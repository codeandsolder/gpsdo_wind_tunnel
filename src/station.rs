//! Surveyed static-station timing reconstruction from measured GPS
//! observations and explicit orbit, clock, bias and antenna products.
use crate::antenna::{Antennas, Basis, local_basis, satellite_basis, sun_ecef, windup_cycles};
use crate::bias::BiasTable;
use crate::calibration::frequency;
use crate::ephemeris::{
    Epoch, GpsPrn, ProductSampler, RecordedSky, import_station_products, parse_epoch_fields,
};
use crate::numeric::{Moments, count_f64, floor_bin, fortran_f64, lerp};
use crate::orbit::{C, EARTH_RATE, Vec3, dot, norm, rotate_z, scale, site_from_ecef, sub};
use crate::rinex::{Event, Metadata, SatelliteObservation, read_observations};
use crate::signal::ionosphere_scale;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub station: String,
    pub antenna_type: String,
    pub signals: [String; 2],
    /// Required clock datum; checked against Bias-SINEX GPS metadata.
    pub clock_reference: [String; 2],
    pub period_s: f64,
    /// Train uncertainty and clock-offset calibration before this GPS
    /// second relative to the SP3 origin; evaluate on later observations.
    pub training_end_s: f64,
    pub elevation_mask_deg: f64,
    pub min_cn0_dbhz: f64,
    pub min_satellites: usize,
    /// Actual pressure when known; otherwise use standard-atmosphere height.
    pub pressure_hpa: Option<f64>,
    pub zenith_wet_m: f64,
    pub zenith_wet_sigma_m: f64,
    pub carrier_outlier_m: f64,
    /// Explicit provenance: orbit/clock and bias products may not be the same
    /// solution. A match of clock reference observables is not datum identity.
    pub provenance: String,
}
impl Options {
    #[expect(
        clippy::float_cmp,
        reason = "nominal frequencies identify discrete GPS bands"
    )]
    fn validate(&self) -> Result<[f64; 2], String> {
        let f = [
            frequency(&self.signals[0]).ok_or("unsupported primary signal")?,
            frequency(&self.signals[1]).ok_or("unsupported secondary signal")?,
        ];
        if f[0] == f[1]
            || self.station.trim().is_empty()
            || self.antenna_type.trim().is_empty()
            || !self.period_s.is_finite()
            || self.period_s <= 0.0
            || !self.training_end_s.is_finite()
            || self.training_end_s <= 0.0
            || !(0.1..90.0).contains(&self.elevation_mask_deg)
            || !(0.0..=100.0).contains(&self.min_cn0_dbhz)
            || !(2..=64).contains(&self.min_satellites)
            || self
                .pressure_hpa
                .is_some_and(|p| !(100.0..=1200.0).contains(&p))
            || !(0.0..=2.0).contains(&self.zenith_wet_m)
            || !(0.0..=2.0).contains(&self.zenith_wet_sigma_m)
            || !self.carrier_outlier_m.is_finite()
            || self.carrier_outlier_m <= 0.0
            || self.provenance.trim().is_empty()
        {
            return Err("invalid static station timing options".into());
        }
        Ok(f)
    }
}

/// First-order ionosphere-free coefficients for two distinct frequencies.
#[must_use = "the returned weights cancel first-order ionospheric delay"]
pub fn if_weights(frequency_hz: [f64; 2]) -> [f64; 2] {
    let a = frequency_hz.map(ionosphere_scale);
    [a[1] / (a[1] - a[0]), -a[0] / (a[1] - a[0])]
}
fn combination(w: [f64; 2], v: [f64; 2]) -> f64 {
    w[1].mul_add(v[1], w[0] * v[0])
}

fn geometry_pseudorange(weights: [f64; 2], code: [Option<f64>; 2]) -> Option<f64> {
    match code {
        [Some(a), Some(b)] => Some(combination(weights, [a, b])),
        [Some(a), None] | [None, Some(a)] => Some(a),
        [None, None] => None,
    }
}

#[derive(Debug, Clone)]
struct StationClock {
    position: Vec3,
    marker_number: String,
    antenna_model: String,
    gps_minus_utc_s: f64,
    points: Vec<(f64, f64)>,
}
#[derive(Default)]
struct StationClockBuilder {
    position: Option<Vec3>,
    marker_number: String,
    antenna_model: String,
    leap: Option<f64>,
    points: Vec<(f64, f64)>,
}

impl StationClockBuilder {
    fn header(&mut self, line: &str, name: &str) -> Result<(), String> {
        if line.contains("LEAP SECONDS") && self.leap.is_none() {
            self.leap = line
                .split_ascii_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok());
        }
        if let Some((data, _)) = line.split_once("SYS / PCVS APPLIED") {
            let mut fields = data.split_ascii_whitespace();
            if fields.next() == Some("G") {
                fields
                    .last()
                    .ok_or("missing GPS antenna model")?
                    .clone_into(&mut self.antenna_model);
            }
        }
        if let Some((data, _)) = line.split_once("SOLN STA NAME / NUM") {
            let mut fields = data.split_ascii_whitespace();
            if fields.next() == Some(name) {
                if self.position.is_some() {
                    return Err("duplicate surveyed station record".into());
                }
                let marker = fields.next().ok_or("missing surveyed station marker")?;
                let mut xyz = [0.0; 3];
                for v in &mut xyz {
                    *v = fields
                        .next()
                        .ok_or("missing CLK station coordinate")?
                        .parse::<f64>()
                        .map_err(|_| "invalid CLK station coordinate")?
                        * 1e-3;
                }
                if fields.next().is_some() {
                    return Err("invalid surveyed station record".into());
                }
                self.position = Some(xyz);
                marker.clone_into(&mut self.marker_number);
            }
        }
        Ok(())
    }

    fn observe(
        &mut self,
        line: &str,
        name: &str,
        origin: Epoch,
        header: bool,
    ) -> Result<(), String> {
        if header {
            return self.header(line, name);
        }
        let mut fields = line.split_ascii_whitespace();
        fields.next();
        if fields.next() != Some(name) {
            return Ok(());
        }
        let t = parse_epoch_fields(fields.by_ref().take(6))?.relative(origin);
        let count = fields
            .next()
            .ok_or("CLK station value count missing")?
            .parse::<usize>()
            .map_err(|_| "invalid CLK value count")?;
        if count == 0 {
            return Err("empty CLK station record".into());
        }
        let value = fortran_f64(
            fields.next().ok_or("CLK station offset missing")?,
            "CLK station offset",
        )?;
        self.points.push((t, value));
        Ok(())
    }

    fn finish(self) -> Result<StationClock, String> {
        if self.antenna_model.is_empty()
            || self.points.len() < 2
            || self.points.windows(2).any(|p| p[0].0 >= p[1].0)
        {
            return Err("missing or invalid precise GPS station clock data".into());
        }
        let position = self
            .position
            .ok_or("surveyed station coordinates missing from CLK")?;
        site_from_ecef(position).ok_or("invalid CLK surveyed ECEF position")?;
        let gps_minus_utc_s = self
            .leap
            .filter(|v| (0.0..=100.0).contains(v))
            .ok_or("missing GPS-UTC offset in CLK")?;
        Ok(StationClock {
            position,
            marker_number: self.marker_number,
            antenna_model: self.antenna_model,
            gps_minus_utc_s,
            points: self.points,
        })
    }
}

fn station_products(
    sp3: impl BufRead,
    clk: impl BufRead,
    name: &str,
) -> Result<(RecordedSky, Epoch, StationClock), String> {
    let mut builder = StationClockBuilder::default();
    let (sky, origin) = import_station_products(sp3, clk, |origin, line, header| {
        builder.observe(line, name, origin, header)
    })?;
    Ok((sky, origin, builder.finish()?))
}

impl StationClock {
    #[expect(
        clippy::float_cmp,
        reason = "a reference clock is accepted only at the identical observed epoch"
    )]
    fn exact(&self, t: f64) -> Option<f64> {
        let i = self.points.partition_point(|p| p.0 < t);
        let point = self.points.get(i)?;
        (point.0 == t).then_some(point.1)
    }
}

#[derive(Debug, Clone, Copy)]
struct Geometry {
    range_m: f64,
    clock_s: f64,
    ray: Vec3,
    position: Vec3,
    tx_s: f64,
}
/// RINEX observation tags use the receiver timebase. Pseudorange identifies
/// satellite-clock transmission time; subtract the satellite clock offset
/// before evaluating the precise orbit. Rotate into the receive ECEF frame
/// using the geometric propagation interval, not receiver clock bias.
fn geometry(
    track: &mut ProductSampler<'_>,
    t: f64,
    pseudorange: f64,
    receiver: Vec3,
) -> Result<Option<Geometry>, String> {
    let tag = t - pseudorange / C;
    let mut tx = tag;
    let Some(mut state) = track.state(tx)? else {
        return Ok(None);
    };
    for _ in 0..4 {
        let next = tag - state.clock_s;
        if (next - tx).abs() < 1e-10 {
            break;
        }
        tx = next;
        let Some(next_state) = track.state(tx)? else {
            return Ok(None);
        };
        state = next_state;
    }
    if (tag - state.clock_s - tx).abs() > 1e-9 {
        return Ok(None);
    }
    let mut offset = sub(state.position_m, receiver);
    let mut range = norm(offset);
    let mut pos = state.position_m;
    for _ in 0..3 {
        pos = rotate_z(state.position_m, -EARTH_RATE * (range / C));
        offset = sub(pos, receiver);
        range = norm(offset);
    }
    if !range.is_finite() || range <= 1e-12 {
        return Err("invalid station propagation vector".into());
    }
    let ray = scale(offset, 1.0 / range);
    Ok(Some(Geometry {
        range_m: range,
        clock_s: state.clock_s,
        ray,
        position: pos,
        tx_s: tx,
    }))
}

/// Compute pressure-derived hydrostatic delay with an explicit wet prior.
///
/// Smooth continued-fraction mapping is a reduced model,
/// not a full meteorological ray trace or site-specific VMF product.
#[must_use = "the returned delay corrects the observation model"]
pub fn neutral_delay(
    latitude_deg: f64,
    altitude_m: f64,
    pressure_hpa: f64,
    wet_m: f64,
    sin_el: f64,
) -> (f64, f64) {
    NeutralDelay::new(latitude_deg, altitude_m, pressure_hpa, wet_m).at(sin_el)
}

/// Fixed zenith delays for the surveyed site and pressure prior.
#[derive(Clone, Copy)]
struct NeutralDelay {
    hydrostatic_m: f64,
    wet_m: f64,
}

impl NeutralDelay {
    fn new(latitude_deg: f64, altitude_m: f64, pressure_hpa: f64, wet_m: f64) -> Self {
        let hydrostatic_m = 0.002_276_8 * pressure_hpa
            / (0.00028 * altitude_m).mul_add(
                -1e-3,
                0.00266_f64.mul_add(-(2.0 * latitude_deg.to_radians()).cos(), 1.0),
            );
        Self {
            hydrostatic_m,
            wet_m,
        }
    }

    fn at(self, sin_el: f64) -> (f64, f64) {
        let mapping = |a: f64, b: f64, c: f64| {
            (1.0 + a / (1.0 + b / (1.0 + c))) / (sin_el + a / (sin_el + b / (sin_el + c)))
        };
        let hydro = mapping(0.00125, 0.0029, 0.062);
        let wet = mapping(0.00058, 0.00146, 0.04391);
        (self.wet_m.mul_add(wet, self.hydrostatic_m * hydro), wet)
    }
}

fn summary(stats: Moments) -> Summary {
    Summary {
        count: stats.n as u64,
        mean: (stats.n > 0).then_some(stats.mean()),
        rms: stats.rms(),
        centered_rms: stats.centered_rms(),
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Summary {
    pub count: u64,
    pub mean: Option<f64>,
    pub rms: Option<f64>,
    pub centered_rms: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct ClockObs {
    corrected_m: f64,
    sin_el: f64,
    bin: (i32, i32),
    wet_map: f64,
}

#[derive(Debug, Clone, Copy)]
struct Obs {
    raw_m: f64,
    bias_m: f64,
    clock: ClockObs,
    rate_mps: Option<f64>,
}
impl Obs {
    fn validate(self) -> Result<Self, String> {
        if ![
            self.raw_m,
            self.bias_m,
            self.clock.corrected_m,
            self.clock.sin_el,
            self.clock.wet_map,
        ]
        .into_iter()
        .all(f64::is_finite)
            || self.rate_mps.is_some_and(|v| !v.is_finite())
        {
            return Err("nonfinite corrected station observation".into());
        }
        Ok(self)
    }
}

#[derive(Debug, Default)]
struct NoiseModel {
    all: Moments,
    elevation: BTreeMap<i32, Moments>,
    bins: BTreeMap<(i32, i32), Moments>,
}
impl NoiseModel {
    fn train(&mut self, obs: &[Obs]) -> Result<(), String> {
        let scale = obs
            .iter()
            .map(|o| o.clock.corrected_m.abs())
            .fold(0.0, f64::max)
            .max(f64::MIN_POSITIVE);
        let weight = obs.iter().map(|o| o.clock.sin_el.powi(2)).sum::<f64>();
        let sum = obs
            .iter()
            .map(|o| (o.clock.corrected_m / scale) * o.clock.sin_el.powi(2))
            .sum::<f64>();
        for o in obs {
            let w = o.clock.sin_el.powi(2);
            if weight <= w {
                continue;
            }
            // Held-out satellite residual against the other satellites.
            // Normalize by the initial sin(elevation) noise assumption.
            let normalized = o.clock.corrected_m / scale;
            let error =
                (normalized - w.mul_add(-normalized, sum) / (weight - w)) * o.clock.sin_el * scale;
            self.all.add(error)?;
            let (el, cn0) = o.clock.bin;
            self.elevation.entry(el).or_default().add(error)?;
            self.bins.entry((el, cn0)).or_default().add(error)?;
        }
        Ok(())
    }
    fn prior_sigma(&self) -> f64 {
        self.all.rms().unwrap_or(0.0).max(1e-3)
    }

    fn relative_sigma(&self, bin: (i32, i32), prior: f64) -> f64 {
        // Shrink in variance units, represented as a norm of weighted
        // amplitudes so a representable standard deviation never needs
        // an overflowing squared intermediate.
        let (el, cn0) = bin;
        let shrink = |parent: f64, cell: Option<&Moments>| {
            cell.map_or(parent, |cell| {
                let fraction = count_f64(cell.n) / (count_f64(cell.n) + 100.0);
                (parent * (1.0 - fraction).sqrt())
                    .hypot((cell.rms().unwrap_or(0.0) / prior) * fraction.sqrt())
            })
        };
        let elevation = shrink(1.0, self.elevation.get(&el));
        shrink(elevation, self.bins.get(&(el, cn0))).max(0.1)
    }
    fn report(&self) -> Vec<NoiseBin> {
        self.bins
            .iter()
            .map(|(&(el, cn0), s)| NoiseBin {
                elevation_min_deg: el,
                cn0_min_dbhz: cn0,
                normalized_leave_one_out_m: summary(*s),
            })
            .collect()
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoiseBin {
    pub elevation_min_deg: i32,
    pub cn0_min_dbhz: i32,
    pub normalized_leave_one_out_m: Summary,
}

#[derive(Debug, Default, Clone, Copy)]
struct ProfileAccumulator {
    rows: u64,
    code: [u64; 2],
    phase: [u64; 2],
    cn0: [Moments; 2],
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileBin {
    pub elevation_min_deg: i32,
    pub observed_rows: u64,
    pub code_observations: [u64; 2],
    pub carrier_observations: [u64; 2],
    pub cn0_dbhz: [Summary; 2],
}
#[derive(Debug, Default)]
struct SignalProfile(BTreeMap<i32, ProfileAccumulator>);
impl SignalProfile {
    fn observe(&mut self, el: f64, o: &SatelliteObservation) -> Result<(), String> {
        let Some(key) = floor_bin(el, 10).map(|key| key.min(80)) else {
            return Err("invalid elevation for signal profile".into());
        };
        let b = self.0.entry(key).or_default();
        b.rows += 1;
        for i in 0..2 {
            b.code[i] += u64::from(o.code_m[i].is_some());
            b.phase[i] += u64::from(o.phase_cycles[i].is_some() && o.lli[i] & 2 == 0);
            if let Some(v) = o.cn0_dbhz[i] {
                b.cn0[i].add(v)?;
            }
        }
        Ok(())
    }
    fn report(&self) -> Vec<ProfileBin> {
        self.0
            .iter()
            .map(|(&el, b)| ProfileBin {
                elevation_min_deg: el,
                observed_rows: b.rows,
                code_observations: b.code,
                carrier_observations: b.phase,
                cn0_dbhz: b.cn0.map(summary),
            })
            .collect()
    }
}
const VARIANTS: [&str; 5] = [
    "raw",
    "code_bias",
    "antenna_and_bias",
    "learned_weights",
    "learned_weights_wet_prior",
];
// A single pass computes the three nominal solutions. The learned
// solution and wet-prior correction share one centered weighted regression.
#[derive(Default)]
struct WeightedClock {
    weight: f64,
    mean: f64,
    wet: f64,
    cross: f64,
    square: f64,
}

impl WeightedClock {
    fn add(&mut self, value: f64, wet: f64, weight: f64) {
        if weight == 0.0 {
            return;
        }
        let total = self.weight + weight;
        let fraction = weight / total;
        let old_wet = self.wet;
        self.mean = lerp(self.mean, value, fraction);
        self.wet = lerp(old_wet, wet, fraction);
        self.cross = (weight * (wet - old_wet)).mul_add(value - self.mean, self.cross);
        self.square = (weight * (wet - old_wet)).mul_add(wet - self.wet, self.square);
        self.weight = total;
    }

    fn clock(&self, wet_sigma: f64, weight_scale: f64, value_scale: f64) -> Option<f64> {
        if self.weight <= 0.0 {
            return None;
        }
        let mut clock = self.mean;
        if wet_sigma > 0.0 {
            // Normalized learned weights are (weight_scale / sigma)^2.
            // Their matching prior precision is (weight_scale / wet_sigma)^2.
            let prior = (weight_scale / wet_sigma).powi(2);
            clock = self
                .wet
                .mul_add(-(self.cross / (self.square + prior)), clock);
        }
        let clock_s = clock * (value_scale / C);
        clock_s.is_finite().then_some(clock_s)
    }
}

#[derive(Default)]
struct NominalClock {
    mean: [f64; 3],
    weight: f64,
}

impl NominalClock {
    fn add(&mut self, obs: Obs, weight: f64) {
        self.weight += weight;
        for (mean, value) in
            self.mean
                .iter_mut()
                .zip([obs.raw_m, obs.bias_m, obs.clock.corrected_m])
        {
            *mean = lerp(*mean, value, weight / self.weight);
        }
    }

    fn solutions(self) -> [Option<f64>; 3] {
        self.mean
            .map(|value| (self.weight > 0.0).then_some(value / C))
    }
}

struct LearnedClock {
    clock: WeightedClock,
    prior: f64,
    value_scale: f64,
}

impl LearnedClock {
    fn new(observations: impl Iterator<Item = ClockObs>, prior: f64) -> Self {
        let value_scale = observations
            .map(|o| o.corrected_m.abs())
            .fold(0.0, f64::max)
            .max(f64::MIN_POSITIVE);
        Self {
            clock: WeightedClock::default(),
            prior,
            value_scale,
        }
    }

    fn add(&mut self, o: ClockObs, weight: f64, relative_sigma: f64) {
        self.clock.add(
            o.corrected_m / self.value_scale,
            o.wet_map,
            weight / relative_sigma.powi(2),
        );
    }

    fn solutions(&self, wet_sigma: f64) -> [Option<f64>; 2] {
        [
            self.clock.clock(0.0, self.prior, self.value_scale),
            self.clock.clock(wet_sigma, self.prior, self.value_scale),
        ]
    }
}

fn solutions(
    obs: &[Obs],
    prior: f64,
    wet_sigma: f64,
    mut relative_sigma: impl FnMut((i32, i32)) -> f64,
) -> [Option<f64>; 5] {
    let mut nominal = NominalClock::default();
    let mut learned = LearnedClock::new(obs.iter().map(|o| o.clock), prior);
    for &o in obs {
        let w = o.clock.sin_el.powi(2);
        nominal.add(o, w);
        learned.add(o.clock, w, relative_sigma(o.clock.bin));
    }
    let [raw, bias, corrected] = nominal.solutions();
    let [weighted, wet] = learned.solutions(wet_sigma);
    [raw, bias, corrected, weighted, wet]
}

fn online_solutions(obs: &[Obs], noise: &NoiseModel, wet_sigma: f64) -> [Option<f64>; 5] {
    let prior = noise.prior_sigma();
    solutions(obs, prior, wet_sigma, |bin| {
        noise.relative_sigma(bin, prior)
    })
}

// All reference recomputation and held-out epochs use the same frozen
// training noise model, including fallback shrinkage for unseen bins.
struct FrozenWeights {
    prior: f64,
    sigmas: BTreeMap<(i32, i32), f64>,
}

impl FrozenWeights {
    fn new(noise: &NoiseModel) -> Self {
        Self {
            prior: noise.prior_sigma(),
            sigmas: BTreeMap::new(),
        }
    }

    fn sigma(&mut self, noise: &NoiseModel, bin: (i32, i32)) -> f64 {
        *self
            .sigmas
            .entry(bin)
            .or_insert_with(|| noise.relative_sigma(bin, self.prior))
    }

    fn solutions(&mut self, obs: &[Obs], noise: &NoiseModel, wet_sigma: f64) -> [Option<f64>; 5] {
        solutions(obs, self.prior, wet_sigma, |bin| self.sigma(noise, bin))
    }
}

// Only the learned solutions depend on the final trained noise model.
// Store their sufficient per-observation inputs in a flat arena and
// retain one endpoint per matched reference epoch.
#[derive(Default)]
struct TrainingRows {
    observations: Vec<ClockObs>,
    epochs: Vec<(f64, usize)>,
}

impl TrainingRows {
    fn add(&mut self, reference: f64, observations: &[Obs]) {
        self.observations
            .extend(observations.iter().map(|o| o.clock));
        self.epochs.push((reference, self.observations.len()));
    }

    fn evaluate(
        self,
        noise: &NoiseModel,
        weights: &mut FrozenWeights,
        wet_sigma: f64,
        stats: &mut [VariantStats],
    ) -> Result<(), String> {
        let mut start = 0;
        for (reference, end) in self.epochs {
            let observations = &self.observations[start..end];
            let mut learned = LearnedClock::new(observations.iter().copied(), weights.prior);
            for &o in observations {
                let sigma = weights.sigma(noise, o.bin);
                learned.add(o, o.sin_el.powi(2), sigma);
            }
            for (value, stats) in learned.solutions(wet_sigma).into_iter().zip(&mut *stats) {
                if let Some(value) = value {
                    stats.train.add(value - reference)?;
                }
            }
            start = end;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct Arc {
    t: f64,
    carrier_m: f64,
    windup: f64,
}

struct StationCorrections {
    bias: [f64; 2],
    antenna: [f64; 2],
    body: Basis,
}

#[derive(Clone, Copy)]
struct CarrierContext {
    old: Option<Arc>,
    time_s: f64,
    geometry_state: Geometry,
    body: Basis,
    base: f64,
    ant: [f64; 2],
}

#[derive(Debug, Default, Clone, Copy)]
struct VariantStats {
    train: Moments,
    heldout: Moments,
    calibrated_heldout: Moments,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Comparison {
    pub name: String,
    pub training_reference_error_s: Summary,
    pub heldout_reference_error_s: Summary,
    pub heldout_after_training_offset_s: Summary,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub options: Options,
    pub epoch_label: String,
    pub station_ecef_m: Vec3,
    pub pressure_hpa: f64,
    pub documents: u64,
    pub epochs: u64,
    pub code_fixes: u64,
    pub carrier_rate_fixes: u64,
    pub selected_observations: u64,
    pub missing_geometry: u64,
    pub missing_bias: u64,
    pub missing_antenna: u64,
    pub carrier_outliers: u64,
    pub comparison: Vec<Comparison>,
    pub carrier_increment_error_s: Summary,
    pub noise_training_bins: Vec<NoiseBin>,
    pub heldout_noise_bins: Vec<NoiseBin>,
    pub training_signal_profile: Vec<ProfileBin>,
    pub heldout_signal_profile: Vec<ProfileBin>,
    pub assumptions: Vec<String>,
}

#[expect(
    clippy::float_cmp,
    reason = "antenna metadata must remain identical throughout the experiment"
)]
fn check_metadata(
    opt: &Options,
    clock: &StationClock,
    previous: Option<&Metadata>,
    meta: &Metadata,
) -> Result<(), String> {
    if meta.marker != opt.station.get(..4).unwrap_or(&opt.station) && meta.marker != opt.station
        || meta.marker_number != clock.marker_number
        || meta.antenna_type.trim_end() != opt.antenna_type.trim_end()
        || meta.clock_offsets_applied.unwrap_or(0) != 0
    {
        return Err("RINEX marker, antenna, or unapplied receiver-clock convention differs from station configuration".into());
    }
    if previous.is_some_and(|old| {
        old.marker != meta.marker
            || old.marker_number != meta.marker_number
            || old.antenna_type != meta.antenna_type
            || old.antenna_serial != meta.antenna_serial
            || old.arp_offset_neu_m != meta.arp_offset_neu_m
    }) {
        return Err("RINEX station metadata changed within experiment".into());
    }
    Ok(())
}

struct Processor<'a, W> {
    opt: Options,
    origin: Epoch,
    label: String,
    clock: StationClock,
    tracks: BTreeMap<GpsPrn, (&'a str, ProductSampler<'a>)>,
    antennas: Antennas,
    biases: BiasTable,
    local: Basis,
    neutral: NeutralDelay,
    pressure: f64,
    code_signals: [String; 2],
    frequency: [f64; 2],
    weights: [f64; 2],
    metadata: Option<Metadata>,
    history: [Option<Arc>; GpsPrn::SLOTS],
    epoch_obs: Vec<Obs>,
    rate_scratch: Vec<f64>,
    noise: NoiseModel,
    training_profile: SignalProfile,
    heldout_profile: SignalProfile,
    training_reference_rows: TrainingRows,
    frozen_weights: Option<FrozenWeights>,
    heldout_noise: NoiseModel,
    variants: [VariantStats; 5],
    reference_integral: Option<(f64, f64)>,
    carrier_comparison: Moments,
    last_time: Option<f64>,
    documents: u64,
    epochs: u64,
    fixes: u64,
    rates: u64,
    selected: u64,
    no_geometry: u64,
    no_bias: u64,
    no_antenna: u64,
    outliers: u64,
    writer: W,
}
impl<W: Write> Processor<'_, W> {
    fn event(&mut self, event: Event<'_>) -> Result<(), String> {
        match event {
            Event::Header(meta) => {
                check_metadata(&self.opt, &self.clock, self.metadata.as_ref(), &meta)?;
                self.metadata = Some(meta);
                self.documents += 1;
                self.history.fill(None);
                self.reference_integral = None;
            }
            Event::Break => {
                self.history.fill(None);
                self.reference_integral = None;
            }
            Event::Epoch {
                time,
                power_loss,
                observations,
            } => self.epoch(time.relative(self.origin), power_loss, observations)?,
        }
        Ok(())
    }
    fn observation(
        &mut self,
        time_s: f64,
        observation: SatelliteObservation,
        sun: Vec3,
    ) -> Result<Option<Obs>, String> {
        let old = self.history[observation.satellite.index()].take();
        let Some(pseudorange) = geometry_pseudorange(self.weights, observation.code_m) else {
            return Ok(None);
        };
        let Some((name, track)) = self.tracks.get_mut(&observation.satellite) else {
            self.no_geometry += 1;
            return Ok(None);
        };
        let name = *name;
        let Some(geometry_state) = geometry(track, time_s, pseudorange, self.clock.position)?
        else {
            self.no_geometry += 1;
            return Ok(None);
        };
        let sin_el = dot(geometry_state.ray, self.local.z).clamp(-1.0, 1.0);
        let elevation = sin_el.asin().to_degrees();
        if elevation < self.opt.elevation_mask_deg {
            return Ok(None);
        }
        if time_s < self.opt.training_end_s {
            self.training_profile.observe(elevation, &observation)?;
        } else {
            self.heldout_profile.observe(elevation, &observation)?;
        }
        let [Some(band_a), Some(band_b)] = observation.code_m else {
            return Ok(None);
        };
        let [Some(cn0_a), Some(cn0_b)] = observation.cn0_dbhz else {
            return Ok(None);
        };
        let cn0 = cn0_a.min(cn0_b);
        if cn0 < self.opt.min_cn0_dbhz {
            return Ok(None);
        }
        let Some(StationCorrections {
            bias: bias_pair,
            antenna: ant,
            body,
        }) = self.corrections(name, geometry_state, time_s, sun)?
        else {
            return Ok(None);
        };
        let (trop, wet_map) = self.neutral.at(sin_el);
        // Subtract the large modeled geometric range separately per band
        // before combining, retaining precision at centimetre scale.
        let base = C.mul_add(-geometry_state.clock_s, geometry_state.range_m) + trop;
        let raw = combination(self.weights, [band_a - base, band_b - base]);
        let bias = raw - combination(self.weights, bias_pair);
        let corrected = bias - combination(self.weights, ant);
        let rate = self.carrier_rate(
            observation,
            CarrierContext {
                old,
                time_s,
                geometry_state,
                body,
                base,
                ant,
            },
        );
        let obs = Obs {
            raw_m: raw,
            bias_m: bias,
            clock: ClockObs {
                corrected_m: corrected,
                sin_el,
                bin: (
                    floor_bin(elevation, 10)
                        .ok_or("invalid station elevation bin")?
                        .min(80),
                    floor_bin(cn0, 5).ok_or("invalid station C/N0 bin")?,
                ),
                wet_map,
            },
            rate_mps: rate,
        }
        .validate()?;
        self.selected += 1;
        Ok(Some(obs))
    }
    fn corrections(
        &mut self,
        satellite: &str,
        geometry_state: Geometry,
        time_s: f64,
        sun: Vec3,
    ) -> Result<Option<StationCorrections>, String> {
        let meta = self
            .metadata
            .as_ref()
            .ok_or("missing observation metadata")?;
        let bias_a = self.biases.code_m(satellite, &self.code_signals[0], time_s);
        let bias_b = self.biases.code_m(satellite, &self.code_signals[1], time_s);
        let Some(bias_pair) = bias_a.zip(bias_b) else {
            self.no_bias += 1;
            return Ok(None);
        };
        let Some(body) = satellite_basis(geometry_state.position, sun) else {
            self.no_antenna += 1;
            return Ok(None);
        };
        let Some(ant) = self.antennas.corrections(
            satellite,
            &meta.antenna_serial,
            &self.opt.signals,
            crate::antenna::CorrectionGeometry {
                time_s: geometry_state.tx_s,
                ray: geometry_state.ray,
                local: self.local,
                body,
                arp_neu: meta.arp_offset_neu_m,
            },
        ) else {
            self.no_antenna += 1;
            return Ok(None);
        };
        Ok(Some(StationCorrections {
            bias: bias_pair.into(),
            antenna: ant,
            body,
        }))
    }

    fn carrier_rate(
        &mut self,
        observation: SatelliteObservation,
        context: CarrierContext,
    ) -> Option<f64> {
        let CarrierContext {
            old,
            time_s,
            geometry_state,
            body,
            base,
            ant,
        } = context;
        let mut rate = None;
        if let [Some(band_a), Some(band_b)] = observation.phase_cycles
            && observation.lli.iter().all(|v| v & 2 == 0)
        {
            let continuous = old.filter(|p| {
                observation.lli.iter().all(|v| v & 1 == 0)
                    && (time_s - p.t - self.opt.period_s).abs() < 1e-7 * self.opt.period_s
            });
            if let Some(principal) = windup_cycles(geometry_state.ray, self.local, body) {
                let windup =
                    continuous.map_or(principal, |p| principal + (p.windup - principal).round());
                let carrier = combination(
                    self.weights,
                    [
                        (band_a - windup) * C / self.frequency[0] - base - ant[0],
                        (band_b - windup) * C / self.frequency[1] - base - ant[1],
                    ],
                );
                rate = continuous.map(|p| (carrier - p.carrier_m) / self.opt.period_s);
                self.history[observation.satellite.index()] = Some(Arc {
                    t: time_s,
                    carrier_m: carrier,
                    windup,
                });
            }
        }
        rate
    }
    fn estimate_rate(&mut self, obs: &[Obs]) -> (Option<f64>, usize) {
        let rates = &mut self.rate_scratch;
        rates.clear();
        rates.extend(obs.iter().filter_map(|o| o.rate_mps));
        let mut rate = None;
        let mut rate_n = 0;
        if rates.len() >= self.opt.min_satellites {
            let middle = rates.len() / 2;
            let (_, median, _) = rates.select_nth_unstable_by(middle, f64::total_cmp);
            let median = *median;
            let mut sum = 0.0;
            let mut weight = 0.0;
            for o in obs {
                if let Some(v) = o.rate_mps {
                    if (v - median).abs() * self.opt.period_s > self.opt.carrier_outlier_m {
                        self.outliers += 1;
                        continue;
                    }
                    let w = o.clock.sin_el.powi(2);
                    sum = f64::mul_add(w, v, sum);
                    weight += w;
                    rate_n += 1;
                }
            }
            if rate_n >= self.opt.min_satellites && weight > 0.0 {
                rate = Some(sum / weight / C);
                self.rates += 1;
            }
        }
        (rate, rate_n)
    }

    fn finalize_training(&mut self) -> Result<(), String> {
        if self.frozen_weights.is_some() {
            return Ok(());
        }
        let mut weights = FrozenWeights::new(&self.noise);
        std::mem::take(&mut self.training_reference_rows).evaluate(
            &self.noise,
            &mut weights,
            self.opt.zenith_wet_sigma_m,
            &mut self.variants[3..],
        )?;
        self.frozen_weights = Some(weights);
        Ok(())
    }
    fn estimate_clock(
        &mut self,
        obs: &[Obs],
        training: bool,
        reference: Option<f64>,
    ) -> Result<[Option<f64>; 5], String> {
        let mut fix = [None; 5];
        if obs.len() >= self.opt.min_satellites {
            fix = if training {
                self.noise.train(obs)?;
                online_solutions(obs, &self.noise, self.opt.zenith_wet_sigma_m)
            } else {
                self.heldout_noise.train(obs)?;
                self.frozen_weights
                    .as_mut()
                    .ok_or("missing frozen training weights")?
                    .solutions(obs, &self.noise, self.opt.zenith_wet_sigma_m)
            };
            if fix.iter().all(Option::is_some) {
                self.fixes += 1;
            }
            if let Some(reference) = reference {
                if training {
                    for (value, stats) in fix[..3].iter().zip(&mut self.variants[..3]) {
                        if let Some(value) = value {
                            stats.train.add(value - reference)?;
                        }
                    }
                    self.training_reference_rows.add(reference, obs);
                } else {
                    for (value, stats) in fix.iter().zip(&mut self.variants) {
                        if let Some(value) = value {
                            let error = value - reference;
                            stats.heldout.add(error)?;
                            if stats.train.n > 0 {
                                stats.calibrated_heldout.add(error - stats.train.mean())?;
                            }
                        }
                    }
                }
            }
        }
        Ok(fix)
    }

    fn epoch(
        &mut self,
        t: f64,
        power_loss: bool,
        observations: &[SatelliteObservation],
    ) -> Result<(), String> {
        if self.last_time.is_some_and(|p| t <= p) {
            return Err("duplicate or unordered station epochs".into());
        }
        if (t / self.opt.period_s - (t / self.opt.period_s).round()).abs() > 1e-6 {
            return Err("station observation time not on requested grid".into());
        }
        if power_loss
            || self
                .last_time
                .is_some_and(|p| (t - p - self.opt.period_s).abs() > 1e-7 * self.opt.period_s)
        {
            self.history.fill(None);
            self.reference_integral = None;
        }
        self.last_time = Some(t);
        self.epochs += 1;
        let sun = sun_ecef(self.origin, t, self.clock.gps_minus_utc_s);
        let mut obs = std::mem::take(&mut self.epoch_obs);
        obs.clear();
        for &observation in observations {
            if let Some(o) = self.observation(t, observation, sun)? {
                obs.push(o);
            }
        }
        // Clear missing satellites explicitly, even when the time grid
        // is near its floating-point precision limit.
        for history in &mut self.history {
            if history.is_some_and(|p| p.t.to_bits() != t.to_bits()) {
                *history = None;
            }
        }
        let training = t < self.opt.training_end_s;
        if !training {
            self.finalize_training()?;
        }
        if !training && self.noise.all.n == 0 {
            return Err("no training observations before held-out interval".into());
        }
        let reference = self.clock.exact(t);
        let fix = self.estimate_clock(&obs, training, reference)?;
        let (rate, rate_n) = self.estimate_rate(&obs);
        // Integral across complete intervals between exact published station
        // clock epochs. Never interpolate reference values through gaps.
        if let Some((reference_t, expected)) = self.reference_integral {
            if let Some(rate) = rate {
                let remaining = f64::mul_add(rate, self.opt.period_s, expected);
                if let Some(reference) = reference {
                    if !training && reference_t >= self.opt.training_end_s {
                        self.carrier_comparison.add(remaining - reference)?;
                    }
                    self.reference_integral = Some((t, reference));
                } else {
                    self.reference_integral = Some((reference_t, remaining));
                }
            } else {
                self.reference_integral = None;
            }
        }
        if self.reference_integral.is_none() {
            self.reference_integral = reference.map(|r| (t, r));
        }
        let field = |v| crate::output::OptionalCell(v);
        writeln!(
            self.writer,
            "{t:.9},{},{},{},{},{},{},{},{},{rate_n}",
            field(reference),
            obs.len(),
            field(fix[0]),
            field(fix[1]),
            field(fix[2]),
            field(fix[3]),
            field(fix[4]),
            field(rate)
        )
        .map_err(|e| e.to_string())?;
        self.epoch_obs = obs;
        Ok(())
    }
    fn report(self) -> Result<Report, String> {
        if self.fixes == 0 || self.variants[0].train.n == 0 || self.variants[0].heldout.n == 0 {
            return Err(format!(
                "insufficient matched station-clock epochs: fixes={}, train={}, heldout={}, missing geometry/bias/antenna={}/{}/{}",
                self.fixes,
                self.variants[0].train.n,
                self.variants[0].heldout.n,
                self.no_geometry,
                self.no_bias,
                self.no_antenna
            ));
        }
        Ok(Report{options:self.opt,epoch_label:self.label,station_ecef_m:self.clock.position,pressure_hpa:self.pressure,
            documents:self.documents,epochs:self.epochs,code_fixes:self.fixes,carrier_rate_fixes:self.rates,
            selected_observations:self.selected,missing_geometry:self.no_geometry,missing_bias:self.no_bias,missing_antenna:self.no_antenna,carrier_outliers:self.outliers,
            comparison:VARIANTS.into_iter().zip(self.variants).map(|(name,s)|Comparison{name:name.into(),training_reference_error_s:summary(s.train),heldout_reference_error_s:summary(s.heldout),heldout_after_training_offset_s:summary(s.calibrated_heldout)}).collect(),
            carrier_increment_error_s:summary(self.carrier_comparison),noise_training_bins:self.noise.report(),heldout_noise_bins:self.heldout_noise.report(),training_signal_profile:self.training_profile.report(),heldout_signal_profile:self.heldout_profile.report(),
            assumptions:vec![
                "GPS-only surveyed static station; precise SP3/CLK with declared Bias-SINEX clock reference and matching ANTEX release. Bias and clock products can still have different datums; provenance is explicit.".into(),
                "Code observations are combined ionosphere-free; model includes satellite clock relativity, transmit-time and Earth rotation, receiver and satellite antenna PCO/PCV, ARP offsets, code OSBs and pressure/wet neutral atmosphere approximation.".into(),
                "ANTEX phase corrections approximate code antenna delays; group-delay variation, site displacement, detailed meteorology, higher-order ionosphere and receiver hardware bias are not independently modeled. Nominal satellite yaw and phase wind-up omit eclipse maneuvers and EOP.".into(),
                "Training-only leave-one-out residual second moments estimate relative code weights, with shrinkage. Exact training clock offsets are evaluated with the frozen final training weights; training CSV learned fixes are online estimates. Exact published station-clock epochs are compared without interpolation, and constant offset is estimated only on training. Station reference shares GNSS products and is not independent UTC truth.".into(),
                "Per-band C/N0 and code/carrier counts are conditional on RINEX rows containing at least one selected code and visible product geometry; they are not absolute acquisition probability.".into(),
                "Carrier increments use continuous matched arcs and median-relative slip rejection; phase ambiguities cancel only within arcs. Complete reference-interval increments are compared without filling gaps.".into(),
            ]})
    }
}

#[derive(Clone, Copy)]
pub struct Inputs<R> {
    pub sp3: R,
    pub clock: R,
    pub bias: R,
    pub antenna: R,
}

/// Process chronological RINEX observation streams into epoch solutions and
/// a compact held-out station timing report.
///
/// # Errors
/// Invalid or inconsistent products, metadata, observations or insufficient
/// training/held-out coverage.
pub fn analyze(
    inputs: Inputs<impl BufRead>,
    options: Options,
    readers: impl IntoIterator<Item = impl BufRead>,
    mut writer: impl Write,
) -> Result<Report, String> {
    let frequency = options.validate()?;
    let (sky, origin, clock) = station_products(inputs.sp3, inputs.clock, &options.station)?;
    let biases = BiasTable::parse(inputs.bias, origin)?;
    if biases.clock_reference != options.clock_reference
        || biases.antenna_model != clock.antenna_model
    {
        return Err(
            "bias clock datum or antenna release does not match configured precise product".into(),
        );
    }
    let antennas = Antennas::parse(
        inputs.antenna,
        origin,
        &options.antenna_type,
        &clock.antenna_model,
    )?;
    let site = site_from_ecef(clock.position).ok_or("invalid station ECEF")?;
    let pressure = options
        .pressure_hpa
        .unwrap_or_else(|| 1013.25 * 2.25577e-5f64.mul_add(-site.altitude_m, 1.0).powf(5.25588));
    let local = local_basis(site.latitude_deg, site.longitude_deg);
    let tracks = sky
        .tracks
        .iter()
        .map(|t| {
            let prn = GpsPrn::parse(&t.name).ok_or("invalid station product PRN")?;
            Ok((prn, (t.name.as_str(), t.truth.sampler())))
        })
        .collect::<Result<_, String>>()?;
    writeln!(writer,"time_s,reference_clock_s,satellites,raw_clock_s,bias_clock_s,corrected_clock_s,learned_clock_s,learned_wet_clock_s,carrier_rate,rate_satellites").map_err(|e|e.to_string())?;
    let signals = options.signals.clone();
    let code_signals = signals.each_ref().map(|s| format!("C{s}"));
    let mut p = Processor {
        neutral: NeutralDelay::new(
            site.latitude_deg,
            site.altitude_m,
            pressure,
            options.zenith_wet_m,
        ),
        opt: options,
        origin,
        label: sky.epoch_label.clone(),
        clock,
        tracks,
        antennas,
        biases,
        local,
        pressure,
        code_signals,
        frequency,
        weights: if_weights(frequency),
        metadata: None,
        history: [None; GpsPrn::SLOTS],
        epoch_obs: Vec::new(),
        rate_scratch: Vec::new(),
        noise: NoiseModel::default(),
        training_profile: SignalProfile::default(),
        heldout_profile: SignalProfile::default(),
        training_reference_rows: TrainingRows::default(),
        frozen_weights: None,
        heldout_noise: NoiseModel::default(),
        variants: Default::default(),
        reference_integral: None,
        carrier_comparison: Moments::default(),
        last_time: None,
        documents: 0,
        epochs: 0,
        fixes: 0,
        rates: 0,
        selected: 0,
        no_geometry: 0,
        no_bias: 0,
        no_antenna: 0,
        outliers: 0,
        writer,
    };
    for reader in readers {
        read_observations(reader, &signals, |e| p.event(e))?;
        p.history.fill(None);
        p.reference_integral = None;
    }
    p.writer.flush().map_err(|e| e.to_string())?;
    p.report()
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileReport {
    pub options: Options,
    pub epoch_label: String,
    pub station_ecef_m: Vec3,
    pub documents: u64,
    pub epochs: u64,
    pub missing_geometry: u64,
    pub training_signal_profile: Vec<ProfileBin>,
    pub heldout_signal_profile: Vec<ProfileBin>,
    pub assumption: String,
}

/// Measure per-frequency conditional link-budget profiles independently of
/// code-bias and antenna products. A band need not have an absolute OSB to
/// characterize its observed C/N0 or availability.
///
/// # Errors
/// Invalid station products, observation metadata, cadence or absent profiles.
pub fn analyze_profiles(
    sp3: impl BufRead,
    clock_text: impl BufRead,
    options: Options,
    readers: impl IntoIterator<Item = impl BufRead>,
) -> Result<ProfileReport, String> {
    let f = options.validate()?;
    let weights = if_weights(f);
    let (sky, origin, clock) = station_products(sp3, clock_text, &options.station)?;
    let site = site_from_ecef(clock.position).ok_or("invalid surveyed ECEF")?;
    let local = local_basis(site.latitude_deg, site.longitude_deg);
    let mut tracks: BTreeMap<_, _> = sky
        .tracks
        .iter()
        .map(|t| {
            let prn = GpsPrn::parse(&t.name).ok_or("invalid station product PRN")?;
            Ok((prn, t.truth.sampler()))
        })
        .collect::<Result<_, String>>()?;
    let mut train = SignalProfile::default();
    let mut heldout = SignalProfile::default();
    let mut metadata = None;
    let mut last_time = None;
    let mut documents = 0;
    let mut epochs = 0;
    let mut missing_geometry = 0;
    for reader in readers {
        read_observations(reader, &options.signals, |event| {
            match event {
                Event::Header(meta) => {
                    check_metadata(&options, &clock, metadata.as_ref(), &meta)?;
                    metadata = Some(meta);
                    documents += 1;
                }
                Event::Break => {}
                Event::Epoch {
                    time, observations, ..
                } => {
                    let t = time.relative(origin);
                    if last_time.is_some_and(|last| last >= t)
                        || (t / options.period_s - (t / options.period_s).round()).abs() > 1e-6
                    {
                        return Err("invalid or unordered profile observation epoch".into());
                    }
                    last_time = Some(t);
                    epochs += 1;
                    let profile = if t < options.training_end_s {
                        &mut train
                    } else {
                        &mut heldout
                    };
                    for o in observations {
                        let Some(pseudorange) = geometry_pseudorange(weights, o.code_m) else {
                            continue;
                        };
                        let geometry_state = match tracks.get_mut(&o.satellite) {
                            Some(track) => geometry(track, t, pseudorange, clock.position)?,
                            None => None,
                        };
                        let Some(g) = geometry_state else {
                            missing_geometry += 1;
                            continue;
                        };
                        let elevation = dot(g.ray, local.z).clamp(-1.0, 1.0).asin().to_degrees();
                        if elevation >= options.elevation_mask_deg {
                            profile.observe(elevation, o)?;
                        }
                    }
                }
            }
            Ok(())
        })?;
    }
    if train.0.is_empty() || heldout.0.is_empty() {
        return Err("missing training or held-out signal profile".into());
    }
    Ok(ProfileReport{options,epoch_label:sky.epoch_label,station_ecef_m:clock.position,documents,epochs,missing_geometry,
        training_signal_profile:train.report(),heldout_signal_profile:heldout.report(),
        assumption:"Conditional per-band C/N0 and code/carrier presence among RINEX rows with at least one selected code and visible product geometry. No absolute acquisition probability, no code-bias or antenna correction needed.".into()})
}

#[cfg(test)]
mod tests {
    use super::{
        ClockObs, FrozenWeights, NoiseModel, Obs, TrainingRows, VariantStats, online_solutions,
    };
    use crate::orbit::C;

    #[test]
    fn common_clock_and_wet_prior_match_weighted_normal_equations() -> Result<(), String> {
        let observations = [
            Obs {
                raw_m: 12.0,
                bias_m: 10.0,
                clock: ClockObs {
                    corrected_m: 8.0,
                    sin_el: 0.5,
                    bin: (30, 40),
                    wet_map: 2.0,
                },
                rate_mps: None,
            },
            Obs {
                raw_m: 24.0,
                bias_m: 22.0,
                clock: ClockObs {
                    corrected_m: 20.0,
                    sin_el: 1.0,
                    bin: (80, 40),
                    wet_map: 1.0,
                },
                rate_mps: None,
            },
        ];
        let model = NoiseModel::default();
        let sigma = 0.001;
        let result = online_solutions(&observations, &model, sigma);
        let expected = [21.6, 19.6, 17.6, 17.6, 20.0];
        // Weighted mean corrected clock is 17.6 m; centered wet
        // covariance is -2.4 and variance is 0.2. Prior precision 1
        // in normalized coordinates gives 17.6 + 1.2*2.4/1.2 = 20.
        for (actual, expected) in result.into_iter().zip(expected) {
            assert!(actual.ok_or("missing clock")?.mul_add(C, -expected).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn station_clock_weighting_preserves_large_finite_common_offset() -> Result<(), String> {
        let obs = Obs {
            raw_m: 1e308,
            bias_m: 1e308,
            clock: ClockObs {
                corrected_m: 1e308,
                sin_el: 1.0,
                bin: (80, 40),
                wet_map: 1.0,
            },
            rate_mps: None,
        };
        let result = online_solutions(&[obs; 4], &NoiseModel::default(), 0.1);
        for clock in result {
            assert!((clock.ok_or("missing clock")? / (1e308 / C) - 1.0).abs() < 1e-13);
        }
        Ok(())
    }
    #[test]
    fn retained_training_rows_use_final_weights_and_preserve_epoch_boundaries() -> Result<(), String>
    {
        let observation = |corrected_m, sin_el, bin, wet_map| Obs {
            raw_m: corrected_m,
            bias_m: corrected_m,
            clock: ClockObs {
                corrected_m,
                sin_el,
                bin,
                wet_map,
            },
            rate_mps: None,
        };
        let epochs = [
            (
                3.0 / C,
                [
                    observation(5.0, 0.5, (30, 40), 2.0),
                    observation(10.0, 1.0, (80, 45), 1.0),
                ],
            ),
            (
                7.0 / C,
                [
                    observation(-20.0, 0.5, (30, 40), 2.0),
                    observation(14.0, 1.0, (80, 45), 1.0),
                ],
            ),
        ];
        let wet_sigma = 0.2;
        let mut rows = TrainingRows::default();
        let mut noise = NoiseModel::default();
        for (reference, obs) in &epochs {
            noise.train(obs)?;
            rows.add(*reference, obs);
        }
        let prior = noise.prior_sigma();
        let mut expected = [[0.0; 2]; 2];
        for ((reference, obs), out) in epochs.iter().zip(&mut expected) {
            let w = obs
                .map(|o| o.clock.sin_el.powi(2) / noise.relative_sigma(o.clock.bin, prior).powi(2));
            let x = obs.map(|o| o.clock.wet_map);
            let y = obs.map(|o| o.clock.corrected_m);
            let sum = w.iter().sum::<f64>();
            let sx = w[0].mul_add(x[0], w[1] * x[1]);
            let sy = w[0].mul_add(y[0], w[1] * y[1]);
            let map_square = (prior / wet_sigma).mul_add(
                prior / wet_sigma,
                w[0].mul_add(x[0].powi(2), w[1] * x[1].powi(2)),
            );
            let xy = (w[0] * x[0]).mul_add(y[0], w[1] * x[1] * y[1]);
            let det = sum.mul_add(map_square, -sx.powi(2));
            *out = [
                sy / sum / C - reference,
                sy.mul_add(map_square, -sx * xy) / det / C - reference,
            ];
        }
        let mut weights = FrozenWeights::new(&noise);
        let mut stats = [VariantStats::default(); 2];
        rows.evaluate(&noise, &mut weights, wet_sigma, &mut stats)?;
        for (i, stats) in stats.iter().enumerate() {
            assert_eq!(stats.train.n, 2);
            assert!((stats.train.mean() - expected[0][i].midpoint(expected[1][i])).abs() < 1e-20);
            let rms = expected[0][i]
                .powi(2)
                .midpoint(expected[1][i].powi(2))
                .sqrt();
            assert!((stats.train.rms().ok_or("missing training RMS")? - rms).abs() < 1e-20);
        }
        // An unseen held-out bin must use the training prior and elevation
        // fallback, never learn from held-out observations.
        let unseen = [
            observation(9.0, 0.5, (30, 60), 2.0),
            observation(4.0, 1.0, (80, 45), 1.0),
        ];
        let direct = online_solutions(&unseen, &noise, wet_sigma);
        let cached = weights.solutions(&unseen, &noise, wet_sigma);
        assert_eq!(
            direct.map(|v| v.map(f64::to_bits)),
            cached.map(|v| v.map(f64::to_bits))
        );
        Ok(())
    }
}
