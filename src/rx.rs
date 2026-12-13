//! Observation-domain GNSS receiver: dynamic geometry, error processes, RF cascade,
//! tracking-state surrogates and surveyed-position or joint position/clock WLS.
use crate::config::{ObservationMode, Receiver, Scenario, Signal, ValidatedScenario};
use crate::noise::{ChannelKey, Ou, OuStep, RandomEpoch, RandomStream, normal, quantize};
use crate::orbit::{self, C, Vec3, add, dot, norm, scale, sub};
use crate::signal::{self, MAX_SIGNALS};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::struct_field_names,
    reason = "all RF budget quantities explicitly use decibels"
)]
pub struct RfBudget {
    pub gain_db: f64,
    pub noise_figure_db: f64,
    pub implementation_loss_db: f64,
}
#[must_use = "the returned cascade budget determines receiver sensitivity"]
pub fn rf_budget(rx: &Receiver) -> RfBudget {
    // Friis in the log domain: a long cascade can exceed f64's linear
    // dynamic range even though its dB representation is perfectly finite.
    const DB_TO_NEPER: f64 = std::f64::consts::LN_10 / 10.0;
    let mut gain_db = 0.0;
    let mut log_factor = 0.0_f64;
    let mut loss = 0.0;
    for stage in &rx.stages {
        if stage.noise_figure_db > 0.0 {
            let term = f64::mul_add(
                gain_db,
                -DB_TO_NEPER,
                (stage.noise_figure_db * DB_TO_NEPER).exp_m1().ln(),
            );
            let high = log_factor.max(term);
            let low = log_factor.min(term);
            log_factor = high + (low - high).exp().ln_1p();
        }
        gain_db += stage.gain_db;
        loss += stage.implementation_loss_db;
    }
    RfBudget {
        gain_db,
        noise_figure_db: log_factor / DB_TO_NEPER,
        implementation_loss_db: loss,
    }
}

#[derive(Debug, Default)]
struct Band {
    dll_noise: Ou,
    pll_noise: Ou,
    acquisition_elapsed: f64,
    locked: bool,
    code_track: Option<f64>,
    carrier_track: Option<f64>,
    prev_carrier: Option<f64>,
    physical_carrier: Option<f64>,
    residual_rate_hz: Option<f64>,
}
impl Band {
    fn lose_lock(&mut self) {
        self.locked = false;
        self.acquisition_elapsed = 0.0;
        self.code_track = None;
        self.carrier_track = None;
        self.prev_carrier = None;
        self.physical_carrier = None;
        self.residual_rate_hz = None;
        self.dll_noise = Ou::default();
        self.pll_noise = Ou::default();
    }
}

#[derive(Debug)]
struct Channel {
    id: u32,
    random_key: ChannelKey,
    orbit: [Ou; 3],
    clock: Ou,
    multipath: crate::multipath::State,
    bands: Vec<TrackedBand>,
    mask: u16,
    hatch: Option<f64>,
    hatch_age: f64,
}

impl Channel {
    fn new(
        id: u32,
        recorded: bool,
        signals: &[Signal],
        multipath: &crate::multipath::Sampling,
    ) -> Self {
        let key = u64::from(id) | if recorded { 1 << 32 } else { 0 };
        Self {
            id,
            random_key: ChannelKey::new(key),
            orbit: Default::default(),
            clock: Ou::default(),
            multipath: multipath.state(key),
            bands: signals
                .iter()
                .map(|signal| TrackedBand {
                    key: ChannelKey::new(key ^ signal.carrier_hz.to_bits().rotate_left(17)),
                    state: Band::default(),
                })
                .collect(),
            mask: 0,
            hatch: None,
            hatch_age: 0.0,
        }
    }
    const fn reset_arc(&mut self) {
        self.mask = 0;
        self.hatch = None;
        self.hatch_age = 0.0;
    }
    fn advance_errors(
        &mut self,
        s: &crate::config::Sky,
        dynamics: &ReceiverDynamics,
        epoch: RandomEpoch,
    ) -> Result<SatelliteErrors, String> {
        let stream = epoch.stream(self.random_key);
        let error = std::array::from_fn(|axis| {
            self.orbit[axis].advance(s.ephemeris_sigma_m, dynamics.ephemeris, || {
                stream.normal(10 + axis as u64)
            })
        });
        let clock = self
            .clock
            .advance(s.satellite_clock_sigma_s, dynamics.satellite_clock, || {
                stream.normal(13)
            });
        let mp = self.multipath.advance(epoch);
        if !error
            .into_iter()
            .chain([clock])
            .chain(mp.code_m)
            .chain(mp.carrier_m)
            .all(f64::is_finite)
        {
            return Err("nonfinite satellite error process".into());
        }
        Ok(SatelliteErrors {
            orbit: error,
            clock,
            multipath: mp,
        })
    }

    fn lose_lock(&mut self) {
        for band in &mut self.bands {
            band.state.lose_lock();
        }
        self.reset_arc();
    }
}

struct SatelliteErrors {
    orbit: Vec3,
    clock: f64,
    multipath: crate::multipath::Measurement,
}

#[derive(Debug)]
struct TrackedBand {
    key: ChannelKey,
    state: Band,
}

#[derive(Debug, Clone, Copy)]
struct BandMeasurement {
    code: f64,
    carrier: f64,
    delta: Option<f64>,
    code_sigma: f64,
    carrier_sigma: f64,
    cn0_dbhz: f64,
}

#[derive(Clone, Copy)]
struct BandInput {
    random: RandomStream,
    cn0_dbhz: f64,
    code: f64,
    carrier: f64,
}

#[derive(Clone, Copy)]
struct TrackingDynamics {
    dll: OuStep,
    pll: OuStep,
    slip_probability: f64,
    ionosphere_scale: f64,
    thermal: signal::ThermalModel,
}

impl TrackingDynamics {
    fn new(signal: &Signal, dt: f64) -> Self {
        Self {
            dll: OuStep::from_ratio(4.0 * (signal.dll_bandwidth_hz * dt)),
            pll: OuStep::from_ratio(4.0 * (signal.pll_bandwidth_hz * dt)),
            slip_probability: -(-signal.cycle_slip_rate_per_s * dt).exp_m1(),
            ionosphere_scale: signal::ionosphere_scale(signal.carrier_hz),
            thermal: signal::ThermalModel::new(signal),
        }
    }
}

struct ReceiverDynamics {
    ephemeris: OuStep,
    satellite_clock: OuStep,
    atmosphere: OuStep,
    common_clock: OuStep,
    tracking: Vec<TrackingDynamics>,
    sin_elevation_mask: f64,
    ionosphere_mapping: signal::IonosphereMapping,
    phase_prior: [f64; 2],
    rate_prior: [f64; 2],
    common_phase_var: f64,
    common_rate_var: f64,
    period_s: f64,
    code_variance: f64,
    carrier_difference_variance: f64,
}

impl ReceiverDynamics {
    fn new(cfg: &Scenario, front_end: &ReceiverFrontEnd) -> Self {
        let dt = cfg.step_s * f64::from(cfg.receiver_period_steps);
        let sky = &cfg.sky;
        let ephemeris = OuStep::new(dt, sky.ephemeris_correlation_s);
        let satellite_clock = OuStep::new(dt, sky.satellite_clock_correlation_s);
        let ephemeris_var = sky.ephemeris_sigma_m.powi(2);
        let clock_var = (C * sky.satellite_clock_sigma_s).powi(2);
        let atmosphere = OuStep::new(dt, sky.atmosphere_correlation_s);
        let common_clock = OuStep::new(dt, sky.common_clock_correlation_s);
        let phase_prior = [sky.ionosphere_sigma_m, sky.troposphere_sigma_m];
        let rate_factor = atmosphere.difference_variance_factor().sqrt() / dt;
        let (phase_var, rate_var) = front_end.noise_variance();
        Self {
            ephemeris,
            satellite_clock,
            atmosphere,
            common_clock,
            ionosphere_mapping: signal::IonosphereMapping::new(sky.ionosphere_shell_height_m),
            phase_prior,
            rate_prior: phase_prior.map(|v| v * rate_factor),
            common_phase_var: sky
                .common_clock_sigma_s
                .mul_add(sky.common_clock_sigma_s, phase_var),
            common_rate_var: sky.common_clock_sigma_s.powi(2)
                * common_clock.difference_variance_factor()
                / dt.powi(2)
                + rate_var,
            tracking: cfg
                .rx
                .signals
                .iter()
                .map(|signal| TrackingDynamics::new(signal, dt))
                .collect(),
            sin_elevation_mask: cfg.site.elevation_mask_deg.to_radians().sin(),
            period_s: dt,
            code_variance: ephemeris_var + clock_var,
            carrier_difference_variance: clock_var.mul_add(
                satellite_clock.difference_variance_factor(),
                ephemeris_var * ephemeris.difference_variance_factor(),
            ),
        }
    }
}

/// Track a single physical band independently. Satellite/model and common
/// clock errors are supplied by the caller in nondispersive metres.
fn track_band(
    band: &mut Band,
    signal: &Signal,
    rx: &Receiver,
    epoch: ReceiverEpoch,
    input: BandInput,
    dynamics: &TrackingDynamics,
) -> Result<Option<BandMeasurement>, String> {
    let BandInput {
        random,
        cn0_dbhz,
        code,
        carrier,
    } = input;
    if ![cn0_dbhz, code, carrier].into_iter().all(f64::is_finite) {
        return Err("nonfinite band input".into());
    }
    let dt = epoch.dt;
    if cn0_dbhz < rx.tracking_cn0_dbhz || (!band.locked && cn0_dbhz < rx.acquisition_cn0_dbhz) {
        band.lose_lock();
        return Ok(None);
    }
    if band.locked
        && dynamics.slip_probability > 0.0
        && random.uniform(15) < dynamics.slip_probability
    {
        band.lose_lock();
    }
    if !band.locked {
        if (epoch.fractional_frequency * signal.carrier_hz).abs() > rx.acquisition_search_hz {
            band.lose_lock();
            return Ok(None);
        }
        band.acquisition_elapsed += dt;
        if band.acquisition_elapsed < rx.acquisition_s {
            return Ok(None);
        }
        band.locked = true;
    }
    let residual_rate = band
        .physical_carrier
        .map_or(epoch.fractional_frequency * signal.carrier_hz, |last| {
            (carrier - last) / dt * signal.carrier_hz / C
        });
    if !residual_rate.is_finite() {
        return Err("nonfinite tracking residual rate".into());
    }
    if residual_rate.abs() > rx.tracking_residual_limit_hz
        || band
            .residual_rate_hz
            .is_some_and(|last| (residual_rate - last).abs() / dt > rx.tracking_slew_limit_hz_per_s)
    {
        band.lose_lock();
        return Ok(None);
    }
    band.physical_carrier = Some(carrier);
    band.residual_rate_hz = Some(residual_rate);
    let noise = dynamics.thermal.at(cn0_dbhz);
    let code_track = dynamics.dll.track(band.code_track, code);
    let carrier_track = dynamics.pll.track(band.carrier_track, carrier);
    band.code_track = Some(code_track);
    band.carrier_track = Some(carrier_track);
    let raw_code = code_track
        + band
            .dll_noise
            .advance(noise.code_sigma_m, dynamics.dll, || random.normal(16));
    let raw_carrier = carrier_track
        + band
            .pll_noise
            .advance(noise.carrier_sigma_m, dynamics.pll, || random.normal(17));
    let delta = band.prev_carrier.map(|previous| raw_carrier - previous);
    band.prev_carrier = Some(raw_carrier);
    if ![
        raw_code,
        raw_carrier,
        noise.code_sigma_m,
        noise.carrier_sigma_m,
    ]
    .into_iter()
    .all(f64::is_finite)
        || delta.is_some_and(|d| !d.is_finite())
    {
        return Err("nonfinite tracked band measurement".into());
    }
    Ok(Some(BandMeasurement {
        code: raw_code,
        carrier: raw_carrier,
        delta,
        code_sigma: noise.code_sigma_m,
        carrier_sigma: noise.carrier_sigma_m,
        cn0_dbhz,
    }))
}

#[derive(Debug, Clone, Copy)]
pub struct Observation {
    pub sat_id: u32,
    pub elevation_deg: f64,
    pub cn0_dbhz: f64,
    pub line_of_sight: Vec3,
    /// Observation minus predicted geometric range, in meters.
    pub code_residual_m: f64,
    pub carrier_residual_m: f64,
    pub range_rate_residual_mps: Option<f64>,
    pub code_sigma_m: f64,
    pub rate_sigma_mps: f64,
    /// Signed slant coefficient for a shared zenith L1 ionosphere error.
    pub ionosphere_mapping: f64,
    /// Slant coefficient for a shared zenith troposphere error.
    pub troposphere_mapping: f64,
    /// Active frequency combination (one bit per configured signal).
    pub signal_mask: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct Fix {
    pub time_s: f64,
    pub phase_s: f64,
    /// Mean fractional frequency over the preceding receiver interval.
    pub frequency: Option<f64>,
    pub phase_sigma_s: f64,
    pub frequency_sigma: Option<f64>,
    pub satellites: usize,
    pub position_delta_m: Vec3,
}

impl Fix {
    pub(crate) fn validate(self, arrival_s: f64, previous_s: Option<f64>) -> Result<(), String> {
        if !self.time_s.is_finite()
            || !(0.0..=arrival_s).contains(&self.time_s)
            || previous_s.is_some_and(|previous| self.time_s <= previous)
            || !self.phase_s.is_finite()
            || !self.phase_sigma_s.is_finite()
            || self.phase_sigma_s < 0.0
            || !self.position_delta_m.iter().all(|v| v.is_finite())
            || match (self.frequency, self.frequency_sigma) {
                (None, None) => false,
                (Some(f), Some(sigma)) => !f.is_finite() || !sigma.is_finite() || sigma < 0.0,
                _ => true,
            }
        {
            return Err(format!(
                "invalid or out-of-order receiver fix at {arrival_s} s"
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ReceiverEpoch {
    pub phase_s: f64,
    pub fractional_frequency: f64,
    pub temperature_c: f64,
    pub extra_delay_s: f64,
    pub sample: u64,
    pub time_s: f64,
    pub dt: f64,
    pub outage: bool,
}
pub trait TimingReceiver {
    /// Advance a receiver by one epoch. A missing fix is ordinary receiver
    /// behavior, not a numerical or input error.
    ///
    /// # Errors
    /// Invalid epoch cadence, malformed input, or unrepresentable receiver
    /// state or result. A numerical failure terminates the simulation.
    fn observe(&mut self, epoch: ReceiverEpoch) -> Result<Option<Fix>, String>;
}

/// Fixed receiver cadence; omitted epochs must be supplied as outages so
/// stochastic state, acquisition timers and latency remain synchronized.
pub(crate) struct EpochSequence {
    period_s: f64,
    previous: Option<(f64, u64)>,
}

impl EpochSequence {
    pub(crate) const fn new(period_s: f64) -> Self {
        Self {
            period_s,
            previous: None,
        }
    }

    pub(crate) fn advance(&mut self, epoch: ReceiverEpoch) -> Result<ReceiverEpoch, String> {
        if ![
            epoch.phase_s,
            epoch.fractional_frequency,
            epoch.temperature_c,
            epoch.extra_delay_s,
            epoch.time_s,
            epoch.dt,
        ]
        .into_iter()
        .all(f64::is_finite)
            || epoch.time_s < 0.0
            || epoch.dt <= 0.0
            || (epoch.dt / self.period_s - 1.0).abs() > 1e-10
            || self.previous.is_some_and(|(time, sample)| {
                epoch.sample <= sample || ((epoch.time_s - time) / self.period_s - 1.0).abs() > 1e-7
            })
        {
            return Err(format!(
                "invalid receiver input or cadence at {} s",
                epoch.time_s
            ));
        }
        self.previous = Some((epoch.time_s, epoch.sample));
        Ok(ReceiverEpoch {
            dt: self.period_s,
            ..epoch
        })
    }
}

/// Delay both successful and missing observations by the same number of epochs.
pub(crate) struct FixLatency {
    epochs: usize,
    queue: VecDeque<Option<Fix>>,
}

impl FixLatency {
    pub(crate) const fn new(epochs: u32) -> Self {
        Self {
            epochs: epochs as usize,
            queue: VecDeque::new(),
        }
    }

    pub(crate) fn push(&mut self, fix: Option<Fix>) -> Option<Fix> {
        self.queue.push_back(fix);
        if self.queue.len() > self.epochs {
            self.queue.pop_front().flatten()
        } else {
            None
        }
    }
}

/// Shared physical timing path, applied before phase quantization and
/// timestamp jitter. Replay inputs are already corrected for their original
/// receiver, so these parameters represent *additional* simulated effects.
pub(crate) struct ReceiverFrontEnd {
    seed: u64,
    states: Vec<(Ou, OuStep)>,
    variance: (f64, f64),
}
impl ReceiverFrontEnd {
    pub(crate) fn new(validated: ValidatedScenario<'_>) -> Self {
        let cfg = validated.get();
        let rx = &cfg.rx;
        let dt = cfg.step_s * f64::from(cfg.receiver_period_steps);
        Self {
            seed: validated.seed(),
            states: rx
                .stages
                .iter()
                .map(|s| (Ou::default(), OuStep::new(dt, s.delay_correlation_s)))
                .collect(),
            variance: Self::variance(rx, dt),
        }
    }

    pub(crate) const fn noise_variance(&self) -> (f64, f64) {
        self.variance
    }
    pub(crate) fn delay(&mut self, cfg: &Scenario, epoch: ReceiverEpoch) -> f64 {
        let mut delay = epoch.extra_delay_s - cfg.rx.calibrated_delay_s;
        for (i, ((state, step), stage)) in self.states.iter_mut().zip(&cfg.rx.stages).enumerate() {
            delay += f64::mul_add(
                stage.delay_tempco_s_per_k,
                epoch.temperature_c - cfg.thermal.ambient_c,
                stage.delay_s,
            ) + state.advance(stage.delay_noise_s, *step, || {
                normal(self.seed, 4, i as u64, epoch.sample)
            });
        }
        delay
    }
    pub(crate) fn timestamp(&self, cfg: &Scenario, epoch: ReceiverEpoch, phase: f64) -> f64 {
        quantize(
            cfg.rx.timestamp_jitter_s.mul_add(
                if cfg.rx.timestamp_jitter_s == 0.0 {
                    0.0
                } else {
                    normal(self.seed, 18, 0, epoch.sample)
                },
                phase,
            ),
            cfg.rx.timestamp_resolution_s,
        )
    }
    pub(crate) fn variance(rx: &Receiver, dt: f64) -> (f64, f64) {
        let phase = rx.timestamp_jitter_s.mul_add(
            rx.timestamp_jitter_s,
            rx.timestamp_resolution_s.powi(2) / 12.0,
        ) + rx
            .stages
            .iter()
            .map(|s| s.delay_noise_s.powi(2))
            .sum::<f64>();
        let rate = 2.0
            * rx.stages
                .iter()
                .map(|s| s.delay_noise_s.powi(2) * -(-dt / s.delay_correlation_s).exp_m1())
                .sum::<f64>()
            / dt.powi(2);
        (phase, rate)
    }
}

pub struct GnssReceiver<'a> {
    cfg: &'a Scenario,
    seed: u64,
    channels: Vec<Channel>,
    recorded: Vec<crate::ephemeris::TrackSampler<'a>>,
    constellation: orbit::Constellation,
    combinations: Vec<Option<Combination>>,
    dynamics: ReceiverDynamics,
    site: Vec3,
    assumed_site: Vec3,
    up: Vec3,
    zenith_cn0_dbhz: f64,
    survey_offset: bool,
    iono: Ou,
    tropo: Ou,
    common_clock: Ou,
    front_end: ReceiverFrontEnd,
    observations: Vec<Observation>,
    latency: FixLatency,
    epochs: EpochSequence,
}

struct ChannelContext<'a> {
    cfg: &'a Scenario,
    random: RandomEpoch,
    constellation: &'a orbit::Constellation,
    site: Vec3,
    assumed_site: Vec3,
    up: Vec3,
    zenith_cn0_dbhz: f64,
    survey_offset: bool,
    combinations: &'a [Option<Combination>],
    dynamics: &'a ReceiverDynamics,
    epoch: ReceiverEpoch,
    iono: f64,
    tropo: f64,
    common: f64,
    delay: f64,
}

#[derive(Clone, Copy)]
struct Combination {
    weights: [f64; MAX_SIGNALS],
    zenith_multipath: crate::multipath::CombinationVariance,
    dispersive_gain: f64,
}

struct CombinedBand {
    raw_code: f64,
    raw_carrier: f64,
    delta: Option<f64>,
    code_var: f64,
    carrier_var: f64,
    cn0_dbhz: f64,
}

fn combine_bands(
    bands: &[Option<BandMeasurement>; MAX_SIGNALS],
    weights: &[f64; MAX_SIGNALS],
    tracking: &[TrackingDynamics],
) -> CombinedBand {
    let mut raw_code = 0.0;
    let mut raw_carrier = 0.0;
    let mut delta = Some(0.0);
    let mut code_var = 0.0;
    let mut carrier_var = 0.0;
    let mut cn0_dbhz = f64::INFINITY;
    for ((band, &w), dynamics) in bands.iter().zip(weights).zip(tracking) {
        let Some(band) = band else {
            continue;
        };
        raw_code = f64::mul_add(w, band.code, raw_code);
        raw_carrier = f64::mul_add(w, band.carrier, raw_carrier);
        delta = delta.zip(band.delta).map(|(a, d)| f64::mul_add(w, d, a));
        code_var += (w * band.code_sigma).powi(2);
        // OU tracking noise: adjacent differences are correlated.
        carrier_var = f64::mul_add(
            (w * band.carrier_sigma).powi(2),
            dynamics.pll.difference_variance_factor(),
            carrier_var,
        );
        cn0_dbhz = cn0_dbhz.min(band.cn0_dbhz);
    }
    CombinedBand {
        raw_code,
        raw_carrier,
        delta,
        code_var,
        carrier_var,
        cn0_dbhz,
    }
}

struct ChannelGeometry {
    id: u32,
    mp: crate::multipath::Measurement,
    los: Vec3,
    sin_el: f64,
    iono_mapping: f64,
    tropo_mapping: f64,
    nondispersive: f64,
    cn0_dbhz: f64,
}

impl ChannelContext<'_> {
    fn satellite_positions(
        &self,
        recorded: Option<&mut crate::ephemeris::TrackSampler<'_>>,
        id: u32,
    ) -> Result<Option<(Vec3, Vec3, f64)>, String> {
        let s = &self.cfg.sky;
        let r = &self.cfg.rx;
        let time_s = self.epoch.time_s;
        if let Some(track) = recorded {
            let epoch = time_s + s.recorded.start_offset_s;
            let Some(truth) =
                crate::ephemeris::receive(epoch, self.site, |t| track.truth.state(t))?
            else {
                return Ok(None);
            };
            let predicted = if track.uses_truth() && !self.survey_offset {
                truth
            } else {
                let Some(predicted) = crate::ephemeris::receive(epoch, self.assumed_site, |t| {
                    track.model_state(t, epoch - r.nav_decode_latency_s)
                })?
                else {
                    return Ok(None);
                };
                predicted
            };
            Ok(Some((
                predicted.position_m,
                truth.position_m,
                truth.clock_s - predicted.clock_s,
            )))
        } else {
            let nominal = self
                .constellation
                .received_position(id, time_s, self.site)
                .ok_or("invalid synthetic satellite position")?;
            let predicted = if self.survey_offset {
                self.constellation
                    .received_position(id, time_s, self.assumed_site)
                    .ok_or("invalid synthetic satellite model position")?
            } else {
                nominal
            };
            Ok(Some((predicted, nominal, 0.0)))
        }
    }

    fn geometry(
        &self,
        ch: &mut Channel,
        recorded: Option<&mut crate::ephemeris::TrackSampler<'_>>,
    ) -> Result<Option<ChannelGeometry>, String> {
        let ReceiverEpoch {
            phase_s, outage, ..
        } = self.epoch;
        let s = &self.cfg.sky;
        let Self {
            tropo,
            common,
            delay,
            ..
        } = *self;
        let id = ch.id;
        let SatelliteErrors {
            orbit: error,
            clock,
            multipath: mp,
        } = ch.advance_errors(s, self.dynamics, self.random)?;
        let Some((predicted, truth, clock_residual)) = self.satellite_positions(recorded, id)?
        else {
            ch.lose_lock();
            return Ok(None);
        };
        let actual = add(truth, error);
        let true_vector = sub(actual, self.site);
        let true_distance = norm(true_vector);
        if !true_distance.is_finite() || true_distance <= 0.0 {
            return Err("invalid true satellite range".into());
        }
        let sin_el = dot(scale(true_vector, 1.0 / true_distance), self.up).clamp(-1.0, 1.0);
        if outage || sin_el <= 0.0 || sin_el < self.dynamics.sin_elevation_mask {
            ch.lose_lock();
            return Ok(None);
        }
        let cn0_dbhz = self.zenith_cn0_dbhz;
        let estimated_vector = sub(predicted, self.assumed_site);
        let estimated_distance = norm(estimated_vector);
        if !estimated_distance.is_finite() || estimated_distance <= 0.0 {
            return Err("invalid predicted satellite range".into());
        }
        let los = scale(estimated_vector, 1.0 / estimated_distance);
        // Exact stable range difference: (|a|^2-|b|^2)/(|a|+|b|).
        let geometric = dot(
            sub(true_vector, estimated_vector),
            add(true_vector, estimated_vector),
        ) / (true_distance + estimated_distance);
        let iono_mapping = self.dynamics.ionosphere_mapping.at(sin_el);
        let tropo_mapping = signal::troposphere_mapping(sin_el);
        let nondispersive = tropo.mul_add(
            tropo_mapping,
            C.mul_add(phase_s - clock - clock_residual - common + delay, geometric),
        );
        if ![sin_el, cn0_dbhz, iono_mapping, tropo_mapping, nondispersive]
            .into_iter()
            .chain(los)
            .all(f64::is_finite)
        {
            return Err("nonfinite satellite geometry or range residual".into());
        }
        Ok(Some(ChannelGeometry {
            id,
            mp,
            los,
            sin_el,
            iono_mapping,
            tropo_mapping,
            nondispersive,
            cn0_dbhz,
        }))
    }

    fn track_bands(
        &self,
        ch: &mut Channel,
        geometry: &ChannelGeometry,
        elevation: &crate::elevation::Elevation,
    ) -> Result<([Option<BandMeasurement>; MAX_SIGNALS], u16), String> {
        let ChannelGeometry {
            mp,
            sin_el,
            iono_mapping,
            nondispersive,
            cn0_dbhz,
            ..
        } = *geometry;
        let epoch = self.epoch;
        let r = &self.cfg.rx;
        let iono = self.iono;
        let mut bands: [Option<BandMeasurement>; MAX_SIGNALS] = [None; MAX_SIGNALS];
        let mut mask = 0_u16;
        for (b, (state, signal)) in ch.bands.iter_mut().zip(&r.signals).enumerate() {
            let dynamics = &self.dynamics.tracking[b];
            let dispersive = iono * iono_mapping * dynamics.ionosphere_scale;
            bands[b] = track_band(
                &mut state.state,
                signal,
                r,
                epoch,
                BandInput {
                    random: self.random.stream(state.key),
                    cn0_dbhz: cn0_dbhz
                        + signal.cn0_offset_db
                        + signal.elevation_gain.relative_at(elevation),
                    code: C.mul_add(
                        signal.code_bias_s,
                        nondispersive + dispersive + mp.code_m[b] / sin_el,
                    ),
                    carrier: C.mul_add(
                        signal.carrier_bias_s,
                        nondispersive - dispersive + mp.carrier_m[b] / sin_el,
                    ),
                },
                dynamics,
            )?;
            if bands[b].is_some() {
                mask |= 1 << b;
            }
        }
        Ok((bands, mask))
    }

    fn observe(
        &self,
        ch: &mut Channel,
        recorded: Option<&mut crate::ephemeris::TrackSampler<'_>>,
    ) -> Result<Option<Observation>, String> {
        let Some(geometry) = self.geometry(ch, recorded)? else {
            return Ok(None);
        };
        let ChannelGeometry {
            id,
            los,
            sin_el,
            iono_mapping,
            tropo_mapping,
            ..
        } = geometry;
        let epoch = self.epoch;
        let dt = epoch.dt;
        let r = &self.cfg.rx;
        let elevation = crate::elevation::Elevation::new(sin_el);
        let (bands, mask) = self.track_bands(ch, &geometry, &elevation)?;
        let Some(Combination {
            weights,
            zenith_multipath,
            dispersive_gain,
        }) = self.combinations[usize::from(mask)]
        else {
            ch.reset_arc();
            return Ok(None);
        };
        let CombinedBand {
            raw_code,
            raw_carrier,
            mut delta,
            code_var,
            carrier_var,
            cn0_dbhz,
        } = combine_bands(&bands, &weights, &self.dynamics.tracking);
        // A slipped individual band may reacquire at the same epoch.
        // Any missing increment invalidates the combined carrier arc.
        if ch.mask != mask || delta.is_none() {
            ch.reset_arc();
            delta = None;
        }
        ch.mask = mask;
        let rate = delta.map(|d| d / dt);
        let code_residual = match r.measurement_mode {
            ObservationMode::Code => raw_code,
            ObservationMode::CarrierSmoothedCode => {
                ch.hatch_age = (ch.hatch_age + dt).min(r.hatch_window_s);
                let alpha = (dt / ch.hatch_age).min(1.0);
                ch.hatch.zip(delta).map_or(raw_code, |(old, d)| {
                    f64::mul_add(1.0 - alpha, old + d, alpha * raw_code)
                })
            }
        };
        ch.hatch = Some(code_residual);
        // Shared atmosphere is accounted for in the joint covariance
        // rather than being incorrectly averaged as independent noise.
        let mp_variance = zenith_multipath.at_elevation(sin_el);
        let sigma = (self.dynamics.code_variance + code_var + mp_variance.code_m2).sqrt();
        let rate_sigma = (self.dynamics.carrier_difference_variance
            + carrier_var
            + mp_variance.carrier_difference_m2)
            .sqrt()
            / dt;
        if ![
            sigma,
            rate_sigma,
            code_residual,
            raw_carrier,
            dispersive_gain,
            cn0_dbhz,
        ]
        .into_iter()
        .all(f64::is_finite)
            || rate.is_some_and(|v| !v.is_finite())
        {
            return Err("nonfinite combined receiver observation".into());
        }
        Ok(Some(Observation {
            sat_id: id,
            elevation_deg: elevation.degrees(),
            cn0_dbhz,
            line_of_sight: los,
            code_residual_m: code_residual,
            carrier_residual_m: raw_carrier,
            range_rate_residual_mps: rate,
            code_sigma_m: sigma.max(1e-6),
            rate_sigma_mps: rate_sigma.max(1e-9),
            ionosphere_mapping: dispersive_gain * iono_mapping,
            troposphere_mapping: tropo_mapping,
            signal_mask: mask,
        }))
    }
}

impl<'a> GnssReceiver<'a> {
    /// Construct the receiver and its independent channel states.
    ///
    /// # Errors
    /// Invalid receiver or scenario configuration.
    pub fn new(cfg: &'a Scenario) -> Result<Self, String> {
        Self::from_validated(ValidatedScenario::new(cfg)?)
    }

    pub(crate) fn from_validated(validated: ValidatedScenario<'a>) -> Result<Self, String> {
        let cfg = validated.get();
        let (site, up) = orbit::site_ecef(&cfg.site);
        let count = if cfg.sky.recorded.tracks.is_empty() {
            (cfg.sky.planes * cfg.sky.satellites_per_plane) as usize
        } else {
            cfg.sky.recorded.tracks.len()
        };
        let multipath = cfg.sky.multipath.resolve(&cfg.rx.signals)?;
        let front_end = ReceiverFrontEnd::new(validated);
        let dynamics = ReceiverDynamics::new(cfg, &front_end);
        let sampling = multipath.sampling(dynamics.period_s)?;
        let recorded = !cfg.sky.recorded.tracks.is_empty();
        let channels = (0..count)
            .map(|i| {
                let id = if recorded {
                    cfg.sky.recorded.tracks[i]
                        .gps_prn()
                        .ok_or("invalid recorded satellite PRN")?
                } else {
                    u32::try_from(i).map_err(|_| "invalid synthetic satellite index")?
                };
                Ok(Channel::new(id, recorded, &cfg.rx.signals, &sampling))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let budget = rf_budget(&cfg.rx);
        Ok(Self {
            cfg,
            seed: validated.seed(),
            channels,
            recorded: cfg
                .sky
                .recorded
                .tracks
                .iter()
                .map(crate::ephemeris::Track::sampler)
                .collect(),
            constellation: orbit::Constellation::from_validated(validated),
            combinations: (0..=signal::full_mask(cfg.rx.signals.len()))
                .map(|mask| {
                    signal::weights(&cfg.rx.signals, mask).map(|weights| Combination {
                        weights,
                        dispersive_gain: weights
                            .iter()
                            .zip(&dynamics.tracking)
                            .enumerate()
                            .filter(|(i, _)| mask & (1 << i) != 0)
                            .fold(0.0, |sum, (_, (&w, tracking))| {
                                w.mul_add(tracking.ionosphere_scale, sum)
                            }),
                        zenith_multipath: multipath.combination_variance(
                            weights,
                            dynamics.period_s,
                            1.0,
                        ),
                    })
                })
                .collect(),
            dynamics,
            site,
            assumed_site: add(site, cfg.site.survey_error_m),
            up,
            zenith_cn0_dbhz: cfg.sky.zenith_cn0_dbhz
                - budget.noise_figure_db
                - budget.implementation_loss_db
                - cfg.rx.interference_loss_db,
            survey_offset: cfg.site.survey_error_m.iter().any(|&v| v != 0.0),
            iono: Ou::default(),
            tropo: Ou::default(),
            common_clock: Ou::default(),
            front_end,
            observations: Vec::with_capacity(count),
            latency: FixLatency::new(cfg.rx.latency_epochs),
            epochs: EpochSequence::new(cfg.step_s * f64::from(cfg.receiver_period_steps)),
        })
    }

    #[must_use = "the returned slice contains the most recent receiver observations"]
    pub fn observations(&self) -> &[Observation] {
        &self.observations
    }

    fn measure(&mut self, epoch: ReceiverEpoch) -> Result<Option<Fix>, String> {
        let ReceiverEpoch { sample, time_s, .. } = epoch;
        let s = &self.cfg.sky;
        let r = &self.cfg.rx;
        let random = RandomEpoch::new(self.seed, sample);
        let common_stream = random.stream(ChannelKey::new(0));
        let z = |source| common_stream.normal(source);
        let iono = self
            .iono
            .advance(s.ionosphere_sigma_m, self.dynamics.atmosphere, || z(1));
        let tropo = self
            .tropo
            .advance(s.troposphere_sigma_m, self.dynamics.atmosphere, || z(2));
        let common =
            self.common_clock
                .advance(s.common_clock_sigma_s, self.dynamics.common_clock, || z(3));
        let delay = self.front_end.delay(self.cfg, epoch);
        if ![iono, tropo, common, delay].into_iter().all(f64::is_finite) {
            return Err("nonfinite common receiver error process".into());
        }
        self.observations.clear();
        let context = ChannelContext {
            cfg: self.cfg,
            random,
            constellation: &self.constellation,
            site: self.site,
            assumed_site: self.assumed_site,
            up: self.up,
            zenith_cn0_dbhz: self.zenith_cn0_dbhz,
            survey_offset: self.survey_offset,
            combinations: &self.combinations,
            dynamics: &self.dynamics,
            epoch,
            iono,
            tropo,
            common,
            delay,
        };
        for (i, ch) in self.channels.iter_mut().enumerate() {
            if let Some(observation) = context
                .observe(ch, self.recorded.get_mut(i))
                .map_err(|e| format!("channel {i}: {e}"))?
            {
                self.observations.push(observation);
            }
        }
        if self.observations.len() < r.min_satellites as usize {
            return Ok(None);
        }

        let Some((solution, var)) = solve(
            &self.observations,
            r.estimate_position,
            false,
            self.dynamics.phase_prior,
        )?
        else {
            return Ok(None);
        };
        let frequency = if self
            .observations
            .iter()
            .filter(|o| o.range_rate_residual_mps.is_some())
            .count()
            >= r.min_satellites as usize
        {
            solve(
                &self.observations,
                r.estimate_position,
                true,
                self.dynamics.rate_prior,
            )?
        } else {
            None
        };
        let phase = self.front_end.timestamp(self.cfg, epoch, solution[0] / C);
        let fix = Fix {
            time_s,
            phase_s: phase,
            frequency: frequency.map(|(v, _)| v[0] / C),
            phase_sigma_s: (var / C.powi(2) + self.dynamics.common_phase_var).sqrt(),
            frequency_sigma: frequency
                .map(|(_, v)| (v / C.powi(2) + self.dynamics.common_rate_var).sqrt()),
            satellites: self.observations.len(),
            position_delta_m: [solution[1], solution[2], solution[3]],
        };
        fix.validate(epoch.time_s, None)?;
        Ok(Some(fix))
    }
}

impl TimingReceiver for GnssReceiver<'_> {
    fn observe(&mut self, epoch: ReceiverEpoch) -> Result<Option<Fix>, String> {
        let epoch = self.epochs.advance(epoch)?;
        let fix = self.measure(epoch)?;
        Ok(self.latency.push(fix))
    }
}

// Accumulate one weighted least-squares row into the triangular factor.
// Keep QR (rather than normal equations) for nearly dependent geometry.
fn qr_row<const N: usize, const W: usize>(r: &mut [[f64; W]; N], mut row: [f64; W]) {
    for k in 0..N {
        if row[k] == 0.0 {
            continue;
        }
        let pivot = r[k][k];
        let incoming = row[k];
        if pivot == 0.0 {
            // A previously empty pivot requires only a signed row swap.
            let sign = incoming.signum();
            r[k][k] = incoming.abs();
            for j in k + 1..W {
                let old = r[k][j];
                r[k][j] = sign * row[j];
                row[j] = -sign * old;
            }
        } else {
            // On the ordinary range, avoid libm hypot's scaling and
            // exceptional-case handling. Retain hypot outside it.
            let square = pivot.mul_add(pivot, incoming * incoming);
            let norm = if square.is_normal() {
                square.sqrt()
            } else {
                pivot.hypot(incoming)
            };
            let cos = pivot / norm;
            let sin = incoming / norm;
            r[k][k] = norm;
            for j in k + 1..W {
                let old = r[k][j];
                r[k][j] = sin.mul_add(row[j], cos * old);
                row[j] = sin.mul_add(-old, cos * row[j]);
            }
        }
    }
}

struct Design {
    position: bool,
    rate: bool,
    shared_sigma: [f64; 2],
}

impl Design {
    const fn physical(&self) -> usize {
        if self.position { 4 } else { 1 }
    }

    fn row<const W: usize>(&self, o: &Observation) -> Result<Option<[f64; W]>, String> {
        let (v, sigma) = if self.rate {
            let Some(v) = o.range_rate_residual_mps else {
                return Ok(None);
            };
            (v, o.rate_sigma_mps)
        } else {
            (o.code_residual_m, o.code_sigma_m)
        };
        if !v.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
            return Err("invalid receiver observation or uncertainty".into());
        }
        let mut row = [0.0; W];
        row[0] = 1.0;
        if self.position {
            row[1..4].copy_from_slice(&o.line_of_sight.map(|v| -v));
        }
        let mut column = self.physical();
        let mapping = [o.ionosphere_mapping, o.troposphere_mapping];
        for (i, (&prior, mapping)) in self.shared_sigma.iter().zip(mapping).enumerate() {
            if prior > 0.0 {
                row[column] = mapping * prior * if self.rate && i == 0 { -1.0 } else { 1.0 };
                column += 1;
            }
        }
        row[W - 1] = v;
        for value in &mut row {
            *value /= sigma;
        }
        if !row.iter().all(|v| v.is_finite()) {
            return Err("nonfinite weighted receiver design row".into());
        }
        Ok(Some(row))
    }
}

type Solution = ([f64; 4], f64);

fn solve_design<const N: usize, const W: usize>(
    obs: &[Observation],
    design: &Design,
) -> Result<Option<Solution>, String> {
    let physical = design.physical();
    let mut r = [[0.0; W]; N];
    // Unit prior rows already form a diagonal triangular factor.
    for (i, row) in r.iter_mut().enumerate().skip(physical) {
        row[i] = 1.0;
    }
    let mut count = 0;
    for o in obs {
        if let Some(row) = design.row::<W>(o)? {
            qr_row(&mut r, row);
            count += 1;
        }
    }
    if !r.iter().flatten().all(|v| v.is_finite()) {
        return Err("nonfinite receiver QR factorization".into());
    }
    if count < physical {
        return Ok(None);
    }
    for i in 0..N {
        // Scale the column by its largest entry before checking relative
        // rank; no overflow or underflow in the threshold.
        let scale = r[..=i].iter().map(|row| row[i].abs()).fold(0.0, f64::max);
        if scale == 0.0 {
            return Ok(None);
        }
        let norm = r[..=i]
            .iter()
            .map(|row| (row[i] / scale).powi(2))
            .sum::<f64>()
            .sqrt();
        if (r[i][i] / scale).abs() < 1e-13 * norm {
            return Ok(None);
        }
    }
    let mut x = [0.0; N];
    for i in (0..N).rev() {
        x[i] = (r[i][W - 1] - (i + 1..N).map(|j| r[i][j] * x[j]).sum::<f64>()) / r[i][i];
    }
    // Covariance is R^-1 R^-T; its clock diagonal is ||R^-T e0||².
    let mut inverse_row = [0.0; N];
    for i in 0..N {
        inverse_row[i] = (f64::from(u8::from(i == 0))
            - (0..i).map(|j| r[j][i] * inverse_row[j]).sum::<f64>())
            / r[i][i];
    }
    let var = inverse_row.iter().map(|v| v * v).sum::<f64>();
    let result = std::array::from_fn(|i| if i < physical { x[i] } else { 0.0 });
    if result.iter().all(|v| v.is_finite()) && var.is_finite() && var > 0.0 {
        Ok(Some((result, var)))
    } else {
        Err("nonfinite or unrepresentable receiver solution covariance".into())
    }
}

/// Solve the generalized least-squares observation model.
///
/// Diagonal independent noise and two shared Gaussian zenith atmosphere
/// modes are modeled with an augmented QR solve and Gaussian priors.
/// A zero prior sigma disables the mode rather than creating infinite weight.
/// Insufficient or rank-deficient geometry produces no solution.
///
/// # Errors
/// Invalid observation/prior or unrepresentable numerical solution.
pub fn solve(
    obs: &[Observation],
    position: bool,
    rate: bool,
    shared_sigma: [f64; 2],
) -> Result<Option<Solution>, String> {
    if shared_sigma.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err("invalid shared receiver prior".into());
    }
    let design = Design {
        position,
        rate,
        shared_sigma,
    };
    match design.physical() + shared_sigma.iter().filter(|&&v| v > 0.0).count() {
        1 => solve_design::<1, 2>(obs, &design),
        2 => solve_design::<2, 3>(obs, &design),
        3 => solve_design::<3, 4>(obs, &design),
        4 => solve_design::<4, 5>(obs, &design),
        5 => solve_design::<5, 6>(obs, &design),
        _ => solve_design::<6, 7>(obs, &design),
    }
}
