//! Recorded ECEF orbit and clock products, with independent sample rates.
//! All internal times are relative GPS seconds; UTC is not silently accepted.
use crate::numeric::{count_f64, fortran_f64};
use crate::orbit::{C, EARTH_RATE, Vec3, dot, norm, rotate_z, sub};
use crate::text_input::Records;
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use std::collections::{BTreeMap, HashSet};
use std::io::BufRead;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrbitPoint {
    pub time_s: f64,
    pub position_m: Vec3,
    #[serde(default)]
    pub break_before: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClockPoint {
    pub time_s: f64,
    pub clock_s: f64,
    #[serde(default)]
    pub break_before: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductTrack {
    pub orbit: Arc<Vec<OrbitPoint>>,
    pub clock: Arc<Vec<ClockPoint>>,
    pub max_orbit_gap_s: f64,
    pub max_clock_gap_s: f64,
    /// Precise IGS/CODE clocks omit the eccentricity relativity correction.
    pub apply_relativistic_correction: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelTrack {
    Truth,
    Precise {
        track: ProductTrack,
    },
    Broadcast {
        messages: Arc<Vec<crate::broadcast::Ephemeris>>,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ModelKind {
    Truth,
    Precise,
    Broadcast,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelFields {
    kind: ModelKind,
    #[serde(default, deserialize_with = "crate::serde_fields::present")]
    track: Option<ProductTrack>,
    #[serde(default, deserialize_with = "crate::serde_fields::present")]
    messages: Option<Arc<Vec<crate::broadcast::Ephemeris>>>,
}

impl<'de> Deserialize<'de> for ModelTrack {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields = ModelFields::deserialize(deserializer)?;
        match (fields.kind, fields.track, fields.messages) {
            (ModelKind::Truth, None, None) => Ok(Self::Truth),
            (ModelKind::Precise, Some(track), None) => Ok(Self::Precise { track }),
            (ModelKind::Broadcast, None, Some(messages)) => Ok(Self::Broadcast { messages }),
            _ => Err(D::Error::custom(
                "ephemeris model fields do not match its kind",
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Track {
    pub name: String,
    pub truth: ProductTrack,
    pub model: ModelTrack,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RecordedSky {
    pub epoch_label: String,
    pub start_offset_s: f64,
    pub tracks: Arc<Vec<Track>>,
}

impl Default for RecordedSky {
    fn default() -> Self {
        Self {
            epoch_label: String::new(),
            start_offset_s: 1.0,
            tracks: Arc::default(),
        }
    }
}

impl ProductTrack {
    fn validate(&self) -> bool {
        self.max_orbit_gap_s > 0.0
            && self.max_orbit_gap_s.is_finite()
            && self.max_clock_gap_s > 0.0
            && self.max_clock_gap_s.is_finite()
            && self.orbit.len() >= 2
            && self.clock.len() >= 2
            && self.orbit.windows(2).all(|p| p[0].time_s < p[1].time_s)
            && self.clock.windows(2).all(|p| p[0].time_s < p[1].time_s)
            && self
                .orbit
                .iter()
                .all(|p| p.time_s.is_finite() && (6.5e6..1e8).contains(&norm(p.position_m)))
            && self
                .clock
                .iter()
                .all(|p| p.time_s.is_finite() && p.clock_s.is_finite())
    }

    /// Prepare a reusable interpolator borrowing this immutable product.
    #[must_use = "the sampler reuses the current orbit polynomial"]
    pub fn sampler(&self) -> ProductSampler<'_> {
        ProductSampler {
            clock: ClockSampler::new(&self.clock, self.max_clock_gap_s),
            orbit: OrbitSampler::new(&self.orbit, self.max_orbit_gap_s),
            apply_relativistic_correction: self.apply_relativistic_correction,
        }
    }

    /// Interpolate one orbit and independent clock state without bridging a gap.
    ///
    /// # Errors
    /// Invalid time or unrepresentable interpolation.
    pub fn state(&self, time_s: f64) -> Result<Option<SatelliteState>, String> {
        self.sampler().state(time_s)
    }

    fn coverage(&self) -> Option<(f64, f64)> {
        Some((
            self.orbit.first()?.time_s.max(self.clock.first()?.time_s),
            self.orbit.last()?.time_s.min(self.clock.last()?.time_s),
        ))
    }
}

/// A validated GPS satellite identifier in the RINEX G01..G99 domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpsPrn(u8);

impl GpsPrn {
    pub(crate) const SLOTS: usize = 100;

    #[must_use = "invalid identifiers have no PRN"]
    pub fn parse(name: &str) -> Option<Self> {
        let [b'G', tens @ b'0'..=b'9', ones @ b'0'..=b'9'] = *name.as_bytes() else {
            return None;
        };
        let number = (tens - b'0') * 10 + (ones - b'0');
        (number != 0).then_some(Self(number))
    }

    #[must_use = "the PRN identifies a bounded satellite slot"]
    pub fn index(self) -> usize {
        usize::from(self.0)
    }
}

impl std::fmt::Display for GpsPrn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "G{:02}", self.0)
    }
}

pub(crate) fn valid_gps_prn(name: &str) -> bool {
    GpsPrn::parse(name).is_some()
}

impl Track {
    #[must_use = "the parsed PRN identifies the GPS satellite"]
    pub fn gps_prn(&self) -> Option<u32> {
        GpsPrn::parse(&self.name).map(|p| u32::from(p.0))
    }
    /// Interpolate one model state, subject to the navigation reception cutoff.
    ///
    /// # Errors
    /// Invalid epoch or nonfinite model state.
    pub fn model_state(
        &self,
        time_s: f64,
        received_by_s: f64,
    ) -> Result<Option<SatelliteState>, String> {
        self.sampler().model_state(time_s, received_by_s)
    }

    pub(crate) fn sampler(&self) -> TrackSampler<'_> {
        TrackSampler {
            truth: self.truth.sampler(),
            precise: match &self.model {
                ModelTrack::Precise { track } => Some(track.sampler()),
                _ => None,
            },
            broadcast: match &self.model {
                ModelTrack::Broadcast { messages } => Some(messages.as_slice()),
                _ => None,
            },
        }
    }
}

impl RecordedSky {
    /// Check all tracks, timestamps and product coverage metadata.
    ///
    /// # Errors
    /// Invalid or duplicate satellite tracks and invalid ephemeris data.
    pub fn validate(&self) -> Result<(), String> {
        if self.tracks.len() > 256 || !self.start_offset_s.is_finite() {
            return Err("invalid recorded orbit dimensions".into());
        }
        let mut names = HashSet::new();
        for track in self.tracks.iter() {
            let model_valid = match &track.model {
                ModelTrack::Truth => true,
                ModelTrack::Precise { track } => track.validate(),
                ModelTrack::Broadcast { messages } => {
                    !messages.is_empty() && messages.iter().all(crate::broadcast::Ephemeris::valid)
                }
            };
            if track.gps_prn().is_none()
                || !names.insert(&track.name)
                || !track.truth.validate()
                || !model_valid
            {
                return Err(format!("invalid orbit/clock series for {}", track.name));
            }
        }
        Ok(())
    }

    /// Union coverage across satellites; missing satellites at an epoch are
    /// handled by receiver availability rather than truncating the entire day.
    #[must_use = "the returned interval bounds valid product interpolation"]
    pub fn coverage(&self) -> Option<(f64, f64)> {
        self.tracks
            .iter()
            .filter_map(|t| {
                let (mut start, mut end) = t.truth.coverage()?;
                if let ModelTrack::Precise { track } = &t.model {
                    let (a, b) = track.coverage()?;
                    start = start.max(a);
                    end = end.min(b);
                }
                (end > start).then_some((start, end))
            })
            .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SatelliteState {
    pub position_m: Vec3,
    /// Physical satellite clock offset including orbital relativity.
    pub clock_s: f64,
    /// Broadcast L1 group delay relative to the ionosphere-free clock datum.
    pub group_delay_s: f64,
}

/// Independent orbit interpolation state for one immutable product. Only
/// the last selected stencil is retained, so memory is bounded regardless
/// of the length of the recorded data.
pub struct ProductSampler<'a> {
    clock: ClockSampler<'a>,
    orbit: OrbitSampler<'a>,
    apply_relativistic_correction: bool,
}

impl ProductSampler<'_> {
    /// Evaluate the product at an arbitrary epoch. Repeated nearby queries
    /// reuse polynomial coefficients; a gap remains an absent state.
    ///
    /// # Errors
    /// Invalid time or unrepresentable interpolation.
    pub fn state(&mut self, time_s: f64) -> Result<Option<SatelliteState>, String> {
        let Some(clock) = self.clock.at(time_s)? else {
            return Ok(None);
        };
        let Some((position_m, velocity_mps)) = self.orbit.at(time_s)? else {
            return Ok(None);
        };
        let correction = if self.apply_relativistic_correction {
            -2.0 * dot(position_m, velocity_mps) / C.powi(2)
        } else {
            0.0
        };
        checked_state(SatelliteState {
            position_m,
            clock_s: clock + correction,
            group_delay_s: 0.0,
        })
        .map(Some)
    }
}

pub(crate) struct TrackSampler<'a> {
    pub(crate) truth: ProductSampler<'a>,
    precise: Option<ProductSampler<'a>>,
    broadcast: Option<&'a [crate::broadcast::Ephemeris]>,
}

impl TrackSampler<'_> {
    pub(crate) const fn uses_truth(&self) -> bool {
        self.precise.is_none() && self.broadcast.is_none()
    }

    pub(crate) fn model_state(
        &mut self,
        time_s: f64,
        received_by_s: f64,
    ) -> Result<Option<SatelliteState>, String> {
        if !time_s.is_finite() || !received_by_s.is_finite() {
            return Err("invalid model ephemeris epoch".into());
        }
        if let Some(track) = &mut self.precise {
            track.state(time_s)
        } else if let Some(messages) = self.broadcast {
            crate::broadcast::select(messages, time_s, received_by_s)
                .map(|e| checked_state(e.state(time_s)))
                .transpose()
        } else {
            self.truth.state(time_s)
        }
    }
}

fn checked_state(state: SatelliteState) -> Result<SatelliteState, String> {
    if state
        .position_m
        .into_iter()
        .chain([state.clock_s, state.group_delay_s])
        .all(f64::is_finite)
    {
        Ok(state)
    } else {
        Err("nonfinite satellite product state".into())
    }
}

/// The first sample at or after the requested time. Reuse an existing
/// bracket only if its exact half-open time interval still contains the
/// query; arbitrary jumps and reversed queries use binary search.
#[derive(Default)]
struct EpochIndex(usize);

impl EpochIndex {
    fn upper<T>(&mut self, points: &[T], t: f64, time: impl Fn(&T) -> f64) -> usize {
        let i = self.0;
        if (i == 0 || time(&points[i - 1]) < t) && (i == points.len() || t <= time(&points[i])) {
            return i;
        }
        self.0 = points.partition_point(|p| time(p) < t);
        self.0
    }
}

fn continuous(points: &[OrbitPoint], i: usize, max_gap_s: f64) -> bool {
    !points[i].break_before && points[i].time_s - points[i - 1].time_s <= max_gap_s
}

#[expect(
    clippy::float_cmp,
    reason = "an exact product epoch permits a one-sided interpolation stencil across a gap"
)]
fn stencil(
    points: &[OrbitPoint],
    upper: usize,
    t: f64,
    max_gap_s: f64,
) -> Option<std::ops::Range<usize>> {
    if points.len() < 2 || !t.is_finite() {
        return None;
    }
    if t < points.first()?.time_s || t > points.last()?.time_s {
        return None;
    }
    let continuous = |i| continuous(points, i, max_gap_s);
    let exact = points.get(upper).is_some_and(|p| p.time_s == t);
    let mut lo = if exact {
        upper
    } else {
        if upper == 0 || upper >= points.len() || !continuous(upper) {
            return None;
        }
        upper - 1
    };
    let mut hi = upper + 1;
    while hi - lo < 9 {
        let left = lo > 0 && continuous(lo);
        let right = hi < points.len() && continuous(hi);
        if left && (!right || t - points[lo - 1].time_s < points[hi].time_s - t) {
            lo -= 1;
        } else if right {
            hi += 1;
        } else {
            break;
        }
    }
    (hi - lo >= 2).then_some(lo..hi)
}

type OrbitState = (Vec3, Vec3);

// A selected stencil consists of the nearest (up to nine) nodes on
// one continuous arc. Only its immediate excluded neighbors can displace
// a selected endpoint. Ties favor the later node, as in stencil().
struct StencilWindow {
    range: std::ops::Range<usize>,
    first: f64,
    last: f64,
    left: Option<f64>,
    right: Option<f64>,
}

impl StencilWindow {
    fn new(points: &[OrbitPoint], range: std::ops::Range<usize>, gap: f64) -> Self {
        let first = points[range.start].time_s;
        let last = points[range.end - 1].time_s;
        let left = (range.start > 0 && continuous(points, range.start, gap))
            .then(|| points[range.start - 1].time_s);
        let right = (range.end < points.len() && continuous(points, range.end, gap))
            .then(|| points[range.end].time_s);
        Self {
            range,
            first,
            last,
            left,
            right,
        }
    }

    fn contains(&self, t: f64) -> bool {
        t >= self.first
            && t <= self.last
            && self.left.is_none_or(|left| t - left >= self.last - t)
            && self.right.is_none_or(|right| t - self.first < right - t)
    }
}

struct OrbitPolynomial {
    window: StencilWindow,
    origin: f64,
    scale: f64,
    nodes: [f64; 9],
    coefficients: [Vec3; 9],
}

impl OrbitPolynomial {
    fn new(points: &[OrbitPoint], window: StencilWindow) -> Result<Self, String> {
        let points = &points[window.range.clone()];
        let n = points.len();
        // Translation of all Newton nodes does not change divided
        // differences. Anchor the polynomial at a fixed central node
        // rather than the evaluation epoch so it can be reused.
        let origin = points[n / 2].time_s;
        let scale = (points[n - 1].time_s - points[0].time_s) / count_f64(n - 1);
        if !scale.is_finite() || scale <= 0.0 {
            return Err("invalid orbit interpolation time scale".into());
        }
        let mut nodes = [0.0; 9];
        let mut coefficients = [[0.0; 3]; 9];
        for (i, p) in points.iter().enumerate() {
            nodes[i] = (p.time_s - origin) / scale;
            coefficients[i] = p.position_m;
        }
        for order in 1..n {
            for i in (order..n).rev() {
                let denominator = nodes[i] - nodes[i - order];
                for axis in 0..3 {
                    coefficients[i][axis] =
                        (coefficients[i][axis] - coefficients[i - 1][axis]) / denominator;
                }
            }
        }
        if nodes[..n]
            .iter()
            .chain(coefficients[..n].iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite orbit interpolation polynomial".into());
        }
        Ok(Self {
            window,
            origin,
            scale,
            nodes,
            coefficients,
        })
    }

    fn at(&self, time_s: f64) -> Result<OrbitState, String> {
        let t = (time_s - self.origin) / self.scale;
        let n = self.window.range.len();
        let mut value = self.coefficients[n - 1];
        let mut derivative = [0.0; 3];
        for i in (0..n - 1).rev() {
            let d = t - self.nodes[i];
            for axis in 0..3 {
                derivative[axis] = d.mul_add(derivative[axis], value[axis]);
                value[axis] = d.mul_add(value[axis], self.coefficients[i][axis]);
            }
        }
        let derivative = derivative.map(|x| x / self.scale);
        if value.into_iter().chain(derivative).all(f64::is_finite) {
            Ok((value, derivative))
        } else {
            Err("nonfinite interpolated orbit state".into())
        }
    }
}

struct OrbitSampler<'a> {
    points: &'a [OrbitPoint],
    max_gap_s: f64,
    polynomial: Option<OrbitPolynomial>,
    index: EpochIndex,
}

impl<'a> OrbitSampler<'a> {
    const fn new(points: &'a [OrbitPoint], max_gap_s: f64) -> Self {
        Self {
            points,
            max_gap_s,
            polynomial: None,
            index: EpochIndex(0),
        }
    }

    fn at(&mut self, time_s: f64) -> Result<Option<OrbitState>, String> {
        if !time_s.is_finite() || !self.max_gap_s.is_finite() || self.max_gap_s <= 0.0 {
            return Err("invalid orbit interpolation epoch or maximum gap".into());
        }
        if let Some(p) = &self.polynomial
            && p.window.contains(time_s)
        {
            return p.at(time_s).map(Some);
        }
        let upper = self.index.upper(self.points, time_s, |p| p.time_s);
        let Some(range) = stencil(self.points, upper, time_s, self.max_gap_s) else {
            return Ok(None);
        };
        if self
            .polynomial
            .as_ref()
            .is_none_or(|p| p.window.range != range)
        {
            let window = StencilWindow::new(self.points, range, self.max_gap_s);
            self.polynomial = Some(OrbitPolynomial::new(self.points, window)?);
        }
        self.polynomial
            .as_ref()
            .ok_or("missing prepared orbit polynomial")?
            .at(time_s)
            .map(Some)
    }
}

/// Local polynomial position and analytic derivative in ECEF, including
/// at exact sample timestamps. No extrapolation across product gaps.
///
/// # Errors
/// Invalid interpolation coordinates or nonfinite polynomial/state.
pub fn interpolate_orbit(
    points: &[OrbitPoint],
    time_s: f64,
    max_gap_s: f64,
) -> Result<Option<OrbitState>, String> {
    OrbitSampler::new(points, max_gap_s).at(time_s)
}

struct ClockSampler<'a> {
    points: &'a [ClockPoint],
    max_gap_s: f64,
    index: EpochIndex,
}

impl<'a> ClockSampler<'a> {
    const fn new(points: &'a [ClockPoint], max_gap_s: f64) -> Self {
        Self {
            points,
            max_gap_s,
            index: EpochIndex(0),
        }
    }

    #[expect(
        clippy::float_cmp,
        reason = "the exact clock sample must be returned without interpolation"
    )]
    fn at(&mut self, time_s: f64) -> Result<Option<f64>, String> {
        if !time_s.is_finite() || !self.max_gap_s.is_finite() || self.max_gap_s <= 0.0 {
            return Err("invalid clock interpolation epoch or maximum gap".into());
        }
        let points = self.points;
        let upper = self.index.upper(points, time_s, |p| p.time_s);
        let Some(b) = points.get(upper) else {
            return Ok(None);
        };
        let value = if b.time_s == time_s {
            b.clock_s
        } else {
            if upper == 0 {
                return Ok(None);
            }
            let a = points[upper - 1];
            if b.break_before || b.time_s - a.time_s > self.max_gap_s {
                return Ok(None);
            }
            crate::numeric::lerp(
                a.clock_s,
                b.clock_s,
                crate::numeric::fraction(a.time_s, b.time_s, time_s),
            )
        };
        if value.is_finite() {
            Ok(Some(value))
        } else {
            Err("nonfinite interpolated clock".into())
        }
    }
}

/// Independent linear clock interpolation with an explicit discontinuity gate.
///
/// # Errors
/// Invalid time/gap or nonfinite interpolated clock.
pub fn interpolate_clock(
    points: &[ClockPoint],
    time_s: f64,
    max_gap_s: f64,
) -> Result<Option<f64>, String> {
    ClockSampler::new(points, max_gap_s).at(time_s)
}

/// Evaluate at iterated transmit time, then rotate into receive-time ECEF.
///
/// # Errors
/// Invalid reception geometry, or errors evaluating a satellite state.
pub fn receive(
    time_s: f64,
    receiver: Vec3,
    mut state: impl FnMut(f64) -> Result<Option<SatelliteState>, String>,
) -> Result<Option<SatelliteState>, String> {
    if !time_s.is_finite() || !receiver.into_iter().all(f64::is_finite) {
        return Err("invalid satellite reception epoch or position".into());
    }
    let mut delay = 0.075;
    let mut result = None;
    for _ in 0..3 {
        let Some(mut s) = state(time_s - delay)? else {
            return Ok(None);
        };
        s.position_m = rotate_z(s.position_m, -EARTH_RATE * delay);
        delay = norm(sub(s.position_m, receiver)) / C;
        if !delay.is_finite() || delay <= 0.0 {
            return Err("invalid satellite propagation delay".into());
        }
        result = Some(checked_state(s)?);
    }
    Ok(result)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Epoch {
    day: i32,
    second: f64,
}
impl Epoch {
    pub(crate) fn relative(self, origin: Self) -> f64 {
        f64::from(self.day - origin.day).mul_add(86400.0, self.second) - origin.second
    }
    pub(crate) fn year_day(year: i32, day: i32, second: f64) -> Result<Self, String> {
        let jan = calendar_epoch(year, 1, 1, 0, 0, 0.0)?;
        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
        if !(1..=365 + i32::from(leap)).contains(&day) || !(0.0..86400.0).contains(&second) {
            return Err("invalid year/day GPS epoch".into());
        }
        Ok(Self {
            day: jan.day + day - 1,
            second,
        })
    }
    /// Days since J2000 noon in GPS time (solar orientation approximation).
    pub(crate) fn j2000_days(self, offset_s: f64) -> f64 {
        // Gregorian day index of 2000-01-01 is 730_119.
        f64::from(self.day - 730_119) + (self.second + offset_s) / 86400.0 - 0.5
    }
    pub(crate) fn week_seconds(self, week: f64, sow: f64) -> f64 {
        // Gregorian day index of GPS epoch 1980-01-06 is 722_819.
        week.mul_add(7.0, -f64::from(self.day - 722_819))
            .mul_add(86400.0, sow)
            - self.second
    }
}

pub(crate) fn parse_epoch(fields: &str) -> Result<Epoch, String> {
    parse_epoch_fields(fields.split_ascii_whitespace())
}

pub(crate) fn parse_epoch_fields<'a>(
    mut fields: impl Iterator<Item = &'a str>,
) -> Result<Epoch, String> {
    let mut integer = || {
        fields
            .next()
            .ok_or("truncated GPS epoch")?
            .parse::<i32>()
            .map_err(|_| "invalid GPS calendar")
    };
    let year = integer()?;
    let month = usize::try_from(integer()?).map_err(|_| "invalid GPS calendar month")?;
    let day = integer()?;
    let hour = integer()?;
    let minute = integer()?;
    let second = fortran_f64(fields.next().ok_or("missing GPS second")?, "GPS second")?;
    if fields.next().is_some() {
        return Err("unexpected GPS calendar fields".into());
    }
    calendar_epoch(year, month, day, hour, minute, second)
}

fn calendar_epoch(
    year: i32,
    month: usize,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> Result<Epoch, String> {
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let months = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1900..=2200).contains(&year)
        || !(1..=12).contains(&month)
        || day < 1
        || day > months[month - 1]
        || !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0.0..60.0).contains(&second)
    {
        return Err("unsupported GPS calendar epoch".into());
    }
    let y = year - 1;
    let days =
        365 * y + y / 4 - y / 100 + y / 400 + months[..month - 1].iter().sum::<i32>() + day - 1;
    Ok(Epoch {
        day: days,
        second: f64::from(hour * 3600 + minute * 60) + second,
    })
}

struct Product {
    origin: Epoch,
    label: String,
    frame: String,
    series: BTreeMap<GpsPrn, ProductTrack>,
}
fn sp3_field(line: &str, start: usize, end: usize) -> Result<f64, String> {
    let x = line
        .get(start..end)
        .ok_or("truncated SP3 numeric field")?
        .trim()
        .parse::<f64>()
        .map_err(|_| "invalid SP3 numeric field")?;
    if !x.is_finite() {
        return Err("nonfinite SP3 field".into());
    }
    Ok(x)
}

fn sp3_header(reader: &mut Records<impl BufRead>) -> Result<(String, f64), String> {
    let first = reader.next_text()?.ok_or("empty SP3 file")?;
    if !first.starts_with("#c") && !first.starts_with("#d") {
        return Err("only SP3-c/d is supported".into());
    }
    let frame = first
        .get(46..51)
        .ok_or("SP3 coordinate frame missing")?
        .trim()
        .to_string();
    if frame.is_empty() {
        return Err("empty SP3 frame".into());
    }
    let interval = reader
        .next_text()?
        .ok_or("SP3 interval missing")?
        .split_ascii_whitespace()
        .nth(3)
        .ok_or("SP3 interval missing")?
        .parse::<f64>()
        .map_err(|_| "invalid SP3 interval")?;
    if !interval.is_finite() || interval <= 0.0 {
        return Err("invalid SP3 interval".into());
    }
    Ok((frame, interval))
}

fn parse_sp3(reader: impl BufRead) -> Result<Product, String> {
    let mut reader = Records::new(reader);
    let (frame, interval) = sp3_header(&mut reader)?;
    let mut gps = false;
    let mut origin = None;
    let mut label = String::new();
    let mut epoch = None;
    let mut epoch_satellites = [false; GpsPrn::SLOTS];
    let mut series: BTreeMap<GpsPrn, ProductTrack> = BTreeMap::new();
    let mut orbit_break = [false; GpsPrn::SLOTS];
    let mut clock_break = [false; GpsPrn::SLOTS];
    while let Some(line) = reader.next_text()? {
        if line.starts_with("%c") {
            gps |= line.split_ascii_whitespace().any(|v| v == "GPS");
        } else if let Some(fields) = line.strip_prefix('*') {
            let parsed = parse_epoch(fields)?;
            if origin.is_none() {
                origin = Some(parsed);
                label = fields.trim().to_string();
            }
            let time_s = parsed.relative(origin.ok_or("SP3 origin missing")?);
            if epoch.is_some_and(|previous| time_s <= previous) {
                return Err("duplicate or unordered SP3 epoch".into());
            }
            epoch = Some(time_s);
            epoch_satellites.fill(false);
        } else if line.starts_with("PG") {
            let prn = GpsPrn::parse(line.get(1..4).ok_or("truncated satellite record")?)
                .ok_or("invalid GPS SP3 satellite record")?;
            let slot = prn.index();
            if std::mem::replace(&mut epoch_satellites[slot], true) {
                return Err("duplicate GPS SP3 satellite record".into());
            }
            let pos = [
                sp3_field(line, 4, 18)? * 1000.0,
                sp3_field(line, 18, 32)? * 1000.0,
                sp3_field(line, 32, 46)? * 1000.0,
            ];
            let clock = sp3_field(line, 46, 60)?;
            let flags = line.as_bytes();
            let time_s = epoch.ok_or("SP3 record before epoch")?;
            let track = series.entry(prn).or_insert_with(|| ProductTrack {
                orbit: Arc::default(),
                clock: Arc::default(),
                max_orbit_gap_s: 1.5 * interval,
                max_clock_gap_s: 1.5 * interval,
                apply_relativistic_correction: true,
            });
            if (6.5e6..1e8).contains(&norm(pos)) {
                Arc::make_mut(&mut track.orbit).push(OrbitPoint {
                    time_s,
                    position_m: pos,
                    break_before: std::mem::take(&mut orbit_break[slot])
                        || flags.get(78) == Some(&b'M'),
                });
            } else {
                orbit_break[slot] = true;
            }
            if clock.abs() < 999_999.0 {
                Arc::make_mut(&mut track.clock).push(ClockPoint {
                    time_s,
                    clock_s: clock * 1e-6,
                    break_before: std::mem::take(&mut clock_break[slot])
                        || flags.get(74) == Some(&b'E'),
                });
            } else {
                clock_break[slot] = true;
            }
        }
    }
    if !gps {
        return Err("SP3 must explicitly use GPS time".into());
    }
    let origin = origin.ok_or("SP3 epochs missing")?;
    if series.is_empty() {
        return Err("no GPS orbit records".into());
    }
    Ok(Product {
        origin,
        label,
        frame,
        series,
    })
}

// Split one ASCII field without examining subsequent fields.
fn take_field<'a>(tail: &mut &'a str) -> Option<&'a str> {
    let input = tail.trim_ascii_start();
    if input.is_empty() {
        return None;
    }
    let end = input
        .as_bytes()
        .iter()
        .position(u8::is_ascii_whitespace)
        .unwrap_or(input.len());
    let (field, rest) = input.split_at(end);
    *tail = rest;
    Some(field)
}

#[derive(Default)]
struct ClockEpoch {
    prefix: String,
    time_s: Option<f64>,
}

impl ClockEpoch {
    fn parse<'a>(&mut self, tail: &mut &'a str, origin: Epoch) -> Result<f64, String> {
        let input = tail.trim_ascii_start();
        if let Some(time) = self.time_s
            && let Some(rest) = input.strip_prefix(&self.prefix)
            && rest.as_bytes().first().is_some_and(u8::is_ascii_whitespace)
        {
            *tail = rest;
            return Ok(time);
        }
        *tail = input;
        let mut tokens = [""; 6];
        for token in &mut tokens {
            *token = take_field(tail).ok_or("truncated GPS epoch")?;
        }
        let time = parse_epoch_fields(tokens.into_iter())?.relative(origin);
        // Keep the entire validated timestamp, including its separators.
        // A hit requires a field boundary; changed widths take the same
        // general parser path as any other timestamp.
        input[..input.len() - tail.len()].clone_into(&mut self.prefix);
        self.time_s = Some(time);
        Ok(time)
    }
}

fn override_clocks(
    product: &mut Product,
    reader: impl BufRead,
    mut observe: impl FnMut(Epoch, &str, bool) -> Result<(), String>,
) -> Result<(), String> {
    let mut gps = false;
    let mut header = false;
    let mut clock: BTreeMap<GpsPrn, Vec<ClockPoint>> = BTreeMap::new();
    let mut epoch = ClockEpoch::default();
    let mut reader = Records::new(reader);
    while let Some(line) = reader.next_text()? {
        if !header {
            observe(product.origin, line, true)?;
            if line.contains("TIME SYSTEM ID") {
                gps = line.split_ascii_whitespace().next() == Some("GPS");
            }
            if line.contains("END OF HEADER") {
                header = true;
                if !gps {
                    return Err("RINEX CLK must explicitly use GPS time".into());
                }
            }
            continue;
        }
        if !line.starts_with("AS G") {
            if line.starts_with("AR ") {
                observe(product.origin, line, false)?;
            }
            continue;
        }
        let mut tail = &line[3..];
        let prn = GpsPrn::parse(take_field(&mut tail).ok_or("truncated RINEX clock record")?)
            .ok_or("invalid RINEX satellite clock record")?;
        let time_s = epoch.parse(&mut tail, product.origin)?;
        let mut fields = tail.split_ascii_whitespace();
        if fields
            .next()
            .and_then(|v| v.parse::<usize>().ok())
            .is_none_or(|n| n == 0)
        {
            return Err("invalid RINEX satellite clock value count".into());
        }
        let clock_s = fortran_f64(
            fields.next().ok_or("truncated RINEX clock value")?,
            "RINEX clock value",
        )?;
        clock.entry(prn).or_default().push(ClockPoint {
            time_s,
            clock_s,
            break_before: false,
        });
    }
    if !header || clock.is_empty() {
        return Err("no GPS satellite clocks in RINEX CLK".into());
    }
    for (name, track) in &mut product.series {
        let Some(mut series) = clock.remove(name) else {
            track.clock = Arc::default();
            continue;
        };
        // Most products already arrive in chronological satellite order.
        if !series.is_sorted_by(|a, b| a.time_s <= b.time_s) {
            series.sort_unstable_by(|a, b| a.time_s.total_cmp(&b.time_s));
        }
        // Preserve discontinuity events known from the corresponding SP3.
        for event in track.clock.iter().filter(|p| p.break_before) {
            let next = series.partition_point(|p| p.time_s < event.time_s);
            if let Some(p) = series.get_mut(next) {
                p.break_before = true;
            }
        }
        let mut steps: Vec<_> = series
            .windows(2)
            .map(|p| p[1].time_s - p[0].time_s)
            .collect();
        if steps.is_empty() || steps.iter().any(|&v| v <= 0.0) {
            return Err(format!("invalid clock series for {name}"));
        }
        let middle = steps.len() / 2;
        let (_, median, _) = steps.select_nth_unstable_by(middle, f64::total_cmp);
        track.max_clock_gap_s = 1.5 * *median;
        track.clock = series.into();
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub struct PreciseInput<R> {
    pub sp3: R,
    pub clock: Option<R>,
}
#[derive(Clone, Copy)]
pub enum ModelInput<R> {
    Truth,
    Precise(PreciseInput<R>),
    Broadcast(R),
}

fn load(input: PreciseInput<impl BufRead>) -> Result<Product, String> {
    let mut p = parse_sp3(input.sp3)?;
    if let Some(clock) = input.clock {
        override_clocks(&mut p, clock, |_, _, _| Ok(()))?;
    }
    Ok(p)
}

/// Import independent orbit/clock products or causal GPS LNAV model.
///
/// # Errors
/// Invalid input, mismatched precise ECEF frames, or no usable common tracks.
pub fn import_products<R: BufRead>(
    truth: PreciseInput<R>,
    model: ModelInput<R>,
) -> Result<RecordedSky, String> {
    assemble(load(truth)?, model)
}

/// Parse satellite and selected station clock records in the same CLK
/// traversal. The observer sees header and receiver-clock records only.
pub(crate) fn import_station_products(
    sp3: impl BufRead,
    clk: impl BufRead,
    observe: impl FnMut(Epoch, &str, bool) -> Result<(), String>,
) -> Result<(RecordedSky, Epoch), String> {
    let mut truth = parse_sp3(sp3)?;
    override_clocks(&mut truth, clk, observe)?;
    let origin = truth.origin;
    // The model is truth; no additional input stream is required.
    Ok((assemble(truth, ModelInput::<&[u8]>::Truth)?, origin))
}

fn assemble(truth: Product, model: ModelInput<impl BufRead>) -> Result<RecordedSky, String> {
    let mut precise = None;
    let mut broadcast = None;
    match model {
        ModelInput::Truth => {}
        ModelInput::Precise(input) => {
            let model = load(input)?;
            if model.frame != truth.frame {
                return Err("SP3 reference frames differ".into());
            }
            precise = Some(model);
        }
        ModelInput::Broadcast(input) => {
            broadcast = Some(crate::broadcast::parse(input, truth.origin)?);
        }
    }
    let mut tracks = Vec::new();
    for (prn, points) in truth.series {
        let name = prn.to_string();
        if !points.validate() {
            continue;
        }
        let model = if let Some(model) = &mut precise {
            let Some(mut track) = model.series.remove(&prn) else {
                continue;
            };
            if !track.validate() {
                continue;
            }
            let delta = model.origin.relative(truth.origin);
            for p in Arc::make_mut(&mut track.orbit) {
                p.time_s += delta;
            }
            for p in Arc::make_mut(&mut track.clock) {
                p.time_s += delta;
            }
            ModelTrack::Precise { track }
        } else if let Some(model) = &mut broadcast {
            let Some(messages) = model.remove(&name) else {
                continue;
            };
            ModelTrack::Broadcast {
                messages: messages.into(),
            }
        } else {
            ModelTrack::Truth
        };
        tracks.push(Track {
            name,
            truth: points,
            model,
        });
    }
    if tracks.is_empty() {
        return Err("no matching usable GPS tracks".into());
    }
    let recorded = RecordedSky {
        epoch_label: format!("{} GPS / {}", truth.label, truth.frame),
        start_offset_s: 1.0,
        tracks: tracks.into(),
    };
    recorded.validate()?;
    Ok(recorded)
}
