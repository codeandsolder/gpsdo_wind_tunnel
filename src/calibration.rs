//! Geometry-free RINEX observation diagnostics. Within uninterrupted carrier
//! arcs, code-minus-carrier combinations cancel the receiver/satellite clocks,
//! geometry, neutral atmosphere and first-order ionosphere. Their variograms
//! characterize the remaining code/phase multipath and tracking noise.
use crate::ephemeris::{Epoch, parse_epoch};
use crate::orbit::C;
use crate::signal::ionosphere_scale;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::io::BufRead;

#[derive(Debug, Clone)]
pub struct CalibrationConfig {
    /// RINEX GPS signal suffixes, e.g. "1C" and "2W".
    pub signals: [String; 2],
    pub period_s: f64,
    pub lags: Vec<usize>,
}
fn frequency(signal: &str) -> Option<f64> {
    let b = signal.as_bytes();
    if b.len() != 2 || !b[1].is_ascii_uppercase() {
        return None;
    }
    match b[0] {
        b'1' => Some(1_575_420_000.0),
        b'2' => Some(1_227_600_000.0),
        b'5' => Some(1_176_450_000.0),
        _ => None,
    }
}

/// Multipath combinations in metres. Constants contain carrier ambiguities
/// and code biases, which cancel in the within-arc differences used below.
#[must_use]
pub fn multipath_combinations(
    code_m: [f64; 2],
    carrier_m: [f64; 2],
    frequency_hz: [f64; 2],
) -> [f64; 2] {
    let a = frequency_hz.map(ionosphere_scale);
    let iono_free = (carrier_m[0] - carrier_m[1]) * 2.0 / (a[0] - a[1]);
    std::array::from_fn(|i| code_m[i] - carrier_m[i] + a[i] * iono_free)
}

#[derive(Debug, Default, Clone, Copy)]
struct Covariance {
    n: u64,
    mean: [f64; 2],
    m2: [f64; 3],
}
impl Covariance {
    fn add(&mut self, x: [f64; 2]) {
        self.n += 1;
        let delta = std::array::from_fn::<_, 2, _>(|i| x[i] - self.mean[i]);
        for (m, d) in self.mean.iter_mut().zip(delta) {
            *m += d / self.n as f64;
        }
        self.m2[0] += delta[0] * (x[0] - self.mean[0]);
        self.m2[1] += delta[1] * (x[1] - self.mean[1]);
        self.m2[2] += delta[0] * (x[1] - self.mean[1]);
    }
    fn summary(&self) -> CovarianceSummary {
        let covariance = if self.n > 1 {
            Some(self.m2.map(|x| x / (self.n - 1) as f64))
        } else {
            None
        };
        let correlation = covariance.and_then(|[x, y, xy]| {
            (x > 0.0 && y > 0.0).then(|| (xy / (x * y).sqrt()).clamp(-1.0, 1.0))
        });
        CovarianceSummary {
            count: self.n,
            mean: (self.n > 0).then_some(self.mean),
            covariance,
            correlation,
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CovarianceSummary {
    pub count: u64,
    pub mean: Option<[f64; 2]>,
    /// [variance first, variance second, cross covariance].
    pub covariance: Option<[f64; 3]>,
    pub correlation: Option<f64>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LagStatistics {
    pub lag_s: f64,
    /// Covariance of (multipath(t+lag)-multipath(t))/sqrt(2), in m².
    pub aggregate: CovarianceSummary,
    /// Five-dB bins keyed by the lower edge of the weaker signal's C/N0.
    pub by_min_cn0_dbhz: BTreeMap<i32, CovarianceSummary>,
}
#[derive(Debug, Clone, Serialize)]
pub struct VariogramFit {
    pub white_variance_m2: f64,
    pub ou_variance_m2: f64,
    pub ou_tau_s: f64,
    pub relative_rms_error: f64,
    pub tau_at_search_boundary: bool,
}
#[derive(Debug, Clone, Serialize)]
pub struct CalibrationReport {
    pub signals: [String; 2],
    pub frequency_hz: [f64; 2],
    pub period_s: f64,
    pub documents: u64,
    pub epochs: u64,
    pub matched_observations: u64,
    pub carrier_arcs: u64,
    pub flagged_lock_losses: u64,
    pub rejected_half_cycle: u64,
    pub cn0_dbhz: CovarianceSummary,
    pub cn0_second_minus_first_mean_db: Option<f64>,
    pub lags: Vec<LagStatistics>,
    pub effective_variogram_fit: [Option<VariogramFit>; 2],
    pub effective_joint_fit: Option<crate::variogram::JointFit>,
    pub assumptions: Vec<String>,
}

#[derive(Clone, Copy)]
struct Point {
    index: i64,
    mp: [f64; 2],
    cn0: Option<[f64; 2]>,
}
struct LagAccumulator {
    lag: usize,
    aggregate: Covariance,
    bins: BTreeMap<i32, Covariance>,
}
struct Analyzer {
    cfg: CalibrationConfig,
    frequency: [f64; 2],
    origin: Option<Epoch>,
    last_epoch: Option<i64>,
    history: BTreeMap<String, VecDeque<Point>>,
    lags: Vec<LagAccumulator>,
    cn0: Covariance,
    documents: u64,
    epochs: u64,
    matched: u64,
    arcs: u64,
    slips: u64,
    half_cycle: u64,
}
impl Analyzer {
    fn new(cfg: CalibrationConfig) -> Result<Self, String> {
        let frequency = [
            frequency(&cfg.signals[0]).ok_or("unsupported first GPS signal suffix")?,
            frequency(&cfg.signals[1]).ok_or("unsupported second GPS signal suffix")?,
        ];
        if frequency[0] == frequency[1]
            || !cfg.period_s.is_finite()
            || cfg.period_s <= 0.0
            || cfg.lags.is_empty()
            || cfg.lags.len() > 64
            || cfg.lags.iter().any(|&v| v == 0 || v > 10000)
            || cfg.lags.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("calibration requires distinct GPS frequencies, positive cadence and sorted distinct lags (1..=10000 samples)".into());
        }
        let lags = cfg
            .lags
            .iter()
            .map(|&lag| LagAccumulator {
                lag,
                aggregate: Covariance::default(),
                bins: BTreeMap::new(),
            })
            .collect();
        Ok(Self {
            cfg,
            frequency,
            origin: None,
            last_epoch: None,
            history: BTreeMap::new(),
            lags,
            cn0: Covariance::default(),
            documents: 0,
            epochs: 0,
            matched: 0,
            arcs: 0,
            slips: 0,
            half_cycle: 0,
        })
    }
    fn epoch(&mut self, epoch: Epoch, power_loss: bool) -> Result<i64, String> {
        let origin = *self.origin.get_or_insert(epoch);
        let sample = epoch.relative(origin) / self.cfg.period_s;
        if !sample.is_finite()
            || (sample - sample.round()).abs() > 1e-6
            || sample < 0.0
            || sample > i64::MAX as f64
        {
            return Err("observation timestamps are not on the requested GPS grid".into());
        }
        let index = sample.round() as i64;
        if self.last_epoch.is_some_and(|last| last >= index) {
            return Err("duplicate or unordered RINEX epochs".into());
        }
        if power_loss || self.last_epoch.is_some_and(|last| index - last != 1) {
            self.history.clear();
        }
        self.last_epoch = Some(index);
        self.epochs += 1;
        Ok(index)
    }
    fn point(
        &mut self,
        sat: &str,
        index: i64,
        code: [f64; 2],
        phase_cycles: [f64; 2],
        lli: [u8; 2],
        cn0: Option<[f64; 2]>,
    ) {
        if lli.iter().any(|v| v & 1 != 0) {
            self.slips += 1;
            self.history.remove(sat);
        }
        if lli.iter().any(|v| v & 2 != 0) {
            self.half_cycle += 1;
            self.history.remove(sat);
            return;
        }
        let phase = std::array::from_fn(|i| phase_cycles[i] * C / self.frequency[i]);
        let mp = multipath_combinations(code, phase, self.frequency);
        if !mp.iter().all(|v| v.is_finite()) {
            self.history.remove(sat);
            return;
        }
        self.matched += 1;
        if let Some(cn0) = cn0 {
            self.cn0.add(cn0);
        }
        let history = self.history.entry(sat.into()).or_default();
        if history.back().is_some_and(|last| last.index + 1 != index) {
            history.clear();
        }
        if history.is_empty() {
            self.arcs += 1;
        }
        for lag in &mut self.lags {
            if history.len() < lag.lag {
                continue;
            }
            let old = history[history.len() - lag.lag];
            if index - old.index != lag.lag as i64 {
                continue;
            }
            let delta = std::array::from_fn(|i| (mp[i] - old.mp[i]) / 2.0_f64.sqrt());
            lag.aggregate.add(delta);
            if let Some((a, b)) = cn0.zip(old.cn0) {
                let min = a[0].min(a[1]).min(b[0]).min(b[1]);
                let bin = (min / 5.0).floor() as i32 * 5;
                lag.bins.entry(bin).or_default().add(delta);
            }
        }
        history.push_back(Point { index, mp, cn0 });
        if history.len() > self.lags.last().map_or(0, |l| l.lag) {
            history.pop_front();
        }
    }
    fn report(self) -> Result<CalibrationReport, String> {
        if self.matched == 0 || self.lags.iter().all(|l| l.aggregate.n < 2) {
            return Err("no usable continuous dual-frequency observations".into());
        }
        let lags: Vec<_> = self
            .lags
            .into_iter()
            .map(|l| LagStatistics {
                lag_s: l.lag as f64 * self.cfg.period_s,
                aggregate: l.aggregate.summary(),
                by_min_cn0_dbhz: l.bins.into_iter().map(|(k, v)| (k, v.summary())).collect(),
            })
            .collect();
        let fit = std::array::from_fn(|band| fit_variogram(&lags, band));
        let joint = refit_lags(&lags, None)?;
        Ok(CalibrationReport{signals:self.cfg.signals,frequency_hz:self.frequency,period_s:self.cfg.period_s,
            documents:self.documents,epochs:self.epochs,matched_observations:self.matched,carrier_arcs:self.arcs,
            flagged_lock_losses:self.slips,rejected_half_cycle:self.half_cycle,cn0_dbhz:self.cn0.summary(),
            cn0_second_minus_first_mean_db:(self.cn0.n>0).then_some(self.cn0.mean[1]-self.cn0.mean[0]),
            lags,effective_variogram_fit:fit,effective_joint_fit:joint,assumptions:vec![
                "GPS RINEX 3, explicit GPS timestamps, exact sample cadence; selected paired code/carrier observations only.".into(),
                "Code-minus-carrier multipath combinations cancel geometry, clocks, neutral atmosphere and first-order ionosphere. Carrier ambiguities and constant hardware biases cancel only within uninterrupted arcs.".into(),
                "Arc boundaries: missing observations, cadence gaps, power loss, file boundaries and LLI lock/half-cycle flags. Unflagged cycle slips and higher-order ionosphere can remain.".into(),
                "Variogram includes both code and amplified carrier tracking/multipath, across mixed elevations and satellites. Overlapping differences are not independent samples.".into(),
                "Effective white-plus-single-OU and joint PSD mode fits are descriptive, not a calibrated physical separation of thermal noise and multipath. The joint fit retains signed, lag-dependent correlation; long-pole stationary variance outside measured lags is not identifiable. Inspect fit error and C/N0 bins before choosing model parameters.".into(),
            ]})
    }
}

/// Refit existing calibration diagnostics without reading the raw observations.
/// With no explicit poles, use a small logarithmic grid spanning the measured
/// lags and one short-time pole for the effective white residual floor.
///
/// # Errors
/// Invalid covariance data or explicit pole grid.
pub fn refit_lags(
    lags: &[LagStatistics],
    taus: Option<&[f64]>,
) -> Result<Option<crate::variogram::JointFit>, String> {
    let points: Vec<_> = lags
        .iter()
        .filter_map(|lag| {
            (lag.aggregate.count >= 10).then_some((lag.lag_s, lag.aggregate.covariance?))
        })
        .collect();
    if points.len() < 3 {
        return Ok(None);
    }
    if let Some(taus) = taus {
        return crate::variogram::fit(&points, taus).map(Some);
    }
    let low = points[0].0;
    let high = points[points.len() - 1].0 * 10.0;
    let n = points.len().min(5) - 1;
    let mut taus = vec![low * 0.01];
    for i in 0..n {
        taus.push(low * (high / low).powf(i as f64 / (n - 1) as f64));
    }
    crate::variogram::fit(&points, &taus).map(Some)
}
// Fit nonnegative white + OU variogram using a logarithmic tau search and
// weighted least squares in relative variance units. At each tau the two
// coefficients have an exact constrained least-squares solution.
fn fit_variogram(lags: &[LagStatistics], band: usize) -> Option<VariogramFit> {
    let points: Vec<_> = lags
        .iter()
        .filter_map(|l| {
            let v = l.aggregate.covariance?[band];
            (l.aggregate.count >= 10 && v.is_finite() && v > 0.0).then_some((l.lag_s, v))
        })
        .collect();
    if points.len() < 3 {
        return None;
    }
    let low = points.first()?.0 / 10.0;
    let high = points.last()?.0 * 10.0;
    let mut best = None::<VariogramFit>;
    for step in 0..=160 {
        let tau = low * (high / low).powf(f64::from(step) / 160.0);
        let mut aa = 0.0;
        let mut ab = 0.0;
        let mut bb = 0.0;
        let mut ay = 0.0;
        let mut by = 0.0;
        for &(t, v) in &points {
            let a = 1.0 / v;
            let b = -(-t / tau).exp_m1() / v;
            aa += a * a;
            ab += a * b;
            bb += b * b;
            ay += a;
            by += b;
        }
        let determinant = aa * bb - ab * ab;
        let mut candidates = vec![(ay / aa, 0.0), (0.0, by / bb)];
        if determinant > 1e-14 * aa * bb {
            let x = (ay * bb - by * ab) / determinant;
            let y = (by * aa - ay * ab) / determinant;
            if x >= 0.0 && y >= 0.0 {
                candidates.push((x, y));
            }
        }
        for (white, ou) in candidates {
            let err = (points
                .iter()
                .map(|&(t, v)| ((white + ou * -(-t / tau).exp_m1()) / v - 1.0).powi(2))
                .sum::<f64>()
                / points.len() as f64)
                .sqrt();
            if err.is_finite() && best.as_ref().is_none_or(|b| err < b.relative_rms_error) {
                best = Some(VariogramFit {
                    white_variance_m2: white,
                    ou_variance_m2: ou,
                    ou_tau_s: tau,
                    relative_rms_error: err,
                    tau_at_search_boundary: step == 0 || step == 160,
                });
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
struct Field {
    value: f64,
    lli: u8,
}
fn field(line: &str, index: usize) -> Result<Option<Field>, String> {
    let start = 3 + 16 * index;
    if start >= line.len() {
        return Ok(None);
    }
    let end = (start + 14).min(line.len());
    let text = line
        .get(start..end)
        .ok_or("non-ASCII RINEX observation field")?
        .trim();
    if text.is_empty() {
        return Ok(None);
    }
    if end < start + 14 {
        return Err("truncated nonblank RINEX observation".into());
    }
    let value = text
        .replace('D', "E")
        .parse::<f64>()
        .map_err(|_| "invalid RINEX observation value")?;
    if !value.is_finite() {
        return Err("nonfinite RINEX observation".into());
    }
    let lli = match line.as_bytes().get(start + 14) {
        None | Some(b' ') => 0,
        Some(v @ b'0'..=b'7') => v - b'0',
        _ => return Err("invalid RINEX LLI".into()),
    };
    Ok(Some(Field { value, lli }))
}

struct Header {
    code: [usize; 2],
    phase: [usize; 2],
    cn0: [Option<usize>; 2],
}
fn header(
    first: &str,
    lines: &mut impl Iterator<Item = std::io::Result<String>>,
    signals: &[String; 2],
) -> Result<Header, String> {
    let version = first
        .get(..9)
        .ok_or("missing RINEX version")?
        .trim()
        .parse::<f64>()
        .map_err(|_| "invalid RINEX version")?;
    if !(3.0..4.0).contains(&version) || first.as_bytes().get(20) != Some(&b'O') {
        return Err("expected RINEX 3 observation file".into());
    }
    let mut types = Vec::new();
    let mut count = None;
    let mut active = b' ';
    let mut gps = false;
    let mut dbhz = false;
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let label = line.get(60..).unwrap_or("").trim();
        let data = line.get(..60).unwrap_or(&line);
        match label {
            "SYS / # / OBS TYPES" => {
                let system = *line
                    .as_bytes()
                    .first()
                    .ok_or("empty observation type header")?;
                if system != b' ' {
                    active = system;
                }
                if active == b'G' {
                    if system == b'G' {
                        count = Some(
                            line.get(3..6)
                                .ok_or("missing GPS observation count")?
                                .trim()
                                .parse::<usize>()
                                .map_err(|_| "invalid GPS observation count")?,
                        );
                    }
                    types.extend(
                        line.get(7..60)
                            .ok_or("truncated observation type header")?
                            .split_whitespace()
                            .map(str::to_owned),
                    );
                }
            }
            "TIME OF FIRST OBS" => gps = data.split_whitespace().last() == Some("GPS"),
            "SIGNAL STRENGTH UNIT" => dbhz = data.trim() == "DBHZ",
            "SYS / SCALE FACTOR" if data.starts_with('G') => {
                // Non-unit stored observation scaling must be applied before
                // using raw metre/cycle fields; reject rather than miscalibrate.
                if data.split_whitespace().nth(1).is_some_and(|v| v != "1") {
                    return Err("non-unit GPS observation scale factor is unsupported".into());
                }
            }
            "END OF HEADER" => {
                if !gps || count != Some(types.len()) || types.len() > 128 {
                    return Err("missing GPS time or inconsistent observation types".into());
                }
                let lookup =
                    |prefix: char, s: &str| types.iter().position(|v| *v == format!("{prefix}{s}"));
                let code = [
                    lookup('C', &signals[0]).ok_or("first code unavailable")?,
                    lookup('C', &signals[1]).ok_or("second code unavailable")?,
                ];
                let phase = [
                    lookup('L', &signals[0]).ok_or("first carrier unavailable")?,
                    lookup('L', &signals[1]).ok_or("second carrier unavailable")?,
                ];
                let cn0 = if dbhz {
                    [lookup('S', &signals[0]), lookup('S', &signals[1])]
                } else {
                    [None; 2]
                };
                return Ok(Header { code, phase, cn0 });
            }
            _ => {}
        }
    }
    Err("truncated RINEX header".into())
}

fn consume(reader: impl BufRead, analyzer: &mut Analyzer) -> Result<(), String> {
    let mut lines = reader.lines();
    let mut h = None::<Header>;
    while let Some(line) = lines.next() {
        let line = line.map_err(|e| e.to_string())?;
        if line
            .get(60..)
            .is_some_and(|v| v.trim() == "RINEX VERSION / TYPE")
        {
            h = Some(header(&line, &mut lines, &analyzer.cfg.signals)?);
            analyzer.documents += 1;
            analyzer.history.clear();
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let h = h.as_ref().ok_or("RINEX data before header")?;
        let epoch = line
            .strip_prefix('>')
            .ok_or("expected RINEX epoch record")?;
        let fields: Vec<_> = epoch.split_whitespace().collect();
        if fields.len() < 8 {
            return Err("truncated RINEX epoch".into());
        }
        let flag = fields[6]
            .parse::<u8>()
            .map_err(|_| "invalid RINEX epoch flag")?;
        let count = fields[7]
            .parse::<usize>()
            .map_err(|_| "invalid RINEX record count")?;
        if count > 4096 {
            return Err("excessive RINEX epoch record count".into());
        }
        if flag > 6 {
            return Err("unknown RINEX epoch flag".into());
        }
        if flag >= 2 {
            // A dynamic header update could change signal field offsets.
            if flag == 4 {
                return Err("dynamic RINEX observation header changes are unsupported".into());
            }
            analyzer.history.clear();
            for _ in 0..count {
                lines
                    .next()
                    .ok_or("truncated RINEX event")?
                    .map_err(|e| e.to_string())?;
            }
            continue;
        }
        let index = analyzer.epoch(parse_epoch(&fields[..6].join(" "))?, flag == 1)?;
        let mut seen = std::collections::HashSet::new();
        for _ in 0..count {
            let obs = lines
                .next()
                .ok_or("truncated RINEX satellite epoch")?
                .map_err(|e| e.to_string())?;
            let sat_bytes = obs.as_bytes();
            if sat_bytes.len() < 3
                || !sat_bytes[0].is_ascii_uppercase()
                || !sat_bytes[1..3].iter().all(u8::is_ascii_digit)
            {
                return Err("invalid RINEX satellite record or epoch count".into());
            }
            if !obs.starts_with('G') {
                continue;
            }
            let sat = obs.get(..3).ok_or("truncated GPS satellite identifier")?;
            if !sat.as_bytes()[1..].iter().all(u8::is_ascii_digit) || !seen.insert(sat.to_owned()) {
                return Err("invalid or duplicate GPS satellite record".into());
            }
            let code = [field(&obs, h.code[0])?, field(&obs, h.code[1])?];
            let phase = [field(&obs, h.phase[0])?, field(&obs, h.phase[1])?];
            let [Some(a), Some(b)] = code else {
                analyzer.history.remove(sat);
                continue;
            };
            let [Some(c), Some(d)] = phase else {
                analyzer.history.remove(sat);
                continue;
            };
            if a.value <= 0.0 || b.value <= 0.0 {
                analyzer.history.remove(sat);
                continue;
            }
            let cn0 = match h.cn0 {
                [Some(i), Some(j)] => field(&obs, i)?
                    .zip(field(&obs, j)?)
                    .map(|(x, y)| [x.value, y.value])
                    .filter(|v| v.iter().all(|x| (0.0..=100.0).contains(x))),
                _ => None,
            };
            analyzer.point(
                sat,
                index,
                [a.value, b.value],
                [c.value, d.value],
                [c.lli, d.lli],
                cn0,
            );
        }
    }
    Ok(())
}

/// Analyze one or more chronological RINEX streams. Concatenated complete
/// RINEX documents are accepted; each header starts fresh carrier arcs.
///
/// # Errors
/// Invalid input, unsupported signal/data conventions, unordered epochs or
/// insufficient valid observations.
pub fn analyze(
    readers: impl IntoIterator<Item = impl BufRead>,
    cfg: CalibrationConfig,
) -> Result<CalibrationReport, String> {
    let mut analyzer = Analyzer::new(cfg)?;
    for reader in readers {
        consume(reader, &mut analyzer)?;
        analyzer.history.clear();
    }
    analyzer.report()
}
