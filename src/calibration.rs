//! Geometry-free RINEX observation diagnostics.
//!
//! Within uninterrupted carrier arcs, code-minus-carrier combinations cancel the receiver/satellite clocks,
//! geometry, neutral atmosphere and first-order ionosphere. Their variograms
//! characterize the remaining code/phase multipath and tracking noise.
use crate::ephemeris::{Epoch, GpsPrn};
use crate::numeric::{Bivariate, count_f64, floor_bin};
use crate::orbit::C;
use crate::signal::ionosphere_scale;
use num_traits::ToPrimitive;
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
pub(crate) const fn frequency(signal: &str) -> Option<f64> {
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
#[must_use = "the returned combinations are the geometry-free residual measurements"]
pub fn multipath_combinations(
    code_m: [f64; 2],
    carrier_m: [f64; 2],
    frequency_hz: [f64; 2],
) -> [f64; 2] {
    MultipathCombination::new(frequency_hz).evaluate(code_m, carrier_m)
}

#[derive(Clone, Copy)]
struct MultipathCombination {
    dispersive: [f64; 2],
    difference: f64,
}

impl MultipathCombination {
    fn new(frequency_hz: [f64; 2]) -> Self {
        let dispersive = frequency_hz.map(ionosphere_scale);
        Self {
            dispersive,
            difference: dispersive[0] - dispersive[1],
        }
    }

    fn evaluate(self, code_m: [f64; 2], carrier_m: [f64; 2]) -> [f64; 2] {
        let iono_free = (carrier_m[0] - carrier_m[1]) * 2.0 / self.difference;
        std::array::from_fn(|i| {
            f64::mul_add(self.dispersive[i], iono_free, code_m[i] - carrier_m[i])
        })
    }
}

fn summary(stats: Bivariate) -> Result<CovarianceSummary, String> {
    Ok(CovarianceSummary {
        count: stats.n,
        mean: stats.mean(),
        covariance: stats.covariance()?,
        correlation: stats.correlation(),
    })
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
    aggregate: Bivariate,
    bins: BTreeMap<i32, Bivariate>,
}
struct Analyzer {
    cfg: CalibrationConfig,
    frequency: [f64; 2],
    combination: MultipathCombination,
    origin: Option<Epoch>,
    last_epoch: Option<i64>,
    history: [VecDeque<Point>; GpsPrn::SLOTS],
    lags: Vec<LagAccumulator>,
    cn0: Bivariate,
    documents: u64,
    epochs: u64,
    matched: u64,
    arcs: u64,
    slips: u64,
    half_cycle: u64,
}
impl Analyzer {
    #[expect(
        clippy::float_cmp,
        reason = "identical nominal GPS carrier frequencies make the combination singular"
    )]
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
                aggregate: Bivariate::default(),
                bins: BTreeMap::new(),
            })
            .collect();
        Ok(Self {
            cfg,
            frequency,
            combination: MultipathCombination::new(frequency),
            origin: None,
            last_epoch: None,
            history: std::array::from_fn(|_| VecDeque::new()),
            lags,
            cn0: Bivariate::default(),
            documents: 0,
            epochs: 0,
            matched: 0,
            arcs: 0,
            slips: 0,
            half_cycle: 0,
        })
    }
    fn break_arcs(&mut self) {
        for history in &mut self.history {
            history.clear();
        }
    }

    fn epoch(&mut self, epoch: Epoch, power_loss: bool) -> Result<i64, String> {
        let origin = *self.origin.get_or_insert(epoch);
        let sample = epoch.relative(origin) / self.cfg.period_s;
        if !sample.is_finite() || (sample - sample.round()).abs() > 1e-6 || sample < 0.0 {
            return Err("observation timestamps are not on the requested GPS grid".into());
        }
        let index = sample
            .round()
            .to_i64()
            .ok_or("observation timestamp exceeds GPS grid index range")?;
        if self.last_epoch.is_some_and(|last| last >= index) {
            return Err("duplicate or unordered RINEX epochs".into());
        }
        if power_loss || self.last_epoch.is_some_and(|last| index - last != 1) {
            self.break_arcs();
        }
        self.last_epoch = Some(index);
        self.epochs += 1;
        Ok(index)
    }
    fn point(
        &mut self,
        sat: GpsPrn,
        index: i64,
        code: [f64; 2],
        phase_cycles: [f64; 2],
        lli: [u8; 2],
        cn0: Option<[f64; 2]>,
    ) -> Result<(), String> {
        if lli.iter().any(|v| v & 1 != 0) {
            self.slips += 1;
            self.history[sat.index()].clear();
        }
        if lli.iter().any(|v| v & 2 != 0) {
            self.half_cycle += 1;
            self.history[sat.index()].clear();
            return Ok(());
        }
        let phase = std::array::from_fn(|i| phase_cycles[i] * C / self.frequency[i]);
        let mp = self.combination.evaluate(code, phase);
        if !mp.iter().all(|v| v.is_finite()) {
            return Err(format!("nonfinite multipath combination for {sat}"));
        }
        self.matched += 1;
        if let Some(cn0) = cn0 {
            self.cn0.add(cn0)?;
        }
        let history = &mut self.history[sat.index()];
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
            if usize::try_from(index - old.index).ok() != Some(lag.lag) {
                continue;
            }
            let delta = std::array::from_fn(|i| (mp[i] - old.mp[i]) / 2.0_f64.sqrt());
            lag.aggregate.add(delta)?;
            if let Some((a, b)) = cn0.zip(old.cn0) {
                let min = a[0].min(a[1]).min(b[0]).min(b[1]);
                if let Some(bin) = floor_bin(min, 5) {
                    lag.bins.entry(bin).or_default().add(delta)?;
                }
            }
        }
        history.push_back(Point { index, mp, cn0 });
        if history.len() > self.lags.last().map_or(0, |l| l.lag) {
            history.pop_front();
        }
        Ok(())
    }
    fn report(self) -> Result<CalibrationReport, String> {
        if self.matched == 0 || self.lags.iter().all(|l| l.aggregate.n < 2) {
            return Err("no usable continuous dual-frequency observations".into());
        }
        let lags: Vec<_> = self
            .lags
            .into_iter()
            .map(|l| {
                Ok(LagStatistics {
                    lag_s: count_f64(l.lag) * self.cfg.period_s,
                    aggregate: summary(l.aggregate)?,
                    by_min_cn0_dbhz: l
                        .bins
                        .into_iter()
                        .map(|(k, v)| Ok((k, summary(v)?)))
                        .collect::<Result<_, String>>()?,
                })
            })
            .collect::<Result<_, String>>()?;
        let fit = std::array::from_fn(|band| fit_variogram(&lags, band));
        let joint = refit_lags(&lags, None)?;
        Ok(CalibrationReport{signals:self.cfg.signals,frequency_hz:self.frequency,period_s:self.cfg.period_s,
            documents:self.documents,epochs:self.epochs,matched_observations:self.matched,carrier_arcs:self.arcs,
            flagged_lock_losses:self.slips,rejected_half_cycle:self.half_cycle,cn0_dbhz:summary(self.cn0)?,
            cn0_second_minus_first_mean_db:self.cn0.mean().map(|[a, b]| b-a),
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
///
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
        taus.push(low * (high / low).powf(count_f64(i) / count_f64(n - 1)));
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
    let low = points.first()?.0.ln() - 10.0_f64.ln();
    let high = points.last()?.0.ln() + 10.0_f64.ln();
    let scale = points.iter().map(|(_, v)| *v).fold(f64::INFINITY, f64::min);
    let mut best = None::<VariogramFit>;
    for step in 0..=160 {
        let tau = crate::numeric::lerp(low, high, f64::from(step) / 160.0).exp();
        if !tau.is_finite() || tau <= 0.0 {
            continue;
        }
        let mut aa = 0.0;
        let mut ab = 0.0;
        let mut bb = 0.0;
        let mut ay = 0.0;
        let mut by = 0.0;
        for &(t, v) in &points {
            let a = scale / v;
            let b = a * -(-t / tau).exp_m1();
            aa = f64::mul_add(a, a, aa);
            ab = f64::mul_add(a, b, ab);
            bb = f64::mul_add(b, b, bb);
            ay += a;
            by += b;
        }
        let determinant = f64::mul_add(ab, -ab, aa * bb);
        let mut candidates = vec![(ay / aa, 0.0), (0.0, by / bb)];
        if determinant > 1e-14 * aa * bb {
            let x = f64::mul_add(by, -ab, ay * bb) / determinant;
            let y = f64::mul_add(ay, -ab, by * aa) / determinant;
            if x >= 0.0 && y >= 0.0 {
                candidates.push((x, y));
            }
        }
        for (white, ou) in candidates {
            let err = (points
                .iter()
                .map(|&(t, v)| {
                    f64::mul_add(
                        f64::mul_add(ou, -(-t / tau).exp_m1(), white),
                        scale / v,
                        -1.0,
                    )
                    .powi(2)
                })
                .sum::<f64>()
                / count_f64(points.len()))
            .sqrt();
            if err.is_finite()
                && (white * scale).is_finite()
                && (ou * scale).is_finite()
                && best.as_ref().is_none_or(|b| err < b.relative_rms_error)
            {
                best = Some(VariogramFit {
                    white_variance_m2: white * scale,
                    ou_variance_m2: ou * scale,
                    ou_tau_s: tau,
                    relative_rms_error: err,
                    tau_at_search_boundary: step == 0 || step == 160,
                });
            }
        }
    }
    best
}

fn consume(reader: impl BufRead, analyzer: &mut Analyzer) -> Result<(), String> {
    use crate::rinex::{Event, read_observations};
    let signals = analyzer.cfg.signals.clone();
    read_observations(reader, &signals, |event| {
        match event {
            Event::Header(_) => {
                analyzer.documents += 1;
                analyzer.break_arcs();
            }
            Event::Break => analyzer.break_arcs(),
            Event::Epoch {
                time,
                power_loss,
                observations,
            } => {
                let index = analyzer.epoch(time, power_loss)?;
                for o in observations {
                    let ([Some(a), Some(b)], [Some(c), Some(d)]) = (o.code_m, o.phase_cycles)
                    else {
                        analyzer.history[o.satellite.index()].clear();
                        continue;
                    };
                    let cn0 = match o.cn0_dbhz {
                        [Some(a), Some(b)] => Some([a, b]),
                        _ => None,
                    };
                    analyzer.point(o.satellite, index, [a, b], [c, d], o.lli, cn0)?;
                }
            }
        }
        Ok(())
    })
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
        analyzer.break_arcs();
    }
    analyzer.report()
}

#[cfg(test)]
mod tests {
    use super::{CovarianceSummary, LagStatistics, fit_variogram};
    #[test]
    fn scalar_variogram_fit_is_invariant_to_absolute_variance_units() -> Result<(), String> {
        let lags = |scale: f64| {
            [0.1_f64, 0.5, 1.0, 5.0, 10.0, 50.0]
                .into_iter()
                .map(|lag_s| {
                    let v = scale * 0.8_f64.mul_add(-(-lag_s / 5.0).exp_m1(), 0.2);
                    LagStatistics {
                        lag_s,
                        aggregate: CovarianceSummary {
                            count: 100,
                            mean: Some([0.0; 2]),
                            covariance: Some([v, v, 0.0]),
                            correlation: Some(0.0),
                        },
                        by_min_cn0_dbhz: std::collections::BTreeMap::new(),
                    }
                })
                .collect::<Vec<_>>()
        };
        let reference = fit_variogram(&lags(1.0), 0).ok_or("missing reference fit")?;
        for scale in [1e-250, 1e250] {
            let fitted = fit_variogram(&lags(scale), 0).ok_or("missing scaled fit")?;
            assert!((fitted.white_variance_m2 / scale - reference.white_variance_m2).abs() < 1e-12);
            assert!((fitted.ou_variance_m2 / scale - reference.ou_variance_m2).abs() < 1e-12);
            assert!((fitted.ou_tau_s / reference.ou_tau_s - 1.0).abs() < 1e-12);
        }
        Ok(())
    }
}
