//! Paired intervention experiments with common random numbers.
//! Results are signed changes in physical metrics, not additive noise shares.
use crate::config::{Scenario, ValidatedScenario};
use crate::metrics::{Metrics, default_taus, simulate_metrics_validated};
use crate::numeric::{Moments, count_f64};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum Change {
    /// Numeric parameter multiplier. Zero can disable an additive error source.
    Scale { path: String, factor: f64 },
    /// Replace a configuration value, including categorical modes and arrays.
    Set {
        path: String,
        value: serde_json::Value,
    },
}
impl Change {
    pub(crate) fn path(&self) -> &str {
        match self {
            Self::Scale { path, .. } | Self::Set { path, .. } => path,
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridAxis {
    pub path: String,
    pub values: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Intervention {
    pub name: String,
    pub changes: Vec<Change>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Study {
    pub seeds: Vec<u64>,
    /// Maximum number of concurrent simulations (also limited by available CPUs).
    pub max_parallel_simulations: usize,
    pub taus_s: Vec<f64>,
    pub interventions: Vec<Intervention>,
    pub pair_interactions: bool,
    pub grid: Vec<GridAxis>,
    /// Lower-is-better metrics used to compute a nondominated design set.
    pub pareto_metrics: Vec<String>,
}
impl Default for Study {
    fn default() -> Self {
        let groups: &[(&str, &[&str])] = &[
            ("ephemeris", &["/sky/ephemeris_sigma_m"]),
            (
                "satellite_clock",
                &["/sky/satellite_clock_sigma_s", "/sky/common_clock_sigma_s"],
            ),
            (
                "atmosphere",
                &["/sky/ionosphere_sigma_m", "/sky/troposphere_sigma_m"],
            ),
            ("multipath", &["/sky/multipath/zenith_scale_m"]),
            (
                "primary_signal_tracking",
                &[
                    "/rx/signals/0/dll_bandwidth_hz",
                    "/rx/signals/0/pll_bandwidth_hz",
                ],
            ),
            (
                "timestamp",
                &["/rx/timestamp_resolution_s", "/rx/timestamp_jitter_s"],
            ),
            (
                "oscillator_noise",
                &[
                    "/oscillator/white_fm_1s",
                    "/oscillator/rw_fm",
                    "/oscillator/flicker_fm_per_pole",
                ],
            ),
            (
                "thermal_sensitivity",
                &[
                    "/oscillator/linear_tempco_per_k",
                    "/oscillator/quadratic_tempco_per_k2",
                    "/oscillator/cubic_tempco_per_k3",
                ],
            ),
            ("power_supply", &["/oscillator/supply_noise_v"]),
            (
                "actuation",
                &["/oscillator/actuator_step", "/oscillator/actuator_noise"],
            ),
            (
                "oven_sensor",
                &[
                    "/thermal/sensor_noise_k",
                    "/thermal/sensor_resolution_k",
                    "/thermal/heater_step_w",
                ],
            ),
        ];
        Self {
            seeds: vec![1, 2, 3],
            max_parallel_simulations: 4,
            taus_s: vec![],
            interventions: groups
                .iter()
                .map(|(name, paths)| Intervention {
                    name: (*name).into(),
                    changes: paths
                        .iter()
                        .map(|p| Change::Scale {
                            path: (*p).into(),
                            factor: 0.5,
                        })
                        .collect(),
                })
                .collect(),
            pair_interactions: false,
            grid: vec![],
            pareto_metrics: vec![],
        }
    }
}
/// Apply typed JSON-pointer interventions, sharing untouched recorded payloads.
/// # Errors
/// Invalid pointers, incompatible values, nonexact integer scaling or invalid resulting scenario.
pub fn apply(base: &Scenario, changes: &[Change]) -> Result<Scenario, String> {
    let cfg = crate::study_patch::apply(base, changes)?;
    cfg.validate()?;
    Ok(cfg)
}

#[derive(Debug, Clone, Serialize)]
pub struct Effect {
    pub metric: String,
    pub baseline_mean: f64,
    pub modified_mean: f64,
    /// Baseline minus intervention; positive means the metric decreased.
    pub mean_improvement: f64,
    pub improvement_standard_error: Option<f64>,
    pub relative_improvement: Option<f64>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Trial {
    pub name: String,
    pub changes: Vec<Change>,
    pub metrics: Vec<Metrics>,
    pub effects: Vec<Effect>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Interaction {
    pub first: String,
    pub second: String,
    /// Joint improvement minus both individual improvements; positive means synergy.
    pub effects: Vec<Effect>,
}
#[derive(Debug, Clone, Serialize)]
pub struct StudyResult {
    pub seeds: Vec<u64>,
    pub baseline: Vec<Metrics>,
    pub trials: Vec<Trial>,
    pub interactions: Vec<Interaction>,
    pub skipped_interactions: Vec<SkippedInteraction>,
    pub pareto: Vec<ParetoPoint>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SkippedInteraction {
    pub first: String,
    pub second: String,
    pub reason: String,
}
#[derive(Debug, Clone, Serialize)]
pub struct ParetoPoint {
    pub name: String,
    pub objectives: Vec<(String, f64)>,
}

fn overlaps(a: &str, b: &str) -> bool {
    a == b
        || a.strip_prefix(b).is_some_and(|s| s.starts_with('/'))
        || b.strip_prefix(a).is_some_and(|s| s.starts_with('/'))
}

/// Expand the Cartesian product in declaration order. Reject repeated or
/// overlapping axes, and bound total experiment count before allocation.
fn interventions(study: &Study) -> Result<Vec<Intervention>, String> {
    const MAX_VARIANTS: usize = 4096;
    if study.interventions.len() > MAX_VARIANTS {
        return Err("too many interventions".into());
    }
    let mut out = study.interventions.clone();
    if !study.grid.is_empty() {
        let mut count = 1usize;
        for (i, axis) in study.grid.iter().enumerate() {
            if axis.values.is_empty()
                || study.grid[..i]
                    .iter()
                    .any(|a| overlaps(&a.path, &axis.path))
            {
                return Err("grid requires nonempty, disjoint axes".into());
            }
            count = count
                .checked_mul(axis.values.len())
                .ok_or("grid too large")?;
            if count > MAX_VARIANTS - out.len() {
                return Err("grid exceeds experiment limit".into());
            }
        }
        for n in 0..count {
            let mut k = n;
            let mut changes = Vec::with_capacity(study.grid.len());
            let mut labels = Vec::with_capacity(study.grid.len());
            for axis in study.grid.iter().rev() {
                let value = &axis.values[k % axis.values.len()];
                k /= axis.values.len();
                labels.push(format!("{}={value}", axis.path));
                changes.push(Change::Set {
                    path: axis.path.clone(),
                    value: value.clone(),
                });
            }
            changes.reverse();
            labels.reverse();
            out.push(Intervention {
                name: labels.join(", "),
                changes,
            });
        }
    }
    let mut names = std::collections::HashSet::new();
    if out
        .iter()
        .any(|i| i.name.is_empty() || i.name == "baseline" || !names.insert(&i.name))
    {
        return Err("experiment names must be distinct, nonempty, and not 'baseline'".into());
    }
    if study.pair_interactions
        && out.len().saturating_mul(out.len().saturating_sub(1)) / 2 > MAX_VARIANTS
    {
        return Err(
            "too many requested pair interactions; use a separate smaller factorial study".into(),
        );
    }
    Ok(out)
}

type ScalarMetric = (&'static str, fn(&Metrics) -> f64);

#[derive(Clone, Copy)]
enum MetricField {
    Scalar(fn(&Metrics) -> f64),
    Allan(usize),
    Tdev(usize),
    Mtie(usize),
}

struct MetricLayout {
    fields: Vec<(String, MetricField)>,
    taus: Vec<u64>,
}

impl MetricLayout {
    fn new(m: &Metrics) -> Result<Self, String> {
        let scalars: [ScalarMetric; 8] = [
            ("phase_rms_s", |m| m.phase_rms_s),
            ("phase_peak_abs_s", |m| m.phase_peak_abs_s),
            ("frequency_rms", |m| m.frequency_rms),
            ("crystal_rms_k", |m| m.crystal_rms_k),
            ("unavailability", |m| 1.0 - m.fix_availability),
            ("max_holdover_s", |m| m.max_holdover_s),
            ("saturation_fraction", |m| m.saturation_fraction),
            ("actuator_code_activity_per_s", |m| {
                m.actuator_code_activity_per_s
            }),
        ];
        let mut fields: Vec<_> = scalars
            .into_iter()
            .map(|(name, f)| (name.into(), MetricField::Scalar(f)))
            .collect();
        let mut taus = Vec::with_capacity(m.stability.len());
        let mut seen = std::collections::HashSet::new();
        for (i, stability) in m.stability.iter().enumerate() {
            if !seen.insert(stability.tau_s.to_bits()) {
                return Err("duplicate study averaging interval".into());
            }
            taus.push(stability.tau_s.to_bits());
            fields.push((format!("adev@{}s", stability.tau_s), MetricField::Allan(i)));
            if stability.tdev_s.is_some() {
                fields.push((format!("tdev@{}s", stability.tau_s), MetricField::Tdev(i)));
            }
            fields.push((format!("mtie@{}s", stability.tau_s), MetricField::Mtie(i)));
        }
        Ok(Self { fields, taus })
    }

    fn values(&self, m: &Metrics) -> Result<Vec<f64>, String> {
        if m.stability.len() != self.taus.len()
            || m.stability
                .iter()
                .zip(&self.taus)
                .any(|(s, tau)| s.tau_s.to_bits() != *tau)
        {
            return Err("inconsistent study metric grid".into());
        }
        self.fields
            .iter()
            .map(|(_, f)| match *f {
                MetricField::Scalar(get) => Ok(get(m)),
                MetricField::Allan(i) => Ok(m.stability[i].overlapping_adev),
                MetricField::Tdev(i) => m.stability[i]
                    .tdev_s
                    .ok_or_else(|| "missing paired TDEV metric".into()),
                MetricField::Mtie(i) => Ok(m.stability[i].mtie_s),
            })
            .collect()
    }

    fn matrix(&self, metrics: &[Metrics]) -> Result<Vec<Vec<f64>>, String> {
        metrics.iter().map(|m| self.values(m)).collect()
    }

    fn objectives(&self, objectives: &[String]) -> Result<Vec<usize>, String> {
        objectives
            .iter()
            .map(|name| {
                self.fields
                    .iter()
                    .position(|(key, _)| key == name)
                    .ok_or_else(|| format!("unknown Pareto metric {name}"))
            })
            .collect()
    }

    fn compare(&self, a: &[Vec<f64>], b: &[Vec<f64>]) -> Result<Vec<Effect>, String> {
        if a.is_empty()
            || a.len() != b.len()
            || a.iter().chain(b).any(|r| r.len() != self.fields.len())
        {
            return Err("inconsistent paired study matrix".into());
        }
        let mut stats = vec![[Moments::default(); 3]; self.fields.len()];
        for (x, y) in a.iter().zip(b) {
            for ((stats, &x), &y) in stats.iter_mut().zip(x).zip(y) {
                stats[0].add(x)?;
                stats[1].add(y)?;
                stats[2].add(x - y)?;
            }
        }
        self.fields
            .iter()
            .zip(stats)
            .map(|((metric, _), [a, b, d])| {
                let baseline = a.mean();
                let mean = d.mean();
                let relative = (baseline != 0.0).then_some(mean / baseline);
                let se = d
                    .centered_rms()
                    .filter(|_| d.n > 1)
                    .map(|s| s / count_f64(d.n - 1).sqrt());
                if relative.is_some_and(|v| !v.is_finite()) || se.is_some_and(|v| !v.is_finite()) {
                    return Err("unrepresentable paired study statistic".into());
                }
                Ok(Effect {
                    metric: metric.clone(),
                    baseline_mean: baseline,
                    modified_mean: b.mean(),
                    mean_improvement: mean,
                    improvement_standard_error: se,
                    relative_improvement: relative,
                })
            })
            .collect()
    }
}

fn pareto_point(
    name: &str,
    values: &[Vec<f64>],
    objectives: &[String],
    indices: &[usize],
) -> Result<ParetoPoint, String> {
    let objectives = objectives
        .iter()
        .zip(indices)
        .map(|(key, &i)| {
            let mean = Moments::from_values(values.iter().map(|r| r[i]))?.mean();
            Ok((key.clone(), mean))
        })
        .collect::<Result<_, String>>()?;
    Ok(ParetoPoint {
        name: name.into(),
        objectives,
    })
}

fn pareto(points: Vec<ParetoPoint>) -> Vec<ParetoPoint> {
    let dominated: Vec<_> = points
        .iter()
        .map(|p| {
            points.iter().any(|q| {
                let comparisons = p.objectives.iter().zip(&q.objectives);
                comparisons.clone().all(|((_, x), (_, y))| y <= x)
                    && comparisons.clone().any(|((_, x), (_, y))| y < x)
            })
        })
        .collect();
    points
        .into_iter()
        .zip(dominated)
        .filter_map(|(p, d)| (!d).then_some(p))
        .collect()
}

// The additive counterfactual is a + b - baseline. Pick a safe
// association for nonnegative metrics, avoiding overflowing a+b.
fn additive_expected(a: f64, b: f64, baseline: f64) -> f64 {
    (a - baseline) + b
}

/// Execute bounded batches of scenario/seed jobs. In small ensembles,
/// spare workers process independent variants, rather than sitting idle.
/// Only one batch's typed scenarios and simulation state are live.
struct Executor<'a> {
    seeds: &'a [u64],
    taus: &'a [f64],
    workers: usize,
}

impl<'a> Executor<'a> {
    fn new(study: &'a Study, taus: &'a [f64]) -> Result<Self, String> {
        if study.max_parallel_simulations == 0 || study.seeds.is_empty() {
            return Err("study requires positive parallelism and nonempty seeds".into());
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .min(study.max_parallel_simulations);
        Ok(Self {
            seeds: &study.seeds,
            taus,
            workers,
        })
    }

    const fn batch_size(&self) -> usize {
        self.workers.div_ceil(self.seeds.len())
    }

    fn run(&self, scenarios: &[ValidatedScenario<'_>]) -> Result<Vec<Vec<Metrics>>, String> {
        let jobs = scenarios
            .len()
            .checked_mul(self.seeds.len())
            .ok_or("study batch too large")?;
        if jobs == 0 {
            return Ok(Vec::new());
        }
        let mut flat = Vec::with_capacity(jobs);
        // All members of a sharing group execute simultaneously. Bound
        // live simulation state by the configured worker limit.
        for start in (0..jobs).step_by(self.workers) {
            let end = start.saturating_add(self.workers).min(jobs);
            let wave = (start..end)
                .map(|job| {
                    scenarios[job / self.seeds.len()].with_seed(self.seeds[job % self.seeds.len()])
                })
                .collect::<Vec<_>>();
            flat.extend(self.wave(&wave)?);
        }
        let mut flat = flat.into_iter();
        Ok((0..scenarios.len())
            .map(|_| flat.by_ref().take(self.seeds.len()).collect())
            .collect())
    }

    fn wave(&self, wave: &[ValidatedScenario<'_>]) -> Result<Vec<Metrics>, String> {
        if let [scenario] = wave {
            return Ok(vec![simulate_metrics_validated(
                *scenario, self.taus, None,
            )?]);
        }
        let mut shares = (0..wave.len()).map(|_| None).collect::<Vec<_>>();
        let mut grouped = vec![false; wave.len()];
        for (i, scenario) in wave.iter().enumerate() {
            if grouped[i] {
                continue;
            }
            grouped[i] = true;
            let mut members = vec![i];
            for j in i + 1..wave.len() {
                if !grouped[j] && crate::propagation::compatible(scenario.get(), wave[j].get()) {
                    members.push(j);
                    grouped[j] = true;
                }
            }
            let channels = crate::propagation::group(members.len())?;
            for (j, shared) in members.into_iter().zip(channels) {
                shares[j] = shared;
            }
        }
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(wave.len());
            for (&scenario, shared) in wave.iter().zip(shares) {
                handles.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            simulate_metrics_validated(scenario, self.taus, shared)
                        })
                        .map_err(|e| format!("cannot start simulation worker: {e}"))?,
                );
            }
            let mut metrics = Vec::with_capacity(wave.len());
            let mut errors = Vec::new();
            for handle in handles {
                match handle.join() {
                    Ok(Ok(value)) => metrics.push(value),
                    Ok(Err(error)) => errors.push(error),
                    Err(_) => errors.push("simulation worker panicked".into()),
                }
            }
            if errors.is_empty() {
                Ok(metrics)
            } else {
                Err(errors.join("; "))
            }
        })
    }

    fn variants<'b>(
        &self,
        cfg: &Scenario,
        edits: impl IntoIterator<Item = &'b [Change]>,
    ) -> Result<Vec<Vec<Metrics>>, String> {
        let variants = edits
            .into_iter()
            .map(|changes| crate::study_patch::apply(cfg, changes))
            .collect::<Result<Vec<_>, String>>()?;
        let validated = variants
            .iter()
            .map(ValidatedScenario::new)
            .collect::<Result<Vec<_>, String>>()?;
        self.run(&validated)
    }
}

fn evaluate_pairs(
    cfg: &Scenario,
    executor: &Executor<'_>,
    layout: &MetricLayout,
    trials: &[Trial],
    trial_values: &[Vec<Vec<f64>>],
    baseline_values: &[Vec<f64>],
) -> Result<(Vec<Interaction>, Vec<SkippedInteraction>), String> {
    let mut pairs = Vec::new();
    let mut skipped_interactions = Vec::new();
    for i in 0..trials.len() {
        for j in i + 1..trials.len() {
            if trials[i].changes.iter().any(|a| {
                trials[j]
                    .changes
                    .iter()
                    .any(|b| overlaps(a.path(), b.path()))
            }) {
                skipped_interactions.push(SkippedInteraction {
                    first: trials[i].name.clone(),
                    second: trials[j].name.clone(),
                    reason: "overlapping configuration changes".into(),
                });
            } else {
                pairs.push((i, j));
            }
        }
    }
    let mut interactions = Vec::with_capacity(pairs.len());
    for batch in pairs.chunks(executor.batch_size()) {
        let changes: Vec<_> = batch
            .iter()
            .map(|&(i, j)| {
                trials[i]
                    .changes
                    .iter()
                    .chain(&trials[j].changes)
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .collect();
        let metrics = executor.variants(cfg, changes.iter().map(Vec::as_slice))?;
        for (&(i, j), joint) in batch.iter().zip(metrics) {
            let expected: Vec<Vec<f64>> = trial_values[i]
                .iter()
                .zip(&trial_values[j])
                .zip(baseline_values)
                .map(|((a, b), z)| {
                    a.iter()
                        .zip(b)
                        .zip(z)
                        .map(|((&a, &b), &z)| additive_expected(a, b, z))
                        .collect()
                })
                .collect();
            let actual = layout.matrix(&joint)?;
            interactions.push(Interaction {
                first: trials[i].name.clone(),
                second: trials[j].name.clone(),
                effects: layout.compare(&expected, &actual)?,
            });
        }
    }
    Ok((interactions, skipped_interactions))
}

#[expect(
    clippy::float_cmp,
    reason = "paired studies must preserve the identical simulation time grid, not approximately equal grids"
)]
fn preflight(cfg: &Scenario, interventions: &[Intervention]) -> Result<(), String> {
    // Preflight one variant at a time; a recorded full-day constellation may
    // be tens of megabytes, so retaining every grid scenario is not viable.
    for i in interventions {
        let v = apply(cfg, &i.changes)?;
        if v.step_s != cfg.step_s
            || v.duration_s != cfg.duration_s
            || v.warmup_s != cfg.warmup_s
            || v.seed != cfg.seed
        {
            return Err("interventions must preserve seed, duration, warmup and time grid".into());
        }
    }
    Ok(())
}

/// Evaluate paired interventions over the requested seeds and design grid.
///
/// # Errors
/// Invalid scenario, study definition, intervention or simulation failure.
pub fn evaluate(cfg: &Scenario, study: &Study) -> Result<StudyResult, String> {
    let validated = ValidatedScenario::new(cfg)?;
    if study.seeds.is_empty() || study.seeds.len() > 1024 {
        return Err("study requires 1–1024 seeds".into());
    }
    let unique: std::collections::HashSet<_> = study.seeds.iter().collect();
    if unique.len() != study.seeds.len() {
        return Err("study seeds must be distinct".into());
    }
    let taus = if study.taus_s.is_empty() {
        default_taus(cfg.step_s)
    } else {
        study.taus_s.clone()
    };
    let mut seen_lags = std::collections::HashSet::new();
    for &tau in &taus {
        let coordinate = tau / cfg.step_s;
        if !coordinate.is_finite()
            || coordinate < 1.0
            || (coordinate - coordinate.round()).abs() > 1e-8
            || !seen_lags.insert(coordinate.round().to_bits())
        {
            return Err(format!(
                "invalid or duplicate study averaging interval {tau} s"
            ));
        }
    }
    let interventions = interventions(study)?;
    let executor = Executor::new(study, &taus)?;
    preflight(cfg, &interventions)?;
    let baseline = executor
        .run(&[validated])?
        .pop()
        .ok_or("missing baseline ensemble")?;
    let layout = MetricLayout::new(&baseline[0])?;
    let baseline_values = layout.matrix(&baseline)?;
    let objective_indices = layout.objectives(&study.pareto_metrics)?;
    let mut pareto_points = Vec::new();
    if !objective_indices.is_empty() {
        pareto_points.push(pareto_point(
            "baseline",
            &baseline_values,
            &study.pareto_metrics,
            &objective_indices,
        )?);
    }
    let mut trials = Vec::with_capacity(interventions.len());
    let mut trial_values = Vec::new();
    for batch in interventions.chunks(executor.batch_size()) {
        let metrics = executor.variants(cfg, batch.iter().map(|i| i.changes.as_slice()))?;
        for (i, metrics) in batch.iter().zip(metrics) {
            let values = layout.matrix(&metrics)?;
            if !objective_indices.is_empty() {
                pareto_points.push(pareto_point(
                    &i.name,
                    &values,
                    &study.pareto_metrics,
                    &objective_indices,
                )?);
            }
            let effects = layout.compare(&baseline_values, &values)?;
            if study.pair_interactions {
                trial_values.push(values);
            }
            trials.push(Trial {
                name: i.name.clone(),
                changes: i.changes.clone(),
                effects,
                metrics,
            });
        }
    }
    let (interactions, skipped_interactions) = if study.pair_interactions {
        evaluate_pairs(
            cfg,
            &executor,
            &layout,
            &trials,
            &trial_values,
            &baseline_values,
        )?
    } else {
        (Vec::new(), Vec::new())
    };
    let pareto = pareto(pareto_points);
    Ok(StudyResult {
        seeds: study.seeds.clone(),
        baseline,
        trials,
        interactions,
        skipped_interactions,
        pareto,
    })
}

#[cfg(test)]
mod tests {
    use super::{MetricField, MetricLayout};

    #[test]
    fn shared_propagation_preserves_independent_seed_results_across_blocks() -> Result<(), String> {
        use super::Scenario;
        use crate::config::Outage;
        let mut cfg = Scenario {
            duration_s: 200.0,
            step_s: 0.2,
            warmup_s: 0.0,
            receiver_period_steps: 3,
            outages: vec![Outage {
                start_s: 37.0,
                end_s: 50.0,
            }],
            ..Scenario::default()
        };
        cfg.site.survey_error_m = [15.0, -20.0, 10.0];
        let mut modified = cfg.clone();
        modified.oscillator.white_fm_1s *= 0.5;
        let mut different = cfg.clone();
        different.sky.orbit_phase_deg += 1.0;
        compare_shared_ensemble(&[cfg, modified, different], &[0.2, 1.0, 2.0])
    }

    fn compare_shared_ensemble(scenarios: &[super::Scenario], taus: &[f64]) -> Result<(), String> {
        use super::{Executor, ValidatedScenario, simulate_metrics_validated};
        let scenarios = scenarios
            .iter()
            .map(ValidatedScenario::new)
            .collect::<Result<Vec<_>, _>>()?;
        let seeds = [7, 9];
        let executor = Executor {
            seeds: &seeds,
            taus,
            workers: 4,
        };
        let actual = executor.run(&scenarios)?;
        for (scenario, ensemble) in scenarios.into_iter().zip(actual) {
            for (seed, result) in seeds.into_iter().zip(ensemble) {
                let expected = simulate_metrics_validated(scenario.with_seed(seed), taus, None)?;
                assert!(expected.fix_availability > 0.0);
                assert_eq!(
                    serde_json::to_value(expected).map_err(|e| e.to_string())?,
                    serde_json::to_value(result).map_err(|e| e.to_string())?
                );
            }
        }
        Ok(())
    }

    #[test]
    fn shared_recorded_propagation_preserves_gaps_and_distinct_models() -> Result<(), String> {
        use super::Scenario;
        use crate::ephemeris::{
            ClockPoint, ModelTrack, OrbitPoint, ProductTrack, RecordedSky, Track,
        };
        let mut cfg = Scenario {
            duration_s: 200.0,
            warmup_s: 0.0,
            ..Scenario::default()
        };
        let constellation = crate::orbit::Constellation::new(&cfg.sky)?;
        let tracks = (0..24)
            .map(|id| {
                let orbit = (-2..=42)
                    .map(|i| {
                        let time_s = f64::from(i) * 5.0;
                        Ok(OrbitPoint {
                            time_s,
                            position_m: constellation
                                .position(id, time_s)
                                .ok_or("missing synthetic orbit")?,
                            break_before: false,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let clock = (-2..=42)
                    .filter(|i| *i != 19)
                    .map(|i| ClockPoint {
                        time_s: f64::from(i) * 5.0,
                        clock_s: f64::from(id) * 1e-10,
                        break_before: i == 20,
                    })
                    .collect::<Vec<_>>();
                let truth = ProductTrack {
                    orbit: orbit.into(),
                    clock: clock.into(),
                    max_orbit_gap_s: 5.0,
                    max_clock_gap_s: 5.0,
                    apply_relativistic_correction: true,
                };
                let mut model = truth.clone();
                for point in std::sync::Arc::make_mut(&mut model.clock) {
                    point.clock_s += 5e-10;
                }
                Ok(Track {
                    name: format!("G{:02}", id + 1),
                    truth,
                    model: ModelTrack::Precise { track: model },
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        cfg.sky.recorded = RecordedSky {
            tracks: tracks.into(),
            ..RecordedSky::default()
        };
        let mut variant = cfg.clone();
        variant.sky.ephemeris_sigma_m *= 0.5;
        let mut changed = cfg.clone();
        changed.sky.recorded.start_offset_s += 1.0;
        compare_shared_ensemble(&[cfg, variant, changed], &[1.0, 5.0, 20.0])
    }

    #[test]
    fn paired_standard_error_and_means_survive_large_metric_scale() -> Result<(), String> {
        let layout = MetricLayout {
            fields: vec![("phase_rms_s".into(), MetricField::Scalar(|m| m.phase_rms_s))],
            taus: vec![],
        };
        let baseline = vec![vec![1e308], vec![1e308]];
        let modified = vec![vec![0.0], vec![1e308]];
        let effects = layout.compare(&baseline, &modified)?;
        let effect = &effects[0];
        assert!((effect.baseline_mean / 1e308 - 1.0).abs() < 1e-14);
        assert!((effect.mean_improvement / 1e308 - 0.5).abs() < 1e-14);
        assert!(
            (effect
                .improvement_standard_error
                .ok_or("missing paired SE")?
                / 1e308
                - 0.5)
                .abs()
                < 1e-14
        );
        assert!(
            (effect
                .relative_improvement
                .ok_or("missing relative improvement")?
                - 0.5)
                .abs()
                < 1e-14
        );
        Ok(())
    }
}
