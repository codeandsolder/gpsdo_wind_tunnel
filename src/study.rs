//! Paired intervention experiments with common random numbers.
//! Results are signed changes in physical metrics, not additive noise shares.
use crate::config::Scenario;
use crate::metrics::{Metrics, default_taus, summarize};
use crate::numeric::count_f64;
use crate::sim::run;
use num_traits::ToPrimitive;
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
    fn path(&self) -> &str {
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
/// Apply validated typed JSON-pointer interventions to a scenario.
///
/// # Errors
/// Invalid pointers, incompatible values, nonexact integer scaling or invalid resulting scenario.
pub fn apply(base: &Scenario, changes: &[Change]) -> Result<Scenario, String> {
    let mut value = serde_json::to_value(base).map_err(|e| e.to_string())?;
    for change in changes {
        let path = change.path();
        if !path.starts_with('/') || path == "/" {
            return Err(format!("expected a non-root JSON pointer: {path}"));
        }
        let entry = value
            .pointer_mut(path)
            .ok_or_else(|| format!("unknown parameter {path}"))?;
        match change {
            Change::Set { value, .. } => *entry = value.clone(),
            Change::Scale { factor, .. } => {
                if !factor.is_finite() || *factor < 0.0 {
                    return Err("invalid intervention factor".into());
                }
                let original = entry
                    .as_f64()
                    .ok_or_else(|| format!("parameter is not numeric: {path}"))?;
                if entry.is_u64() || entry.is_i64() {
                    let scaled = original * factor;
                    if entry.as_u64().is_some_and(|n| n > (1_u64 << 53))
                        || entry
                            .as_i64()
                            .is_some_and(|n| n.unsigned_abs() > (1_u64 << 53))
                        || scaled.fract() != 0.0
                        || scaled.abs() > 2_f64.powi(53)
                    {
                        return Err(format!(
                            "integer parameter cannot be scaled exactly: {path}"
                        ));
                    }
                    if scaled < 0.0 {
                        *entry = serde_json::Value::from(
                            scaled.to_i64().ok_or("scaled integer out of range")?,
                        );
                    } else {
                        *entry = serde_json::Value::from(
                            scaled.to_u64().ok_or("scaled integer out of range")?,
                        );
                    }
                } else {
                    *entry = serde_json::Value::from(original * factor);
                }
            }
        }
    }
    let cfg: Scenario = serde_json::from_value(value).map_err(|e| e.to_string())?;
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

fn pareto(
    baseline: &[Metrics],
    trials: &[Trial],
    objectives: &[String],
) -> Result<Vec<ParetoPoint>, String> {
    if objectives.is_empty() {
        return Ok(vec![]);
    }
    let mut points = Vec::with_capacity(trials.len() + 1);
    for (name, metrics) in std::iter::once(("baseline", baseline)).chain(
        trials
            .iter()
            .map(|t| (t.name.as_str(), t.metrics.as_slice())),
    ) {
        let flattened: Vec<_> = metrics.iter().map(flatten).collect();
        let mut values = Vec::with_capacity(objectives.len());
        for key in objectives {
            let sum = flattened
                .iter()
                .map(|row| {
                    row.iter()
                        .find(|(k, _)| k == key)
                        .map(|(_, v)| *v)
                        .ok_or_else(|| format!("unknown Pareto metric {key}"))
                })
                .sum::<Result<f64, String>>()?;
            values.push((key.clone(), sum / count_f64(metrics.len())));
        }
        points.push(ParetoPoint {
            name: name.into(),
            objectives: values,
        });
    }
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
    Ok(points
        .into_iter()
        .zip(dominated)
        .filter_map(|(p, d)| (!d).then_some(p))
        .collect())
}

fn flatten(m: &Metrics) -> Vec<(String, f64)> {
    let mut values = vec![
        ("phase_rms_s".into(), m.phase_rms_s),
        ("phase_peak_abs_s".into(), m.phase_peak_abs_s),
        ("frequency_rms".into(), m.frequency_rms),
        ("crystal_rms_k".into(), m.crystal_rms_k),
        ("unavailability".into(), 1.0 - m.fix_availability),
        ("max_holdover_s".into(), m.max_holdover_s),
        ("saturation_fraction".into(), m.saturation_fraction),
        (
            "actuator_code_activity_per_s".into(),
            m.actuator_code_activity_per_s,
        ),
    ];
    for s in &m.stability {
        values.push((format!("adev@{}s", s.tau_s), s.overlapping_adev));
        if let Some(tdev) = s.tdev_s {
            values.push((format!("tdev@{}s", s.tau_s), tdev));
        }
        values.push((format!("mtie@{}s", s.tau_s), s.mtie_s));
    }
    values
}
fn effects(base: &[Metrics], modified: &[Metrics]) -> Vec<Effect> {
    let a: Vec<_> = base.iter().map(flatten).collect();
    let b: Vec<_> = modified.iter().map(flatten).collect();
    compare(&a, &b)
}
fn compare(a: &[Vec<(String, f64)>], b: &[Vec<(String, f64)>]) -> Vec<Effect> {
    let Some(first) = a.first() else {
        return vec![];
    };
    let n = count_f64(a.len());
    first
        .iter()
        .enumerate()
        .map(|(i, (key, _))| {
            let baseline = a.iter().map(|row| row[i].1).sum::<f64>() / n;
            let modified = b.iter().map(|row| row[i].1).sum::<f64>() / n;
            let mean = a.iter().zip(b).map(|(x, y)| x[i].1 - y[i].1).sum::<f64>() / n;
            let se = if a.len() > 1 {
                Some(
                    (a.iter()
                        .zip(b)
                        .map(|(x, y)| (x[i].1 - y[i].1 - mean).powi(2))
                        .sum::<f64>()
                        / (n * (n - 1.0)))
                        .sqrt(),
                )
            } else {
                None
            };
            Effect {
                metric: key.clone(),
                baseline_mean: baseline,
                modified_mean: modified,
                mean_improvement: mean,
                improvement_standard_error: se,
                relative_improvement: if baseline == 0.0 {
                    None
                } else {
                    Some(mean / baseline)
                },
            }
        })
        .collect()
}
fn ensemble(cfg: &Scenario, seeds: &[u64], taus: &[f64]) -> Result<Vec<Metrics>, String> {
    // Parallel independent seeds without relying on process-global RNG state.
    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(seeds.len())
        .min(4);
    let chunk = seeds.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = seeds
            .chunks(chunk)
            .map(|group| {
                scope.spawn(move || {
                    group
                        .iter()
                        .map(|&seed| {
                            let mut cfg = cfg.clone();
                            cfg.seed = seed;
                            let rows = run(&cfg)?;
                            summarize(
                                &rows,
                                cfg.step_s,
                                cfg.warmup_s,
                                taus,
                                crate::actuator::Actuator::command_bounds(&cfg.oscillator),
                                cfg.thermal.setpoint_c,
                            )
                        })
                        .collect::<Result<Vec<_>, String>>()
                })
            })
            .collect();
        let mut out = Vec::with_capacity(seeds.len());
        for h in handles {
            out.extend(
                h.join()
                    .map_err(|_| "simulation worker panicked".to_string())??,
            );
        }
        Ok(out)
    })
}
/// Evaluate paired interventions over the requested seeds and design grid.
///
/// # Errors
/// Invalid scenario, study definition, intervention or simulation failure.
#[expect(
    clippy::float_cmp,
    reason = "paired studies must preserve the identical simulation time grid, not approximately equal grids"
)]
pub fn evaluate(cfg: &Scenario, study: &Study) -> Result<StudyResult, String> {
    cfg.validate()?;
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
    let interventions = interventions(study)?;
    // Preflight one variant at a time; a recorded full-day constellation may
    // be tens of megabytes, so retaining every grid scenario is not viable.
    for i in &interventions {
        let v = apply(cfg, &i.changes)?;
        if v.step_s != cfg.step_s
            || v.duration_s != cfg.duration_s
            || v.warmup_s != cfg.warmup_s
            || v.seed != cfg.seed
        {
            return Err("interventions must preserve seed, duration, warmup and time grid".into());
        }
    }
    let baseline = ensemble(cfg, &study.seeds, &taus)?;
    let mut trials = Vec::new();
    for i in &interventions {
        let variant = apply(cfg, &i.changes)?;
        let metrics = ensemble(&variant, &study.seeds, &taus)?;
        trials.push(Trial {
            name: i.name.clone(),
            changes: i.changes.clone(),
            effects: effects(&baseline, &metrics),
            metrics,
        });
    }
    let mut interactions = Vec::new();
    let mut skipped_interactions = Vec::new();
    if study.pair_interactions {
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
                    continue;
                }
                let mut changes = trials[i].changes.clone();
                changes.extend(trials[j].changes.clone());
                let variant = apply(cfg, &changes)?;
                let joint = ensemble(&variant, &study.seeds, &taus)?;
                let expected: Vec<_> = trials[i]
                    .metrics
                    .iter()
                    .zip(&trials[j].metrics)
                    .zip(&baseline)
                    .map(|((x, y), z)| {
                        flatten(x)
                            .into_iter()
                            .zip(flatten(y))
                            .zip(flatten(z))
                            .map(|(((key, x), (_, y)), (_, z))| (key, x + y - z))
                            .collect()
                    })
                    .collect();
                let actual: Vec<_> = joint.iter().map(flatten).collect();
                interactions.push(Interaction {
                    first: trials[i].name.clone(),
                    second: trials[j].name.clone(),
                    effects: compare(&expected, &actual),
                });
            }
        }
    }
    let pareto = pareto(&baseline, &trials, &study.pareto_metrics)?;
    Ok(StudyResult {
        seeds: study.seeds.clone(),
        baseline,
        trials,
        interactions,
        skipped_interactions,
        pareto,
    })
}
