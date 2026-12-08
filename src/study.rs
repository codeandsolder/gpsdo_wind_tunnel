//! Paired intervention experiments with common random numbers.
//! Results are signed changes in physical metrics, not additive noise shares.
use crate::config::Scenario;
use crate::metrics::{Metrics, default_taus, summarize};
use crate::sim::run;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    pub path: String,
    /// Numeric parameter multiplier. Zero can disable an additive error source.
    pub factor: f64,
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
            ("multipath", &["/sky/multipath_sigma_m"]),
            (
                "receiver_tracking",
                &["/rx/dll_bandwidth_hz", "/rx/pll_bandwidth_hz"],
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
                        .map(|p| Change {
                            path: (*p).into(),
                            factor: 0.5,
                        })
                        .collect(),
                })
                .collect(),
            pair_interactions: false,
        }
    }
}
pub fn apply(base: &Scenario, changes: &[Change]) -> Result<Scenario, String> {
    let mut value = serde_json::to_value(base).map_err(|e| e.to_string())?;
    for change in changes {
        if !change.factor.is_finite() || change.factor < 0.0 {
            return Err("invalid intervention factor".into());
        }
        let entry = value
            .pointer_mut(&change.path)
            .ok_or_else(|| format!("unknown parameter {}", change.path))?;
        let original = entry
            .as_f64()
            .ok_or_else(|| format!("parameter is not numeric: {}", change.path))?;
        if entry.is_u64() || entry.is_i64() {
            let scaled = original * change.factor;
            if scaled.fract() != 0.0 || scaled < 0.0 || scaled > u32::MAX as f64 {
                return Err(format!(
                    "integer parameter cannot be scaled exactly: {}",
                    change.path
                ));
            }
            *entry = serde_json::Value::from(scaled as u64);
        } else {
            *entry = serde_json::Value::from(original * change.factor);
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
    let n = a.len() as f64;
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
        .map_or(1, |n| n.get())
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
                                cfg.oscillator.actuator_range,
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
    let variants: Vec<_> = study
        .interventions
        .iter()
        .map(|i| apply(cfg, &i.changes))
        .collect::<Result<_, _>>()?;
    // Comparing different sample grids, warm-up times, or seeds would invalidate pairing.
    if variants.iter().any(|v| {
        v.step_s != cfg.step_s
            || v.duration_s != cfg.duration_s
            || v.warmup_s != cfg.warmup_s
            || v.seed != cfg.seed
    }) {
        return Err("interventions must preserve seed, duration, warmup and time grid".into());
    }
    let baseline = ensemble(cfg, &study.seeds, &taus)?;
    let mut trials = Vec::new();
    for (i, variant) in study.interventions.iter().zip(variants) {
        let metrics = ensemble(&variant, &study.seeds, &taus)?;
        trials.push(Trial {
            name: i.name.clone(),
            changes: i.changes.clone(),
            effects: effects(&baseline, &metrics),
            metrics,
        });
    }
    let mut interactions = Vec::new();
    if study.pair_interactions {
        for i in 0..trials.len() {
            for j in i + 1..trials.len() {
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
    Ok(StudyResult {
        seeds: study.seeds.clone(),
        baseline,
        trials,
        interactions,
    })
}
