//! Identify a realizable oscillator noise model.
//!
//! Uniformly sampled phase observations determine the noise parameters. Exact continuous-time Allan variance kernels correspond to
//! the interval-integrated processes used by the simulator.
use crate::config::Scenario;
use crate::numeric::count_f64;
use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};
use std::io::BufRead;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PhaseNoise {
    None,
    /// Independent phase observation uncertainty, not oscillator FM.
    Known {
        sigma_s: f64,
    },
    Fit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub provenance: String,
    pub phase_column: String,
    pub sample_period_s: f64,
    pub training_duration_s: f64,
    pub taus_s: Vec<f64>,
    pub ou_tau_s: Vec<f64>,
    pub phase_noise: PhaseNoise,
    pub remove_linear_frequency_drift: bool,
    pub min_disjoint_intervals: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Component {
    WhitePhase,
    WhiteFm,
    RandomWalkFm,
    OuFm { correlation_s: f64 },
}
impl Component {
    /// Allan variance for unit squared amplitude.
    #[must_use = "the returned kernel sets this noise component contribution to stability"]
    pub fn kernel(&self, tau: f64) -> f64 {
        match self {
            Self::WhitePhase => 3.0 / tau.powi(2),
            Self::WhiteFm => 1.0 / tau,
            Self::RandomWalkFm => tau / 3.0,
            Self::OuFm { correlation_s } => {
                let r = tau / correlation_s;
                // Cancellation-free expansion around zero and stable
                // expression at long averaging intervals.
                if r < 0.01 {
                    r * r.mul_add(
                        r.mul_add(r.mul_add(-1.0 / 12.0 + r * 31.0 / 1260.0, 7.0 / 30.0), -0.5),
                        2.0 / 3.0,
                    )
                } else {
                    let a = -(-r).exp_m1();
                    a.mul_add(-a, 2.0 * (r - a)) / r.powi(2)
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct FitComponent {
    pub component: Component,
    /// Standard deviation (s for white phase, dimensionless for white FM at
    /// 1 s and OU, fractional frequency / sqrt(s) for random-walk diffusion).
    pub amplitude: f64,
    pub fitted: bool,
}
#[derive(Debug, Clone, Serialize)]
pub struct Point {
    pub tau_s: f64,
    pub training_adev: f64,
    pub heldout_adev: f64,
    pub predicted_adev: f64,
    pub training_terms: usize,
    pub heldout_terms: usize,
    pub training_disjoint_intervals: usize,
    pub heldout_disjoint_intervals: usize,
}
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub options: Options,
    pub training_samples: usize,
    pub heldout_samples: usize,
    pub training_valid_samples: usize,
    pub heldout_valid_samples: usize,
    pub removed_training_frequency_drift_per_s: f64,
    pub components: Vec<FitComponent>,
    pub points: Vec<Point>,
    /// Relative RMS variance error; equally weighted across selected lags.
    pub training_relative_variance_rms: f64,
    pub heldout_relative_variance_rms: f64,
    /// Cosine of the most similar fitted kernel columns after weighting.
    /// Near unity indicates that individual amplitudes can be poorly identified.
    pub maximum_kernel_cosine: f64,
    pub iterations: usize,
    pub converged: bool,
    pub assumptions: Vec<String>,
}

fn grid_index(t: f64, dt: f64) -> Option<usize> {
    let x = t / dt;
    ((0.0..=10_000_000.0).contains(&x) && (x - x.round()).abs() < 1e-6)
        .then(|| x.round().to_usize())
        .flatten()
}

impl Options {
    fn validate(&self) -> Result<(), String> {
        if self.provenance.trim().is_empty()
            || self.phase_column.trim().is_empty()
            || self.phase_column == "time_s"
            || !self.sample_period_s.is_finite()
            || self.sample_period_s <= 0.0
            || grid_index(self.training_duration_s, self.sample_period_s).is_none()
            || self.taus_s.len() < 3
            || self.taus_s.len() > 128
            || self.taus_s.windows(2).any(|p| p[0] >= p[1])
            || self
                .taus_s
                .iter()
                .any(|&v| grid_index(v, self.sample_period_s).is_none_or(|m| m == 0))
            || self.ou_tau_s.len() > 32
            || self.ou_tau_s.windows(2).any(|p| p[0] >= p[1])
            || self.ou_tau_s.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || self.min_disjoint_intervals == 0
            || matches!(self.phase_noise,PhaseNoise::Known{sigma_s} if !sigma_s.is_finite()||sigma_s<0.0)
        {
            return Err("invalid oscillator identification grid, provenance or noise model".into());
        }
        let components =
            2 + self.ou_tau_s.len() + usize::from(matches!(self.phase_noise, PhaseNoise::Fit));
        if self.taus_s.len() < components {
            return Err("fewer Allan lags than unknown noise components".into());
        }
        Ok(())
    }
}

/// Read an unquoted numeric CSV with `time_s` and a selected phase-in-seconds
/// column. Omitted timestamps and empty phase values become missing samples.
/// No interpolation or cross-gap Allan differences.
///
/// # Errors
/// Invalid header, grid, timestamps or nonfinite measurements.
pub fn read_phase(reader: impl BufRead, opt: &Options) -> Result<Vec<Option<f64>>, String> {
    opt.validate()?;
    let mut lines = reader.lines();
    let header = lines
        .next()
        .ok_or("empty phase CSV")?
        .map_err(|e| e.to_string())?;
    let fields: Vec<_> = header.split(',').map(str::trim).collect();
    let unique = |name: &str| -> Result<usize, String> {
        let indices: Vec<_> = fields
            .iter()
            .enumerate()
            .filter_map(|(i, f)| (*f == name).then_some(i))
            .collect();
        if let [i] = indices.as_slice() {
            Ok(*i)
        } else {
            Err(format!("expected one CSV column {name}"))
        }
    };
    let ti = unique("time_s")?;
    let xi = unique(&opt.phase_column)?;
    let mut origin = None;
    let mut samples = Vec::new();
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let row: Vec<_> = line.split(',').map(str::trim).collect();
        if row.len() != fields.len() {
            return Err("phase CSV row length differs from header".into());
        }
        let time = row[ti]
            .parse::<f64>()
            .map_err(|_| "invalid phase timestamp")?;
        if !time.is_finite() {
            return Err("nonfinite phase timestamp".into());
        }
        let first = *origin.get_or_insert(time);
        let index = grid_index(time - first, opt.sample_period_s)
            .ok_or("phase timestamp off grid or record exceeds limit")?;
        if index < samples.len() {
            return Err("unordered or duplicate phase timestamps".into());
        }
        samples.resize(index, None);
        let phase = if row[xi].is_empty() {
            None
        } else {
            let v = row[xi].parse::<f64>().map_err(|_| "invalid phase value")?;
            if !v.is_finite() {
                return Err("nonfinite phase value".into());
            }
            Some(v)
        };
        samples.push(phase);
    }
    Ok(samples)
}

#[derive(Debug, Default)]
struct Moments {
    n: usize,
    mx: f64,
    my: f64,
    xx: f64,
    xy: f64,
}
impl Moments {
    fn add(&mut self, x: f64, y: f64) {
        self.n += 1;
        let dx = x - self.mx;
        let dy = y - self.my;
        self.mx += dx / count_f64(self.n);
        self.my += dy / count_f64(self.n);
        self.xx = dx.mul_add(x - self.mx, self.xx);
        self.xy = dx.mul_add(y - self.my, self.xy);
    }
}
fn drift(samples: &[Option<f64>], dt: f64) -> Option<f64> {
    let mut m = Moments::default();
    for (i, p) in samples.windows(2).enumerate() {
        if let [Some(a), Some(b)] = p {
            m.add((count_f64(i) + 0.5) * dt, (b - a) / dt);
        }
    }
    (m.n >= 3 && m.xx > 0.0).then_some(m.xy / m.xx)
}
#[derive(Debug, Clone, Copy)]
struct Allan {
    variance: f64,
    terms: usize,
    disjoint: usize,
}
/// Build consecutive valid arcs once so all Allan differences remain
/// inside a continuous record, including the disjoint-interval count.
fn arcs(samples: &[Option<f64>]) -> Vec<&[Option<f64>]> {
    samples
        .split(Option::is_none)
        .filter(|a| !a.is_empty())
        .collect()
}
fn allan(arcs: &[&[Option<f64>]], dt: f64, lag: usize, aging: f64) -> Allan {
    let tau = dt * count_f64(lag);
    let mut terms = 0;
    let mut disjoint = 0;
    let mut sum = 0.0;
    for arc in arcs {
        if arc.len() <= 2 * lag {
            continue;
        }
        disjoint += (arc.len() - 1) / (2 * lag);
        for i in 0..arc.len() - 2 * lag {
            // Arcs contain only valid phase values by construction.
            let first = arc[i].unwrap_or_default();
            let middle = arc[i + lag].unwrap_or_default();
            let last = arc[i + 2 * lag].unwrap_or_default();
            let difference = aging.mul_add(-tau, ((last - middle) - (middle - first)) / tau);
            sum = difference.mul_add(difference, sum);
            terms += 1;
        }
    }
    Allan {
        variance: if terms > 0 {
            sum / (2.0 * count_f64(terms))
        } else {
            0.0
        },
        terms,
        disjoint,
    }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn residual(columns: &[Vec<f64>], x: &[f64], y: &[f64]) -> Vec<f64> {
    (0..y.len())
        .map(|i| columns.iter().zip(x).map(|(c, v)| c[i] * v).sum::<f64>() - y[i])
        .collect()
}

/// FISTA with nonnegative projection and restart on rising objective.
/// Column normalization makes amplitudes in different units comparable.
/// Return squared amplitudes, convergence, iteration count and kernel cosine.
fn nnls(columns: &[Vec<f64>], y: &[f64]) -> Result<(Vec<f64>, bool, usize, f64), String> {
    let scale: Vec<_> = columns.iter().map(|c| dot(c, c).sqrt()).collect();
    if scale.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err("unresolved Allan kernel column".into());
    }
    let normalized: Vec<Vec<_>> = columns
        .iter()
        .zip(&scale)
        .map(|(c, s)| c.iter().map(|solution| solution / s).collect())
        .collect();
    let columns_count = normalized.len();
    let gram: Vec<Vec<_>> = normalized
        .iter()
        .map(|c| normalized.iter().map(|d| dot(c, d)).collect())
        .collect();
    let max_cos = (0..columns_count)
        .flat_map(|i| (i + 1..columns_count).map(move |j| (i, j)))
        .map(|(i, j)| gram[i][j])
        .fold(0.0_f64, f64::max);
    let lipschitz = gram
        .iter()
        .map(|residuals| residuals.iter().map(|solution| solution.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let rhs: Vec<_> = normalized.iter().map(|c| dot(c, y)).collect();
    let mut solution = vec![0.0; columns_count];
    let mut accelerated = solution.clone();
    let mut momentum = 1.0_f64;
    let mut objective = dot(y, y);
    let mut converged = false;
    let mut iterations = 0;
    for i in 0..100_000 {
        iterations = i + 1;
        let step = |at: &[f64]| -> Vec<f64> {
            (0..columns_count)
                .map(|j| (at[j] - (dot(&gram[j], at) - rhs[j]) / lipschitz).max(0.0))
                .collect()
        };
        let mut next = step(&accelerated);
        let mut residuals = residual(&normalized, &next, y);
        let mut cost = dot(&residuals, &residuals);
        if cost > objective * (1.0 + 1e-13) {
            momentum = 1.0;
            accelerated.clone_from(&solution);
            next = step(&accelerated);
            residuals = residual(&normalized, &next, y);
            cost = dot(&residuals, &residuals);
        }
        // Check the projected gradient at the actual iterate, rather than
        // mistaking a small accelerated step for optimality.
        let check = step(&next);
        let err = check
            .iter()
            .zip(&next)
            .map(|(normalized, b)| (normalized - b).abs())
            .fold(0.0_f64, f64::max);
        let magnitude = next.iter().copied().fold(0.0_f64, f64::max).max(1.0);
        if err <= 1e-11 * magnitude {
            solution = next;
            converged = true;
            break;
        }
        let next_momentum = f64::midpoint(1.0, (4.0 * momentum).mul_add(momentum, 1.0).sqrt());
        accelerated = next
            .iter()
            .zip(&solution)
            .map(|(normalized, b)| normalized + (momentum - 1.0) / next_momentum * (normalized - b))
            .collect();
        solution = next;
        momentum = next_momentum;
        objective = cost;
    }
    let variance: Vec<_> = solution
        .into_iter()
        .zip(scale)
        .map(|(solution, s)| solution / s)
        .collect();
    if variance.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err("nonfinite oscillator fit".into());
    }
    Ok((variance, converged, iterations, max_cos))
}

struct ComponentFit {
    fitted: Vec<FitComponent>,
    floor: f64,
    converged: bool,
    iterations: usize,
    max_cos: f64,
}

fn fit_components(
    opt: &Options,
    observations: &[(f64, Allan, Allan)],
) -> Result<ComponentFit, String> {
    let mut components = vec![Component::WhiteFm, Component::RandomWalkFm];
    if matches!(opt.phase_noise, PhaseNoise::Fit) {
        components.insert(0, Component::WhitePhase);
    }
    components.extend(
        opt.ou_tau_s
            .iter()
            .map(|&correlation_s| Component::OuFm { correlation_s }),
    );
    let known = match opt.phase_noise {
        PhaseNoise::Known { sigma_s } => sigma_s,
        _ => 0.0,
    };
    let max_var = observations
        .iter()
        .map(|(_, tr, _)| tr.variance)
        .fold(0.0_f64, f64::max);
    let floor = (max_var * 1e-12).max(1e-300);
    let weights: Vec<_> = observations
        .iter()
        .map(|(_, tr, _)| 1.0 / tr.variance.max(floor))
        .collect();
    let y: Vec<_> = observations
        .iter()
        .zip(&weights)
        .map(|((tau, tr, _), w)| {
            w * f64::mul_add(
                known.powi(2),
                -Component::WhitePhase.kernel(*tau),
                tr.variance,
            )
        })
        .collect();
    let columns: Vec<Vec<_>> = components
        .iter()
        .map(|c| {
            observations
                .iter()
                .zip(&weights)
                .map(|((tau, _, _), w)| w * c.kernel(*tau))
                .collect()
        })
        .collect();
    let (vars, converged, iterations, max_cos) = if max_var == 0.0 && known == 0.0 {
        (vec![0.0; components.len()], true, 0, 0.0)
    } else {
        // Rescale columns before the normalizer to avoid overflow in dot
        // products for very small measured phase errors.
        let scale = weights.iter().copied().fold(0.0_f64, f64::max);
        let scaled: Vec<Vec<_>> = columns
            .iter()
            .map(|c| c.iter().map(|v| v / scale).collect())
            .collect();
        let (x, converged, iterations, max_cos) = nnls(&scaled, &y)?;
        (
            x.into_iter().map(|v| v / scale).collect(),
            converged,
            iterations,
            max_cos,
        )
    };
    let mut fitted: Vec<_> = components
        .into_iter()
        .zip(vars)
        .map(|(component, v)| FitComponent {
            component,
            amplitude: v.sqrt(),
            fitted: true,
        })
        .collect();
    if matches!(opt.phase_noise, PhaseNoise::Known { .. }) {
        fitted.insert(
            0,
            FitComponent {
                component: Component::WhitePhase,
                amplitude: known,
                fitted: false,
            },
        );
    }
    Ok(ComponentFit {
        fitted,
        floor,
        converged,
        iterations,
        max_cos,
    })
}

/// Fit only the chronological training segment and evaluate a separate
/// held-out segment without changing coefficients. All lags must have the
/// requested count of non-overlapping complete intervals.
///
/// # Errors
/// Invalid options, inadequate complete data, or nonfinite fit.
pub fn identify(samples: &[Option<f64>], opt: Options) -> Result<Report, String> {
    opt.validate()?;
    if samples.len() > 10_000_001 || samples.iter().flatten().any(|v| !v.is_finite()) {
        return Err("invalid phase samples".into());
    }
    let cut =
        grid_index(opt.training_duration_s, opt.sample_period_s).ok_or("invalid training cut")?;
    if cut == 0 || cut >= samples.len() {
        return Err("training and held-out phase records must both be present".into());
    }
    let (training, heldout) = samples.split_at(cut);
    let dt = opt.sample_period_s;
    let aging = if opt.remove_linear_frequency_drift {
        drift(training, dt).ok_or("insufficient training data to estimate frequency drift")?
    } else {
        0.0
    };
    let ta = arcs(training);
    let ha = arcs(heldout);
    let mut observations = Vec::new();
    for &tau in &opt.taus_s {
        let m = grid_index(tau, dt).ok_or("invalid Allan lag")?;
        let tr = allan(&ta, dt, m, aging);
        let he = allan(&ha, dt, m, aging);
        if tr.disjoint < opt.min_disjoint_intervals
            || he.disjoint < opt.min_disjoint_intervals
            || !tr.variance.is_finite()
            || !he.variance.is_finite()
        {
            return Err(format!(
                "insufficient complete independent-length intervals or nonfinite Allan variance at tau={tau} s: training {}, heldout {}",
                tr.disjoint, he.disjoint
            ));
        }
        observations.push((tau, tr, he));
    }
    let ComponentFit {
        fitted,
        floor,
        converged,
        iterations,
        max_cos,
    } = fit_components(&opt, &observations)?;
    let mut points = Vec::new();
    let mut et = 0.0;
    let mut eh = 0.0;
    let heldout_floor = (observations
        .iter()
        .map(|(_, _, he)| he.variance)
        .fold(0.0_f64, f64::max)
        * 1e-12)
        .max(1e-300);
    for (tau, tr, he) in observations {
        let v = fitted
            .iter()
            .map(|c| c.amplitude.powi(2) * c.component.kernel(tau))
            .sum::<f64>();
        et += ((v - tr.variance) / tr.variance.max(floor)).powi(2);
        eh += ((v - he.variance) / he.variance.max(heldout_floor)).powi(2);
        points.push(Point {
            tau_s: tau,
            training_adev: tr.variance.sqrt(),
            heldout_adev: he.variance.sqrt(),
            predicted_adev: v.sqrt(),
            training_terms: tr.terms,
            heldout_terms: he.terms,
            training_disjoint_intervals: tr.disjoint,
            heldout_disjoint_intervals: he.disjoint,
        });
    }
    let n = count_f64(points.len());
    if !et.is_finite() || !eh.is_finite() {
        return Err("nonfinite fit comparison".into());
    }
    Ok(Report{options:opt,training_samples:training.len(),heldout_samples:heldout.len(),
        training_valid_samples:training.iter().flatten().count(),heldout_valid_samples:heldout.iter().flatten().count(),
        removed_training_frequency_drift_per_s:aging,components:fitted,points,
        training_relative_variance_rms:(et/n).sqrt(),heldout_relative_variance_rms:(eh/n).sqrt(),
        maximum_kernel_cosine:max_cos,iterations,converged,
        assumptions:vec![
            "Phase samples are seconds of error relative to a stated reference. Any reference noise or environmental effects in the record can be attributed to the fitted model; this is not automatically intrinsic oscillator noise.".into(),
            "Exact continuous-time Allan variance kernels for independent white phase observation noise, white FM, Brownian FM and stationary OU FM. Fit uses relative variance residuals equally weighted by lag. Overlapping Allan estimates are correlated; disjoint counts are coverage diagnostics, not statistical confidence intervals.".into(),
            "Chronological training only; held-out phase records are not used in fitting or drift removal. Missing samples break continuous arcs. Optional training frequency drift removal can absorb random-walk or environmental trends, not necessarily deterministic aging.".into(),
            "High kernel cosine or comparable fit errors can indicate non-identifiability. Model extrapolation beyond observed lags is not qualified. White phase measurement noise and removed drift are reported, not automatically injected as oscillator frequency noise.".into(),
        ]})
}

/// Populate only the oscillator's stochastic FM terms. Preserve the plant,
/// controller, deterministic aging and observation noise configuration.
///
/// # Errors
/// Unconverged fit or invalid resulting scenario.
pub fn apply(mut cfg: Scenario, report: &Report) -> Result<Scenario, String> {
    if !report.converged {
        return Err("oscillator fit has not converged".into());
    }
    let o = &mut cfg.oscillator;
    o.flicker_tau_s.clear();
    o.flicker_relative_amplitudes.clear();
    let mut amps = Vec::new();
    for c in &report.components {
        match c.component {
            Component::WhitePhase => {}
            Component::WhiteFm => o.white_fm_1s = c.amplitude,
            Component::RandomWalkFm => o.rw_fm = c.amplitude,
            Component::OuFm { correlation_s } => {
                o.flicker_tau_s.push(correlation_s);
                amps.push(c.amplitude);
            }
        }
    }
    let scale = amps.iter().copied().fold(0.0_f64, f64::max);
    o.flicker_fm_per_pole = scale;
    o.flicker_relative_amplitudes = amps
        .into_iter()
        .map(|a| if scale > 0.0 { a / scale } else { 0.0 })
        .collect();
    cfg.validate()?;
    Ok(cfg)
}
