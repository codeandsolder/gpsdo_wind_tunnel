//! Identify a realizable oscillator noise model.
//!
//! Uniformly sampled phase observations determine the noise parameters. Exact continuous-time Allan variance kernels correspond to
//! the interval-integrated processes used by the simulator.
use crate::config::{Controller, MAX_CONTROLLER_OU_MODES, Oscillator, OuPrior, Scenario};
use crate::numeric::{Bivariate, Moments as ScalarMoments, SquareSum, count_f64, positive_product};
use crate::numeric_csv::{NumericCsv, number, optional_number};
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

/// Destination of the identified FM process amplitudes. Reference
/// phase noise and removed drift are reported, never applied implicitly.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Application {
    PlantOnly,
    ControllerPriorOnly,
    PlantAndControllerPrior,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub provenance: String,
    pub application: Application,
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
        self.root_kernel(tau).powi(2)
    }

    /// Allan deviation per unit process amplitude, including cases where
    /// the variance kernel itself is outside floating-point range.
    fn root_kernel(&self, tau: f64) -> f64 {
        match self {
            Self::WhitePhase => 3.0_f64.sqrt() / tau,
            Self::WhiteFm => 1.0 / tau.sqrt(),
            Self::RandomWalkFm => tau.sqrt() / 3.0_f64.sqrt(),
            Self::OuFm { correlation_s } => {
                let r = tau / correlation_s;
                if r < 0.01 {
                    let polynomial = r.mul_add(
                        r.mul_add(r.mul_add(-1.0 / 12.0 + r * 31.0 / 1260.0, 7.0 / 30.0), -0.5),
                        2.0 / 3.0,
                    );
                    (tau.sqrt() / correlation_s.sqrt()) * polynomial.sqrt()
                } else {
                    let a = -(-r).exp_m1();
                    (correlation_s.sqrt() / tau.sqrt()) * (2.0 - (a * (2.0 + a)) / r).sqrt()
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
            || self.ou_tau_s.len() > MAX_CONTROLLER_OU_MODES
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
    let mut csv = NumericCsv::new(reader)?;
    let columns = [csv.column("time_s")?, csv.column(&opt.phase_column)?];
    let mut origin = None;
    let mut samples = Vec::new();
    while let Some([time, phase]) = csv.next(columns)? {
        let time = number(time, "time_s")?;
        let first = *origin.get_or_insert(time);
        let index = grid_index(time - first, opt.sample_period_s)
            .ok_or("phase timestamp off grid or record exceeds limit")?;
        if index < samples.len() {
            return Err("unordered or duplicate phase timestamps".into());
        }
        samples.resize(index, None);
        samples.push(optional_number(phase, &opt.phase_column)?);
    }
    Ok(samples)
}

fn drift(samples: &[Option<f64>], dt: f64) -> Result<f64, String> {
    let mut m = Bivariate::default();
    for (i, p) in samples.windows(2).enumerate() {
        if let [Some(a), Some(b)] = p {
            let difference = b - a;
            let frequency = if difference.is_finite() {
                difference / dt
            } else {
                b / dt - a / dt
            };
            m.add([(count_f64(i) + 0.5) * dt, frequency])?;
        }
    }
    m.slope()
        .ok_or_else(|| "insufficient or unrepresentable training frequency drift".into())
}
#[derive(Debug, Clone, Copy)]
struct Allan {
    deviation: f64,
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
fn allan(arcs: &[&[Option<f64>]], dt: f64, lag: usize, aging: f64) -> Result<Allan, String> {
    let tau = dt * count_f64(lag);
    let mut disjoint = 0;
    let mut stats = ScalarMoments::default();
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
            let difference = crate::metrics::allan_difference(first, middle, last, tau);
            stats.add(aging.mul_add(-tau, difference) * std::f64::consts::FRAC_1_SQRT_2)?;
        }
    }
    Ok(Allan {
        deviation: stats.rms().unwrap_or(0.0),
        terms: stats.n,
        disjoint,
    })
}
struct ComponentFit {
    fitted: Vec<FitComponent>,
    scale: f64,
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
    let AmplitudeFit {
        amplitudes,
        scale,
        converged,
        iterations,
        max_cos,
    } = fit_amplitudes(&components, known, observations)?;
    let mut fitted: Vec<_> = components
        .into_iter()
        .zip(amplitudes)
        .map(|(component, amplitude)| FitComponent {
            component,
            amplitude,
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
        scale,
        converged,
        iterations,
        max_cos,
    })
}

struct AmplitudeFit {
    amplitudes: Vec<f64>,
    scale: f64,
    converged: bool,
    iterations: usize,
    max_cos: f64,
}

fn fit_amplitudes(
    components: &[Component],
    known: f64,
    observations: &[(f64, Allan, Allan)],
) -> Result<AmplitudeFit, String> {
    let peak = observations
        .iter()
        .map(|(_, tr, _)| tr.deviation)
        .fold(0.0_f64, f64::max);
    let known_peak = observations
        .iter()
        .map(|(tau, _, _)| {
            if known == 0.0 {
                0.0
            } else {
                known * Component::WhitePhase.root_kernel(*tau)
            }
        })
        .fold(0.0_f64, f64::max);
    let scale = if peak == 0.0 { known_peak } else { peak };
    let roots: Vec<Vec<f64>> = components
        .iter()
        .map(|c| {
            observations
                .iter()
                .map(|(tau, _, _)| c.root_kernel(*tau))
                .collect()
        })
        .collect();
    let maxima: Vec<_> = roots
        .iter()
        .map(|r| r.iter().copied().fold(0.0_f64, f64::max))
        .collect();
    if maxima.iter().any(|v| !v.is_finite() || *v <= 0.0) || !scale.is_finite() {
        return Err("unresolved Allan deviation kernel".into());
    }
    let (amplitudes, converged, iterations, max_cos) = if scale == 0.0 {
        (vec![0.0; components.len()], true, 0, 0.0)
    } else {
        // Relative variance weights, expressed as amplitude ratios so
        // physical variance never has to be representable.
        let denominators: Vec<_> = observations
            .iter()
            .map(|(_, tr, _)| (tr.deviation / scale).max(1e-6))
            .collect();
        let y: Vec<_> = observations
            .iter()
            .zip(&denominators)
            .map(|((tau, tr, _), &d)| {
                let measured = (tr.deviation / scale) / d;
                let known =
                    positive_product([known, Component::WhitePhase.root_kernel(*tau)], [scale, d]);
                [known.mul_add(-known, measured.powi(2))]
            })
            .collect();
        let columns: Vec<Vec<_>> = roots
            .iter()
            .zip(&maxima)
            .map(|(r, &max)| {
                r.iter()
                    .zip(&denominators)
                    .map(|(&root, &d)| ((root / max) / d).powi(2))
                    .collect()
            })
            .collect();
        let fit = crate::projected::solve(&columns, &y, |[v]| [v.max(0.0)], 100_000)?;
        let amplitudes = fit
            .values
            .into_iter()
            .zip(&maxima)
            .map(|([v], &max)| positive_product([v.sqrt(), scale], [max]))
            .collect::<Vec<_>>();
        (amplitudes, fit.converged, fit.iterations, fit.max_cosine)
    };
    if amplitudes.iter().any(|a| !a.is_finite()) {
        return Err("nonfinite fitted oscillator amplitude".into());
    }
    Ok(AmplitudeFit {
        amplitudes,
        scale,
        converged,
        iterations,
        max_cos,
    })
}

fn relative_variance_error(prediction: f64, observed: f64, scale: f64) -> Result<f64, String> {
    if !prediction.is_finite() {
        return Err("nonfinite predicted Allan deviation".into());
    }
    if scale == 0.0 {
        return if prediction == 0.0 && observed == 0.0 {
            Ok(0.0)
        } else {
            Err("nonzero noise on zero reference scale".into())
        };
    }
    let d = (observed / scale).max(1e-6);
    let p = (prediction / scale) / d;
    let o = (observed / scale) / d;
    Ok((p - o) * (p + o))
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
        drift(training, dt)?
    } else {
        0.0
    };
    let ta = arcs(training);
    let ha = arcs(heldout);
    let mut observations = Vec::new();
    for &tau in &opt.taus_s {
        let m = grid_index(tau, dt).ok_or("invalid Allan lag")?;
        let tr = allan(&ta, dt, m, aging)?;
        let he = allan(&ha, dt, m, aging)?;
        if tr.disjoint < opt.min_disjoint_intervals
            || he.disjoint < opt.min_disjoint_intervals
            || !tr.deviation.is_finite()
            || !he.deviation.is_finite()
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
        scale,
        converged,
        iterations,
        max_cos,
    } = fit_components(&opt, &observations)?;
    let mut points = Vec::with_capacity(observations.len());
    let mut et = ScalarMoments::default();
    let mut eh = ScalarMoments::default();
    let heldout_peak = observations
        .iter()
        .map(|(_, _, he)| he.deviation)
        .fold(0.0_f64, f64::max);
    let heldout_scale = if heldout_peak == 0.0 {
        scale
    } else {
        heldout_peak
    };
    for (tau, tr, he) in observations {
        let mut sum = SquareSum::default();
        for c in &fitted {
            if c.amplitude > 0.0 {
                sum.add(c.amplitude * c.component.root_kernel(tau));
            }
        }
        let prediction = sum.norm();
        et.add(relative_variance_error(prediction, tr.deviation, scale)?)?;
        eh.add(relative_variance_error(
            prediction,
            he.deviation,
            heldout_scale,
        )?)?;
        points.push(Point {
            tau_s: tau,
            training_adev: tr.deviation,
            heldout_adev: he.deviation,
            predicted_adev: prediction,
            training_terms: tr.terms,
            heldout_terms: he.terms,
            training_disjoint_intervals: tr.disjoint,
            heldout_disjoint_intervals: he.disjoint,
        });
    }
    Ok(Report{options:opt,training_samples:training.len(),heldout_samples:heldout.len(),
        training_valid_samples:training.iter().flatten().count(),heldout_valid_samples:heldout.iter().flatten().count(),
        removed_training_frequency_drift_per_s:aging,components:fitted,points,
        training_relative_variance_rms:et.rms().ok_or("missing training residuals")?,heldout_relative_variance_rms:eh.rms().ok_or("missing heldout residuals")?,
        maximum_kernel_cosine:max_cos,iterations,converged,
        assumptions:vec![
            "Phase samples are seconds of error relative to a stated reference. Any reference noise or environmental effects in the record can be attributed to the fitted model; this is not automatically intrinsic oscillator noise.".into(),
            "Exact continuous-time Allan variance kernels for independent white phase observation noise, white FM, Brownian FM and stationary OU FM. Fit uses relative variance residuals equally weighted by lag, with a variance floor relative to the largest observed training variance (1e-12 of that variance). Overlapping Allan estimates are correlated; disjoint counts are coverage diagnostics, not statistical confidence intervals.".into(),
            "Chronological training only; held-out phase records are not used in fitting or drift removal. Missing samples break continuous arcs. Optional training frequency drift removal can absorb random-walk or environmental trends, not necessarily deterministic aging.".into(),
            "High kernel cosine or comparable fit errors can indicate non-identifiability. Model extrapolation beyond observed lags is not qualified. White phase measurement noise and removed drift are reported, not automatically injected as oscillator frequency noise.".into(),
        ]})
}

/// Common identified process model. Both destinations consume the same
/// amplitudes; the plant retains its relative-weight representation.
struct FittedFm {
    white: f64,
    random_walk: f64,
    modes: Vec<OuPrior>,
}

impl FittedFm {
    fn from_report(report: &Report) -> Result<Self, String> {
        report.options.validate()?;
        if !report.converged {
            return Err("oscillator fit has not converged".into());
        }
        let mut white = None;
        let mut random_walk = None;
        let mut modes = Vec::new();
        for c in &report.components {
            if !c.amplitude.is_finite() || c.amplitude < 0.0 {
                return Err("invalid fitted oscillator amplitude".into());
            }
            match c.component {
                Component::WhitePhase => {}
                Component::WhiteFm => {
                    if white.replace(c.amplitude).is_some() {
                        return Err("duplicate fitted white FM".into());
                    }
                }
                Component::RandomWalkFm => {
                    if random_walk.replace(c.amplitude).is_some() {
                        return Err("duplicate fitted random-walk FM".into());
                    }
                }
                Component::OuFm { correlation_s } => {
                    modes.push(OuPrior {
                        correlation_s,
                        sigma: c.amplitude,
                    });
                }
            }
        }
        if modes.len() != report.options.ou_tau_s.len()
            || modes
                .iter()
                .zip(&report.options.ou_tau_s)
                .any(|(mode, tau)| mode.correlation_s.to_bits() != tau.to_bits())
        {
            return Err("fitted OU modes do not match the identification grid".into());
        }
        Ok(Self {
            white: white.ok_or("missing fitted white FM")?,
            random_walk: random_walk.ok_or("missing fitted random-walk FM")?,
            modes,
        })
    }

    fn apply_plant(&self, oscillator: &mut Oscillator) {
        oscillator.white_fm_1s = self.white;
        oscillator.rw_fm = self.random_walk;
        oscillator.flicker_tau_s = self.modes.iter().map(|p| p.correlation_s).collect();
        let scale = self.modes.iter().map(|p| p.sigma).fold(0.0_f64, f64::max);
        oscillator.flicker_fm_per_pole = scale;
        oscillator.flicker_relative_amplitudes = self
            .modes
            .iter()
            .map(|p| if scale > 0.0 { p.sigma / scale } else { 0.0 })
            .collect();
    }

    fn apply_controller(&self, controller: &mut Controller) {
        controller.kalman_phase_white_fm = self.white;
        controller.kalman_frequency_rw = self.random_walk;
        controller.kalman_ou_modes = self
            .modes
            .iter()
            .copied()
            .filter(|p| p.sigma > 0.0)
            .collect();
    }
}

/// Apply identified FM to the explicitly selected destination. Preserve
/// deterministic aging, measurement noise and all other configuration.
/// # Errors
/// Unconverged or invalid fit, or invalid resulting scenario.
pub fn apply(mut cfg: Scenario, report: &Report) -> Result<Scenario, String> {
    let model = FittedFm::from_report(report)?;
    match report.options.application {
        Application::PlantOnly => model.apply_plant(&mut cfg.oscillator),
        Application::ControllerPriorOnly => model.apply_controller(&mut cfg.controller),
        Application::PlantAndControllerPrior => {
            model.apply_plant(&mut cfg.oscillator);
            model.apply_controller(&mut cfg.controller);
        }
    }
    cfg.validate()?;
    Ok(cfg)
}
