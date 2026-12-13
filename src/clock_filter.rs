//! Measurement-epoch clock estimation. A single filter covers the
//! uncolored and stationary colored-frequency models. Interval-average
//! rate observations share the endpoint's integrated process noise.
use crate::{config::Controller, noise::IntegratedOuStep, numeric::positive_product};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (&a, &b)| a.mul_add(b, sum))
}

fn integral_gain(dt: f64, tau: f64, step: IntegratedOuStep) -> f64 {
    if dt <= tau {
        dt * step.mean_gain
    } else {
        tau * (1.0 - step.endpoint_gain)
    }
}

/// Process noise represented by its joint endpoint and interval-mean
/// innovation amplitudes, before multiplying by the process sigma.
struct Innovation {
    endpoint: f64,
    correlated: f64,
    bridge: f64,
    sigma: f64,
}

impl Innovation {
    fn variance(&self, coeff: f64) -> f64 {
        positive_product([self.sigma, self.sigma, coeff, coeff], [])
    }

    fn mean_covariance(&self, factors: [f64; 2]) -> f64 {
        [self.correlated, self.bridge]
            .into_iter()
            .map(|coeff| {
                positive_product(
                    [self.sigma, self.sigma, coeff, coeff, factors[0], factors[1]],
                    [],
                )
            })
            .sum()
    }

    fn endpoint_cross(&self, factor: f64) -> f64 {
        positive_product(
            [
                self.sigma,
                self.sigma,
                self.endpoint,
                self.correlated,
                factor,
            ],
            [],
        )
    }
}

struct Transition {
    prepared_interval: Option<u64>,
    phase: Vec<f64>,
    rate: Vec<f64>,
    decay: Vec<f64>,
    phase_cross: Vec<f64>,
    rate_cross: Vec<f64>,
    variance: Vec<f64>,
    phase_rate: f64,
    rate_variance: f64,
}

impl Transition {
    fn new(n: usize) -> Self {
        Self {
            prepared_interval: None,
            phase: vec![0.0; n],
            rate: vec![0.0; n],
            decay: vec![1.0; n],
            phase_cross: vec![0.0; n],
            rate_cross: vec![0.0; n],
            variance: vec![0.0; n],
            phase_rate: 0.0,
            rate_variance: 0.0,
        }
    }

    fn prepare(&mut self, cfg: &Controller, dt: f64) {
        // A filter's priors never change. Reuse the exact transition
        // whenever the measurement interval is unchanged; gaps and
        // fractional-grid rounding use their actual elapsed time.
        if self.prepared_interval == Some(dt.to_bits()) {
            return;
        }
        self.prepared_interval = Some(dt.to_bits());
        self.phase[0] = 1.0;
        self.phase[1] = dt;
        self.rate[1] = 1.0;
        self.phase_cross[0] = 0.0;
        self.phase_rate = 0.0;
        self.rate_variance = 0.0;

        let root = dt.sqrt();
        let brownian = Innovation {
            endpoint: root,
            correlated: root * 0.5,
            bridge: root / 12.0_f64.sqrt(),
            sigma: cfg.kalman_frequency_rw,
        };
        self.add_frequency_noise(1, dt, &brownian);
        // White FM has no endpoint frequency state.
        let white = Innovation {
            endpoint: 0.0,
            correlated: 0.0,
            bridge: 1.0 / root,
            sigma: cfg.kalman_phase_white_fm,
        };
        self.add_phase_noise(dt, &white);
        for (i, prior) in cfg.kalman_ou_modes.iter().enumerate() {
            let j = i + 2;
            let step = IntegratedOuStep::new(dt, prior.correlation_s);
            self.phase[j] = integral_gain(dt, prior.correlation_s, step);
            self.rate[j] = step.mean_gain;
            self.decay[j] = step.endpoint_gain;
            self.add_frequency_noise(
                j,
                dt,
                &Innovation {
                    endpoint: step.endpoint_std,
                    correlated: step.correlated,
                    bridge: step.bridge,
                    sigma: prior.sigma,
                },
            );
        }
    }

    fn add_phase_noise(&mut self, dt: f64, innovation: &Innovation) {
        self.phase_cross[0] += innovation.mean_covariance([dt, dt]);
        self.phase_rate += innovation.mean_covariance([dt, 1.0]);
        self.rate_variance += innovation.mean_covariance([1.0, 1.0]);
    }

    fn add_frequency_noise(&mut self, index: usize, dt: f64, innovation: &Innovation) {
        self.add_phase_noise(dt, innovation);
        self.phase_cross[index] = innovation.endpoint_cross(dt);
        self.rate_cross[index] = innovation.endpoint_cross(1.0);
        self.variance[index] = innovation.variance(innovation.endpoint);
    }
}

// One extra slot is reserved for the interval-average rate observation.
// It is active only during joint conditioning. No state/covariance or
// transition allocation is needed in the measurement loop.
struct Posterior {
    n: usize,
    mean: Vec<f64>,
    covariance: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
}

impl Posterior {
    fn new(cfg: &Controller) -> Self {
        let n = 2 + cfg.kalman_ou_modes.len();
        let width = n + 1;
        let mut p = Self {
            n,
            mean: vec![0.0; width],
            covariance: vec![0.0; width * width],
            first: vec![0.0; width],
            second: vec![0.0; width],
        };
        p.set(0, 0, cfg.kalman_initial_phase_sigma_s.powi(2));
        p.set(1, 1, cfg.kalman_initial_frequency_sigma.powi(2));
        for (i, prior) in cfg.kalman_ou_modes.iter().enumerate() {
            p.set(i + 2, i + 2, prior.sigma.powi(2));
        }
        p
    }

    const fn width(&self) -> usize {
        self.n + 1
    }

    fn at(&self, i: usize, j: usize) -> f64 {
        self.covariance[i * self.width() + j]
    }

    fn set(&mut self, i: usize, j: usize, value: f64) {
        let width = self.width();
        self.covariance[i * width + j] = value;
        self.covariance[j * width + i] = value;
    }

    fn validate(&self, active: usize) -> Result<(), String> {
        if self.mean[..active].iter().any(|v| !v.is_finite())
            || (0..active)
                .any(|i| self.at(i, i) < 0.0 || (i..active).any(|j| !self.at(i, j).is_finite()))
        {
            Err("invalid Kalman state or covariance".into())
        } else {
            Ok(())
        }
    }

    fn advance(&mut self, t: &Transition, joint_rate: bool) -> Result<(), String> {
        let n = self.n;
        let width = self.width();
        for (i, row) in self.covariance.chunks_exact(width).take(n).enumerate() {
            self.first[i] = dot(&row[..n], &t.phase);
            if joint_rate {
                self.second[i] = dot(&row[..n], &t.rate);
            }
        }
        if joint_rate {
            // Rate projection uses the prior state, not the endpoint.
            self.mean[n] = dot(&t.rate, &self.mean[..n]);
            self.set(n, n, dot(&t.rate, &self.second[..n]) + t.rate_variance);
            self.set(0, n, dot(&t.phase, &self.second[..n]) + t.phase_rate);
            for i in 1..n {
                self.set(i, n, t.decay[i].mul_add(self.second[i], t.rate_cross[i]));
            }
        }
        self.mean[0] = dot(&t.phase, &self.mean[..n]);
        for (x, decay) in self.mean[1..n].iter_mut().zip(&t.decay[1..]) {
            *x *= decay;
        }
        for i in 1..n {
            for j in i..n {
                let prior = self.at(i, j);
                let noise = if i == j { t.variance[i] } else { 0.0 };
                self.set(i, j, (prior * t.decay[i]).mul_add(t.decay[j], noise));
            }
        }
        self.set(0, 0, dot(&t.phase, &self.first[..n]) + t.phase_cross[0]);
        for i in 1..n {
            self.set(0, i, self.first[i].mul_add(t.decay[i], t.phase_cross[i]));
        }
        self.validate(n + usize::from(joint_rate))
    }

    /// Scalar Joseph update. Copy the observed row and gains into existing
    /// scratch storage, then update the symmetric covariance in O(n²).
    /// The observed coordinate uses its exact residual factor, avoiding
    /// cancellation when the measurement gain rounds to one.
    fn condition(
        &mut self,
        active: usize,
        index: usize,
        value: f64,
        variance: f64,
    ) -> Result<(), String> {
        let prior = self.at(index, index);
        let denom = prior + variance;
        let innovation = value - self.mean[index];
        if denom <= 0.0
            || !denom.is_finite()
            || !variance.is_finite()
            || variance < 0.0
            || !innovation.is_finite()
        {
            return Err("invalid Kalman measurement innovation or covariance".into());
        }
        let width = self.width();
        self.first[..active]
            .copy_from_slice(&self.covariance[index * width..index * width + active]);
        for i in 0..active {
            self.second[i] = self.first[i] / denom;
            self.mean[i] = self.second[i].mul_add(innovation, self.mean[i]);
        }
        let factor = variance / denom;
        for i in 0..active {
            for j in i..active {
                let p = if i == index || j == index {
                    let other = if i == index { j } else { i };
                    if variance <= prior {
                        self.second[other] * variance
                    } else {
                        self.first[other] * factor
                    }
                } else {
                    self.joseph(i, j, prior, variance)
                };
                self.set(i, j, p);
            }
        }
        self.validate(active)
    }

    fn joseph(&self, i: usize, j: usize, prior: f64, variance: f64) -> f64 {
        let (ki, kj) = (self.second[i], self.second[j]);
        let (ri, rj) = (self.first[i], self.first[j]);
        let left = (-ki).mul_add(rj, self.at(i, j));
        let residual = (-ki).mul_add(prior, ri);
        // (I-KH) P (I-KH)^T + KRK^T. The final correction
        // uses the computed residual rather than subtracting two matrices.
        (ki.mul_add(variance, -residual)).mul_add(kj, left)
    }
}

pub struct Filter<'a> {
    cfg: &'a Controller,
    posterior: Posterior,
    transition: Transition,
    time_s: f64,
}

impl<'a> Filter<'a> {
    pub fn new(cfg: &'a Controller) -> Self {
        let posterior = Posterior::new(cfg);
        Self {
            transition: Transition::new(posterior.n),
            posterior,
            cfg,
            time_s: 0.0,
        }
    }

    pub const fn time_s(&self) -> f64 {
        self.time_s
    }

    fn propagate(&mut self, time_s: f64, joint_rate: bool) -> Result<(), String> {
        let dt = time_s - self.time_s;
        if !dt.is_finite() || dt < 0.0 || (joint_rate && dt == 0.0) {
            return Err("invalid Kalman propagation interval".into());
        }
        if dt > 0.0 {
            self.transition.prepare(self.cfg, dt);
            self.posterior.advance(&self.transition, joint_rate)?;
            self.time_s = time_s;
        }
        Ok(())
    }

    pub fn condition(
        &mut self,
        end: f64,
        start: f64,
        phase: f64,
        phase_variance: f64,
        rate: Option<(f64, f64)>,
    ) -> Result<(), String> {
        let n = self.posterior.n;
        // An overlapping rate interval has process correlations not
        // represented by the posterior. Use only its phase observation.
        if let Some((rate, variance)) = rate.filter(|_| {
            end > self.time_s
                && end > start
                && start >= 1e-7_f64.mul_add(-(end - start), self.time_s)
        }) {
            self.propagate(start.max(self.time_s), false)?;
            self.propagate(end, true)?;
            self.posterior.condition(n + 1, 0, phase, phase_variance)?;
            self.posterior.condition(n + 1, n, rate, variance)
        } else {
            self.propagate(end, false)?;
            self.posterior.condition(n, 0, phase, phase_variance)
        }
    }

    /// Predict free phase at arrival and average free frequency over the
    /// next held-command interval. The controller never sees plant truth.
    pub fn predict_command(&self, now: f64, horizon: f64) -> Result<(f64, f64), String> {
        let dt = now - self.time_s;
        if !dt.is_finite() || dt < 0.0 || !horizon.is_finite() || horizon <= 0.0 {
            return Err("invalid Kalman prediction interval".into());
        }
        let mean = &self.posterior.mean;
        let mut phase = dt.mul_add(mean[1], mean[0]);
        let mut average = mean[1];
        for (i, prior) in self.cfg.kalman_ou_modes.iter().enumerate() {
            let x = mean[i + 2];
            let delay = IntegratedOuStep::new(dt, prior.correlation_s);
            let future = IntegratedOuStep::new(horizon, prior.correlation_s);
            phase = integral_gain(dt, prior.correlation_s, delay).mul_add(x, phase);
            average = (delay.endpoint_gain * future.mean_gain).mul_add(x, average);
        }
        if phase.is_finite() && average.is_finite() {
            Ok((phase, average))
        } else {
            Err("nonfinite Kalman forecast".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Filter, Posterior};
    use crate::config::{Controller, OuPrior};

    // Independent stationary covariance integral for a mean over an
    // interval and an OU endpoint. The tested ratios are well away
    // from the cancellation region of the closed-form expression.
    fn stationary_rate(prior: OuPrior, dt: f64) -> (f64, f64) {
        let r = dt / prior.correlation_s;
        let a = -(-r).exp_m1();
        let sigma2 = prior.sigma.powi(2);
        (2.0 * sigma2 * (r - a) / r.powi(2), sigma2 * a / r)
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 2e-12 * expected.abs().max(1.0),
            "{actual:e} versus {expected:e}"
        );
    }

    #[test]
    fn joint_phase_and_interval_rate_predict_analytic_future_average() -> Result<(), String> {
        let modes = (0..32)
            .map(|i| OuPrior {
                correlation_s: f64::from(i).mul_add(0.5, 2.0),
                sigma: f64::from(i).mul_add(0.02, 0.3),
            })
            .collect::<Vec<_>>();
        for count in [0, 1, 2, modes.len()] {
            for use_rate in [false, true] {
                let cfg = Controller {
                    kalman_frequency_rw: 0.15,
                    kalman_phase_white_fm: 0.2,
                    kalman_initial_frequency_sigma: 0.4,
                    kalman_initial_phase_sigma_s: 0.5,
                    kalman_ou_modes: modes[..count].to_vec(),
                    ..Controller::default()
                };
                let (dt, delay, horizon) = (3.0_f64, 5.0_f64, 4.0_f64);
                let (phase_obs, rate_obs) = (0.7_f64, -0.3_f64);
                let (phase_noise, rate_noise) = (0.13_f64, 0.07_f64);
                let rw = cfg.kalman_frequency_rw.powi(2);
                let white = cfg.kalman_phase_white_fm.powi(2);
                let initial_freq = cfg.kalman_initial_frequency_sigma.powi(2);
                let mut rate_var = rw.mul_add(dt / 3.0, initial_freq) + white / dt;
                let baseline_cross = rw.mul_add(dt / 2.0, initial_freq);
                // Covariances of the predicted future mean and phase
                // increment with the observed interval's average.
                let mut future_cross = baseline_cross;
                let mut phase_increment_cross = delay * baseline_cross;
                for &prior in &cfg.kalman_ou_modes {
                    let (v, endpoint) = stationary_rate(prior, dt);
                    rate_var += v;
                    let a = (-delay / prior.correlation_s).exp();
                    let mean_gain =
                        -(-horizon / prior.correlation_s).exp_m1() * prior.correlation_s / horizon;
                    future_cross = (endpoint * a).mul_add(mean_gain, future_cross);
                    phase_increment_cross =
                        (endpoint * prior.correlation_s).mul_add(1.0 - a, phase_increment_cross);
                }
                let phase_var = dt
                    .powi(2)
                    .mul_add(rate_var, cfg.kalman_initial_phase_sigma_s.powi(2));
                let cross = dt * rate_var;
                let s00 = phase_var + phase_noise;
                let s11 = rate_var + rate_noise;
                // Solve the independent 2x2 observation system directly.
                let (alpha, beta) = if use_rate {
                    let det = s00.mul_add(s11, -cross.powi(2));
                    (
                        phase_obs.mul_add(s11, -rate_obs * cross) / det,
                        rate_obs.mul_add(s00, -phase_obs * cross) / det,
                    )
                } else {
                    (phase_obs / s00, 0.0)
                };
                let expected_phase = alpha.mul_add(
                    dt.mul_add(phase_increment_cross, phase_var),
                    beta * (cross + phase_increment_cross),
                );
                let expected_rate = alpha.mul_add(dt, beta) * future_cross;
                let mut filter = Filter::new(&cfg);
                filter.condition(
                    dt,
                    0.0,
                    phase_obs,
                    phase_noise,
                    use_rate.then_some((rate_obs, rate_noise)),
                )?;
                let (phase, rate) = filter.predict_command(dt + delay, horizon)?;
                assert_close(phase, expected_phase);
                assert_close(rate, expected_rate);
            }
        }
        Ok(())
    }

    #[test]
    fn almost_exact_observation_retains_nonzero_conditional_uncertainty() -> Result<(), String> {
        let cfg = Controller::default();
        let mut p = Posterior::new(&cfg);
        // Perfectly correlated prior: measuring phase also measures
        // frequency, but a tiny observation variance must survive.
        p.set(0, 0, 1.0);
        p.set(0, 1, 2.0);
        p.set(1, 1, 4.0);
        let variance = 1e-30;
        p.condition(2, 0, 3.0, variance)?;
        assert_close(p.mean[0], 3.0);
        assert_close(p.mean[1], 6.0);
        assert!((p.at(0, 0) / variance - 1.0).abs() < 1e-12);
        assert!((p.at(0, 1) / variance - 2.0).abs() < 1e-12);
        assert!((p.at(1, 1) / variance - 4.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn overlapping_rate_interval_is_not_treated_as_an_independent_measurement() -> Result<(), String>
    {
        let cfg = Controller::default();
        let mut phase_only = Filter::new(&cfg);
        let mut overlapping = Filter::new(&cfg);
        for f in [&mut phase_only, &mut overlapping] {
            f.condition(10.0, 0.0, 1e-8, 1e-18, Some((1e-9, 1e-20)))?;
        }
        phase_only.condition(15.0, 5.0, 2e-8, 1e-18, None)?;
        overlapping.condition(15.0, 5.0, 2e-8, 1e-18, Some((100.0, 1e-30)))?;
        let expected = phase_only.predict_command(18.0, 5.0)?;
        let actual = overlapping.predict_command(18.0, 5.0)?;
        assert_eq!(actual.0.to_bits(), expected.0.to_bits());
        assert_eq!(actual.1.to_bits(), expected.1.to_bits());
        assert!(overlapping.condition(14.0, 10.0, 0.0, 1e-18, None).is_err());
        Ok(())
    }
}
