//! Measurement-epoch Kalman filter for free phase, Brownian frequency and
//! independent stationary OU frequency modes. The interval-rate observation
//! is jointly distributed with the endpoint, not a second instantaneous
//! frequency measurement.
use crate::{config::Controller, noise::ou_coefficients};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OuPrior {
    pub correlation_s: f64,
    pub sigma: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn multiply(p: &[f64], v: &[f64]) -> Vec<f64> {
    p.chunks_exact(v.len()).map(|r| dot(r, v)).collect()
}

struct Transition {
    phase: Vec<f64>,
    decay: Vec<f64>,
    /// Process covariance of endpoint phase with every endpoint component.
    phase_noise: Vec<f64>,
    /// Independent frequency-state process variances.
    variance: Vec<f64>,
}
impl Transition {
    fn new(cfg: &Controller, dt: f64) -> Self {
        let n = 2 + cfg.kalman_ou_modes.len();
        let q = cfg.kalman_frequency_rw.powi(2);
        let w = cfg.kalman_phase_white_fm.powi(2);
        let mut t = Self {
            phase: vec![0.0; n],
            decay: vec![1.0; n],
            phase_noise: vec![0.0; n],
            variance: vec![0.0; n],
        };
        t.phase[0] = 1.0;
        t.phase[1] = dt;
        t.phase_noise[0] = q * dt.powi(3) / 3.0 + w * dt;
        t.phase_noise[1] = q * dt.powi(2) / 2.0;
        t.variance[1] = q * dt;
        for (i, p) in cfg.kalman_ou_modes.iter().enumerate() {
            let j = i + 2;
            let c = ou_coefficients(dt, p.correlation_s);
            let sigma2 = p.sigma.powi(2);
            t.phase[j] = dt * c.mean_gain;
            t.decay[j] = c.endpoint_gain;
            t.phase_noise[0] += sigma2 * dt.powi(2) * (c.correlated.powi(2) + c.bridge.powi(2));
            t.phase_noise[j] = sigma2 * dt * c.correlated * c.endpoint_std;
            t.variance[j] = sigma2 * c.endpoint_std.powi(2);
        }
        t
    }
}
pub(crate) struct Filter<'a> {
    cfg: &'a Controller,
    mean: Vec<f64>,
    covariance: Vec<f64>,
    pub(crate) time_s: f64,
}
impl<'a> Filter<'a> {
    pub(crate) fn new(cfg: &'a Controller) -> Self {
        let n = 2 + cfg.kalman_ou_modes.len();
        let mut covariance = vec![0.0; n * n];
        covariance[0] = cfg.kalman_initial_phase_sigma_s.powi(2);
        covariance[n + 1] = cfg.kalman_initial_frequency_sigma.powi(2);
        for (i, p) in cfg.kalman_ou_modes.iter().enumerate() {
            let j = i + 2;
            covariance[j * n + j] = p.sigma.powi(2);
        }
        Self {
            cfg,
            mean: vec![0.0; n],
            covariance,
            time_s: 0.0,
        }
    }

    fn advance(&mut self, t: &Transition, time_s: f64) {
        let n = self.mean.len();
        let p_phase = multiply(&self.covariance, &t.phase);
        self.mean[0] = dot(&t.phase, &self.mean);
        for (x, a) in self.mean[1..].iter_mut().zip(&t.decay[1..]) {
            *x *= a;
        }
        for i in 1..n {
            for j in i..n {
                let p = self.covariance[i * n + j] * t.decay[i] * t.decay[j]
                    + if i == j { t.variance[i] } else { 0.0 };
                self.covariance[i * n + j] = p;
                self.covariance[j * n + i] = p;
            }
        }
        self.covariance[0] = dot(&t.phase, &p_phase) + t.phase_noise[0];
        for i in 1..n {
            let p = p_phase[i] * t.decay[i] + t.phase_noise[i];
            self.covariance[i] = p;
            self.covariance[i * n] = p;
        }
        self.time_s = time_s;
    }
    fn propagate(&mut self, time_s: f64) {
        if time_s > self.time_s {
            let t = Transition::new(self.cfg, time_s - self.time_s);
            self.advance(&t, time_s);
        }
    }

    /// Condition on free phase and optionally mean frequency over the
    /// preceding nonoverlapping measurement interval.
    pub(crate) fn condition(
        &mut self,
        end: f64,
        start: f64,
        phase: f64,
        phase_variance: f64,
        rate: Option<(f64, f64)>,
    ) {
        let n = self.mean.len();
        if let Some((rate, rate_variance)) =
            rate.filter(|_| start >= self.time_s - 1e-7 * (end - start) && end > start)
        {
            self.propagate(start.max(self.time_s));
            let dt = end - self.time_s;
            if dt > 0.0 {
                let t = Transition::new(self.cfg, dt);
                let mut h: Vec<_> = t.phase.iter().map(|b| b / dt).collect();
                h[0] = 0.0;
                let rate_mean = dot(&h, &self.mean);
                let p_h = multiply(&self.covariance, &h);
                // The rate process noise is precisely the integrated
                // phase process noise divided by interval duration.
                let rate_var = dot(&h, &p_h) + t.phase_noise[0] / dt.powi(2);
                let mut cross = vec![0.0; n];
                cross[0] = dot(&t.phase, &p_h) + t.phase_noise[0] / dt;
                for i in 1..n {
                    cross[i] = t.decay[i] * p_h[i] + t.phase_noise[i] / dt;
                }
                self.advance(&t, end);
                let m = n + 1;
                let mut joint = vec![0.0; m * m];
                let mut means = self.mean.clone();
                means.push(rate_mean);
                for i in 0..n {
                    joint[i * m..i * m + n].copy_from_slice(&self.covariance[i * n..(i + 1) * n]);
                    joint[i * m + n] = cross[i];
                    joint[n * m + i] = cross[i];
                }
                joint[n * m + n] = rate_var;
                update(&mut means, &mut joint, 0, phase, phase_variance);
                update(&mut means, &mut joint, n, rate, rate_variance);
                self.mean.copy_from_slice(&means[..n]);
                for i in 0..n {
                    self.covariance[i * n..(i + 1) * n].copy_from_slice(&joint[i * m..i * m + n]);
                }
                return;
            }
        }
        self.propagate(end);
        update(
            &mut self.mean,
            &mut self.covariance,
            0,
            phase,
            phase_variance,
        );
    }

    /// Predict phase at arrival and average free frequency during the
    /// next held-command interval. Fast OU modes are not blindly
    /// extrapolated as persistent frequency offsets.
    pub(crate) fn predict_command(&self, now: f64, horizon: f64) -> (f64, f64) {
        let dt = (now - self.time_s).max(0.0);
        let mut phase = self.mean[0] + dt * self.mean[1];
        let mut average = self.mean[1];
        for (i, p) in self.cfg.kalman_ou_modes.iter().enumerate() {
            let x = self.mean[i + 2];
            let delay = ou_coefficients(dt, p.correlation_s);
            let future = ou_coefficients(horizon, p.correlation_s);
            phase += dt * delay.mean_gain * x;
            average += delay.endpoint_gain * future.mean_gain * x;
        }
        (phase, average)
    }
}

/// Scalar observation Joseph covariance update in O(n²). Use the exact
/// residual factor r/(p+r) on the observed coordinate to avoid subtracting
/// a gain rounded to one when the measurement variance is very small.
fn update(mean: &mut [f64], covariance: &mut [f64], idx: usize, value: f64, variance: f64) {
    let n = mean.len();
    let denom = covariance[idx * n + idx] + variance;
    if denom <= 0.0 || !denom.is_finite() {
        return;
    }
    let innovation = value - mean[idx];
    let row = covariance[idx * n..(idx + 1) * n].to_vec();
    let k: Vec<_> = row.iter().map(|v| v / denom).collect();
    for (x, gain) in mean.iter_mut().zip(&k) {
        *x += gain * innovation;
    }
    let factor = variance / denom;
    let mut left = covariance.to_vec();
    for i in 0..n {
        for j in 0..n {
            left[i * n + j] = if i == idx {
                factor * row[j]
            } else {
                covariance[i * n + j] - k[i] * row[j]
            };
        }
    }
    for i in 0..n {
        for j in i..n {
            let a = if j == idx {
                factor * left[i * n + j]
            } else {
                left[i * n + j] - left[i * n + idx] * k[j]
            };
            let b = if i == idx {
                factor * left[j * n + i]
            } else {
                left[j * n + i] - left[j * n + idx] * k[i]
            };
            let p = 0.5 * (a + b) + k[i] * variance * k[j];
            covariance[i * n + j] = p;
            covariance[j * n + i] = p;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Filter, OuPrior};
    use crate::config::Controller;

    #[test]
    fn stationary_ou_rate_conditioning_predicts_analytic_future_interval() {
        // With a known zero baseline, an exact interval-average observation
        // determines a Gaussian conditional forecast. Independently integrate
        // the stationary covariance exp(-|t-s|/tau) over the two intervals.
        let tau = 50.0_f64;
        let dt = 10.0_f64;
        let delay = 20.0_f64;
        let horizon = 15.0_f64;
        let observed = 2e-10;
        let cfg = Controller {
            kalman_frequency_rw: 0.0,
            kalman_phase_white_fm: 0.0,
            kalman_initial_frequency_sigma: 0.0,
            kalman_initial_phase_sigma_s: 0.0,
            kalman_ou_modes: vec![OuPrior {
                correlation_s: tau,
                sigma: 2e-10,
            }],
            ..Controller::default()
        };
        let mut filter = Filter::new(&cfg);
        filter.condition(dt, 0.0, observed * dt, 1.0, Some((observed, 1e-36)));
        let r = dt / tau;
        let u = horizon / tau;
        let observed_variance = 2.0 * (r - 1.0 + (-r).exp()) / (r * r);
        let future_covariance =
            (-delay / tau).exp() * (1.0 - (-r).exp()) / r * (1.0 - (-u).exp()) / u;
        let expected = observed * future_covariance / observed_variance;
        let (_, forecast) = filter.predict_command(dt + delay, horizon);
        assert!(
            (forecast / expected - 1.0).abs() < 1e-10,
            "{forecast:e} versus {expected:e}"
        );
        let (_, later) = filter.predict_command(dt + delay + tau, horizon);
        assert!((later / forecast - (-1.0_f64).exp()).abs() < 1e-10);
    }
}
