//! Disciplined oscillator controller implementations. Only receiver observations
//! and the controller's own command enter the estimator; simulated truth is private.
use crate::config::{ControlMode, Controller};
use crate::rx::Fix;
use std::f64::consts::TAU;

pub trait Discipline {
    fn advance(&mut self, fix: Option<Fix>, time_s: f64, dt: f64) -> f64;
}

pub struct Loop<'a> {
    cfg: &'a Controller,
    limit: f64,
    command: f64,
    integral: f64,
    last_fix: Option<f64>,
    x: [f64; 2],
    p: [[f64; 2]; 2],
    /// Nominal actuator model; uses the commanded value, never truth.
    actuator_tau_s: f64,
    receiver_period_s: f64,
    actuator: f64,
}
impl<'a> Loop<'a> {
    pub fn new(
        cfg: &'a Controller,
        limit: f64,
        actuator_tau_s: f64,
        receiver_period_s: f64,
    ) -> Self {
        Self {
            cfg,
            limit,
            command: 0.0,
            integral: 0.0,
            last_fix: None,
            x: [0.0; 2],
            p: [
                [cfg.kalman_initial_phase_sigma_s.powi(2), 0.0],
                [0.0, cfg.kalman_initial_frequency_sigma.powi(2)],
            ],
            actuator_tau_s,
            receiver_period_s,
            actuator: 0.0,
        }
    }
    fn update(&mut self, idx: usize, value: f64, variance: f64) {
        let innovation = value - self.x[idx];
        let denom = self.p[idx][idx] + variance;
        if denom <= 0.0 {
            return;
        }
        let k = [self.p[0][idx] / denom, self.p[1][idx] / denom];
        for i in 0..2 {
            self.x[i] += k[i] * innovation;
        }
        // Joseph covariance update for scalar observation.
        let old = self.p;
        let m: [[f64; 2]; 2] = std::array::from_fn(|i| {
            std::array::from_fn(|j| f64::from(u8::from(i == j)) - if j == idx { k[i] } else { 0.0 })
        });
        self.p = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (0..2)
                    .map(|a| (0..2).map(|b| m[i][a] * old[a][b] * m[j][b]).sum::<f64>())
                    .sum::<f64>()
                    + k[i] * variance * k[j]
            })
        });
    }
}
impl Discipline for Loop<'_> {
    fn advance(&mut self, fix: Option<Fix>, time_s: f64, dt: f64) -> f64 {
        let omega = TAU / self.cfg.natural_period_s;
        if matches!(self.cfg.mode, ControlMode::FreeRunning) {
            return 0.0;
        }
        if matches!(self.cfg.mode, ControlMode::Kalman) {
            let decay = -(-dt / self.actuator_tau_s).exp_m1();
            let applied =
                self.command + (self.actuator - self.command) * self.actuator_tau_s / dt * decay;
            self.actuator += decay * (self.command - self.actuator);
            self.x[0] += dt * (self.x[1] + applied);
            let q = self.cfg.kalman_frequency_rw.powi(2);
            let p = self.p;
            self.p = [
                [
                    p[0][0]
                        + dt * (p[0][1] + p[1][0])
                        + dt * dt * p[1][1]
                        + q * dt.powi(3) / 3.0
                        + self.cfg.kalman_phase_white_fm.powi(2) * dt,
                    p[0][1] + dt * p[1][1] + q * dt.powi(2) / 2.0,
                ],
                [
                    p[1][0] + dt * p[1][1] + q * dt.powi(2) / 2.0,
                    p[1][1] + q * dt,
                ],
            ];
        }
        // Hold the last command during invalid or unavailable GNSS measurements.
        let Some(fix) = fix else {
            return self.command;
        };
        let elapsed = self.last_fix.map_or(self.receiver_period_s, |last| {
            (fix.time_s - last).min(self.receiver_period_s)
        });
        self.last_fix = Some(fix.time_s);
        match self.cfg.mode {
            ControlMode::FreeRunning => 0.0,
            ControlMode::Pi => {
                let kp = 2.0 * self.cfg.damping * omega;
                let ki = omega.powi(2);
                // No integral accumulation during GNSS holdover, and conditional
                // integration prevents actuator saturation wind-up.
                let candidate = self.integral - ki * fix.phase_s * elapsed;
                let raw = candidate - kp * fix.phase_s;
                if raw.abs() <= self.limit || raw.signum() == fix.phase_s.signum() {
                    self.integral = candidate;
                }
                self.command = (self.integral - kp * fix.phase_s).clamp(-self.limit, self.limit);
                self.command
            }
            ControlMode::Kalman => {
                // Approximate delayed-fix extrapolation only with available measured rate.
                let age = (time_s - fix.time_s).max(0.0);
                if age > 0.0 && fix.frequency.is_none() {
                    return self.command;
                }
                let measurement = fix.phase_s + age * fix.frequency.unwrap_or(0.0);
                let variance = fix
                    .phase_sigma_s
                    .max(self.cfg.kalman_measurement_floor_s)
                    .powi(2)
                    + age.powi(2) * fix.frequency_sigma.unwrap_or(0.0).powi(2)
                    + age * self.cfg.kalman_phase_white_fm.powi(2);
                self.update(0, measurement, variance);
                if let Some((freq, sigma)) = fix.frequency.zip(fix.frequency_sigma) {
                    self.update(1, freq - self.actuator, sigma.max(1e-15).powi(2));
                }
                self.command = (-self.x[1] - omega * self.x[0]).clamp(-self.limit, self.limit);
                self.command
            }
        }
    }
}
