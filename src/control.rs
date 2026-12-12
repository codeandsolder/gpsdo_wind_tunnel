//! Disciplined oscillator controller implementations. Only receiver observations
//! and the controller's own command enter the estimator; simulated truth is private.
use crate::config::{ControlMode, Controller, ValidatedScenario};
use crate::rx::Fix;
use std::collections::VecDeque;
use std::f64::consts::TAU;

pub trait Discipline {
    /// Advance the controller and return its next command.
    ///
    /// # Errors
    /// Invalid observation or time interval, or unrepresentable numerical state.
    fn advance(&mut self, fix: Option<Fix>, time_s: f64, dt: f64) -> Result<f64, String>;
}

pub struct Loop<'a> {
    cfg: &'a Controller,
    bounds: [f64; 2],
    command: f64,
    integral: f64,
    last_fix: Option<f64>,
    x: [f64; 2],
    p: [[f64; 2]; 2],
    /// Nominal actuator model; uses the commanded value, never truth.
    receiver_period_s: f64,
    actuator: crate::actuator::Actuator<'a>,
    actuator_phase: f64,
    actuator_history: VecDeque<(f64, f64)>,
    history_limit: usize,
    filter_time_s: f64,
}
impl<'a> Loop<'a> {
    #[must_use = "the returned controller owns its discipline state"]
    pub fn new(validated: ValidatedScenario<'a>) -> Self {
        let scenario = validated.get();
        let cfg = &scenario.controller;
        let actuator = crate::actuator::Actuator::nominal(validated);
        let bounds = actuator.rails();
        let receiver_period_s = scenario.step_s * f64::from(scenario.receiver_period_steps);
        let latency_epochs = scenario.rx.latency_epochs;
        Self {
            cfg,
            bounds,
            command: 0.0,
            integral: 0.0,
            last_fix: None,
            x: [0.0; 2],
            p: [
                [cfg.kalman_initial_phase_sigma_s.powi(2), 0.0],
                [0.0, cfg.kalman_initial_frequency_sigma.powi(2)],
            ],
            receiver_period_s,
            actuator,
            actuator_phase: 0.0,
            actuator_history: VecDeque::from([(0.0, 0.0)]),
            history_limit: latency_epochs as usize + 2,
            filter_time_s: 0.0,
        }
    }
    fn propagate(&mut self, time_s: f64) -> Result<(), String> {
        let dt = time_s - self.filter_time_s;
        let q = self.cfg.kalman_frequency_rw.powi(2);
        let w = self.cfg.kalman_phase_white_fm.powi(2);
        self.x[0] = dt.mul_add(self.x[1], self.x[0]);
        let p = self.p;
        self.p = [
            [
                w.mul_add(
                    dt,
                    (dt * dt).mul_add(p[1][1], dt.mul_add(p[0][1] + p[1][0], p[0][0]))
                        + q * dt.powi(3) / 3.0,
                ),
                dt.mul_add(p[1][1], p[0][1]) + q * dt.powi(2) / 2.0,
            ],
            [
                dt.mul_add(p[1][1], p[1][0]) + q * dt.powi(2) / 2.0,
                q.mul_add(dt, p[1][1]),
            ],
        ];
        self.filter_time_s = time_s;
        validate_posterior(&self.x, &self.p)
    }

    fn actuator_phase_at(&self, time_s: f64) -> Option<f64> {
        let tolerance = 1e-7 * self.receiver_period_s;
        self.actuator_history
            .iter()
            .rev()
            .find(|(t, _)| (t - time_s).abs() <= tolerance)
            .map(|(_, phase)| *phase)
    }

    fn measure(&mut self, fix: Fix, now: f64, omega: f64) -> Result<(), String> {
        // Anchor the posterior at the measurement epoch, not its arrival.
        // Fixed receiver latency preserves the order of observation epochs.
        if fix.time_s < self.filter_time_s || fix.time_s > now {
            return Err("measurement epoch precedes estimator state or follows arrival".into());
        }
        let applied_phase = self
            .actuator_phase_at(fix.time_s)
            .ok_or("receiver measurement epoch is outside nominal actuator history")?;
        let phase = fix.phase_s - applied_phase;
        let phase_variance = fix
            .phase_sigma_s
            .max(self.cfg.kalman_measurement_floor_s)
            .powi(2);
        let period = self.receiver_period_s;
        let start = fix.time_s - period;
        let rate = fix
            .frequency
            .zip(fix.frequency_sigma)
            .and_then(|(f, sigma)| {
                self.actuator_phase_at(start)
                    .map(|p| (f - (applied_phase - p) / period, sigma.max(1e-15).powi(2)))
            });
        if let Some((rate, rate_variance)) =
            rate.filter(|_| start >= 1e-7f64.mul_add(-period, self.filter_time_s))
        {
            self.propagate(start.max(self.filter_time_s))?;
            let dt = fix.time_s - self.filter_time_s;
            let q = self.cfg.kalman_frequency_rw.powi(2);
            let w = self.cfg.kalman_phase_white_fm.powi(2);
            let p = self.p;
            let x = self.x;
            self.propagate(fix.time_s)?;
            // Joint prior of end phase, end frequency and interval-average
            // frequency. Integrated random-walk and white FM enter both
            // observations, so their process-noise covariance is retained.
            let phase_rate = dt.mul_add(p[1][1], p[0][1]) + q * dt.powi(2) / 3.0 + w;
            let freq_rate = p[1][1] + q * dt / 2.0;
            let mut joint = [
                [self.p[0][0], self.p[0][1], phase_rate],
                [self.p[1][0], self.p[1][1], freq_rate],
                [phase_rate, freq_rate, p[1][1] + q * dt / 3.0 + w / dt],
            ];
            let mut mean = [self.x[0], self.x[1], x[1]];
            update(&mut mean, &mut joint, 0, phase, phase_variance)?;
            update(&mut mean, &mut joint, 2, rate, rate_variance)?;
            self.x = [mean[0], mean[1]];
            self.p = [[joint[0][0], joint[0][1]], [joint[1][0], joint[1][1]]];
        } else {
            self.propagate(fix.time_s)?;
            update(&mut self.x, &mut self.p, 0, phase, phase_variance)?;
        }
        let predicted_phase =
            (now - self.filter_time_s).mul_add(self.x[1], self.x[0]) + self.actuator_phase;
        let command = omega.mul_add(-predicted_phase, -self.x[1]);
        if !command.is_finite() {
            return Err("nonfinite Kalman command".into());
        }
        self.command = command.clamp(self.bounds[0], self.bounds[1]);
        Ok(())
    }
}

fn validate_posterior<const N: usize>(x: &[f64; N], p: &[[f64; N]; N]) -> Result<(), String> {
    if x.iter().chain(p.iter().flatten()).any(|v| !v.is_finite())
        || p.iter().enumerate().any(|(i, row)| row[i] < 0.0)
    {
        Err("invalid Kalman state or covariance".into())
    } else {
        Ok(())
    }
}

fn update<const N: usize>(
    x: &mut [f64; N],
    p: &mut [[f64; N]; N],
    idx: usize,
    value: f64,
    variance: f64,
) -> Result<(), String> {
    let innovation = value - x[idx];
    let denom = p[idx][idx] + variance;
    if denom <= 0.0
        || !denom.is_finite()
        || !variance.is_finite()
        || variance < 0.0
        || !innovation.is_finite()
    {
        return Err("invalid Kalman measurement innovation or covariance".into());
    }
    let k: [f64; N] = std::array::from_fn(|i| p[i][idx] / denom);
    for (state, gain) in x.iter_mut().zip(k) {
        *state = f64::mul_add(gain, innovation, *state);
    }
    // Joseph form preserves positive semidefiniteness under roundoff.
    let old = *p;
    let m: [[f64; N]; N] = std::array::from_fn(|i| {
        std::array::from_fn(|j| f64::from(u8::from(i == j)) - if j == idx { k[i] } else { 0.0 })
    });
    *p = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (k[i] * variance).mul_add(
                k[j],
                (0..N)
                    .map(|a| (0..N).map(|b| m[i][a] * old[a][b] * m[j][b]).sum::<f64>())
                    .sum::<f64>(),
            )
        })
    });
    validate_posterior(x, p)
}

impl Discipline for Loop<'_> {
    fn advance(&mut self, fix: Option<Fix>, time_s: f64, dt: f64) -> Result<f64, String> {
        if !time_s.is_finite() || !dt.is_finite() || dt <= 0.0 || time_s < dt {
            return Err("invalid discipline time interval".into());
        }
        if let Some(fix) = fix {
            fix.validate(time_s, self.last_fix)?;
        }
        if matches!(self.cfg.mode, ControlMode::FreeRunning) {
            if let Some(fix) = fix {
                self.last_fix = Some(fix.time_s);
            }
            return Ok(0.0);
        }
        let omega = TAU / self.cfg.natural_period_s;
        if matches!(self.cfg.mode, ControlMode::Kalman) {
            let applied = self
                .actuator
                .advance(self.command, (time_s - dt).max(0.0), dt)?;
            self.actuator_phase = dt.mul_add(applied.mean, self.actuator_phase);
            if !self.actuator_phase.is_finite() {
                return Err("nonfinite nominal actuator phase".into());
            }
            let epoch = (time_s / self.receiver_period_s).round();
            if epoch.mul_add(-self.receiver_period_s, time_s).abs() <= 1e-7 * self.receiver_period_s
            {
                self.actuator_history
                    .push_back((time_s, self.actuator_phase));
                while self.actuator_history.len() > self.history_limit {
                    self.actuator_history.pop_front();
                }
            }
        }

        // Hold the last command while no GNSS observation is available.
        let Some(fix) = fix else {
            return Ok(self.command);
        };
        let elapsed = self.last_fix.map_or(self.receiver_period_s, |last| {
            (fix.time_s - last).min(self.receiver_period_s)
        });
        self.last_fix = Some(fix.time_s);
        match self.cfg.mode {
            ControlMode::FreeRunning => Ok(0.0),
            ControlMode::Pi => {
                let kp = 2.0 * self.cfg.damping * omega;
                let ki = omega.powi(2);
                // No integral accumulation during GNSS holdover, and conditional
                // integration prevents actuator saturation wind-up.
                let candidate = (ki * fix.phase_s).mul_add(-elapsed, self.integral);
                let raw = kp.mul_add(-fix.phase_s, candidate);
                if !candidate.is_finite() || !raw.is_finite() {
                    return Err("nonfinite PI integral or command".into());
                }
                if (self.bounds[0]..=self.bounds[1]).contains(&raw)
                    || (raw > self.bounds[1] && fix.phase_s > 0.0)
                    || (raw < self.bounds[0] && fix.phase_s < 0.0)
                {
                    self.integral = candidate;
                }
                let command = kp.mul_add(-fix.phase_s, self.integral);
                if !command.is_finite() {
                    return Err("nonfinite PI command".into());
                }
                self.command = command.clamp(self.bounds[0], self.bounds[1]);
                Ok(self.command)
            }
            ControlMode::Kalman => {
                self.measure(fix, time_s, omega)?;
                Ok(self.command)
            }
        }
    }
}
