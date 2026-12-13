//! Disciplined oscillator controller implementations. Only receiver observations
//! and the controller's own command enter the estimator; simulated truth is private.
use crate::clock_filter::Filter;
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
    filter: Filter<'a>,
    /// Nominal actuator model; uses the commanded value, never truth.
    receiver_period_s: f64,
    actuator: crate::actuator::Actuator<'a>,
    actuator_phase: f64,
    actuator_history: VecDeque<(f64, f64)>,
    history_limit: usize,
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
            filter: Filter::new(cfg),
            receiver_period_s,
            actuator,
            actuator_phase: 0.0,
            actuator_history: VecDeque::from([(0.0, 0.0)]),
            history_limit: latency_epochs as usize + 2,
        }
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
        if fix.time_s < self.filter.time_s() || fix.time_s > now {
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
        self.filter
            .condition(fix.time_s, start, phase, phase_variance, rate)?;
        let (phase, frequency) = self.filter.predict_command(now, period)?;
        let predicted_phase = phase + self.actuator_phase;
        let command = omega.mul_add(-predicted_phase, -frequency);
        if !command.is_finite() {
            return Err("nonfinite Kalman command".into());
        }
        self.command = command.clamp(self.bounds[0], self.bounds[1]);
        Ok(())
    }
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
