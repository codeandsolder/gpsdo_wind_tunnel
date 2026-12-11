//! Disciplined oscillator controller implementations. Only receiver observations
//! and the controller's own command enter the estimator; simulated truth is private.
use crate::config::{ControlMode, Controller, Scenario};
use crate::rx::Fix;
use std::collections::VecDeque;
use std::f64::consts::TAU;

pub trait Discipline {
    fn advance(&mut self, fix: Option<Fix>, time_s: f64, dt: f64) -> f64;
}

pub struct Loop<'a> {
    cfg: &'a Controller,
    bounds: [f64; 2],
    command: f64,
    integral: f64,
    last_fix: Option<f64>,
    filter: crate::clock_filter::Filter<'a>,
    /// Nominal actuator model; uses the commanded value, never truth.
    receiver_period_s: f64,
    actuator: crate::actuator::Actuator,
    actuator_phase: f64,
    actuator_history: VecDeque<(f64, f64)>,
    history_limit: usize,
}
impl<'a> Loop<'a> {
    pub fn new(scenario: &'a Scenario) -> Self {
        let cfg = &scenario.controller;
        let bounds = crate::actuator::Actuator::command_bounds(&scenario.oscillator);
        let receiver_period_s = scenario.step_s * f64::from(scenario.receiver_period_steps);
        let latency_epochs = scenario.rx.latency_epochs;
        Self {
            cfg,
            bounds,
            command: 0.0,
            integral: 0.0,
            last_fix: None,
            filter: crate::clock_filter::Filter::new(cfg),
            receiver_period_s,
            actuator: crate::actuator::Actuator::nominal(&scenario.oscillator, scenario.seed),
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

    fn measure(&mut self, fix: Fix, now: f64, omega: f64) {
        // Anchor the posterior at the measurement epoch, not its arrival.
        // Fixed receiver latency preserves the order of observation epochs.
        if fix.time_s <= self.filter.time_s || fix.time_s > now {
            return;
        }
        let Some(applied_phase) = self.actuator_phase_at(fix.time_s) else {
            return;
        };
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
            .condition(fix.time_s, start, phase, phase_variance, rate);
        let (phase, frequency) = self.filter.predict_command(now, self.receiver_period_s);
        let predicted_phase = phase + self.actuator_phase;
        self.command = (-frequency - omega * predicted_phase).clamp(self.bounds[0], self.bounds[1]);
    }
}

impl Discipline for Loop<'_> {
    fn advance(&mut self, fix: Option<Fix>, time_s: f64, dt: f64) -> f64 {
        let omega = TAU / self.cfg.natural_period_s;
        if matches!(self.cfg.mode, ControlMode::FreeRunning) {
            return 0.0;
        }
        if matches!(self.cfg.mode, ControlMode::Kalman) {
            let applied = self.actuator.advance(self.command, time_s - dt, dt);
            self.actuator_phase += dt * applied.mean;
            let epoch = (time_s / self.receiver_period_s).round();
            if (time_s - epoch * self.receiver_period_s).abs() <= 1e-7 * self.receiver_period_s {
                self.actuator_history
                    .push_back((time_s, self.actuator_phase));
                while self.actuator_history.len() > self.history_limit {
                    self.actuator_history.pop_front();
                }
            }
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
                if (self.bounds[0]..=self.bounds[1]).contains(&raw)
                    || (raw > self.bounds[1] && fix.phase_s > 0.0)
                    || (raw < self.bounds[0] && fix.phase_s < 0.0)
                {
                    self.integral = candidate;
                }
                self.command =
                    (self.integral - kp * fix.phase_s).clamp(self.bounds[0], self.bounds[1]);
                self.command
            }
            ControlMode::Kalman => {
                self.measure(fix, time_s, omega);
                self.command
            }
        }
    }
}
