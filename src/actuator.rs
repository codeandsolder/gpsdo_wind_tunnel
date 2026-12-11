//! Clocked DAC modulation and exact first-order analog tuning response.
use crate::config::Oscillator;
use crate::noise::uniform;
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Modulation {
    /// Round to the nearest DAC code at each plant interval.
    #[default]
    Nearest,
    /// First-order error feedback at a physical DAC update cadence.
    ErrorFeedback { update_period_s: f64 },
    /// Randomized first-order error feedback; bounded code-area error
    /// with decorrelated quantization thresholds.
    DitheredFeedback { update_period_s: f64 },
    /// Independent, unbiased stochastic rounding at each DAC update.
    Stochastic { update_period_s: f64 },
}
impl Modulation {
    fn period(self) -> Option<f64> {
        match self {
            Self::Nearest => None,
            Self::ErrorFeedback { update_period_s }
            | Self::DitheredFeedback { update_period_s }
            | Self::Stochastic { update_period_s } => Some(update_period_s),
        }
    }

    /// Check update cadence and the maximum number of DAC events.
    ///
    /// # Errors
    /// Invalid update period, unrepresentable code grid or excessive work.
    pub(crate) fn validate(self, o: &Oscillator, duration_s: f64) -> Result<(), String> {
        if o.actuator_step > 0.0
            && !(1.0..=4_503_599_627_370_496.0).contains(&(o.actuator_range / o.actuator_step))
        {
            return Err(
                "DAC must have at least one signed code and an exactly representable code index"
                    .into(),
            );
        }
        if let Some(period) = self.period() {
            if o.actuator_step <= 0.0
                || !period.is_finite()
                || period <= 0.0
                || !(0.0..=100_000_000.0).contains(&(duration_s / period))
            {
                return Err("fractional DAC requires positive code step and update period, at most 100 million updates per simulation".into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Output {
    /// Mean fractional frequency, including any switching phase increment.
    pub mean: f64,
    /// Analog tuning response at the end of the interval, without impulses.
    pub endpoint: f64,
    /// Sum of absolute digital code changes, in LSBs, within this interval.
    pub code_activity: f64,
    /// Switching phase accumulated within this interval (signed by coefficient).
    pub switching_phase_s: f64,
}

pub struct Actuator {
    range: f64,
    step: f64,
    gain: f64,
    tau: f64,
    switch_phase: f64,
    modulation: Modulation,
    seed: u64,
    code: f64,
    residual: f64,
    endpoint: f64,
    tick: u64,
}
impl Actuator {
    /// Validate the independent tuning path over the requested duration.
    ///
    /// # Errors
    /// Nonphysical or nonfinite parameters, invalid code grid or update cadence.
    pub fn validate(o: &Oscillator, duration_s: f64) -> Result<(), String> {
        if !duration_s.is_finite()
            || duration_s <= 0.0
            || !o.actuator_range.is_finite()
            || o.actuator_range <= 0.0
            || !o.actuator_tau_s.is_finite()
            || o.actuator_tau_s <= 0.0
            || !o.actuator_step.is_finite()
            || o.actuator_step < 0.0
            || !o.actuator_gain.is_finite()
            || o.actuator_gain < 0.0
            || !o.actuator_switch_phase_s_per_lsb.is_finite()
            || !o.nominal_hz.is_finite()
            || o.nominal_hz <= 0.0
        {
            return Err("invalid tuning path parameters".into());
        }
        o.actuator_modulation.validate(o, duration_s)
    }

    /// Construct physical tuning path; scenario validation precedes simulation.
    #[must_use]
    pub fn new(o: &Oscillator, seed: u64) -> Self {
        Self {
            range: o.actuator_range,
            step: o.actuator_step,
            gain: o.actuator_gain,
            tau: o.actuator_tau_s,
            switch_phase: o.actuator_switch_phase_s_per_lsb,
            modulation: o.actuator_modulation,
            seed,
            code: 0.0,
            residual: 0.0,
            endpoint: 0.0,
            tick: 0,
        }
    }

    /// Known digital commands and nominal analog response, without simulated
    /// gain error or switching-induced phase perturbations.
    #[must_use]
    pub(crate) fn nominal(o: &Oscillator, seed: u64) -> Self {
        let mut a = Self::new(o, seed);
        a.gain = 1.0;
        a.switch_phase = 0.0;
        a
    }

    fn stochastic_code(&self, desired: f64) -> f64 {
        let lo = desired.floor();
        let draw = uniform(self.seed, 112, 0, self.tick);
        lo + f64::from(u8::from(draw < desired - lo))
    }

    fn update_code(&mut self, command: f64) -> f64 {
        let limit = (self.range / self.step).floor();
        let wanted = (command / self.step).clamp(-limit, limit);
        let code = match self.modulation {
            Modulation::Nearest => wanted.round(),
            Modulation::ErrorFeedback { .. } | Modulation::DitheredFeedback { .. } => {
                // In code units. For any sequence of bounded desired codes,
                // cumulative digital quantization error telescopes to the
                // bounded residual, including while held at either rail.
                let adjusted = wanted + self.residual;
                let code = if matches!(self.modulation, Modulation::DitheredFeedback { .. }) {
                    self.stochastic_code(adjusted)
                } else {
                    adjusted.round()
                }
                .clamp(-limit, limit);
                self.residual = adjusted - code;
                code
            }
            Modulation::Stochastic { .. } => self.stochastic_code(wanted),
        };
        let activity = (code - self.code).abs();
        self.code = code;
        activity
    }

    fn integrate(&mut self, target: f64, dt: f64) -> f64 {
        // Exact endpoint and integrated phase of a first-order ZOH response.
        // Compute 1 - (1-exp(-r))/r without cancellation for small r.
        let r = dt / self.tau;
        let decay = -(-r).exp_m1();
        let mean_response = if r < 1e-4 {
            r * (0.5 + r * (-1.0 / 6.0 + r * (1.0 / 24.0 - r / 120.0)))
        } else {
            1.0 - decay / r
        };
        let difference = target - self.endpoint;
        let mean = self.endpoint + difference * mean_response;
        self.endpoint += difference * decay;
        mean * dt
    }

    /// Advance over [start, start+dt) with a constant requested command.
    /// Call on successive contiguous intervals beginning at time zero.
    /// DAC ticks are absolute multiples of their physical update period;
    /// arbitrary alignment with the plant grid is supported. Tick at the
    /// right endpoint belongs to the following interval. All subinterval
    /// analog responses are integrated, never replaced by a mean DAC code.
    #[must_use]
    pub fn advance(&mut self, command: f64, start_s: f64, dt: f64) -> Output {
        let mut activity = 0.0;
        let mut integral = 0.0;
        if self.step == 0.0 {
            integral = self.integrate(self.gain * command.clamp(-self.range, self.range), dt);
        } else if let Some(period) = self.modulation.period() {
            let end = start_s + dt;
            // Relative to the simulated time, but far smaller than a DAC tick.
            let tolerance = (8.0 * f64::EPSILON * end.abs().max(period)).min(period * 1e-5);
            let mut cursor = start_s;
            loop {
                let next = self.tick as f64 * period;
                if next <= cursor + tolerance {
                    activity += self.update_code(command);
                    self.tick += 1;
                    continue;
                }
                let boundary = if next >= end - tolerance { end } else { next };
                integral += self.integrate(self.gain * self.code * self.step, boundary - cursor);
                cursor = boundary;
                if cursor == end {
                    break;
                }
            }
        } else {
            activity = self.update_code(command);
            integral = self.integrate(self.gain * self.code * self.step, dt);
        }
        let switching_phase_s = self.switch_phase * activity;
        Output {
            mean: (integral + switching_phase_s) / dt,
            endpoint: self.endpoint,
            code_activity: activity,
            switching_phase_s,
        }
    }
}
