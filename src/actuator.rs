//! Clocked DAC modulation and exact first-order analog tuning response.
use crate::actuator_curve::{Curve, Transient};
use crate::config::{Oscillator, ValidatedScenario};
use crate::dynamics::{FirstOrderStep, StepCache};
use crate::noise::uniform;
use crate::numeric::count_f64;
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
    const fn period(self) -> Option<f64> {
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
        if let Some(period) = self.period()
            && (o.actuator_step <= 0.0
                || !period.is_finite()
                || period <= 0.0
                || !(0.0..=100_000_000.0).contains(&(duration_s / period)))
        {
            return Err("fractional DAC requires positive code step and update period, at most 100 million updates per simulation".into());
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

pub struct Actuator<'a> {
    range: f64,
    rails: [f64; 2],
    limit: f64,
    step: f64,
    gain: f64,
    tau: f64,
    switch_phase: f64,
    switch_signed_phase: f64,
    transfer: &'a Curve,
    calibration: &'a Curve,
    transients: Vec<Transient>,
    modulation: Modulation,
    seed: u64,
    code: f64,
    residual: f64,
    endpoint: f64,
    target: f64,
    cached_transition: StepCache<FirstOrderStep>,
    tick: u64,
    end_s: f64,
    duration_s: f64,
}
impl<'a> Actuator<'a> {
    /// Validate the independent tuning path over the requested duration.
    ///
    /// # Errors
    /// Nonphysical or nonfinite parameters, invalid code grid or update cadence.
    pub fn validate(o: &Oscillator, duration_s: f64) -> Result<(), String> {
        if !duration_s.is_finite()
            || duration_s <= 0.0
            || !o.actuator_tau_s.is_finite()
            || o.actuator_tau_s <= 0.0
            || !o.actuator_gain.is_finite()
            || o.actuator_gain < 0.0
            || !o.actuator_switch_phase_s_per_lsb.is_finite()
            || !o.nominal_hz.is_finite()
            || o.nominal_hz <= 0.0
        {
            return Err("invalid tuning path parameters".into());
        }
        Self::command_bounds(o)?;
        let limit = (o.actuator_range / o.actuator_step).floor();
        o.actuator_transfer
            .validate(limit, o.actuator_step, false)?;
        crate::actuator_curve::validate_dynamics(
            o.actuator_tau_s,
            o.actuator_switch_signed_phase_s_per_lsb,
            o.actuator_switch_phase_s_per_lsb,
            &o.actuator_switching_poles,
        )?;
        o.actuator_dynamic_calibration.validate()?;
        o.actuator_modulation.validate(o, duration_s)
    }

    /// Achievable calibrated command interval, also limited by the
    /// configured requested tuning range.
    ///
    /// # Errors
    /// Invalid requested range, code grid, or inverse calibration.
    pub fn command_bounds(o: &Oscillator) -> Result<[f64; 2], String> {
        if !o.actuator_range.is_finite()
            || o.actuator_range <= 0.0
            || !o.actuator_step.is_finite()
            || o.actuator_step < 0.0
            || (o.actuator_step > 0.0
                && !(1.0..=4_503_599_627_370_496.0).contains(&(o.actuator_range / o.actuator_step)))
        {
            return Err("invalid tuning rails or DAC code grid".into());
        }
        let limit = (o.actuator_range / o.actuator_step).floor();
        o.actuator_calibration
            .validate(limit, o.actuator_step, true)?;
        let [lo, hi] = Self::bounds(o.actuator_range, o.actuator_step, &o.actuator_calibration);
        if lo >= 0.0 || hi <= 0.0 {
            return Err("calibrated tuning range must span zero".into());
        }
        Ok([lo, hi])
    }

    fn bounds(range: f64, step: f64, calibration: &Curve) -> [f64; 2] {
        if step == 0.0 {
            return [-range, range];
        }
        let limit = (range / step).floor();
        [
            calibration.value(-limit, step).max(-range),
            calibration.value(limit, step).min(range),
        ]
    }

    pub(crate) const fn rails(&self) -> [f64; 2] {
        self.rails
    }

    /// Construct a physical tuning path with a bounded simulation horizon.
    ///
    /// # Errors
    /// Invalid tuning configuration or excessive DAC updates.
    pub fn new(o: &'a Oscillator, seed: u64, duration_s: f64) -> Result<Self, String> {
        Self::validate(o, duration_s)?;
        Ok(Self::construct(o, seed, duration_s))
    }

    pub(crate) fn from_validated(validated: ValidatedScenario<'a>) -> Self {
        let cfg = validated.get();
        let duration = (cfg.duration_s / cfg.step_s).round() * cfg.step_s;
        Self::construct(&cfg.oscillator, validated.seed(), duration)
    }

    fn construct(o: &'a Oscillator, seed: u64, duration_s: f64) -> Self {
        let limit = if o.actuator_step == 0.0 {
            0.0
        } else {
            (o.actuator_range / o.actuator_step).floor()
        };
        Self {
            range: o.actuator_range,
            rails: Self::bounds(o.actuator_range, o.actuator_step, &o.actuator_calibration),
            limit,
            step: o.actuator_step,
            gain: o.actuator_gain,
            tau: o.actuator_tau_s,
            switch_phase: o.actuator_switch_phase_s_per_lsb,
            switch_signed_phase: o.actuator_switch_signed_phase_s_per_lsb,
            transfer: &o.actuator_transfer,
            calibration: &o.actuator_calibration,
            transients: o
                .actuator_switching_poles
                .iter()
                .copied()
                .map(Transient::new)
                .collect(),
            modulation: o.actuator_modulation,
            seed,
            code: 0.0,
            residual: 0.0,
            endpoint: 0.0,
            target: o.actuator_gain * o.actuator_transfer.value(0.0, o.actuator_step),
            cached_transition: StepCache::new(),
            tick: 0,
            end_s: 0.0,
            duration_s,
        }
    }

    /// Known digital commands and calibrated dynamics, without access to
    /// the simulated physical transfer, gain error or actual switching response.
    pub(crate) fn nominal(validated: ValidatedScenario<'a>) -> Self {
        let mut a = Self::from_validated(validated);
        a.gain = 1.0;
        a.transfer = a.calibration;
        a.target = a.transfer.value(0.0, a.step);
        let known = &validated.get().oscillator.actuator_dynamic_calibration;
        a.tau = known.tau_s;
        a.switch_phase = known.absolute_impulse_s_per_lsb;
        a.switch_signed_phase = known.signed_impulse_s_per_lsb;
        a.transients = known
            .switching_poles
            .iter()
            .copied()
            .map(Transient::new)
            .collect();
        a
    }

    fn stochastic_code(&self, desired: f64) -> f64 {
        let lo = desired.floor();
        let fraction = desired - lo;
        if fraction == 0.0 {
            return lo;
        }
        let draw = uniform(self.seed, 112, 0, self.tick);
        lo + f64::from(u8::from(draw < fraction))
    }

    #[expect(
        clippy::float_cmp,
        reason = "integral DAC coordinates and exact half-code ties specify the rounding rule"
    )]
    fn update_code(&mut self, command: f64) -> Result<f64, String> {
        let limit = self.limit;
        let code = if matches!(self.calibration, Curve::Linear) {
            let wanted = (command / self.step).clamp(-limit, limit);

            match self.modulation {
                Modulation::Nearest => wanted.round(),
                Modulation::ErrorFeedback { .. } | Modulation::DitheredFeedback { .. } => {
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
            }
        } else {
            // Residual in calibrated fractional-frequency units, not code
            // units: code-area conservation alone is insufficient with DNL.
            let [min, max] = self.rails;
            let wanted = command.clamp(min, max);
            let feedback = matches!(
                self.modulation,
                Modulation::ErrorFeedback { .. } | Modulation::DitheredFeedback { .. }
            );
            let adjusted = if feedback {
                wanted + self.residual
            } else {
                wanted
            };
            let bracket = self.calibration.bracket(adjusted, self.step, limit)?;
            let (code, actual) = if bracket.lo == bracket.hi || bracket.low == bracket.high {
                (bracket.lo, bracket.low)
            } else {
                let fraction = crate::numeric::fraction(
                    bracket.low,
                    bracket.high,
                    adjusted.clamp(bracket.low, bracket.high),
                )
                .clamp(0.0, 1.0);
                let high = match self.modulation {
                    Modulation::Nearest | Modulation::ErrorFeedback { .. } => {
                        fraction > 0.5 || (fraction == 0.5 && bracket.lo >= 0.0)
                    }
                    Modulation::Stochastic { .. } | Modulation::DitheredFeedback { .. } => {
                        uniform(self.seed, 112, 0, self.tick) < fraction
                    }
                };
                if high {
                    (bracket.hi, bracket.high)
                } else {
                    (bracket.lo, bracket.low)
                }
            };
            if feedback {
                self.residual = adjusted - actual;
            }
            code
        };
        let change = code - self.code;
        if change != 0.0 {
            self.code = code;
            self.target = self.gain * self.transfer.value(code, self.step);
            for transient in &mut self.transients {
                transient.transition(change);
            }
        }
        Ok(change)
    }

    fn switching_integral(&mut self, dt: f64) -> f64 {
        self.transients.iter_mut().map(|p| p.integrate(dt)).sum()
    }

    fn integrate(&mut self, target: f64, dt: f64) -> f64 {
        let step = self
            .cached_transition
            .get(dt, |dt| FirstOrderStep::new(dt, self.tau));
        let interval = step.advance(self.endpoint, target);
        self.endpoint = interval.endpoint;
        interval.mean * dt
    }

    /// Advance over [start, start+dt) with a constant requested command.
    /// Call on successive contiguous intervals beginning at time zero.
    /// DAC ticks are absolute multiples of their physical update period;
    /// arbitrary alignment with the plant grid is supported. Tick at the
    /// right endpoint belongs to the following interval. All subinterval
    /// analog responses are integrated, never replaced by a mean DAC code.
    ///
    /// # Errors
    /// Nonfinite command, noncontiguous or out-of-horizon interval, or numerical overflow.
    #[expect(
        clippy::float_cmp,
        reason = "the cursor is assigned the exact selected interval endpoint"
    )]
    pub fn advance(&mut self, command: f64, start_s: f64, dt: f64) -> Result<Output, String> {
        let end = start_s + dt;
        // Allow floating-point roundoff from independently computed grid endpoints,
        // but never permit a genuine gap, overlap, or zero-length interval.
        let tolerance = 8.0 * f64::EPSILON * end.abs().max(self.end_s.abs()).max(dt);
        if !command.is_finite()
            || !start_s.is_finite()
            || start_s < 0.0
            || !dt.is_finite()
            || dt <= 0.0
            || !end.is_finite()
            || end <= start_s
            || (start_s - self.end_s).abs() > tolerance
            || end - self.duration_s > tolerance
        {
            return Err("invalid actuator command or time interval".into());
        }
        let mut activity = 0.0;
        let mut integral = 0.0;
        let mut switching_phase_s = 0.0;
        if self.step == 0.0 {
            integral = self.integrate(self.gain * command.clamp(-self.range, self.range), dt);
        } else if let Some(period) = self.modulation.period() {
            // Relative to the simulated time, but far smaller than a DAC tick.
            let tolerance = (8.0 * f64::EPSILON * end.abs().max(period)).min(period * 1e-5);
            let mut cursor = start_s;
            loop {
                let next = count_f64(self.tick) * period;
                if next <= cursor + tolerance {
                    let change = self.update_code(command)?;
                    activity += change.abs();
                    switching_phase_s += self
                        .switch_signed_phase
                        .mul_add(change, self.switch_phase * change.abs());
                    self.tick += 1;
                    continue;
                }
                let boundary = if next >= end - tolerance { end } else { next };
                let dt = boundary - cursor;
                integral += self.integrate(self.target, dt);
                switching_phase_s += self.switching_integral(dt);
                cursor = boundary;
                if cursor == end {
                    break;
                }
            }
        } else {
            let change = self.update_code(command)?;
            activity = change.abs();
            integral = self.integrate(self.target, dt);
            switching_phase_s = self
                .switch_signed_phase
                .mul_add(change, self.switch_phase * activity)
                + self.switching_integral(dt);
        }

        let out = Output {
            mean: (integral + switching_phase_s) / dt,
            endpoint: self.endpoint,
            code_activity: activity,
            switching_phase_s,
        };
        if ![
            out.mean,
            out.endpoint,
            out.code_activity,
            out.switching_phase_s,
            self.residual,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return Err("nonfinite actuator response".into());
        }
        self.end_s = end;
        Ok(out)
    }
}
