//! Reduced-order thermal and oscillator dynamics. Internal integration does not
//! depend on the receiver cadence.
use crate::config::{Scenario, ValidatedScenario};
use crate::dynamics::CascadeStep;
use crate::noise::{
    IntegratedOu, IntegratedOuStep, Ou, OuStep, normal, quantize, random_walk_interval,
};
use std::f64::consts::TAU;

#[derive(Debug, Clone, Copy)]
pub struct PlantSample {
    pub phase_s: f64,
    pub fractional_frequency: f64,
    pub free_frequency: f64,
    pub applied_frequency: f64,
    pub actuator_code_activity: f64,
    pub actuator_switching_phase_s: f64,
    pub ambient_c: f64,
    pub oven_c: f64,
    pub crystal_c: f64,
    pub heater_w: f64,
    pub supply_v: f64,
}

impl PlantSample {
    pub(crate) fn validate(self) -> Result<(), String> {
        if [
            self.phase_s,
            self.fractional_frequency,
            self.free_frequency,
            self.applied_frequency,
            self.actuator_code_activity,
            self.actuator_switching_phase_s,
            self.ambient_c,
            self.oven_c,
            self.crystal_c,
            self.heater_w,
            self.supply_v,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            Ok(())
        } else {
            Err("nonfinite plant state".into())
        }
    }
}

pub trait ClockPlant {
    fn state(&self) -> PlantSample;

    /// Integrate one plant interval with a constant applied command.
    ///
    /// # Errors
    /// Invalid inputs, time interval, or unrepresentable plant state.
    fn advance(
        &mut self,
        command: f64,
        sample: u64,
        time_s: f64,
        dt: f64,
        effects: crate::coupling::Effects,
    ) -> Result<PlantSample, String>;
}

pub struct Plant<'a> {
    cfg: &'a Scenario,
    seed: u64,
    state: PlantSample,
    ambient: Ou,
    ambient_step: OuStep,
    thermal_step: CascadeStep,
    supply: IntegratedOu,
    supply_step: IntegratedOuStep,
    flicker: Vec<(IntegratedOu, IntegratedOuStep, f64)>,
    rw: f64,
    heater_integral: f64,
    actuator: crate::actuator::Actuator<'a>,
}
impl<'a> Plant<'a> {
    #[must_use = "the returned plant owns the oscillator and thermal state"]
    pub fn new(validated: ValidatedScenario<'a>) -> Self {
        let cfg = validated.get();
        let o = &cfg.oscillator;
        let t = &cfg.thermal;
        let initial_heater = ((t.initial_oven_c - t.ambient_c) / t.heater_k_per_w)
            .clamp(t.heater_min_w, t.heater_max_w);
        Self {
            cfg,
            seed: validated.seed(),
            state: PlantSample {
                phase_s: o.initial_phase_s,
                fractional_frequency: o.initial_fractional_frequency,
                free_frequency: o.initial_fractional_frequency,
                applied_frequency: 0.0,
                actuator_code_activity: 0.0,
                actuator_switching_phase_s: 0.0,
                ambient_c: t.ambient_c,
                oven_c: t.initial_oven_c,
                crystal_c: t.initial_oven_c,
                heater_w: initial_heater,
                supply_v: 0.0,
            },
            ambient: Ou::default(),
            ambient_step: OuStep::new(cfg.step_s, t.ambient_noise_correlation_s),
            thermal_step: CascadeStep::new(cfg.step_s, [t.oven_tau_s, t.crystal_tau_s]),
            supply: IntegratedOu::default(),
            supply_step: IntegratedOuStep::new(cfg.step_s, o.supply_correlation_s),
            flicker: o
                .flicker_tau_s
                .iter()
                .enumerate()
                .map(|(i, &tau)| {
                    (
                        IntegratedOu::default(),
                        IntegratedOuStep::new(cfg.step_s, tau),
                        o.flicker_amplitude(i),
                    )
                })
                .collect(),
            rw: 0.0,
            heater_integral: initial_heater,
            actuator: crate::actuator::Actuator::from_validated(validated),
        }
    }
}

struct ThermalStep {
    ambient: f64,
    heater: f64,
    oven: f64,
    crystal: f64,
    crystal0: f64,
}

impl Plant<'_> {
    fn advance_thermal(
        &mut self,
        sample: u64,
        time_s: f64,
        dt: f64,
        effects: crate::coupling::Effects,
    ) -> ThermalStep {
        let t = &self.cfg.thermal;
        let seed = self.seed;
        let z = |source, channel| normal(seed, source, channel, sample);
        let ambient = if t.ambient_daily_amplitude_k == 0.0 {
            t.ambient_c + effects.ambient_k
        } else {
            t.ambient_daily_amplitude_k.mul_add(
                (TAU * (time_s.rem_euclid(t.ambient_period_s) / t.ambient_period_s)).sin(),
                t.ambient_c + effects.ambient_k,
            )
        } + self
            .ambient
            .advance(t.ambient_noise_k, self.ambient_step, || z(100, 0));
        let sensed = quantize(
            t.sensor_noise_k.mul_add(
                if t.sensor_noise_k == 0.0 {
                    0.0
                } else {
                    z(101, 0)
                },
                self.state.oven_c + t.sensor_bias_k + effects.sensor_k,
            ),
            t.sensor_resolution_k,
        );
        let error = t.setpoint_c - sensed;
        let candidate = (t.ki_w_per_k_s * dt).mul_add(error, self.heater_integral);
        let output = t.kp_w_per_k.mul_add(error, candidate);
        if (output >= t.heater_min_w && output <= t.heater_max_w)
            || (output > t.heater_max_w && error < 0.0)
            || (output < t.heater_min_w && error > 0.0)
        {
            self.heater_integral = candidate;
        }
        let heater = quantize(
            t.kp_w_per_k
                .mul_add(error, self.heater_integral)
                .clamp(t.heater_min_w, t.heater_max_w),
            t.heater_step_w,
        )
        .clamp(t.heater_min_w, t.heater_max_w);
        // Exact solution of two cascaded first-order poles for piecewise constant
        // ambient and heater power, including the coincident-pole limit.
        let target = t.heater_k_per_w.mul_add(heater + effects.heater_w, ambient);
        let oven0 = self.state.oven_c;
        let crystal0 = self.state.crystal_c;
        let [oven, crystal] = self.thermal_step.advance([oven0, crystal0], target);
        ThermalStep {
            ambient,
            heater,
            oven,
            crystal,
            crystal0,
        }
    }
}

impl ClockPlant for Plant<'_> {
    fn state(&self) -> PlantSample {
        self.state
    }

    fn advance(
        &mut self,
        command: f64,
        sample: u64,
        time_s: f64,
        dt: f64,
        effects: crate::coupling::Effects,
    ) -> Result<PlantSample, String> {
        effects.validate(time_s)?;
        if dt.to_bits() != self.cfg.step_s.to_bits() {
            return Err("plant interval differs from configured fixed cadence".into());
        }
        let actuation = self.actuator.advance(command, time_s, dt)?;
        let o = &self.cfg.oscillator;
        let seed = self.seed;
        let z = |source, channel| normal(seed, source, channel, sample);
        let ThermalStep {
            ambient,
            heater,
            oven,
            crystal,
            crystal0,
        } = self.advance_thermal(sample, time_s, dt, effects);
        let rw = random_walk_interval(
            self.rw,
            o.rw_fm,
            dt,
            if o.rw_fm == 0.0 {
                [0.0; 2]
            } else {
                [z(102, 0), z(107, 0)]
            },
        );
        self.rw = rw.endpoint;
        let flicker: f64 = self
            .flicker
            .iter_mut()
            .enumerate()
            .map(|(i, (pole, step, amplitude))| {
                let key = i as u64;
                pole.advance(*amplitude, *step, |index| z([108, 103, 109][index], key))
                    .mean
            })
            .sum();
        let supply = self
            .supply
            .advance(o.supply_noise_v, self.supply_step, |index| {
                z([110, 104, 111][index], 0)
            });
        let temp = 0.5f64.mul_add(crystal0 + crystal, -o.turnover_c);
        let free = o.supply_tempco_per_v.mul_add(
            supply.mean + effects.supply_v,
            o.cubic_tempco_per_k3.mul_add(
                temp.powi(3),
                o.quadratic_tempco_per_k2.mul_add(
                    temp.powi(2),
                    o.linear_tempco_per_k.mul_add(
                        temp,
                        o.aging_per_s
                            .mul_add(0.5_f64.mul_add(dt, time_s), o.initial_fractional_frequency)
                            + (o.white_fm_1s / dt.sqrt()).mul_add(
                                if o.white_fm_1s == 0.0 { 0.0 } else { z(105, 0) },
                                rw.mean,
                            )
                            + flicker,
                    ),
                ),
            ),
        ) + effects.oscillator_frequency;
        let applied = (o.actuator_noise / dt.sqrt()).mul_add(
            if o.actuator_noise == 0.0 {
                0.0
            } else {
                z(106, 0)
            },
            actuation.mean,
        ) + effects.actuator_frequency;
        let frequency = free + applied;
        self.state = PlantSample {
            phase_s: frequency.mul_add(dt, self.state.phase_s),
            fractional_frequency: frequency,
            free_frequency: free,
            applied_frequency: applied,
            actuator_code_activity: actuation.code_activity,
            actuator_switching_phase_s: actuation.switching_phase_s,
            ambient_c: ambient,
            oven_c: oven,
            crystal_c: crystal,
            heater_w: heater + effects.heater_w,
            supply_v: supply.endpoint + effects.supply_v,
        };
        self.state.validate()?;
        Ok(self.state)
    }
}
