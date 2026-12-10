//! Reduced-order thermal and oscillator dynamics. Internal integration does not
//! depend on the receiver cadence.
use crate::config::Scenario;
use crate::noise::{IntegratedOu, Ou, normal, quantize, random_walk_interval};
use std::f64::consts::TAU;

#[derive(Debug, Clone, Copy)]
pub struct PlantSample {
    pub phase_s: f64,
    pub fractional_frequency: f64,
    pub free_frequency: f64,
    pub applied_frequency: f64,
    pub ambient_c: f64,
    pub oven_c: f64,
    pub crystal_c: f64,
    pub heater_w: f64,
    pub supply_v: f64,
}

pub trait ClockPlant {
    fn state(&self) -> PlantSample;
    fn advance(
        &mut self,
        command: f64,
        sample: u64,
        time_s: f64,
        dt: f64,
        effects: crate::coupling::Effects,
    ) -> PlantSample;
}

pub struct Plant<'a> {
    cfg: &'a Scenario,
    state: PlantSample,
    ambient: Ou,
    supply: IntegratedOu,
    flicker: Vec<IntegratedOu>,
    rw: f64,
    heater_integral: f64,
    actuator: f64,
}
impl<'a> Plant<'a> {
    pub fn new(cfg: &'a Scenario) -> Self {
        let o = &cfg.oscillator;
        let t = &cfg.thermal;
        let initial_heater = ((t.initial_oven_c - t.ambient_c) / t.heater_k_per_w)
            .clamp(t.heater_min_w, t.heater_max_w);
        Self {
            cfg,
            state: PlantSample {
                phase_s: o.initial_phase_s,
                fractional_frequency: o.initial_fractional_frequency,
                free_frequency: o.initial_fractional_frequency,
                applied_frequency: 0.0,
                ambient_c: t.ambient_c,
                oven_c: t.initial_oven_c,
                crystal_c: t.initial_oven_c,
                heater_w: initial_heater,
                supply_v: 0.0,
            },
            ambient: Ou::default(),
            supply: IntegratedOu::default(),
            flicker: vec![IntegratedOu::default(); o.flicker_tau_s.len()],
            rw: 0.0,
            heater_integral: initial_heater,
            actuator: 0.0,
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
    ) -> PlantSample {
        let t = &self.cfg.thermal;
        let o = &self.cfg.oscillator;
        let z = |source, channel| normal(self.cfg.seed, source, channel, sample);
        let ambient = t.ambient_c
            + effects.ambient_k
            + t.ambient_daily_amplitude_k * (TAU * time_s / t.ambient_period_s).sin()
            + self.ambient.advance(
                t.ambient_noise_k,
                t.ambient_noise_correlation_s,
                dt,
                z(100, 0),
            );
        let sensed = quantize(
            self.state.oven_c + effects.sensor_k + t.sensor_noise_k * z(101, 0),
            t.sensor_resolution_k,
        );
        let error = t.setpoint_c - sensed;
        let candidate = self.heater_integral + t.ki_w_per_k_s * dt * error;
        let output = candidate + t.kp_w_per_k * error;
        if (output >= t.heater_min_w && output <= t.heater_max_w)
            || (output > t.heater_max_w && error < 0.0)
            || (output < t.heater_min_w && error > 0.0)
        {
            self.heater_integral = candidate;
        }
        let heater = quantize(
            (self.heater_integral + t.kp_w_per_k * error).clamp(t.heater_min_w, t.heater_max_w),
            t.heater_step_w,
        )
        .clamp(t.heater_min_w, t.heater_max_w);
        // Exact solution of two cascaded first-order poles for piecewise constant
        // ambient and heater power, including the coincident-pole limit.
        let target = ambient + t.heater_k_per_w * (heater + effects.heater_w);
        let oven0 = self.state.oven_c;
        let crystal0 = self.state.crystal_c;
        let a = (-dt / t.oven_tau_s).exp();
        let b = (-dt / t.crystal_tau_s).exp();
        let oven = target + (oven0 - target) * a;
        let coupling =
            if (t.oven_tau_s - t.crystal_tau_s).abs() < 1e-8 * t.oven_tau_s.max(t.crystal_tau_s) {
                dt / t.crystal_tau_s * b
            } else {
                t.oven_tau_s / (t.oven_tau_s - t.crystal_tau_s) * (a - b)
            };
        let crystal = target + (crystal0 - target) * b + (oven0 - target) * coupling;
        let rw = random_walk_interval(self.rw, o.rw_fm, dt, [z(102, 0), z(107, 0)]);
        self.rw = rw.endpoint;
        let flicker: f64 = self
            .flicker
            .iter_mut()
            .zip(&o.flicker_tau_s)
            .enumerate()
            .map(|(i, (pole, &tau))| {
                let key = i as u64;
                pole.advance(
                    o.flicker_fm_per_pole,
                    tau,
                    dt,
                    [z(108, key), z(103, key), z(109, key)],
                )
                .mean
            })
            .sum();
        let supply = self.supply.advance(
            o.supply_noise_v,
            o.supply_correlation_s,
            dt,
            [z(110, 0), z(104, 0), z(111, 0)],
        );
        let temp = 0.5 * (crystal0 + crystal) - o.turnover_c;
        let free = o.initial_fractional_frequency
            + o.aging_per_s * (time_s + 0.5 * dt)
            + o.white_fm_1s / dt.sqrt() * z(105, 0)
            + rw.mean
            + flicker
            + o.linear_tempco_per_k * temp
            + o.quadratic_tempco_per_k2 * temp.powi(2)
            + o.cubic_tempco_per_k3 * temp.powi(3)
            + o.supply_tempco_per_v * (supply.mean + effects.supply_v)
            + effects.oscillator_frequency;
        let target_command = o.actuator_gain
            * quantize(
                command.clamp(-o.actuator_range, o.actuator_range),
                o.actuator_step,
            )
            .clamp(-o.actuator_range, o.actuator_range);
        let actuator0 = self.actuator;
        let decay = -(-dt / o.actuator_tau_s).exp_m1();
        self.actuator += decay * (target_command - self.actuator);
        let applied = target_command
            + (actuator0 - target_command) * o.actuator_tau_s / dt * decay
            + o.actuator_noise / dt.sqrt() * z(106, 0)
            + effects.actuator_frequency;
        let frequency = free + applied;
        self.state = PlantSample {
            phase_s: self.state.phase_s + frequency * dt,
            fractional_frequency: frequency,
            free_frequency: free,
            applied_frequency: applied,
            ambient_c: ambient,
            oven_c: oven,
            crystal_c: crystal,
            heater_w: heater + effects.heater_w,
            supply_v: supply.endpoint + effects.supply_v,
        };
        self.state
    }
}
