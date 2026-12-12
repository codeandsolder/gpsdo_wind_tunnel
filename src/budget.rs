//! Conditional small-signal stochastic noise budget at receiver epochs.
//! Independent sources add in power; shared ambient paths add coherently.
use crate::config::{ControlMode, Scenario};
use crate::noise::{IntegratedOuStep, OuStep};
use crate::numeric::{SquareSum, count_f64, positive_product};
use crate::response::{Frequency, LinearModel};
use rustfft::num_complex::Complex64 as Complex;
use serde::Serialize;
use std::f64::consts::{PI, TAU};

const SOURCES: [&str; 10] = [
    "white_fm",
    "flicker_fm",
    "random_walk_fm",
    "supply_fm",
    "actuator_noise",
    "ambient_correlated_thermal_and_rf",
    "oven_sensor",
    "timestamp_jitter",
    "common_satellite_clock",
    "rf_delay_noise",
];

#[derive(Debug, Clone, Serialize)]
#[expect(
    clippy::struct_field_names,
    reason = "total and per-source phase power densities must both retain physical units"
)]
pub struct BudgetPoint {
    pub frequency_hz: f64,
    pub total_phase_psd_s2_per_hz: f64,
    pub phase_psd_s2_per_hz: Vec<f64>,
}
#[derive(Debug, Clone, Serialize)]
pub struct AllanBudget {
    pub tau_s: f64,
    pub total_adev: f64,
    pub component_adev: Vec<f64>,
    pub component_variance_fraction: Vec<f64>,
}
#[derive(Debug, Clone, Serialize)]
pub struct NoiseBudget {
    pub receiver_period_s: f64,
    pub integration_bins: usize,
    pub thermal_alias_count: u32,
    pub temperature_slope_per_k: f64,
    pub sources: Vec<String>,
    pub assumptions: Vec<String>,
    pub points: Vec<BudgetPoint>,
    pub allan: Vec<AllanBudget>,
}

/// Sampled and interval-averaged OU source spectra. Keep the
/// amplitudes separate from the transfer functions until forming power.
struct SampledOu {
    sigma: f64,
    step: OuStep,
}

impl SampledOu {
    fn new(sigma: f64, tau: f64, dt: f64) -> Self {
        Self {
            sigma,
            step: OuStep::new(dt, tau),
        }
    }

    fn amplitude(&self, dt: f64, f: Frequency, gain: f64) -> f64 {
        let denominator = f.pole(self.step.response).norm();
        positive_product(
            [
                std::f64::consts::SQRT_2,
                dt.sqrt(),
                self.sigma,
                self.step.innovation,
                gain,
            ],
            [denominator],
        )
    }
}

struct IntegratedSource {
    sigma: f64,
    step: IntegratedOuStep,
    response: f64,
}

impl IntegratedSource {
    fn new(sigma: f64, tau: f64, dt: f64) -> Self {
        Self {
            sigma,
            step: IntegratedOuStep::new(dt, tau),
            response: -(-dt / tau).exp_m1(),
        }
    }

    fn amplitude(&self, dt: f64, f: Frequency, gain: f64, conversion: f64) -> f64 {
        if self.sigma == 0.0 || gain == 0.0 || conversion == 0.0 {
            return 0.0;
        }
        let coeff = self.step;
        // The OU pole denominator is z-1 + (1-a), not z-a with a
        // rounded to one when its time constant is very long.
        let h = Complex::from(coeff.mean_gain * coeff.endpoint_std).fdiv(f.pole(self.response))
            + Complex::from(coeff.correlated);
        let amplitude = coeff.bridge.hypot(h.norm());
        positive_product(
            [
                std::f64::consts::SQRT_2,
                dt.sqrt(),
                self.sigma,
                gain,
                conversion.abs(),
                amplitude,
            ],
            [],
        )
    }
}
fn temperature_slope(cfg: &Scenario) -> f64 {
    let t = cfg.thermal.setpoint_c - cfg.thermal.sensor_bias_k - cfg.oscillator.turnover_c;
    (3.0 * cfg.oscillator.cubic_tempco_per_k3 * t).mul_add(
        t,
        (2.0 * cfg.oscillator.quadratic_tempco_per_k2)
            .mul_add(t, cfg.oscillator.linear_tempco_per_k),
    )
}

struct BudgetModel<'a> {
    cfg: &'a Scenario,
    linear: LinearModel,
    slope: f64,
    tempco: f64,
    period: f64,
    flicker: Vec<IntegratedSource>,
    supply: IntegratedSource,
    ambient: SampledOu,
    common_clock: SampledOu,
    rf_delay: Vec<SampledOu>,
}

impl<'a> BudgetModel<'a> {
    fn new(cfg: &'a Scenario, slope: f64, period: f64) -> Result<Self, String> {
        let o = &cfg.oscillator;
        let t = &cfg.thermal;
        let rx = &cfg.rx;
        Ok(Self {
            cfg,
            linear: LinearModel::new(cfg)?,
            slope,
            tempco: rx.stages.iter().map(|s| s.delay_tempco_s_per_k).sum(),
            period,
            flicker: o
                .flicker_tau_s
                .iter()
                .enumerate()
                .filter_map(|(i, &tau)| {
                    let sigma = o.flicker_amplitude(i);
                    (sigma > 0.0).then(|| IntegratedSource::new(sigma, tau, period))
                })
                .collect(),
            supply: IntegratedSource::new(o.supply_noise_v, o.supply_correlation_s, period),
            ambient: SampledOu::new(t.ambient_noise_k, t.ambient_noise_correlation_s, cfg.step_s),
            common_clock: SampledOu::new(
                cfg.sky.common_clock_sigma_s,
                cfg.sky.common_clock_correlation_s,
                period,
            ),
            rf_delay: rx
                .stages
                .iter()
                .filter(|s| s.delay_noise_s > 0.0)
                .map(|s| SampledOu::new(s.delay_noise_s, s.delay_correlation_s, period))
                .collect(),
        })
    }

    fn thermal_amplitude(&self, cycles: f64, clock: crate::response::ClockTransfers) -> [f64; 2] {
        let t = &self.cfg.thermal;
        let dt = self.cfg.step_s;
        let ambient_enabled = t.ambient_noise_k > 0.0 && (self.slope != 0.0 || self.tempco != 0.0);
        let sensor_enabled = t.sensor_noise_k > 0.0 && self.slope != 0.0;
        if !ambient_enabled && !sensor_enabled {
            return [0.0; 2];
        }
        let m = self.cfg.receiver_period_steps;
        let mut ambient = SquareSum::default();
        let mut sensor = SquareSum::default();
        for k in 0..m {
            let (base_cycles, average) = trailing_average(cycles, k, m);
            let f = Frequency::new(base_cycles);
            let midpoint = (Complex::from(1.0) + f.z) * Complex::from(0.5);
            let common = clock.free_frequency_end * average * midpoint * Complex::from(self.slope);
            let thermal = self.linear.thermal_at(f);
            if ambient_enabled {
                let path = common * thermal.ambient_complex
                    + clock.reference_bias * Complex::from(self.tempco);
                ambient.add(self.ambient.amplitude(dt, f, path.norm()));
            }
            if sensor_enabled {
                sensor.add(white_amplitude(
                    t.sensor_noise_k,
                    dt,
                    (common * thermal.sensor_complex).norm(),
                ));
            }
        }
        [ambient.norm(), sensor.norm()]
    }

    fn source_amplitudes(&self, frequency_hz: f64) -> Option<[f64; SOURCES.len()]> {
        let o = &self.cfg.oscillator;
        let cycles = frequency_hz * self.period;
        let f = Frequency::new(cycles);
        let clock = self.linear.clock(frequency_hz)?;
        let free = clock.free_frequency;
        let reference = clock.reference;
        let [ambient, sensor] = self.thermal_amplitude(cycles, clock);
        let flicker = square_norm(
            self.flicker
                .iter()
                .map(|mode| mode.amplitude(self.period, f, free, 1.0)),
        );
        let rf_delay = square_norm(
            self.rf_delay
                .iter()
                .map(|mode| mode.amplitude(self.period, f, reference)),
        );
        // Brownian FM bridge and endpoint innovations are independent.
        let (sin, cos) = (PI * cycles).sin_cos();
        let rw = positive_product(
            [
                std::f64::consts::SQRT_2,
                o.rw_fm,
                self.period,
                free,
                (cos * 0.5).hypot(sin / 12.0_f64.sqrt()),
            ],
            [sin.abs()],
        );
        Some([
            white_amplitude(o.white_fm_1s, 1.0, free),
            flicker,
            rw,
            self.supply
                .amplitude(self.period, f, free, o.supply_tempco_per_v),
            white_amplitude(o.actuator_noise, 1.0, free),
            ambient,
            sensor,
            white_amplitude(
                self.cfg.rx.timestamp_jitter_s,
                self.period,
                clock.measurement,
            ),
            self.common_clock.amplitude(self.period, f, reference),
            rf_delay,
        ])
    }
}

fn white_amplitude(sigma: f64, dt: f64, gain: f64) -> f64 {
    positive_product([std::f64::consts::SQRT_2, dt.sqrt(), sigma, gain], [])
}

fn square_norm(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut norm = SquareSum::default();
    for value in values {
        norm.add(value);
    }
    norm.norm()
}

/// M-point trailing boxcar at one alias of the receiver frequency.
/// Work in dimensionless cycles so adding half the sample rate cannot
/// round a tiny nonzero base frequency to DC. The numerator is evaluated
/// using the receiver-frequency remainder, not a nearly integral alias.
fn trailing_average(cycles: f64, k: u32, m: u32) -> (f64, Complex) {
    let count = f64::from(m);
    let unfolded = cycles + f64::from(k);
    let wrapped = unfolded > 0.5 * count;
    let index = if wrapped {
        i64::from(k) - i64::from(m)
    } else {
        i64::from(k)
    };
    let base = if wrapped {
        (cycles - f64::from(m - k)) / count
    } else {
        unfolded / count
    };
    let half = PI * base;
    let numerator = (PI * cycles).sin();
    let magnitude = if half == 0.0 {
        1.0
    } else {
        let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
        sign * numerator / (count * half.sin())
    };
    (
        base,
        Complex::from(magnitude) * Complex::cis(-half * (count - 1.0)),
    )
}

/// Generate a sampled phase-noise budget and Allan deviation from linearized
/// spectra, conditioned on stable, unsaturated, continuously locked operation.
///
/// # Errors
/// Invalid scenario, unsupported Kalman controller, inadequate quadrature
/// resolution or excessive alias/integration workload.
pub fn analyze(cfg: &Scenario, taus_s: &[f64], bins: usize) -> Result<NoiseBudget, String> {
    cfg.validate()?;
    if !matches!(
        cfg.oscillator.actuator_transfer,
        crate::actuator_curve::Curve::Linear
    ) || !matches!(
        cfg.oscillator.actuator_calibration,
        crate::actuator_curve::Curve::Linear
    ) {
        return Err("nonlinear actuator transfer requires a selected operating point; use nonlinear trace spectra and paired studies".into());
    }
    if matches!(cfg.rx.source, crate::replay::ReferenceSource::Replay { .. }) {
        return Err("empirical reference replay is not a stationary analytic noise model; use spectrum and paired simulations".into());
    }
    if matches!(cfg.controller.mode, ControlMode::Kalman) {
        return Err(
            "analytic budget requires PI or free-running controller; use trace spectra for Kalman"
                .into(),
        );
    }
    let period = cfg.step_s * f64::from(cfg.receiver_period_steps);
    if taus_s.is_empty()
        || !(1024..=2_000_000).contains(&bins)
        || bins.saturating_mul(cfg.receiver_period_steps as usize) > 60_000_000
    {
        return Err("invalid noise budget grid or alias workload".into());
    }
    for &tau in taus_s {
        let steps = tau / period;
        if !steps.is_finite()
            || steps < 1.0
            || (steps - steps.round()).abs() > 1e-8
            || steps * 8.0 > count_f64(bins)
        {
            return Err(format!(
                "tau {tau} s must be on receiver grid with at least eight integration bins per tau step"
            ));
        }
    }
    let slope = temperature_slope(cfg);
    let nyquist = 0.5 / period;
    let df = nyquist / count_f64(bins);
    if !slope.is_finite() || !nyquist.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err("unrepresentable noise budget frequency grid or temperature slope".into());
    }
    let model = BudgetModel::new(cfg, slope, period)?;
    let mut variance = vec![[SquareSum::default(); SOURCES.len()]; taus_s.len()];
    let root_df = df.sqrt();
    for k in 0..bins {
        let f = (count_f64(k) + 0.5) * df;
        let amplitudes = model
            .source_amplitudes(f)
            .ok_or("missing linear transfer")?;
        if amplitudes.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("nonfinite linear noise spectrum".into());
        }
        for (&tau, row) in taus_s.iter().zip(&mut variance) {
            let window = (PI * (f * tau)).sin();
            let window = window.abs();
            for (sum, amplitude) in row.iter_mut().zip(amplitudes) {
                let value =
                    positive_product([amplitude, 8.0_f64.sqrt(), window, window, root_df], [tau]);
                if !value.is_finite() {
                    return Err("unrepresentable integrated Allan contribution".into());
                }
                sum.add(value);
            }
        }
    }
    let points = spectrum_points(&model, nyquist)?;
    let allan = taus_s
        .iter()
        .zip(variance)
        .map(|(&tau, v)| {
            let components = v.map(SquareSum::norm);
            let mut norm = SquareSum::default();
            for component in components {
                norm.add(component);
            }
            let total = norm.norm();
            if !total.is_finite() || components.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite integrated Allan deviation".to_owned());
            }
            Ok(AllanBudget {
                tau_s: tau,
                total_adev: total,
                component_adev: components.to_vec(),
                component_variance_fraction: components
                    .map(|a| {
                        if total > 0.0 {
                            (a / total).powi(2)
                        } else {
                            0.0
                        }
                    })
                    .to_vec(),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(NoiseBudget{receiver_period_s:period,integration_bins:bins,thermal_alias_count:cfg.receiver_period_steps,
        temperature_slope_per_k:slope,sources:SOURCES.map(str::to_owned).to_vec(),points,allan,
        assumptions:vec![
            "Stable unsaturated PI or free-running clock; fixed locked receiver channels, stationary steady-state tracking.".into(),
            "Exact sampled/integrated white FM, OU FM and random-walk FM spectra; free-running phase and random walk use generalized spectra for Allan differences.".into(),
            "Oven linearized at setpoint; ambient OU drives both crystal and RF delay coherently, with multirate aliases included.".into(),
            "Includes independent timestamp jitter, common satellite clock and RF delay OU; excludes geometry-dependent orbit/clock/atmosphere/multipath errors, tracking thermal noise, slips and outages.".into(),
            "Excludes DAC/sensor quantization and DAC switching phase impulses, deterministic aging and daily temperature, arbitrary coupling ports and nonlinear interactions. Compare with nonlinear simulations; do not treat as a complete error budget.".into(),
        ]})
}

fn spectrum_points(model: &BudgetModel<'_>, nyquist: f64) -> Result<Vec<BudgetPoint>, String> {
    let mut points = Vec::with_capacity(512);
    let low = (1.0 / model.cfg.duration_s / 100.0).min(nyquist * 1e-5);
    if !low.is_finite() || low <= 0.0 {
        return Err("unrepresentable output noise frequency grid".into());
    }
    for k in 0..512 {
        let f = (low.ln() + (nyquist.ln() - low.ln()) * f64::from(k) / 511.0)
            .exp()
            .min(nyquist);
        let amplitudes = model
            .source_amplitudes(f)
            .ok_or("missing linear transfer")?;
        let psd = amplitudes.map(|a| a * a);
        if psd.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("nonfinite output noise spectrum".into());
        }
        let total: f64 = psd.iter().sum();
        if !total.is_finite() {
            return Err("nonfinite total phase noise spectrum".into());
        }
        points.push(BudgetPoint {
            frequency_hz: f,
            total_phase_psd_s2_per_hz: total,
            phase_psd_s2_per_hz: psd.to_vec(),
        });
    }
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::{Complex, TAU, trailing_average};

    #[test]
    fn alias_boxcar_matches_direct_finite_sum_at_each_alias() {
        for m in [1, 2, 3, 5, 16, 31] {
            for cycles in [1e-20, 1e-8, 0.123, 0.49, 0.5] {
                let mut total_power = 0.0;
                for k in 0..m {
                    let (base, response) = trailing_average(cycles, k, m);
                    let reference = (0..m)
                        .map(|n| Complex::cis(-TAU * base * f64::from(n)))
                        .sum::<Complex>()
                        / f64::from(m);
                    assert!((response - reference).norm() < 1e-13);
                    total_power += response.norm_sqr();
                    if k == 0 && cycles < 1e-10 {
                        assert!(base > 0.0);
                    }
                }
                // Independent aliases of white input have exactly conserved
                // total boxcar PSD weight under this normalization.
                assert!((total_power - 1.0).abs() < 1e-13);
            }
        }
    }
}
