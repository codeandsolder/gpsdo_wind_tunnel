//! Conditional small-signal stochastic noise budget at receiver epochs.
//! Independent sources add in power; shared ambient paths add coherently.
use crate::config::{ControlMode, Scenario};
use crate::noise::IntegratedOuStep;
use crate::numeric::count_f64;
use crate::response::{clock_transfers, thermal_transfers};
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

fn sampled_ou_psd(sigma: f64, tau: f64, dt: f64, f: f64) -> f64 {
    if sigma == 0.0 {
        return 0.0;
    }
    let r = dt / tau;
    let a = (-r).exp();
    let d = -(-r).exp_m1();
    let denominator = (4.0 * a).mul_add((PI * f * dt).sin().powi(2), d * d);
    2.0 * dt * sigma.powi(2) * (-(-2.0 * r).exp_m1()) / denominator
}

fn integrated_ou_psd(sigma: f64, tau: f64, dt: f64, f: f64) -> f64 {
    if sigma == 0.0 {
        return 0.0;
    }
    let coeff = IntegratedOuStep::new(dt, tau);
    let z = Complex::cis(TAU * f * dt);
    let h = Complex::from(coeff.mean_gain * coeff.endpoint_std)
        .fdiv(z - Complex::from(coeff.endpoint_gain))
        + Complex::from(coeff.correlated);
    2.0 * dt * sigma.powi(2) * coeff.bridge.mul_add(coeff.bridge, h.norm().powi(2))
}

fn rw_psd(diffusion: f64, dt: f64, f: f64) -> f64 {
    if diffusion == 0.0 {
        return 0.0;
    }
    let angle = PI * f * dt;
    // Generalized spectrum of interval-averaged Brownian FM. The independent
    // bridge is essential at frequencies near Nyquist.
    2.0 * diffusion.powi(2)
        * dt.powi(2)
        * 0.25f64.mul_add((angle.cos() / angle.sin()).powi(2), 1.0 / 12.0)
}

fn temperature_slope(cfg: &Scenario) -> f64 {
    let t = cfg.thermal.setpoint_c - cfg.thermal.sensor_bias_k - cfg.oscillator.turnover_c;
    (3.0 * cfg.oscillator.cubic_tempco_per_k3 * t).mul_add(
        t,
        (2.0 * cfg.oscillator.quadratic_tempco_per_k2)
            .mul_add(t, cfg.oscillator.linear_tempco_per_k),
    )
}

fn source_psd(cfg: &Scenario, f: f64, slope: f64) -> Option<[f64; SOURCES.len()]> {
    let o = &cfg.oscillator;
    let t = &cfg.thermal;
    let dt = cfg.step_s;
    let period = dt * f64::from(cfg.receiver_period_steps);
    let clock = clock_transfers(cfg, f)?;
    let free = clock.free_frequency.powi(2);
    let reference = clock.reference.powi(2);
    let mut ambient = 0.0;
    let mut sensor = 0.0;
    let tempco = cfg
        .rx
        .stages
        .iter()
        .map(|s| s.delay_tempco_s_per_k)
        .sum::<f64>();
    // Exact alias sum for a sampled base-rate input: the receiver sees a
    // boxcar average of interval FM, and an instantaneous RF delay sample.
    // The two ambient paths are coherent for each alias; combine amplitudes
    // before power, including the sign of the clock correction.
    if (t.ambient_noise_k > 0.0 && (slope != 0.0 || tempco != 0.0))
        || (t.sensor_noise_k > 0.0 && slope != 0.0)
    {
        let fs = 1.0 / dt;
        let m = f64::from(cfg.receiver_period_steps);
        for k in 0..cfg.receiver_period_steps {
            let alias = fs.mul_add(
                -0.5,
                fs.mul_add(0.5, f + f64::from(k) / period).rem_euclid(fs),
            );
            let base_angle = TAU * alias * dt;
            let base_z = Complex::cis(base_angle);
            // Preserve the actual phase of the M-point trailing boxcar.
            let half = base_angle * 0.5;
            let magnitude = (half * m).sin() / (m * half.sin());
            let average = Complex::from(magnitude) * Complex::cis(-half * (m - 1.0));
            let midpoint = (Complex::from(1.0) + base_z) * Complex::from(0.5);
            let thermal = thermal_transfers(cfg, alias);
            let common = clock.free_frequency_end * average * midpoint * Complex::from(slope);
            let ambient_path =
                common * thermal.ambient_complex + clock.reference_bias * Complex::from(tempco);
            ambient = ambient_path.norm().powi(2).mul_add(
                sampled_ou_psd(t.ambient_noise_k, t.ambient_noise_correlation_s, dt, alias),
                ambient,
            );
            sensor = ((common * thermal.sensor_complex).norm().powi(2) * 2.0 * dt)
                .mul_add(t.sensor_noise_k.powi(2), sensor);
        }
    }
    let flicker = o
        .flicker_tau_s
        .iter()
        .enumerate()
        .map(|(i, &tau)| integrated_ou_psd(o.flicker_amplitude(i), tau, period, f))
        .sum::<f64>();
    let rf_delay = cfg
        .rx
        .stages
        .iter()
        .map(|s| sampled_ou_psd(s.delay_noise_s, s.delay_correlation_s, period, f))
        .sum::<f64>();
    Some([
        free * 2.0 * o.white_fm_1s.powi(2),
        free * flicker,
        free * rw_psd(o.rw_fm, period, f),
        free * o.supply_tempco_per_v.powi(2)
            * integrated_ou_psd(o.supply_noise_v, o.supply_correlation_s, period, f),
        free * 2.0 * o.actuator_noise.powi(2),
        ambient,
        sensor,
        clock.measurement.powi(2) * 2.0 * period * cfg.rx.timestamp_jitter_s.powi(2),
        reference
            * sampled_ou_psd(
                cfg.sky.common_clock_sigma_s,
                cfg.sky.common_clock_correlation_s,
                period,
                f,
            ),
        reference * rf_delay,
    ])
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
    let mut variance = vec![[0.0; SOURCES.len()]; taus_s.len()];
    for k in 0..bins {
        let f = (count_f64(k) + 0.5) * df;
        let psd = source_psd(cfg, f, slope).ok_or("missing linear transfer")?;
        if psd.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("nonfinite linear noise spectrum".into());
        }
        for (&tau, row) in taus_s.iter().zip(&mut variance) {
            let weighting = 8.0 * (PI * f * tau).sin().powi(4) / tau.powi(2) * df;
            for (sum, power) in row.iter_mut().zip(psd) {
                *sum = f64::mul_add(power, weighting, *sum);
            }
        }
    }
    let points = spectrum_points(cfg, slope, nyquist)?;
    let allan = taus_s
        .iter()
        .zip(variance)
        .map(|(&tau, v)| {
            let total: f64 = v.iter().sum();
            if !total.is_finite() || v.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err("nonfinite integrated Allan variance".to_owned());
            }
            Ok(AllanBudget {
                tau_s: tau,
                total_adev: total.sqrt(),
                component_adev: v.map(f64::sqrt).to_vec(),
                component_variance_fraction: v
                    .map(|p| if total > 0.0 { p / total } else { 0.0 })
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

fn spectrum_points(cfg: &Scenario, slope: f64, nyquist: f64) -> Result<Vec<BudgetPoint>, String> {
    let mut points = Vec::with_capacity(512);
    let low = (1.0 / cfg.duration_s / 100.0).min(nyquist * 1e-5);
    for k in 0..512 {
        let f = (low.ln() + (nyquist.ln() - low.ln()) * f64::from(k) / 511.0)
            .exp()
            .min(nyquist);
        let psd = source_psd(cfg, f, slope).ok_or("missing linear transfer")?;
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
