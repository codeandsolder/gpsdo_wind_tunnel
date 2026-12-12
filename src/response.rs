//! Small-signal discrete-time frequency response around unsaturated operation.
//!
//! The GPSDO response isolates the PI clock loop; receiver tracking and nonlinear
//! phenomena are evaluated by the observation-domain time simulation.
use crate::config::{ControlMode, ObservationMode, Scenario};
use crate::numeric::count_f64;
use rustfft::num_complex::Complex64 as Complex;
use serde::Serialize;
use std::f64::consts::TAU;

#[derive(Debug, Clone, Serialize)]
pub struct ResponsePoint {
    pub frequency_hz: f64,
    pub open_loop_gain: Option<f64>,
    pub open_loop_phase_deg: Option<f64>,
    pub phase_disturbance_gain: Option<f64>,
    pub measurement_phase_to_output_gain: Option<f64>,
    pub reference_phase_to_output_gain: Option<f64>,
    pub receiver_common_tracking_gain: Option<f64>,
    pub free_frequency_to_phase_s: Option<f64>,
    pub oven_open_loop_gain: Option<f64>,
    pub oven_open_loop_phase_deg: Option<f64>,
    pub ambient_to_crystal_gain: Option<f64>,
    pub sensor_noise_to_crystal_gain: Option<f64>,
    pub heater_noise_to_crystal_k_per_w: Option<f64>,
}
impl ResponsePoint {
    fn validate(&self) -> Result<(), String> {
        if [
            self.open_loop_gain,
            self.open_loop_phase_deg,
            self.phase_disturbance_gain,
            self.measurement_phase_to_output_gain,
            self.reference_phase_to_output_gain,
            self.receiver_common_tracking_gain,
            self.free_frequency_to_phase_s,
            self.oven_open_loop_gain,
            self.oven_open_loop_phase_deg,
            self.ambient_to_crystal_gain,
            self.sensor_noise_to_crystal_gain,
            self.heater_noise_to_crystal_k_per_w,
        ]
        .into_iter()
        .flatten()
        .all(f64::is_finite)
        {
            Ok(())
        } else {
            Err(format!(
                "nonfinite frequency response at {} Hz",
                self.frequency_hz
            ))
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LoopSummary {
    pub peak_sensitivity: Option<f64>,
    pub min_distance_to_minus_one: Option<f64>,
    pub first_unity_gain_hz: Option<f64>,
    pub phase_margin_deg: Option<f64>,
    pub first_minus_180_hz: Option<f64>,
    pub gain_margin_db: Option<f64>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Response {
    pub gpsdo: Option<LoopSummary>,
    pub oven: LoopSummary,
    pub points: Vec<ResponsePoint>,
}
fn summary(points: &[(f64, Complex)]) -> LoopSummary {
    let mut min = f64::INFINITY;
    let mut unity = None;
    let mut pm = None;
    let mut minus = None;
    let mut gm = None;
    let mut previous: Option<(f64, f64, f64)> = None;
    for &(f, l) in points {
        let gain = l.norm();
        min = min.min((Complex::from(1.0) + l).norm());
        let mut phase = l.arg().to_degrees();
        if let Some((pf, pg, pp)) = previous {
            let delta = phase - pp;
            if delta > 180.0 {
                phase = 360.0f64.mul_add(-((delta - 180.0) / 360.0).ceil(), phase);
            } else if delta < -180.0 {
                phase = 360.0f64.mul_add(((-180.0 - delta) / 360.0).ceil(), phase);
            }
            if unity.is_none() && pg >= 1.0 && (0.0..1.0).contains(&gain) && gain > 0.0 {
                let w = pg.ln() / (pg.ln() - gain.ln());
                unity = Some(f64::mul_add(w, f.ln() - pf.ln(), pf.ln()).exp());
                pm = Some(f64::mul_add(w, phase - pp, 180.0 + pp));
            }
            if minus.is_none() && pp > -180.0 && phase <= -180.0 && pg > 0.0 && gain > 0.0 {
                let w = (-180.0 - pp) / (phase - pp);
                minus = Some(f64::mul_add(w, f.ln() - pf.ln(), pf.ln()).exp());
                gm = Some(-20.0 * f64::mul_add(w, gain.log10() - pg.log10(), pg.log10()));
            }
        } else if phase > 0.0 {
            phase -= 360.0;
        }
        previous = Some((f, gain, phase));
    }
    LoopSummary {
        peak_sensitivity: if min > 0.0 && min.is_finite() {
            Some(1.0 / min).filter(|v| v.is_finite())
        } else {
            None
        },
        min_distance_to_minus_one: if min.is_finite() { Some(min) } else { None },
        first_unity_gain_hz: unity,
        phase_margin_deg: pm,
        first_minus_180_hz: minus,
        gain_margin_db: gm,
    }
}
fn pi(kp: f64, ki: f64, dt: f64, z: Complex) -> Complex {
    Complex::from(kp) + (Complex::from(ki * dt) * z).fdiv(z - Complex::from(1.0))
}
fn first_pole(tau: f64, dt: f64, z: Complex) -> Complex {
    let ratio = -dt / tau;
    Complex::from(-ratio.exp_m1()).fdiv(z - Complex::from(ratio.exp()))
}

#[derive(Clone, Copy)]
pub(crate) struct ClockTransfers {
    open_loop: Option<Complex>,
    pub(crate) disturbance: f64,
    pub(crate) measurement: f64,
    pub(crate) reference: f64,
    pub(crate) free_frequency: f64,
    pub(crate) tracking: f64,
    pub(crate) free_frequency_end: Complex,
    pub(crate) reference_bias: Complex,
}

fn tracking(cfg: &Scenario, period: f64, z: Complex) -> Complex {
    if matches!(cfg.rx.source, crate::replay::ReferenceSource::Replay { .. }) {
        return Complex::from(1.0);
    }
    // At a valid steady epoch the DLL/PLL states incorporate the current
    // input, so their ZOH transfer has a numerator z, not a sample delay.
    let sampled_pole = |bandwidth: f64| {
        let ratio = -4.0 * bandwidth * period;
        (Complex::from(-ratio.exp_m1()) * z).fdiv(z - Complex::from(ratio.exp()))
    };
    let weights = crate::signal::weights(
        &cfg.rx.signals,
        crate::signal::full_mask(cfg.rx.signals.len()),
    );
    let Some(weights) = weights else {
        return Complex::from(f64::NAN);
    };
    let code = cfg
        .rx
        .signals
        .iter()
        .zip(weights)
        .fold(Complex::from(0.0), |a, (s, w)| {
            a + Complex::from(w) * sampled_pole(s.dll_bandwidth_hz)
        });
    let carrier = cfg
        .rx
        .signals
        .iter()
        .zip(weights)
        .fold(Complex::from(0.0), |a, (s, w)| {
            a + Complex::from(w) * sampled_pole(s.pll_bandwidth_hz)
        });
    match cfg.rx.measurement_mode {
        ObservationMode::Code => code,
        ObservationMode::CarrierSmoothedCode => {
            let alpha = (period / cfg.rx.hatch_window_s).min(1.0);
            let beta = Complex::from(1.0 - alpha);
            let inv_z = z.conj();
            (Complex::from(alpha) * code + beta * (Complex::from(1.0) - inv_z) * carrier)
                .fdiv(Complex::from(1.0) - beta * inv_z)
        }
    }
}

pub(crate) fn clock_transfers(cfg: &Scenario, frequency_hz: f64) -> Option<ClockTransfers> {
    let period = cfg.step_s * f64::from(cfg.receiver_period_steps);
    let z_step = Complex::cis(TAU * frequency_hz * period);
    let one = Complex::from(1.0);
    let plant_free = Complex::from(period).fdiv(z_step - one);
    let tracking = tracking(cfg, period, z_step);
    match cfg.controller.mode {
        ControlMode::Pi => {
            let tau = cfg.oscillator.actuator_tau_s;
            let ratio = -period / tau;
            let response = -ratio.exp_m1();
            let pole = ratio.exp();
            let integral = tau * response;
            let mean = crate::dynamics::first_order(0.0, 1.0, period, tau).mean;
            let plant = (Complex::from(cfg.oscillator.actuator_gain)
                * (Complex::from(period * mean)
                    + Complex::from(integral * response).fdiv(z_step - Complex::from(pole))))
            .fdiv(z_step - one);
            let natural_rad_s = TAU / cfg.controller.natural_period_s;
            let control = pi(
                2.0 * cfg.controller.damping * natural_rad_s,
                natural_rad_s * natural_rad_s,
                period,
                z_step,
            );
            let delay =
                Complex::cis(-TAU * frequency_hz * period * f64::from(cfg.rx.latency_epochs));
            let forward = plant * control * delay;
            let open_loop = forward * tracking;
            let sensitivity = (one + open_loop).finv();
            Some(ClockTransfers {
                open_loop: Some(open_loop),
                disturbance: sensitivity.norm(),
                measurement: (forward * sensitivity).norm(),
                reference: (open_loop * sensitivity).norm(),
                free_frequency: (plant_free * sensitivity).norm(),
                tracking: tracking.norm(),
                free_frequency_end: plant_free * sensitivity * z_step,
                reference_bias: Complex::from(-1.0) * open_loop * sensitivity,
            })
        }
        ControlMode::FreeRunning => Some(ClockTransfers {
            open_loop: None,
            disturbance: 1.0,
            measurement: 0.0,
            reference: 0.0,
            free_frequency: plant_free.norm(),
            tracking: tracking.norm(),
            free_frequency_end: plant_free * z_step,
            reference_bias: Complex::from(0.0),
        }),
        ControlMode::Kalman => None,
    }
}

pub(crate) struct ThermalTransfers {
    open_loop: Complex,
    pub(crate) ambient: f64,
    pub(crate) sensor: f64,
    pub(crate) heater: f64,
    pub(crate) ambient_complex: Complex,
    pub(crate) sensor_complex: Complex,
}

pub(crate) fn thermal_transfers(cfg: &Scenario, frequency_hz: f64) -> ThermalTransfers {
    let thermal = &cfg.thermal;
    let dt = cfg.step_s;
    let z_step = Complex::cis(TAU * frequency_hz * dt);
    let one = Complex::from(1.0);
    let oven_pole = first_pole(thermal.oven_tau_s, dt, z_step);
    let crystal_ratio = -dt / thermal.crystal_tau_s;
    let crystal_decay = crystal_ratio.exp();
    let coupling =
        crate::dynamics::cascade_coupling(dt, [thermal.oven_tau_s, thermal.crystal_tau_s]);
    let cascade = (Complex::from(coupling) * oven_pole
        + Complex::from(-crystal_ratio.exp_m1() - coupling))
    .fdiv(z_step - Complex::from(crystal_decay));
    let heater = Complex::from(thermal.heater_k_per_w);
    let oc = pi(thermal.kp_w_per_k, thermal.ki_w_per_k_s, dt, z_step);
    let ol = oven_pole * heater * oc;
    let os = (one + ol).finv();
    ThermalTransfers {
        open_loop: ol,
        ambient: (cascade * os).norm(),
        sensor: (cascade * heater * oc * os).norm(),
        heater: (cascade * heater * os).norm(),
        ambient_complex: cascade * os,
        sensor_complex: Complex::from(-1.0) * cascade * heater * oc * os,
    }
}

/// Compute the frequency response up to the smaller Nyquist limit.
///
/// The GPSDO model includes steady locked common-mode DLL/PLL
/// and Hatch tracking, nominal actuator, PI controller and receiver latency.
/// Margins are sampled diagnostics, not a proof of closed-loop stability.
///
/// # Errors
/// Invalid scenario or number of response points.
pub fn analyze(cfg: &Scenario, points: usize) -> Result<Response, String> {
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
    if !(16..=100_000).contains(&points) {
        return Err("response requires 16–100000 points".into());
    }
    let period = cfg.step_s * f64::from(cfg.receiver_period_steps);
    let hi = 0.49 / period;
    let lo = (1.0 / cfg.duration_s / 10.0).min(hi * 1e-4);
    if !hi.is_finite() || !lo.is_finite() || lo <= 0.0 || hi <= lo {
        return Err("unrepresentable frequency response grid".into());
    }
    let mut out = Vec::with_capacity(points);
    let mut gps = Vec::with_capacity(points);
    let mut oven = Vec::with_capacity(points);
    for i in 0..points {
        let f = (lo.ln() + (hi.ln() - lo.ln()) * count_f64(i) / count_f64(points - 1)).exp();
        let thermal = thermal_transfers(cfg, f);
        oven.push((f, thermal.open_loop));
        let clock = clock_transfers(cfg, f);
        if let Some(l) = clock.and_then(|c| c.open_loop) {
            gps.push((f, l));
        }
        let point = ResponsePoint {
            frequency_hz: f,
            open_loop_gain: clock.and_then(|c| c.open_loop).map(Complex::norm),
            open_loop_phase_deg: clock
                .and_then(|c| c.open_loop)
                .map(|l| l.arg().to_degrees()),
            phase_disturbance_gain: clock.map(|c| c.disturbance),
            measurement_phase_to_output_gain: clock.map(|c| c.measurement),
            reference_phase_to_output_gain: clock.map(|c| c.reference),
            receiver_common_tracking_gain: clock.map(|c| c.tracking),
            free_frequency_to_phase_s: clock.map(|c| c.free_frequency),
            oven_open_loop_gain: Some(thermal.open_loop.norm()),
            oven_open_loop_phase_deg: Some(thermal.open_loop.arg().to_degrees()),
            ambient_to_crystal_gain: Some(thermal.ambient),
            sensor_noise_to_crystal_gain: Some(thermal.sensor),
            heater_noise_to_crystal_k_per_w: Some(thermal.heater),
        };
        point.validate()?;
        out.push(point);
    }
    Ok(Response {
        gpsdo: if gps.is_empty() {
            None
        } else {
            Some(summary(&gps))
        },
        oven: summary(&oven),
        points: out,
    })
}
