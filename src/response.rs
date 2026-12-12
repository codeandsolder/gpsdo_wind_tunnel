//! Small-signal discrete-time frequency response around unsaturated operation.
//!
//! The GPSDO response isolates the PI clock loop; receiver tracking and nonlinear
//! phenomena are evaluated by the observation-domain time simulation.
use crate::config::{ControlMode, ObservationMode, Scenario};
use crate::numeric::count_f64;
use serde::Serialize;
use std::f64::consts::TAU;
use std::ops::{Add, Div, Mul, Sub};

#[derive(Clone, Copy)]
pub(crate) struct Complex {
    re: f64,
    im: f64,
}
impl Complex {
    pub(crate) const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
    pub(crate) fn unit(phase: f64) -> Self {
        let (im, re) = phase.sin_cos();
        Self { re, im }
    }
    pub(crate) fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn phase(self) -> f64 {
        self.im.atan2(self.re)
    }
}
impl Add for Complex {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            re: self.re + b.re,
            im: self.im + b.im,
        }
    }
}
impl Sub for Complex {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self {
            re: self.re - b.re,
            im: self.im - b.im,
        }
    }
}
impl Mul for Complex {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self {
            re: self.im.mul_add(-b.im, self.re * b.re),
            im: self.im.mul_add(b.re, self.re * b.im),
        }
    }
}
impl Div for Complex {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let d = b.im.mul_add(b.im, b.re * b.re);
        Self {
            re: self.im.mul_add(b.im, self.re * b.re) / d,
            im: self.re.mul_add(-b.im, self.im * b.re) / d,
        }
    }
}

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
        let gain = l.abs();
        min = min.min((Complex::real(1.0) + l).abs());
        let mut phase = l.phase().to_degrees();
        if let Some((pf, pg, pp)) = previous {
            let delta = phase - pp;
            if delta > 180.0 {
                phase = 360.0f64.mul_add(-((delta - 180.0) / 360.0).ceil(), phase);
            } else if delta < -180.0 {
                phase = 360.0f64.mul_add(((-180.0 - delta) / 360.0).ceil(), phase);
            }
            if unity.is_none() && pg >= 1.0 && gain < 1.0 {
                let w = pg.ln() / (pg.ln() - gain.ln());
                unity = Some(f64::mul_add(w, f.ln() - pf.ln(), pf.ln()).exp());
                pm = Some(f64::mul_add(w, phase - pp, 180.0 + pp));
            }
            if minus.is_none() && pp > -180.0 && phase <= -180.0 {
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
            Some(1.0 / min)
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
    Complex::real(kp) + Complex::real(ki * dt) * z / (z - Complex::real(1.0))
}
fn first_pole(tau: f64, dt: f64, z: Complex) -> Complex {
    let a = (-dt / tau).exp();
    Complex::real(1.0 - a) / (z - Complex::real(a))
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
        return Complex::real(1.0);
    }
    // At a valid steady epoch the DLL/PLL states incorporate the current
    // input, so their ZOH transfer has a numerator z, not a sample delay.
    let sampled_pole = |bandwidth: f64| {
        let a = (-4.0 * bandwidth * period).exp();
        Complex::real(1.0 - a) * z / (z - Complex::real(a))
    };
    let weights = crate::signal::weights(
        &cfg.rx.signals,
        crate::signal::full_mask(cfg.rx.signals.len()),
    );
    let Some(weights) = weights else {
        return Complex::real(f64::NAN);
    };
    let code = cfg
        .rx
        .signals
        .iter()
        .zip(weights)
        .fold(Complex::real(0.0), |a, (s, w)| {
            a + Complex::real(w) * sampled_pole(s.dll_bandwidth_hz)
        });
    let carrier = cfg
        .rx
        .signals
        .iter()
        .zip(weights)
        .fold(Complex::real(0.0), |a, (s, w)| {
            a + Complex::real(w) * sampled_pole(s.pll_bandwidth_hz)
        });
    match cfg.rx.measurement_mode {
        ObservationMode::Code => code,
        ObservationMode::CarrierSmoothedCode => {
            let alpha = (period / cfg.rx.hatch_window_s).min(1.0);
            let beta = Complex::real(1.0 - alpha);
            let inv_z = Complex::real(1.0) / z;
            (Complex::real(alpha) * code + beta * (Complex::real(1.0) - inv_z) * carrier)
                / (Complex::real(1.0) - beta * inv_z)
        }
    }
}

pub(crate) fn clock_transfers(cfg: &Scenario, frequency_hz: f64) -> Option<ClockTransfers> {
    let period = cfg.step_s * f64::from(cfg.receiver_period_steps);
    let z_step = Complex::unit(TAU * frequency_hz * period);
    let one = Complex::real(1.0);
    let plant_free = Complex::real(period) / (z_step - one);
    let tracking = tracking(cfg, period, z_step);
    match cfg.controller.mode {
        ControlMode::Pi => {
            let tau = cfg.oscillator.actuator_tau_s;
            let pole = (-period / tau).exp();
            let integral = tau * (-(-period / tau).exp_m1());
            let plant = Complex::real(cfg.oscillator.actuator_gain)
                * (Complex::real(period - integral)
                    + Complex::real(integral) * Complex::real(1.0 - pole)
                        / (z_step - Complex::real(pole)))
                / (z_step - one);
            let natural_rad_s = TAU / cfg.controller.natural_period_s;
            let control = pi(
                2.0 * cfg.controller.damping * natural_rad_s,
                natural_rad_s * natural_rad_s,
                period,
                z_step,
            );
            let delay =
                Complex::unit(-TAU * frequency_hz * period * f64::from(cfg.rx.latency_epochs));
            let forward = plant * control * delay;
            let open_loop = forward * tracking;
            let sensitivity = one / (one + open_loop);
            Some(ClockTransfers {
                open_loop: Some(open_loop),
                disturbance: sensitivity.abs(),
                measurement: (forward * sensitivity).abs(),
                reference: (open_loop * sensitivity).abs(),
                free_frequency: (plant_free * sensitivity).abs(),
                tracking: tracking.abs(),
                free_frequency_end: plant_free * sensitivity * z_step,
                reference_bias: Complex::real(-1.0) * open_loop * sensitivity,
            })
        }
        ControlMode::FreeRunning => Some(ClockTransfers {
            open_loop: None,
            disturbance: 1.0,
            measurement: 0.0,
            reference: 0.0,
            free_frequency: plant_free.abs(),
            tracking: tracking.abs(),
            free_frequency_end: plant_free * z_step,
            reference_bias: Complex::real(0.0),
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
    let z_step = Complex::unit(TAU * frequency_hz * dt);
    let one = Complex::real(1.0);
    let oven_pole = first_pole(thermal.oven_tau_s, dt, z_step);
    let crystal_decay = (-dt / thermal.crystal_tau_s).exp();
    let coupling =
        crate::dynamics::cascade_coupling(dt, [thermal.oven_tau_s, thermal.crystal_tau_s]);
    let cascade = (Complex::real(coupling) * oven_pole
        + Complex::real(1.0 - crystal_decay - coupling))
        / (z_step - Complex::real(crystal_decay));
    let heater = Complex::real(thermal.heater_k_per_w);
    let oc = pi(thermal.kp_w_per_k, thermal.ki_w_per_k_s, dt, z_step);
    let ol = oven_pole * heater * oc;
    let os = one / (one + ol);
    ThermalTransfers {
        open_loop: ol,
        ambient: (cascade * os).abs(),
        sensor: (cascade * heater * oc * os).abs(),
        heater: (cascade * heater * os).abs(),
        ambient_complex: cascade * os,
        sensor_complex: Complex::real(-1.0) * cascade * heater * oc * os,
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
    let mut out = Vec::with_capacity(points);
    let mut gps = Vec::new();
    let mut oven = Vec::new();
    for i in 0..points {
        let f = (lo.ln() + (hi.ln() - lo.ln()) * count_f64(i) / count_f64(points - 1)).exp();
        let thermal = thermal_transfers(cfg, f);
        oven.push((f, thermal.open_loop));
        let clock = clock_transfers(cfg, f);
        if let Some(l) = clock.and_then(|c| c.open_loop) {
            gps.push((f, l));
        }
        out.push(ResponsePoint {
            frequency_hz: f,
            open_loop_gain: clock.and_then(|c| c.open_loop).map(Complex::abs),
            open_loop_phase_deg: clock
                .and_then(|c| c.open_loop)
                .map(|l| l.phase().to_degrees()),
            phase_disturbance_gain: clock.map(|c| c.disturbance),
            measurement_phase_to_output_gain: clock.map(|c| c.measurement),
            reference_phase_to_output_gain: clock.map(|c| c.reference),
            receiver_common_tracking_gain: clock.map(|c| c.tracking),
            free_frequency_to_phase_s: clock.map(|c| c.free_frequency),
            oven_open_loop_gain: Some(thermal.open_loop.abs()),
            oven_open_loop_phase_deg: Some(thermal.open_loop.phase().to_degrees()),
            ambient_to_crystal_gain: Some(thermal.ambient),
            sensor_noise_to_crystal_gain: Some(thermal.sensor),
            heater_noise_to_crystal_k_per_w: Some(thermal.heater),
        });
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
