//! Small-signal discrete-time frequency response around unsaturated operation.
//! The GPSDO response isolates the PI clock loop; receiver tracking and nonlinear
//! phenomena are evaluated by the observation-domain time simulation.
use crate::config::{ControlMode, Scenario};
use serde::Serialize;
use std::f64::consts::TAU;
use std::ops::{Add, Div, Mul, Sub};

#[derive(Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}
impl Complex {
    fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
    fn unit(phase: f64) -> Self {
        let (im, re) = phase.sin_cos();
        Self { re, im }
    }
    fn abs(self) -> f64 {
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
            re: self.re * b.re - self.im * b.im,
            im: self.re * b.im + self.im * b.re,
        }
    }
}
impl Div for Complex {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let d = b.re * b.re + b.im * b.im;
        Self {
            re: (self.re * b.re + self.im * b.im) / d,
            im: (self.im * b.re - self.re * b.im) / d,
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
            while phase - pp > 180.0 {
                phase -= 360.0;
            }
            while phase - pp < -180.0 {
                phase += 360.0;
            }
            if unity.is_none() && pg >= 1.0 && gain < 1.0 {
                let w = pg.ln() / (pg.ln() - gain.ln());
                unity = Some((pf.ln() + w * (f.ln() - pf.ln())).exp());
                pm = Some(180.0 + pp + w * (phase - pp));
            }
            if minus.is_none() && pp > -180.0 && phase <= -180.0 {
                let w = (-180.0 - pp) / (phase - pp);
                minus = Some((pf.ln() + w * (f.ln() - pf.ln())).exp());
                gm = Some(-20.0 * (pg.log10() + w * (gain.log10() - pg.log10())));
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

/// Frequency response over the smaller of the plant and receiver Nyquist
/// intervals. Margins are sampled diagnostics, not a proof of closed-loop stability.
pub fn analyze(cfg: &Scenario, points: usize) -> Result<Response, String> {
    cfg.validate()?;
    if !(16..=100_000).contains(&points) {
        return Err("response requires 16–100000 points".into());
    }
    let dt = cfg.step_s;
    let period = dt * f64::from(cfg.receiver_period_steps);
    let hi = 0.49 / period;
    let lo = (1.0 / cfg.duration_s / 10.0).min(hi * 1e-4);
    let mut out = Vec::with_capacity(points);
    let mut gps = Vec::new();
    let mut oven = Vec::new();
    let t = &cfg.thermal;
    for i in 0..points {
        let f = (lo.ln() + (hi.ln() - lo.ln()) * i as f64 / (points - 1) as f64).exp();
        let z = Complex::unit(TAU * f * dt);
        let one = Complex::real(1.0);
        let p = first_pole(t.oven_tau_s, dt, z);
        let a = (-dt / t.oven_tau_s).exp();
        let b = (-dt / t.crystal_tau_s).exp();
        let k = if (t.oven_tau_s - t.crystal_tau_s).abs() < 1e-8 * t.oven_tau_s.max(t.crystal_tau_s)
        {
            dt / t.crystal_tau_s * b
        } else {
            t.oven_tau_s / (t.oven_tau_s - t.crystal_tau_s) * (a - b)
        };
        // Exact cascaded RC ZOH (includes input feedthrough in the crystal state update).
        let cascade = (Complex::real(k) * p + Complex::real(1.0 - b - k)) / (z - Complex::real(b));
        let heater = Complex::real(t.heater_k_per_w);
        let oc = pi(t.kp_w_per_k, t.ki_w_per_k_s, dt, z);
        let ol = p * heater * oc;
        let os = one / (one + ol);
        oven.push((f, ol));
        let mut row = ResponsePoint {
            frequency_hz: f,
            open_loop_gain: None,
            open_loop_phase_deg: None,
            phase_disturbance_gain: None,
            measurement_phase_to_output_gain: None,
            free_frequency_to_phase_s: None,
            oven_open_loop_gain: Some(ol.abs()),
            oven_open_loop_phase_deg: Some(ol.phase().to_degrees()),
            ambient_to_crystal_gain: Some((cascade * os).abs()),
            sensor_noise_to_crystal_gain: Some((cascade * heater * oc * os).abs()),
            heater_noise_to_crystal_k_per_w: Some((cascade * heater * os).abs()),
        };
        let z = Complex::unit(TAU * f * period);
        let plant_free = Complex::real(period) / (z - one);
        if matches!(cfg.controller.mode, ControlMode::Pi) {
            let tau = cfg.oscillator.actuator_tau_s;
            let a = (-period / tau).exp();
            let b = tau * (1.0 - a);
            let plant = Complex::real(cfg.oscillator.actuator_gain)
                * (Complex::real(period - b)
                    + Complex::real(b) * Complex::real(1.0 - a) / (z - Complex::real(a)))
                / (z - one);
            let w = TAU / cfg.controller.natural_period_s;
            let control = pi(2.0 * cfg.controller.damping * w, w * w, period, z);
            let delay = Complex::unit(-TAU * f * period * f64::from(cfg.rx.latency_epochs));
            let l = plant * control * delay;
            let s = one / (one + l);
            gps.push((f, l));
            row.open_loop_gain = Some(l.abs());
            row.open_loop_phase_deg = Some(l.phase().to_degrees());
            row.phase_disturbance_gain = Some(s.abs());
            row.measurement_phase_to_output_gain = Some((plant * control * s).abs());
            row.free_frequency_to_phase_s = Some((plant_free * s).abs());
        } else if matches!(cfg.controller.mode, ControlMode::FreeRunning) {
            row.phase_disturbance_gain = Some(1.0);
            row.measurement_phase_to_output_gain = Some(0.0);
            row.free_frequency_to_phase_s = Some(plant_free.abs());
        }
        out.push(row);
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
