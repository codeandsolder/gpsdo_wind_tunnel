//! Small-signal discrete-time frequency response around unsaturated operation.
//!
//! The GPSDO response isolates the PI clock loop; receiver tracking and nonlinear
//! phenomena are evaluated by the observation-domain time simulation.
use crate::config::{ControlMode, ObservationMode, Scenario};
use crate::dynamics::{CascadeStep, FirstOrderStep};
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
/// Unit-circle evaluation retaining the small real part of z-1. Computing
/// cos(angle)-1 directly loses it near DC and near very slow sampled poles.
#[derive(Clone, Copy)]
pub(crate) struct Frequency {
    pub(crate) cycles: f64,
    pub(crate) half_sin: f64,
    pub(crate) half_cos: f64,
    pub(crate) z: Complex,
    pub(crate) delta: Complex,
}

impl Frequency {
    pub(crate) fn new(cycles: f64) -> Self {
        let (sin, cos) = (std::f64::consts::PI * cycles).sin_cos();
        let delta = Complex::new(-2.0 * sin * sin, 2.0 * sin * cos);
        Self {
            cycles,
            half_sin: sin,
            half_cos: cos,
            z: Complex::from(1.0) + delta,
            delta,
        }
    }

    pub(crate) fn pole(self, response: f64) -> Complex {
        self.delta + Complex::from(response)
    }
}

fn pi(kp: f64, ki_dt: f64, f: Frequency) -> Complex {
    if ki_dt == 0.0 {
        Complex::from(kp)
    } else {
        Complex::from(kp) + (Complex::from(ki_dt) * f.z).fdiv(f.delta)
    }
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

#[derive(Clone, Copy)]
struct TrackingBand {
    weight: f64,
    dll_response: f64,
    pll_response: f64,
}

struct TrackingModel {
    bands: Vec<TrackingBand>,
    hatch_alpha: Option<f64>,
    replay: bool,
}

impl TrackingModel {
    fn new(cfg: &Scenario, period: f64) -> Result<Self, String> {
        let weights = crate::signal::weights(
            &cfg.rx.signals,
            crate::signal::full_mask(cfg.rx.signals.len()),
        )
        .ok_or("invalid linear receiver combination")?;
        Ok(Self {
            bands: cfg
                .rx
                .signals
                .iter()
                .zip(weights)
                .map(|(s, weight)| TrackingBand {
                    weight,
                    dll_response: -(-4.0 * (s.dll_bandwidth_hz * period)).exp_m1(),
                    pll_response: -(-4.0 * (s.pll_bandwidth_hz * period)).exp_m1(),
                })
                .collect(),
            hatch_alpha: matches!(
                cfg.rx.measurement_mode,
                ObservationMode::CarrierSmoothedCode
            )
            .then_some((period / cfg.rx.hatch_window_s).min(1.0)),
            replay: matches!(cfg.rx.source, crate::replay::ReferenceSource::Replay { .. }),
        })
    }

    fn transfer(&self, f: Frequency) -> Complex {
        if self.replay {
            return Complex::from(1.0);
        }
        // Tracking incorporates the current input: numerator z rather than a delay.
        let sampled = |response| (Complex::from(response) * f.z).fdiv(f.pole(response));
        let code = self.bands.iter().fold(Complex::from(0.0), |sum, band| {
            sum + Complex::from(band.weight) * sampled(band.dll_response)
        });
        let Some(alpha) = self.hatch_alpha else {
            return code;
        };
        let carrier = self.bands.iter().fold(Complex::from(0.0), |sum, band| {
            sum + Complex::from(band.weight) * sampled(band.pll_response)
        });
        let beta = Complex::from(1.0 - alpha);
        let difference = f.delta.conj();
        (Complex::from(alpha) * code - beta * difference * carrier)
            .fdiv(Complex::from(alpha) - beta * difference)
    }
}

struct ClockModel {
    mode: ControlMode,
    period: f64,
    tracking: TrackingModel,
    actuator: FirstOrderStep,
    actuator_gain: f64,
    kp: f64,
    ki_dt: f64,
    latency: f64,
}

impl ClockModel {
    fn new(cfg: &Scenario) -> Result<Self, String> {
        let period = cfg.step_s * f64::from(cfg.receiver_period_steps);
        let natural = TAU / cfg.controller.natural_period_s;
        Ok(Self {
            mode: cfg.controller.mode,
            period,
            tracking: TrackingModel::new(cfg, period)?,
            actuator: FirstOrderStep::new(period, cfg.oscillator.actuator_tau_s),
            actuator_gain: cfg.oscillator.actuator_gain,
            kp: 2.0 * cfg.controller.damping * natural,
            ki_dt: natural * (natural * period),
            latency: f64::from(cfg.rx.latency_epochs),
        })
    }

    fn transfer(&self, f: Frequency) -> Option<ClockTransfers> {
        let one = Complex::from(1.0);
        let plant_free = Complex::from(self.period).fdiv(f.delta);
        let tracking = self.tracking.transfer(f);
        match self.mode {
            ControlMode::Pi => {
                let step = self.actuator;
                // The exact interval mean uses the initial state plus the
                // current input; avoid tau*(1-exp(-period/tau)).
                let mean_transfer = Complex::from(step.mean_response)
                    + Complex::from(step.mean_gain * step.response).fdiv(f.pole(step.response));
                let plant = plant_free * Complex::from(self.actuator_gain) * mean_transfer;
                let control = pi(self.kp, self.ki_dt, f);
                let delay = Complex::cis(-TAU * f.cycles * self.latency);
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
                    free_frequency_end: plant_free * sensitivity * f.z,
                    reference_bias: -open_loop * sensitivity,
                })
            }
            ControlMode::FreeRunning => Some(ClockTransfers {
                open_loop: None,
                disturbance: 1.0,
                measurement: 0.0,
                reference: 0.0,
                free_frequency: plant_free.norm(),
                tracking: tracking.norm(),
                free_frequency_end: plant_free * f.z,
                reference_bias: Complex::from(0.0),
            }),
            ControlMode::Kalman => None,
        }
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

struct ThermalModel {
    step: CascadeStep,
    transfer: [f64; 2],
    heater: f64,
    kp: f64,
    ki_dt: f64,
}

impl ThermalModel {
    fn new(cfg: &Scenario) -> Self {
        let thermal = &cfg.thermal;
        let dt = cfg.step_s;
        let step = CascadeStep::new(dt, [thermal.oven_tau_s, thermal.crystal_tau_s]);
        Self {
            step,
            transfer: step.transfer(),
            heater: thermal.heater_k_per_w,
            kp: thermal.kp_w_per_k,
            ki_dt: thermal.ki_w_per_k_s * dt,
        }
    }

    fn transfer(&self, f: Frequency) -> ThermalTransfers {
        let one = Complex::from(1.0);
        let oven_response = self.step.oven.response;
        let oven_pole = Complex::from(oven_response).fdiv(f.pole(oven_response));
        let [coupling, target] = self.transfer;
        let cascade = (Complex::from(coupling) * oven_pole + Complex::from(target))
            .fdiv(f.pole(self.step.crystal.response));
        let heater = Complex::from(self.heater);
        let oc = pi(self.kp, self.ki_dt, f);
        let ol = oven_pole * heater * oc;
        let os = (one + ol).finv();
        let ambient_complex = cascade * os;
        let sensor_complex = -ambient_complex * heater * oc;
        ThermalTransfers {
            open_loop: ol,
            ambient: ambient_complex.norm(),
            sensor: sensor_complex.norm(),
            heater: (ambient_complex * heater).norm(),
            ambient_complex,
            sensor_complex,
        }
    }
}

/// Shared precomputed sampled linear model for response sweeps and budgets.
pub(crate) struct LinearModel {
    clock: ClockModel,
    thermal: ThermalModel,
    dt: f64,
}

impl LinearModel {
    pub(crate) fn new(cfg: &Scenario) -> Result<Self, String> {
        Ok(Self {
            clock: ClockModel::new(cfg)?,
            thermal: ThermalModel::new(cfg),
            dt: cfg.step_s,
        })
    }

    pub(crate) fn clock(&self, frequency_hz: f64) -> Option<ClockTransfers> {
        self.clock_at(Frequency::new(frequency_hz * self.clock.period))
    }

    pub(crate) fn clock_at(&self, f: Frequency) -> Option<ClockTransfers> {
        self.clock.transfer(f)
    }

    pub(crate) fn thermal(&self, frequency_hz: f64) -> ThermalTransfers {
        self.thermal
            .transfer(Frequency::new(frequency_hz * self.dt))
    }

    pub(crate) fn thermal_at(&self, f: Frequency) -> ThermalTransfers {
        self.thermal.transfer(f)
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
    let model = LinearModel::new(cfg)?;
    let mut out = Vec::with_capacity(points);
    let mut gps = Vec::with_capacity(points);
    let mut oven = Vec::with_capacity(points);
    for i in 0..points {
        let f = (lo.ln() + (hi.ln() - lo.ln()) * count_f64(i) / count_f64(points - 1)).exp();
        let thermal = model.thermal(f);
        oven.push((f, thermal.open_loop));
        let clock = model.clock(f);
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

#[cfg(test)]
mod tests {
    use super::{Frequency, LinearModel, Scenario};
    use crate::config::{ControlMode, ObservationMode};

    #[test]
    fn slow_poles_retain_dc_gain_below_machine_epsilon() -> Result<(), String> {
        let mut cfg = Scenario::default();
        cfg.controller.mode = ControlMode::FreeRunning;
        cfg.thermal.kp_w_per_k = 0.0;
        cfg.thermal.ki_w_per_k_s = 0.0;
        cfg.thermal.oven_tau_s = 1e20;
        cfg.thermal.crystal_tau_s = 1e20;
        cfg.rx.measurement_mode = ObservationMode::Code;
        cfg.rx.signals[0].dll_bandwidth_hz = 2.5e-21;
        let model = LinearModel::new(&cfg)?;
        // At angular frequency 1/tau, a single pole has 1/sqrt(2)
        // gain and two equal cascaded poles have 1/2 gain.
        let cycles = 1e-20 / std::f64::consts::TAU;
        let thermal = model.thermal_at(Frequency::new(cycles));
        assert!((thermal.ambient - 0.5).abs() < 1e-14);
        let clock = model.clock(cycles).ok_or("missing clock response")?;
        assert!((clock.tracking - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-14);
        Ok(())
    }
}
