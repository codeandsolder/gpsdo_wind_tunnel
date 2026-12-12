//! Isolated, sampled phase-modulation characterization of the tuning path.
//!
//! The comparison is an ideal continuous actuator with the same analog gain
//! and pole. Neither GNSS nor intrinsic oscillator noise enters this test.
use crate::numeric::count_f64;
use crate::{
    actuator::{Actuator, Modulation},
    config::Scenario,
    spectrum::{Signal, WelchConfig, welch},
};
use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub command: f64,
    pub sample_period_s: f64,
    pub duration_s: f64,
    pub warmup_s: f64,
    pub segment_samples: usize,
}

#[derive(Debug, Clone, Serialize)]
#[expect(
    clippy::struct_field_names,
    reason = "spectral columns explicitly encode their physical units"
)]
pub struct SpectralPoint {
    pub frequency_hz: f64,
    pub phase_psd_rad2_per_hz: f64,
    /// Small-angle one-sided sideband density relative to the carrier.
    /// Missing for large modulation or zero power, rather than -infinity.
    pub ssb_dbc_per_hz: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub options: Options,
    pub modulation: Modulation,
    pub carrier_hz: f64,
    pub dac_step: f64,
    pub actuator_tau_s: f64,
    pub switch_phase_s_per_lsb: f64,
    pub switch_signed_phase_s_per_lsb: f64,
    pub switching_poles: Vec<crate::actuator_curve::SwitchingPole>,
    pub transfer: crate::actuator_curve::Curve,
    pub calibration: crate::actuator_curve::Curve,
    pub analyzed_samples: usize,
    pub mean_frequency_error: f64,
    pub frequency_error_centered_rms: f64,
    pub max_sampled_analog_endpoint_error: f64,
    pub centered_detrended_phase_rms_s: f64,
    pub detrended_phase_peak_to_peak_s: f64,
    pub centered_phase_rms_rad: f64,
    pub small_angle_ssb_power_dbc: Option<f64>,
    pub code_activity_per_s: f64,
    pub switching_phase_rate: f64,
    pub resolution_hz: f64,
    pub equivalent_noise_bandwidth_hz: f64,
    pub accepted_segments: usize,
    pub strongest_spectral_peaks: Vec<SpectralPoint>,
    pub assumptions: Vec<String>,
}

pub struct ResultData {
    pub report: Report,
    pub spectrum: Vec<SpectralPoint>,
}

fn grid_index(time: f64, step: f64) -> Option<usize> {
    let n = time / step;
    ((0.0..=2_000_000.0).contains(&n) && (n - n.round()).abs() < 1e-7)
        .then(|| n.round().to_usize())
        .flatten()
}

fn db(power: f64) -> Option<f64> {
    (power.is_finite() && power > 0.0).then(|| 10.0 * power.log10())
}

struct ProbeTrace {
    phase_samples: Vec<f64>,
    freq_samples: Vec<f64>,
    phase: f64,
    activity: f64,
    switching: f64,
    max_analog: f64,
}

fn sample_probe(cfg: &Scenario, opt: Options) -> Result<ProbeTrace, String> {
    let o = &cfg.oscillator;
    if !opt.sample_period_s.is_finite()
        || opt.sample_period_s <= 0.0
        || !opt.command.is_finite()
        || opt.command.abs() > o.actuator_range
    {
        return Err("invalid actuator probe command or sample interval".into());
    }
    let count = grid_index(opt.duration_s, opt.sample_period_s)
        .ok_or("probe duration must align with sample grid (up to 2 million samples)")?;
    let warmup = grid_index(opt.warmup_s, opt.sample_period_s)
        .ok_or("probe warmup must align with sample grid")?;
    let n = count
        .checked_sub(warmup)
        .ok_or("probe warmup exceeds duration")?;
    if !(8..=1_048_576).contains(&opt.segment_samples)
        || !opt.segment_samples.is_power_of_two()
        || n < opt.segment_samples
    {
        return Err(
            "probe requires enough post-warmup samples for a power-of-two Welch segment".into(),
        );
    }
    Actuator::validate(o, opt.duration_s)?;
    let ideal_cfg = crate::config::Oscillator {
        actuator_step: 0.0,
        actuator_modulation: Modulation::Nearest,
        actuator_switch_phase_s_per_lsb: 0.0,
        actuator_switch_signed_phase_s_per_lsb: 0.0,
        actuator_switching_poles: Vec::new(),
        actuator_transfer: crate::actuator_curve::Curve::Linear,
        actuator_calibration: crate::actuator_curve::Curve::Linear,
        ..o.clone()
    };
    let mut actual = Actuator::new(o, cfg.seed);
    let mut ideal = Actuator::new(&ideal_cfg, cfg.seed);
    let mut phase = 0.0;
    let mut phase_samples = Vec::with_capacity(n);
    let mut freq_samples = Vec::with_capacity(n);
    let mut activity = 0.0;
    let mut switching = 0.0;
    let mut max_analog = 0.0_f64;
    let dt = opt.sample_period_s;
    for i in 0..count {
        let start = count_f64(i) * dt;
        let a = actual.advance(opt.command, start, dt);
        let b = ideal.advance(opt.command, start, dt);
        let error = a.mean - b.mean;
        if i >= warmup {
            phase = error.mul_add(dt, phase);
            phase_samples.push(phase);
            freq_samples.push(error);
            activity += a.code_activity;
            switching += a.switching_phase_s;
            max_analog = max_analog.max((a.endpoint - b.endpoint).abs());
        }
    }
    Ok(ProbeTrace {
        phase_samples,
        freq_samples,
        phase,
        activity,
        switching,
        max_analog,
    })
}

fn strongest_peaks(points: &[SpectralPoint]) -> Vec<SpectralPoint> {
    let mut peaks: Vec<_> = points
        .windows(3)
        .filter(|&p| {
            p[1].phase_psd_rad2_per_hz > p[0].phase_psd_rad2_per_hz
                && p[1].phase_psd_rad2_per_hz >= p[2].phase_psd_rad2_per_hz
                && p[1].phase_psd_rad2_per_hz > 0.0
        })
        .map(|p| p[1].clone())
        .collect();
    peaks.sort_by(|a, b| b.phase_psd_rad2_per_hz.total_cmp(&a.phase_psd_rad2_per_hz));
    peaks.truncate(10);
    peaks
}

/// Characterize a constant requested tuning command.
///
/// Choose the observation cadence independently. The analog state is integrated at exact DAC
/// events, even when the observation grid is not aligned with them.
///
/// # Errors
/// Invalid experiment dimensions, command, actuator parameters or spectrum.
pub fn characterize(cfg: &Scenario, opt: Options) -> Result<ResultData, String> {
    let o = &cfg.oscillator;
    let ProbeTrace {
        phase_samples,
        freq_samples,
        phase,
        activity,
        switching,
        max_analog,
    } = sample_probe(cfg, opt)?;
    let dt = opt.sample_period_s;
    let n = phase_samples.len();
    let span = count_f64(n) * dt;
    let bias = phase / span;
    let freq_rms =
        (freq_samples.iter().map(|x| (x - bias).powi(2)).sum::<f64>() / count_f64(n)).sqrt();
    // Remove the mean frequency offset separately. A DC tuning bias is not
    // phase modulation around the actual offset carrier.
    let mut residual: Vec<_> = phase_samples
        .iter()
        .enumerate()
        .map(|(i, x)| x - bias * count_f64(i + 1) * dt)
        .collect();
    let mean = residual.iter().sum::<f64>() / count_f64(n);
    for x in &mut residual {
        *x -= mean;
    }
    let rms = (residual.iter().map(|x| x * x).sum::<f64>() / count_f64(n)).sqrt();
    let (lo, hi) = residual
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
            (lo.min(x), hi.max(x))
        });
    let conversion = TAU * o.nominal_hz;
    let phase_rad: Vec<_> = residual.iter().map(|x| Some(conversion * x)).collect();
    let small_angle = conversion * lo.abs().max(hi.abs()) <= 0.1;
    let spec = welch(
        &[Signal {
            name: "residual_phase",
            unit: "rad",
            values: &phase_rad,
        }],
        WelchConfig {
            step_s: dt,
            segment_samples: opt.segment_samples,
            hop_samples: opt.segment_samples / 2,
        },
    )?;
    let density = &spec
        .auto
        .first()
        .ok_or("missing actuator probe spectrum")?
        .density;
    let points: Vec<_> = spec
        .frequencies_hz
        .iter()
        .zip(density)
        .map(|(&f, &p)| SpectralPoint {
            frequency_hz: f,
            phase_psd_rad2_per_hz: p,
            ssb_dbc_per_hz: if small_angle && f > 0.0 {
                db(p * 0.5)
            } else {
                None
            },
        })
        .collect();
    let peaks = strongest_peaks(&points);
    let radians = rms * conversion;
    let report=Report{
        options:opt,modulation:o.actuator_modulation,carrier_hz:o.nominal_hz,
        dac_step:o.actuator_step,actuator_tau_s:o.actuator_tau_s,
        switch_phase_s_per_lsb:o.actuator_switch_phase_s_per_lsb,
        switch_signed_phase_s_per_lsb:o.actuator_switch_signed_phase_s_per_lsb,
        switching_poles:o.actuator_switching_poles.clone(),
        transfer:o.actuator_transfer.clone(),
        calibration:o.actuator_calibration.clone(),
        analyzed_samples:n,mean_frequency_error:bias,frequency_error_centered_rms:freq_rms,
        max_sampled_analog_endpoint_error:max_analog,centered_detrended_phase_rms_s:rms,
        detrended_phase_peak_to_peak_s:hi-lo,centered_phase_rms_rad:radians,
        small_angle_ssb_power_dbc:if small_angle{db(0.5*radians*radians)}else{None},
        code_activity_per_s:activity/span,switching_phase_rate:switching/span,
        resolution_hz:spec.resolution_hz,equivalent_noise_bandwidth_hz:spec.equivalent_noise_bandwidth_hz,
        accepted_segments:spec.accepted_segments,strongest_spectral_peaks:peaks,
        assumptions:vec![
            "Constant requested tuning command, same continuous ideal analog gain and pole, no oscillator/environment/GNSS noise. Switching phase includes signed and rectified LSB increments and decaying frequency transients.".into(),
            "Analog trajectory is integrated at DAC ticks; reported ripple and spectra are sampled at the observation grid and can alias above its Nyquist frequency. Inspect sufficiently fast samples before interpreting tones.".into(),
            "Mean frequency bias is removed before phase modulation analysis. Hann Welch density is not integrated spur power; small-angle SSB density = one-sided phase PSD / 2. Integrated small-angle SSB power uses time-domain detrended phase variance.".into(),
        ],
    };
    Ok(ResultData {
        report,
        spectrum: points,
    })
}
