//! Frequency-specific tracking and statistically weighted ionosphere-free
//! combinations. All code/carrier combinations are formed in metres.
use crate::config::Signal;
use crate::orbit::C;
use std::f64::consts::TAU;

pub const MAX_SIGNALS: usize = 8;
pub const L1_HZ: f64 = 1_575_420_000.0;

#[must_use = "the returned scale determines frequency-dependent ionospheric delay"]
pub fn ionosphere_scale(carrier_hz: f64) -> f64 {
    (L1_HZ / carrier_hz).powi(2)
}

/// Geometrical zenith-to-slant mapping through a spherical thin shell.
#[must_use = "the returned factor maps vertical ionosphere delay to the line of sight"]
pub fn ionosphere_mapping(sin_el: f64, height_m: f64) -> f64 {
    let radius = 6_371_000.0;
    1.0 / (radius / (radius + height_m))
        .powi(2)
        .mul_add(-sin_el.mul_add(-sin_el, 1.0), 1.0)
        .sqrt()
}

/// Smooth approximate neutral-atmosphere mapping. Normalized at zenith.
#[must_use = "the returned factor maps vertical neutral delay to the line of sight"]
pub fn troposphere_mapping(sin_el: f64) -> f64 {
    (1.0_f64 + 0.001).sqrt() / sin_el.mul_add(sin_el, 0.001).sqrt()
}

#[must_use = "the returned bit mask identifies the configured signals"]
pub const fn full_mask(n: usize) -> u16 {
    if n > MAX_SIGNALS { 0 } else { (1_u16 << n) - 1 }
}

/// Minimize nominal independent code variance under ionosphere-free constraints.
///
/// Require sum(w)=1 and sum(w*f^-2)=0. The nominal zenith C/N0 scales deliberately stay constant throughout
/// a continuous combination arc, even with band-specific elevation patterns.
/// This avoids changing the carrier ambiguity coefficients within an arc. The same weights are used for carrier to avoid dispersive divergence.
/// No single-band fallback in an ionosphere-free scenario.
#[must_use = "the returned combination weights determine whether signals can be used"]
pub fn weights(signals: &[Signal], mask: u16) -> Option<[f64; MAX_SIGNALS]> {
    if signals.is_empty() || signals.len() > MAX_SIGNALS || mask & !full_mask(signals.len()) != 0 {
        return None;
    }
    let mut result = [0.0; MAX_SIGNALS];
    if signals.len() == 1 && mask == 1 {
        result[0] = 1.0;
        return Some(result);
    }
    if mask.count_ones() < 2 {
        return None;
    }
    let mut precision = [0.0; MAX_SIGNALS];
    let mut scale = [0.0; MAX_SIGNALS];
    let mut total = 0.0;
    let mut mean = 0.0;
    for (i, s) in signals.iter().enumerate() {
        if mask & (1 << i) == 0 {
            continue;
        }
        // Common code noise constants cancel out of the constrained solve.
        let p = s.code_rms_bandwidth_hz.powi(2) * 10_f64.powf(s.cn0_offset_db / 10.0)
            / s.dll_bandwidth_hz;
        let a = ionosphere_scale(s.carrier_hz);
        precision[i] = p;
        scale[i] = a;
        total += p;
        mean = p.mul_add(a, mean);
    }
    mean /= total;
    let variance = precision
        .iter()
        .zip(scale)
        .map(|(&p, a)| p * (a - mean).powi(2))
        .sum::<f64>()
        / total;
    if !variance.is_finite() || variance <= 0.0 {
        return None;
    }
    for i in 0..signals.len() {
        result[i] = precision[i] / total * (1.0 - mean * (scale[i] - mean) / variance);
    }
    // Reject numerically unresolved constraints (e.g. extreme precision ratios).
    let gain = result.iter().sum::<f64>();
    let dispersive = result.iter().zip(scale).map(|(w, a)| w * a).sum::<f64>();
    (result.iter().all(|w| w.is_finite()) && (gain - 1.0).abs() < 1e-8 && dispersive.abs() < 1e-8)
        .then_some(result)
}

#[derive(Debug, Clone, Copy)]
pub struct ThermalNoise {
    pub code_sigma_m: f64,
    pub carrier_sigma_m: f64,
}
#[must_use = "the returned variances determine tracking and observation noise"]
pub fn thermal_noise(signal: &Signal, cn0_dbhz: f64) -> ThermalNoise {
    let cn0 = 10_f64.powf(cn0_dbhz / 10.0);
    ThermalNoise {
        code_sigma_m: C / (TAU * signal.code_rms_bandwidth_hz)
            * (signal.dll_bandwidth_hz / cn0).sqrt(),
        carrier_sigma_m: C / signal.carrier_hz / TAU
            * (signal.pll_bandwidth_hz / cn0
                * (1.0 + 1.0 / (2.0 * signal.coherent_integration_s * cn0)))
                .sqrt(),
    }
}
