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
    let mut log_precision = [f64::NEG_INFINITY; MAX_SIGNALS];
    let mut scale = [0.0; MAX_SIGNALS];
    for (i, s) in signals.iter().enumerate() {
        if mask & (1 << i) == 0 {
            continue;
        }
        let p = (std::f64::consts::LN_10 / 10.0).mul_add(
            s.cn0_offset_db,
            2.0_f64.mul_add(s.code_rms_bandwidth_hz.ln(), -s.dll_bandwidth_hz.ln()),
        );
        let a = ionosphere_scale(s.carrier_hz);
        if !p.is_finite() || !a.is_finite() || a <= 0.0 || s.carrier_hz <= 0.0 {
            return None;
        }
        log_precision[i] = p;
        scale[i] = a;
    }
    // Cauchy-Binet expansion of the two-constraint weighted normal equations:
    // the optimum is a mixture of two-band IF combinations, weighted by
    // p_i p_j (a_j-a_i)^2. This avoids subtracting nearly equal moments
    // when the strongest band dominates the precision by many decades.
    let pairs = || {
        (0..signals.len()).flat_map(|i| {
            (i + 1..signals.len()).filter_map(move |j| {
                let d = scale[j] - scale[i];
                let log_weight = 2.0_f64.mul_add(d.abs().ln(), log_precision[i] + log_precision[j]);
                log_weight.is_finite().then_some((i, j, d, log_weight))
            })
        })
    };
    let max_log = pairs().map(|(_, _, _, log)| log).reduce(f64::max)?;
    let mut total = 0.0;
    for (i, j, d, log_weight) in pairs() {
        let w = (log_weight - max_log).exp();
        total += w;
        result[i] = w.mul_add(scale[j] / d, result[i]);
        result[j] = w.mul_add(-scale[i] / d, result[j]);
    }
    for w in &mut result {
        *w /= total;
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
    // Use the ordinary inexpensive formula when all intermediate quantities
    // are normal. For extreme ratios, evaluate the same expression in log
    // space so representable standard deviations survive.
    let cn0 = 10_f64.powf(cn0_dbhz / 10.0);
    let code_ratio = signal.dll_bandwidth_hz / cn0;
    let carrier_ratio = signal.pll_bandwidth_hz / cn0;
    let integration = 2.0 * signal.coherent_integration_s * cn0;
    let carrier_factor = 1.0 + 1.0 / integration;
    let code = C / (TAU * signal.code_rms_bandwidth_hz) * code_ratio.sqrt();
    let carrier = C / signal.carrier_hz / TAU * (carrier_ratio * carrier_factor).sqrt();
    if [
        cn0,
        code_ratio,
        carrier_ratio,
        integration,
        carrier_factor,
        code,
        carrier,
    ]
    .into_iter()
    .all(f64::is_normal)
    {
        return ThermalNoise {
            code_sigma_m: code,
            carrier_sigma_m: carrier,
        };
    }
    let log_cn0 = cn0_dbhz * (std::f64::consts::LN_10 / 10.0);
    let log_c = (C / TAU).ln();
    let log_extra = -std::f64::consts::LN_2 - signal.coherent_integration_s.ln() - log_cn0;
    // log(1 + exp(x)) without overflow.
    let log_factor = log_extra.max(0.0) + (-log_extra.abs()).exp().ln_1p();
    ThermalNoise {
        code_sigma_m: (0.5_f64.mul_add(
            signal.dll_bandwidth_hz.ln() - log_cn0,
            log_c - signal.code_rms_bandwidth_hz.ln(),
        ))
        .exp(),
        carrier_sigma_m: (0.5_f64.mul_add(
            signal.pll_bandwidth_hz.ln() - log_cn0 + log_factor,
            log_c - signal.carrier_hz.ln(),
        ))
        .exp(),
    }
}
