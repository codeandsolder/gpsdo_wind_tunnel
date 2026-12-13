//! Per-satellite multiband residual process.
//!
//! Each independent stationary OU
//! mode has a signed loading on code and carrier for every configured signal.
//! Summing rank-one modes yields positive semidefinite cross-band covariance
//! with different correlation times and arbitrary signed correlations.
use crate::config::Signal;
use crate::noise::{ChannelKey, Ou, OuStep, RandomEpoch};
use crate::signal::MAX_SIGNALS;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Mixing {
    All { gain: f64 },
    Bands { gains: Vec<BandGain> },
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BandGain {
    pub carrier_hz: f64,
    pub gain: f64,
}
impl Mixing {
    #[expect(
        clippy::float_cmp,
        reason = "nominal carrier frequencies are discrete band identifiers, not measurements"
    )]
    fn resolve(&self, signals: &[Signal]) -> Result<[f64; MAX_SIGNALS], String> {
        let mut out = [0.0; MAX_SIGNALS];
        match self {
            Self::All { gain } => {
                if !gain.is_finite() {
                    return Err("nonfinite multipath gain".into());
                }
                out[..signals.len()].fill(*gain);
            }
            Self::Bands { gains } => {
                let mut seen = std::collections::HashSet::new();
                for g in gains {
                    if !g.gain.is_finite() || !(1e8..=1e10).contains(&g.carrier_hz) {
                        return Err("invalid multipath frequency or loading".into());
                    }
                    if !seen.insert(g.carrier_hz.to_bits()) {
                        return Err("duplicate multipath band loading".into());
                    }
                    // The environment may describe more bands than the current
                    // receiver uses; preserve it across single/dual/triple-band studies.
                    if let Some(i) = signals.iter().position(|s| s.carrier_hz == g.carrier_hz) {
                        out[i] = g.gain;
                    }
                }
            }
        }
        Ok(out)
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mode {
    pub correlation_s: f64,
    pub code: Mixing,
    pub carrier: Mixing,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Model {
    /// Common amplitude scale in metres, allowing one paired intervention to
    /// improve all residual paths without altering their relative covariance.
    pub zenith_scale_m: f64,
    pub modes: Vec<Mode>,
}
impl Default for Model {
    fn default() -> Self {
        Self {
            zenith_scale_m: 0.4,
            modes: vec![Mode {
                correlation_s: 60.0,
                code: Mixing::All { gain: 1.0 },
                carrier: Mixing::All { gain: 0.02 },
            }],
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct ResolvedMode {
    correlation_s: f64,
    active: bool,
    code: [f64; MAX_SIGNALS],
    carrier: [f64; MAX_SIGNALS],
}
#[derive(Debug, Clone)]
pub struct Resolved {
    modes: Arc<[ResolvedMode]>,
    bands: usize,
}
impl Model {
    /// Resolve sparse frequency-keyed loadings into the current signal order.
    ///
    /// # Errors
    /// Invalid dimensions, time constants or frequency loadings.
    pub fn resolve(&self, signals: &[Signal]) -> Result<Resolved, String> {
        if signals.is_empty()
            || signals.len() > MAX_SIGNALS
            || self.modes.len() > 128
            || !self.zenith_scale_m.is_finite()
            || self.zenith_scale_m < 0.0
        {
            return Err("invalid multipath model dimensions or amplitude".into());
        }
        let mut frequencies = std::collections::HashSet::with_capacity(signals.len());
        if signals.iter().any(|s| {
            !(1e8..=1e10).contains(&s.carrier_hz) || !frequencies.insert(s.carrier_hz.to_bits())
        }) {
            return Err("invalid or duplicate multipath receiver band".into());
        }
        let mut modes = Vec::with_capacity(self.modes.len());
        for mode in &self.modes {
            if !mode.correlation_s.is_finite() || mode.correlation_s <= 0.0 {
                return Err("invalid multipath mode time constant".into());
            }
            let code = mode.code.resolve(signals)?.map(|x| x * self.zenith_scale_m);
            let carrier = mode
                .carrier
                .resolve(signals)?
                .map(|x| x * self.zenith_scale_m);
            if code.iter().chain(&carrier).any(|x| !x.is_finite()) {
                return Err("multipath loading overflow".into());
            }
            modes.push(ResolvedMode {
                correlation_s: mode.correlation_s,
                active: code.iter().chain(&carrier).any(|&gain| gain != 0.0),
                code,
                carrier,
            });
        }
        Ok(Resolved {
            modes: modes.into(),
            bands: signals.len(),
        })
    }
}
#[derive(Debug, Clone)]
pub struct State {
    sampling: Sampling,
    modes: Vec<(Ou, ChannelKey)>,
}

/// Immutable resolved multipath process at a fixed sampling cadence.
#[derive(Debug, Clone)]
pub struct Sampling {
    model: Resolved,
    steps: Arc<[OuStep]>,
}

impl Sampling {
    #[must_use = "the returned state contains independent residual process states"]
    pub fn state(&self, channel: u64) -> State {
        State {
            sampling: self.clone(),
            modes: (0..self.steps.len())
                .map(|i| {
                    (
                        Ou::default(),
                        ChannelKey::new(channel ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                    )
                })
                .collect(),
        }
    }
}
#[derive(Debug, Clone, Copy, Default)]
pub struct Measurement {
    pub code_m: [f64; MAX_SIGNALS],
    pub carrier_m: [f64; MAX_SIGNALS],
}
#[derive(Debug, Clone, Copy)]
pub struct CombinationVariance {
    pub code_m2: f64,
    pub carrier_difference_m2: f64,
}
impl CombinationVariance {
    pub(crate) fn at_elevation(self, sin_el: f64) -> Self {
        Self {
            code_m2: (self.code_m2 / sin_el) / sin_el,
            carrier_difference_m2: (self.carrier_difference_m2 / sin_el) / sin_el,
        }
    }
}

impl Resolved {
    /// Precompute exact fixed-cadence transitions shared by satellite states.
    ///
    /// # Errors
    /// Invalid sampling interval.
    pub fn sampling(&self, dt: f64) -> Result<Sampling, String> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err("invalid multipath sampling interval".into());
        }
        Ok(Sampling {
            model: self.clone(),
            steps: self
                .modes
                .iter()
                .map(|mode| OuStep::new(dt, mode.correlation_s))
                .collect(),
        })
    }
    /// Exact epoch covariance and adjacent carrier-difference variance of
    /// a linear frequency combination before tracking/Hatch dynamics.
    #[must_use = "the returned variance determines observation weighting"]
    pub fn combination_variance(
        &self,
        weights: [f64; MAX_SIGNALS],
        dt: f64,
        sin_el: f64,
    ) -> CombinationVariance {
        let mut code = 0.0;
        let mut carrier = 0.0;
        for m in self.modes.iter() {
            let sum = |g: [f64; MAX_SIGNALS]| {
                g.into_iter().zip(weights).map(|(x, w)| x * w).sum::<f64>() / sin_el
            };
            code += sum(m.code).powi(2);
            carrier = f64::mul_add(
                2.0 * sum(m.carrier).powi(2),
                -(-dt / m.correlation_s).exp_m1(),
                carrier,
            );
        }
        CombinationVariance {
            code_m2: code,
            carrier_difference_m2: carrier,
        }
    }
    /// Slant variogram of the untracked code process at a fixed elevation.
    /// This is useful for calibration and does not include DLL/PLL noise.
    /// # Errors
    /// Invalid band index, lag, visible elevation, or unrepresentable covariance.
    pub fn code_variogram(
        &self,
        first: usize,
        second: usize,
        lag_s: f64,
        sin_el: f64,
    ) -> Result<[f64; 3], String> {
        if first >= self.bands
            || second >= self.bands
            || !lag_s.is_finite()
            || lag_s < 0.0
            || !(0.0..=1.0).contains(&sin_el)
            || sin_el == 0.0
        {
            return Err("invalid multipath variogram coordinates".into());
        }
        if lag_s == 0.0 {
            return Ok([0.0; 3]);
        }
        let mut out = [0.0; 3];
        for m in self.modes.iter() {
            let a = m.code[first] / sin_el;
            let b = m.code[second] / sin_el;
            let v = -(-lag_s / m.correlation_s).exp_m1();
            out[0] = (v * a).mul_add(a, out[0]);
            out[1] = (v * b).mul_add(b, out[1]);
            out[2] = (v * a).mul_add(b, out[2]);
        }
        if out.into_iter().all(f64::is_finite) {
            Ok(out)
        } else {
            Err("nonfinite multipath variogram".into())
        }
    }
}
impl State {
    #[must_use = "the returned multipath sample must be applied to observations"]
    pub fn advance(&mut self, epoch: RandomEpoch) -> Measurement {
        let mut out = Measurement::default();
        for (((state, key), mode), step) in self
            .modes
            .iter_mut()
            .zip(self.sampling.model.modes.iter())
            .zip(self.sampling.steps.iter())
        {
            if !mode.active {
                continue;
            }
            let value = state.advance(1.0, *step, || epoch.stream(*key).normal(14));
            for b in 0..self.sampling.model.bands {
                out.code_m[b] = f64::mul_add(mode.code[b], value, out.code_m[b]);
                out.carrier_m[b] = f64::mul_add(mode.carrier[b], value, out.carrier_m[b]);
            }
        }
        out
    }
}
