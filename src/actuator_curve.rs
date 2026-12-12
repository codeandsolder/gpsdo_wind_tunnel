//! Static tuning transfer tables. Measured physical transfer and known
//! calibration are distinct: only the latter participates in code selection.
use crate::numeric::code_f64;
use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub code: i64,
    pub fractional_frequency: f64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Curve {
    #[default]
    Linear,
    Table {
        points: Vec<Point>,
    },
}

impl Curve {
    pub(crate) fn validate(&self, limit: f64, step: f64, inverse: bool) -> Result<(), String> {
        let Self::Table { points } = self else {
            return Ok(());
        };
        let limit = limit
            .to_i64()
            .filter(|n| (1..=(1_i64 << 52)).contains(n))
            .ok_or("DAC rail exceeds exact coordinate range")?;
        if step <= 0.0
            || !(2..=1_000_000).contains(&points.len())
            || points.first().is_none_or(|p| p.code != -limit)
            || points.last().is_none_or(|p| p.code != limit)
            || points.iter().any(|p| !p.fractional_frequency.is_finite())
            || points.windows(2).any(|p| {
                p[0].code >= p[1].code
                    || (inverse && p[0].fractional_frequency >= p[1].fractional_frequency)
            })
        {
            return Err("DAC table must cover both signed code rails, with finite ordered code knots and strictly increasing frequency for inverse calibration".into());
        }
        Ok(())
    }

    /// Interpolate between measured integer-code knots. Sparse tables do
    /// not claim to resolve DNL between measured knots.
    #[expect(
        clippy::float_cmp,
        reason = "the exact measured knot must be returned without interpolation rounding"
    )]
    pub(crate) fn value(&self, code: f64, step: f64) -> f64 {
        match self {
            Self::Linear => code * step,
            Self::Table { points } => {
                let i = points.partition_point(|p| (code_f64(p.code)) < code);
                if i == 0 {
                    return points[0].fractional_frequency;
                }
                let a = points[i - 1];
                let Some(b) = points.get(i) else {
                    return a.fractional_frequency;
                };
                if code == code_f64(b.code) {
                    return b.fractional_frequency;
                }
                let f = (code - code_f64(a.code)) / code_f64(b.code - a.code);
                f.mul_add(
                    b.fractional_frequency - a.fractional_frequency,
                    a.fractional_frequency,
                )
            }
        }
    }

    /// Inverse coordinate on a strictly monotonic calibrated transfer.
    pub(crate) fn inverse(&self, target: f64, step: f64, limit: f64) -> f64 {
        match self {
            Self::Linear => (target / step).clamp(-limit, limit),
            Self::Table { points } => {
                let i = points.partition_point(|p| p.fractional_frequency < target);
                if i == 0 {
                    return -limit;
                }
                let Some(b) = points.get(i) else {
                    return limit;
                };
                let a = points[i - 1];
                let f = (target - a.fractional_frequency)
                    / (b.fractional_frequency - a.fractional_frequency);
                f.mul_add(code_f64(b.code - a.code), code_f64(a.code))
                    .clamp(-limit, limit)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchingPole {
    pub tau_s: f64,
    /// Integrated fractional-frequency transient (seconds) per signed LSB.
    pub signed_area_s_per_lsb: f64,
    /// Integrated transient (seconds) per absolute LSB change.
    pub absolute_area_s_per_lsb: f64,
}

/// Controller-known dynamic tuning model, distinct from physical response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DynamicCalibration {
    pub tau_s: f64,
    pub signed_impulse_s_per_lsb: f64,
    pub absolute_impulse_s_per_lsb: f64,
    pub switching_poles: Vec<SwitchingPole>,
}
impl Default for DynamicCalibration {
    fn default() -> Self {
        Self {
            tau_s: 2.0,
            signed_impulse_s_per_lsb: 0.0,
            absolute_impulse_s_per_lsb: 0.0,
            switching_poles: Vec::new(),
        }
    }
}
impl DynamicCalibration {
    pub(crate) fn validate(&self) -> Result<(), String> {
        validate_dynamics(
            self.tau_s,
            self.signed_impulse_s_per_lsb,
            self.absolute_impulse_s_per_lsb,
            &self.switching_poles,
        )
    }
}
pub(crate) fn validate_dynamics(
    tau: f64,
    signed: f64,
    absolute: f64,
    poles: &[SwitchingPole],
) -> Result<(), String> {
    if !tau.is_finite()
        || tau <= 0.0
        || !signed.is_finite()
        || !absolute.is_finite()
        || poles.len() > 64
        || poles.iter().any(|p| {
            !p.tau_s.is_finite()
                || p.tau_s <= 0.0
                || !p.signed_area_s_per_lsb.is_finite()
                || !p.absolute_area_s_per_lsb.is_finite()
        })
    {
        return Err("invalid actuator dynamic response".into());
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Transient {
    pole: SwitchingPole,
    /// Remaining integrated phase of an exponentially decaying transient.
    remaining_s: f64,
}
impl Transient {
    pub(crate) const fn new(pole: SwitchingPole) -> Self {
        Self {
            pole,
            remaining_s: 0.0,
        }
    }
    pub(crate) fn transition(&mut self, change: f64) {
        self.remaining_s += self
            .pole
            .absolute_area_s_per_lsb
            .mul_add(change.abs(), self.pole.signed_area_s_per_lsb * change);
    }
    pub(crate) fn integrate(&mut self, dt: f64) -> f64 {
        let phase = self.remaining_s * -(-dt / self.pole.tau_s).exp_m1();
        self.remaining_s -= phase;
        phase
    }
}
