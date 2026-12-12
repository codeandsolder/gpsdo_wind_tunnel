//! Static tuning transfer tables. Measured physical transfer and known
//! calibration are distinct: only the latter participates in code selection.
use crate::dynamics::StepCache;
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
                crate::numeric::lerp(a.fractional_frequency, b.fractional_frequency, f)
            }
        }
    }

    /// Bracket a requested calibrated frequency by adjacent integer codes.
    /// The inverse search identifies the measured segment; both adjacent
    /// code values are interpolated within that same segment.
    pub(crate) fn bracket(
        &self,
        target: f64,
        step: f64,
        limit: f64,
    ) -> Result<CodeBracket, String> {
        if !target.is_finite() {
            return Err("nonfinite calibrated DAC target".into());
        }
        let Self::Table { points } = self else {
            let code = (target / step).clamp(-limit, limit);
            return Ok(CodeBracket {
                lo: code.floor(),
                hi: code.ceil(),
                low: code.floor() * step,
                high: code.ceil() * step,
            });
        };
        let i = points.partition_point(|p| p.fractional_frequency < target);
        if i == 0 {
            return Ok(CodeBracket::at(points[0]));
        }
        let Some(&b) = points.get(i) else {
            return Ok(CodeBracket::at(points[points.len() - 1]));
        };
        let a = points[i - 1];
        let f = crate::numeric::fraction(a.fractional_frequency, b.fractional_frequency, target);
        let width = code_f64(b.code - a.code);
        let start = code_f64(a.code);
        let coord = f.mul_add(width, start).clamp(start, code_f64(b.code));
        let value = |code| {
            crate::numeric::lerp(
                a.fractional_frequency,
                b.fractional_frequency,
                (code - start) / width,
            )
        };
        let mut lo = coord.floor();
        let mut hi = coord.ceil();
        let mut low = value(lo);
        let mut high = value(hi);
        if target >= low && target <= high {
            return Ok(CodeBracket { lo, hi, low, high });
        }
        // The inverse coordinate can lose a fractional code at large
        // offsets. Search only the measured segment if its initial
        // estimate fails to bracket the target in physical units.
        if target < low {
            hi = lo;
            high = low;
            lo = start;
            low = a.fractional_frequency;
        } else {
            lo = hi;
            low = high;
            hi = code_f64(b.code);
            high = b.fractional_frequency;
        }
        let mut lo_code = lo.to_i64().ok_or("invalid lower DAC code")?;
        let mut hi_code = hi.to_i64().ok_or("invalid upper DAC code")?;
        while hi_code - lo_code > 1 {
            let mid = lo_code + (hi_code - lo_code) / 2;
            let frequency = value(code_f64(mid));
            if frequency < target {
                lo_code = mid;
                low = frequency;
            } else {
                hi_code = mid;
                high = frequency;
            }
        }
        Ok(CodeBracket {
            lo: code_f64(lo_code),
            hi: code_f64(hi_code),
            low,
            high,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CodeBracket {
    pub lo: f64,
    pub hi: f64,
    pub low: f64,
    pub high: f64,
}

impl CodeBracket {
    const fn at(point: Point) -> Self {
        let code = code_f64(point.code);
        Self {
            lo: code,
            hi: code,
            low: point.fractional_frequency,
            high: point.fractional_frequency,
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

/// Exact remaining-area transition for an exponentially decaying switching
/// tail. The small surviving tail is evaluated directly rather than by
/// subtracting an almost equal integrated area.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TailStep {
    decay: [f64; 2],
    response: f64,
}

impl TailStep {
    pub(crate) fn new(dt: f64, tau: f64) -> Self {
        let r = -dt / tau;
        let decay = r.exp();
        let factors = if decay < f64::MIN_POSITIVE {
            [(0.5 * r).exp(); 2]
        } else {
            [decay, 1.0]
        };
        Self {
            decay: factors,
            response: -r.exp_m1(),
        }
    }

    pub(crate) fn integrate(self, remaining: &mut f64) -> f64 {
        let phase = *remaining * self.response;
        *remaining = (*remaining * self.decay[0]) * self.decay[1];
        phase
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Transient {
    pole: SwitchingPole,
    remaining_s: f64,
    cached: StepCache<TailStep>,
}
impl Transient {
    pub(crate) const fn new(pole: SwitchingPole) -> Self {
        Self {
            pole,
            remaining_s: 0.0,
            cached: StepCache::new(),
        }
    }

    pub(crate) fn transition(&mut self, change: f64) {
        self.remaining_s += self
            .pole
            .absolute_area_s_per_lsb
            .mul_add(change.abs(), self.pole.signed_area_s_per_lsb * change);
    }

    pub(crate) fn integrate(&mut self, dt: f64) -> f64 {
        if self.remaining_s == 0.0 {
            return 0.0;
        }
        let step = self.cached.get(dt, |dt| TailStep::new(dt, self.pole.tau_s));
        step.integrate(&mut self.remaining_s)
    }
}
