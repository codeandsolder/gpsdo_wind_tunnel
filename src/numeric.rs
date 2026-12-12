//! Numerical conversion contracts shared by the simulator.
use num_traits::{AsPrimitive, PrimInt, ToPrimitive, Unsigned};

/// Convert a sample count or index to its floating-point numerical weight.
/// Counts up to 2^53 are represented exactly; larger counts are rounded
/// to the nearest representable weight, as required by f64 statistics.
pub fn count_f64<T: PrimInt + Unsigned + AsPrimitive<f64>>(count: T) -> f64 {
    count.as_()
}

/// Validated signed DAC coordinates are bounded to 2^52 in magnitude.
/// Differences of two valid coordinates therefore fit exactly in f64.
#[expect(
    clippy::cast_precision_loss,
    reason = "validated DAC coordinates and their differences are at most 2^53"
)]
pub const fn code_f64(code: i64) -> f64 {
    code as f64
}

/// Return the lower integer edge of a finite, representable bin.
pub fn floor_bin(value: f64, width: i32) -> Option<i32> {
    (value / f64::from(width))
        .floor()
        .to_i32()?
        .checked_mul(width)
}

/// Parse a finite scientific numeric field, including Fortran D exponents.
/// Ordinary E/decimal fields borrow the input without a replacement allocation.
pub fn fortran_f64(value: &str, field: &str) -> Result<f64, String> {
    let value = value.trim();
    let parsed = if value.contains(['D', 'd']) {
        value.replace(['D', 'd'], "E").parse::<f64>()
    } else {
        value.parse::<f64>()
    }
    .map_err(|_| format!("invalid {field}"))?;
    if parsed.is_finite() {
        Ok(parsed)
    } else {
        Err(format!("nonfinite {field}"))
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Moments {
    pub n: usize,
    scale: f64,
    mean_scaled: f64,
    m2_scaled: f64,
}

impl Moments {
    pub fn add(&mut self, value: f64) -> Result<(), String> {
        if !value.is_finite() {
            return Err("nonfinite statistical sample".into());
        }
        self.n = self
            .n
            .checked_add(1)
            .ok_or("statistical sample count overflow")?;
        if value.abs() > self.scale {
            let ratio = self.scale / value.abs();
            self.mean_scaled *= ratio;
            self.m2_scaled *= ratio * ratio;
            self.scale = value.abs();
        }
        let scaled = if self.scale > 0.0 {
            value / self.scale
        } else {
            0.0
        };
        let delta = scaled - self.mean_scaled;
        self.mean_scaled += delta / count_f64(self.n);
        self.m2_scaled = delta.mul_add(scaled - self.mean_scaled, self.m2_scaled);
        Ok(())
    }

    pub fn from_values(values: impl IntoIterator<Item = f64>) -> Result<Self, String> {
        let mut out = Self::default();
        for v in values {
            out.add(v)?;
        }
        Ok(out)
    }

    /// The empty accumulator's internal mean is zero; use n to distinguish
    /// absent statistics from an actual zero mean.
    pub fn mean(self) -> f64 {
        self.scale * self.mean_scaled.clamp(-1.0, 1.0)
    }

    pub fn rms(self) -> Option<f64> {
        (self.n > 0).then(|| {
            self.scale
                * self
                    .mean_scaled
                    .hypot((self.m2_scaled / count_f64(self.n)).max(0.0).sqrt())
                    .min(1.0)
        })
    }

    pub fn centered_rms(self) -> Option<f64> {
        (self.n > 0).then(|| {
            self.scale
                * (self.m2_scaled / count_f64(self.n))
                    .max(0.0)
                    .sqrt()
                    .min(1.0)
        })
    }

    pub fn sample_sigma(self) -> Option<f64> {
        (self.n >= 2).then(|| self.scale * (self.m2_scaled / count_f64(self.n - 1)).max(0.0).sqrt())
    }
}

/// Convex interpolation with exact endpoints, without overflowing the
/// difference of opposite-sign finite endpoints.
pub(crate) fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let d = b - a;
    if d.is_finite() {
        if t <= 0.5 {
            d.mul_add(t, a)
        } else {
            (-d).mul_add(1.0 - t, b)
        }
    } else {
        a.mul_add(1.0 - t, b * t)
    }
}

/// Coordinate of an interior point on an ordered finite interval.
pub(crate) fn fraction(a: f64, b: f64, x: f64) -> f64 {
    let d = b - a;
    if d.is_finite() {
        (x - a) / d
    } else {
        0.5_f64.mul_add(x, -0.5 * a) / 0.5_f64.mul_add(b, -0.5 * a)
    }
}
