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

const FORTRAN_FLOAT: lexical_core::ParseFloatOptions = lexical_core::ParseFloatOptions::builder()
    .exponent(b'd')
    .build_strict();

fn finite_number(parsed: lexical_core::Result<f64>, field: &str) -> Result<f64, String> {
    let value = parsed.map_err(|_| format!("invalid {field}"))?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("nonfinite {field}"))
    }
}

/// Parse a finite decimal field using the normal E exponent convention.
pub fn decimal_f64(value: &str, field: &str) -> Result<f64, String> {
    finite_number(lexical_core::parse(value.trim_ascii().as_bytes()), field)
}

/// Parse a finite scientific numeric field, including Fortran D exponents.
/// Both exponent conventions use the original bytes without allocation.
pub fn fortran_f64(value: &str, field: &str) -> Result<f64, String> {
    let bytes = value.trim_ascii().as_bytes();
    let parsed = lexical_core::parse(bytes).or_else(|_| {
        lexical_core::parse_with_options::<f64, { lexical_core::format::STANDARD }>(
            bytes,
            &FORTRAN_FLOAT,
        )
    });
    finite_number(parsed, field)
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
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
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
pub fn fraction(a: f64, b: f64, x: f64) -> f64 {
    let d = b - a;
    if d.is_finite() {
        (x - a) / d
    } else {
        0.5_f64.mul_add(x, -0.5 * a) / 0.5_f64.mul_add(b, -0.5 * a)
    }
}

/// Product of nonnegative numerator factors divided by positive denominators.
/// Rare extreme intermediate overflow/underflow uses logarithmic scaling.
pub fn positive_product<const N: usize, const D: usize>(
    numerators: [f64; N],
    denominators: [f64; D],
) -> f64 {
    if numerators.contains(&0.0) {
        return 0.0;
    }
    let mut value = 1.0;
    for factor in numerators {
        value *= factor;
        if !value.is_normal() {
            return log_product(numerators, denominators);
        }
    }
    for factor in denominators {
        value /= factor;
        if !value.is_normal() {
            return log_product(numerators, denominators);
        }
    }
    value
}

fn log_product(
    numerators: impl IntoIterator<Item = f64>,
    denominators: impl IntoIterator<Item = f64>,
) -> f64 {
    (numerators.into_iter().map(f64::ln).sum::<f64>()
        - denominators.into_iter().map(f64::ln).sum::<f64>())
    .exp()
}

/// Scaled sum of squares; unlike a variance sum, the norm stays
/// representable even when its square does not.
#[derive(Clone, Copy, Default)]
pub struct SquareSum {
    scale: f64,
    normalized: f64,
}

impl SquareSum {
    pub fn add(&mut self, value: f64) {
        let value = value.abs();
        if value == 0.0 {
            return;
        }
        if value > self.scale {
            self.normalized = self.normalized.mul_add((self.scale / value).powi(2), 1.0);
            self.scale = value;
        } else {
            let ratio = value / self.scale;
            self.normalized = ratio.mul_add(ratio, self.normalized);
        }
    }

    pub const fn peak(self) -> f64 {
        self.scale
    }

    /// Divide before rescaling, so a representable RMS does not require
    /// the unnormalized Euclidean norm to be representable.
    pub fn rms(self, count: usize) -> Option<f64> {
        (count > 0).then(|| self.scale * (self.normalized / count_f64(count)).sqrt().min(1.0))
    }

    pub fn norm(self) -> f64 {
        self.scale * self.normalized.sqrt()
    }
}

/// Independently scaled online two-variable moments. Correlation and
/// regression use dimensionless centered sums without forming a product
/// of physical variances or an unrepresentable physical covariance.
#[derive(Debug, Default, Clone, Copy)]
pub struct Bivariate {
    pub n: u64,
    scale: [f64; 2],
    mean: [f64; 2],
    m2: [f64; 3],
}

impl Bivariate {
    pub fn add(&mut self, values: [f64; 2]) -> Result<(), String> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite bivariate sample".into());
        }
        self.n = self
            .n
            .checked_add(1)
            .ok_or("bivariate sample count overflow")?;
        let mut ratios = [1.0; 2];
        for i in 0..2 {
            if values[i].abs() > self.scale[i] {
                ratios[i] = self.scale[i] / values[i].abs();
                self.scale[i] = values[i].abs();
                self.mean[i] *= ratios[i];
            }
        }
        self.m2[0] *= ratios[0].powi(2);
        self.m2[1] *= ratios[1].powi(2);
        self.m2[2] *= ratios[0] * ratios[1];
        let scaled: [f64; 2] = std::array::from_fn(|i| {
            if self.scale[i] > 0.0 {
                values[i] / self.scale[i]
            } else {
                0.0
            }
        });
        let delta: [f64; 2] = std::array::from_fn(|i| scaled[i] - self.mean[i]);
        for (mean, d) in self.mean.iter_mut().zip(delta) {
            *mean += d / count_f64(self.n);
        }
        self.m2[0] = delta[0].mul_add(scaled[0] - self.mean[0], self.m2[0]);
        self.m2[1] = delta[1].mul_add(scaled[1] - self.mean[1], self.m2[1]);
        self.m2[2] = delta[0].mul_add(scaled[1] - self.mean[1], self.m2[2]);
        Ok(())
    }

    pub fn mean(self) -> Option<[f64; 2]> {
        (self.n > 0).then(|| std::array::from_fn(|i| self.scale[i] * self.mean[i].clamp(-1.0, 1.0)))
    }

    pub fn covariance(self) -> Result<Option<[f64; 3]>, String> {
        if self.n < 2 {
            return Ok(None);
        }
        let count = count_f64(self.n - 1);
        let [sx, sy] = self.scale;
        let [xx, yy, xy] = self.m2;
        let cov = [
            positive_product([xx.max(0.0), sx, sx], [count]),
            positive_product([yy.max(0.0), sy, sy], [count]),
            positive_product([xy.abs(), sx, sy], [count]).copysign(xy),
        ];
        if cov.iter().any(|v| !v.is_finite()) {
            return Err("unrepresentable sample covariance".into());
        }
        Ok(Some(cov))
    }

    pub fn correlation(self) -> Option<f64> {
        let [xx, yy, xy] = self.m2;
        (xx > 0.0 && yy > 0.0).then(|| (xy / xx.sqrt() / yy.sqrt()).clamp(-1.0, 1.0))
    }

    pub fn slope(self) -> Option<f64> {
        (self.n >= 3 && self.m2[0] > 0.0)
            .then(|| {
                positive_product(
                    [self.m2[2].abs(), self.scale[1]],
                    [self.m2[0], self.scale[0]],
                )
                .copysign(self.m2[2])
            })
            .filter(|s| s.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::Bivariate;

    #[test]
    fn scientific_fields_accept_decimal_and_fortran_exponents_and_reject_invalid_values()
    -> Result<(), String> {
        use super::fortran_f64;
        for (text, expected) in [
            (" +1234.56789 ", 1234.56789_f64),
            ("-.125D+3", -125.0),
            ("1.18320145736e-04", 0.000_118_320_145_736),
            ("1.18320145736E-04", 0.000_118_320_145_736),
            ("1.18320145736d-04", 0.000_118_320_145_736),
            ("2.2250738585072014E-308", f64::MIN_POSITIVE),
            ("4.9406564584124654D-324", f64::from_bits(1)),
            ("9007199254740993", 9_007_199_254_740_992.0),
            ("-0D+10", -0.0),
            ("1e-9999", 0.0),
        ] {
            let actual = fortran_f64(text, "scientific field")?;
            assert_eq!(
                actual.is_sign_negative(),
                expected.is_sign_negative(),
                "{text}"
            );
            assert!(
                actual.to_bits().abs_diff(expected.to_bits()) <= 1,
                "{text}: {actual}"
            );
        }
        for text in [
            "", " ", "+", ".", "1.2.3", "1D", "1e+", "1D2E3", "123junk", "1_000", "NaN", "-inf",
            "1D9999", "1e309",
        ] {
            assert!(fortran_f64(text, "scientific field").is_err(), "{text}");
        }
        Ok(())
    }

    #[test]
    fn bivariate_regression_and_correlation_survive_incompatible_physical_scales()
    -> Result<(), String> {
        let mut stats = Bivariate::default();
        for x in [-2.0, -1.0, 0.0, 1.0, 2.0] {
            stats.add([x * 1e150, x * -1e-150])?;
        }
        let cov = stats.covariance()?.ok_or("missing covariance")?;
        assert!((cov[0] / 1e300 - 2.5).abs() < 1e-13);
        assert!((cov[1] / 1e-300 - 2.5).abs() < 1e-13);
        assert!((cov[2] + 2.5).abs() < 1e-13);
        assert!((stats.correlation().ok_or("missing correlation")? + 1.0).abs() < 1e-13);
        assert!((stats.slope().ok_or("missing slope")? / 1e-300 + 1.0).abs() < 1e-13);

        let mut huge = Bivariate::default();
        for x in [-1e200, 0.0, 1e200] {
            huge.add([x, x])?;
        }
        assert!(huge.covariance().is_err());
        assert!((huge.slope().ok_or("missing slope")? - 1.0).abs() < 1e-13);
        assert!((huge.correlation().ok_or("missing correlation")? - 1.0).abs() < 1e-13);
        Ok(())
    }
}
