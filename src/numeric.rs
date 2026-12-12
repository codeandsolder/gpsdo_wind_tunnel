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
