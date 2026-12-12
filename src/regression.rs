//! Shared normalized least-squares factorization for calibration.
use crate::numeric::positive_product;
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Twice-reorthogonalized modified Gram-Schmidt. Unit-norm columns
/// avoid coefficient units (frequency, drift, phase/LSB) dominating
/// numerical rank. A deficient design must be rejected, not assigned
/// arbitrary coefficients.
pub struct Qr {
    q: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
    scales: Vec<[f64; 2]>,
    pub(crate) min_diag: f64,
}
impl Qr {
    pub(crate) fn new(columns: &[Vec<f64>], count: usize) -> Result<Self, String> {
        if columns.is_empty() || count < columns.len() || columns.iter().any(|c| c.len() < count) {
            return Err("invalid regression dimensions".into());
        }
        let n = columns.len();
        let mut q: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut r = vec![vec![0.0; n]; n];
        let mut scales = Vec::with_capacity(n);
        let mut min_diag = 1.0_f64;
        for (j, col) in columns.iter().enumerate() {
            let col = &col[..count];
            if col.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite regression design".into());
            }
            // Keep the maximum and normalized norm separate. An entire
            // column norm can overflow even with finite entries and a
            // perfectly representable regression coefficient.
            let scale = col.iter().map(|x| x.abs()).fold(0.0, f64::max);
            if scale <= 0.0 {
                return Err("unexcited regression column".into());
            }
            let mut v: Vec<_> = col.iter().map(|x| x / scale).collect();
            let norm = dot(&v, &v).sqrt();
            scales.push([scale, norm]);
            for x in &mut v {
                *x /= norm;
            }
            for _ in 0..2 {
                for (i, u) in q.iter().enumerate() {
                    let projection = dot(u, &v);
                    r[i][j] += projection;
                    for (x, y) in v.iter_mut().zip(u) {
                        *x -= projection * y;
                    }
                }
            }
            let diagonal = dot(&v, &v).sqrt();
            if !diagonal.is_finite() || diagonal < 1e-8 {
                return Err("rank-deficient regression design: independently excite the modeled inputs and resolve distinct poles".into());
            }
            min_diag = min_diag.min(diagonal);
            r[j][j] = diagonal;
            for x in &mut v {
                *x /= diagonal;
            }
            q.push(v);
        }
        Ok(Self {
            q,
            r,
            scales,
            min_diag,
        })
    }
    pub(crate) fn solve(&self, y: &[f64]) -> Result<Vec<f64>, String> {
        if self.q.first().is_none_or(|q| q.len() != y.len()) || y.iter().any(|v| !v.is_finite()) {
            return Err("invalid regression observation vector".into());
        }
        let n = self.q.len();
        // Scale the observation vector before projection too: Q^T y may
        // exceed f64 even when the final physical coefficients fit.
        let scale = y.iter().map(|x| x.abs()).fold(0.0, f64::max);
        if scale == 0.0 {
            return Ok(vec![0.0; n]);
        }
        let normalized: Vec<_> = y.iter().map(|x| x / scale).collect();
        let mut x: Vec<_> = self.q.iter().map(|q| dot(q, &normalized)).collect();
        for j in (0..n).rev() {
            let known = (j + 1..n).map(|k| self.r[j][k] * x[k]).sum::<f64>();
            x[j] = (x[j] - known) / self.r[j][j];
        }
        for (v, s) in x.iter_mut().zip(&self.scales) {
            *v = positive_product([v.abs(), scale], *s).copysign(*v);
        }
        if x.iter().all(|v| v.is_finite()) {
            Ok(x)
        } else {
            Err("nonfinite regression coefficients".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Qr;

    #[test]
    fn least_squares_recovers_coefficients_at_extreme_observation_and_column_scales()
    -> Result<(), String> {
        for scale in [1e-300, 1e308] {
            let columns = [vec![scale; 4], vec![scale, -scale, scale, -scale]];
            let y = [scale, 0.0, scale, 0.0];
            let coefficients = Qr::new(&columns, y.len())?.solve(&y)?;
            for coefficient in coefficients {
                assert!((coefficient - 0.5).abs() < 1e-13);
            }
        }
        let columns = [vec![1e308; 4], vec![1e-300, -1e-300, 1e-300, -1e-300]];
        let y = [1e-300, -1e-300, 1e-300, -1e-300];
        let coefficients = Qr::new(&columns, y.len())?.solve(&y)?;
        assert!(coefficients[0].abs() < f64::MIN_POSITIVE);
        assert!((coefficients[1] - 1.0).abs() < 1e-13);
        Ok(())
    }
}
