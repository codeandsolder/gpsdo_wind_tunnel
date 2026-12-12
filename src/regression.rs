//! Shared normalized least-squares factorization for calibration.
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
    scales: Vec<f64>,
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
            let scale = col.iter().copied().fold(0.0, f64::hypot);
            if !scale.is_finite() || scale <= 0.0 {
                return Err("unexcited regression column".into());
            }
            scales.push(scale);
            let mut v: Vec<_> = col.iter().map(|x| x / scale).collect();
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
        let mut x: Vec<_> = self.q.iter().map(|q| dot(q, y)).collect();
        for j in (0..n).rev() {
            let known = (j + 1..n).map(|k| self.r[j][k] * x[k]).sum::<f64>();
            x[j] = (x[j] - known) / self.r[j][j];
        }
        x.iter_mut().zip(&self.scales).for_each(|(v, s)| *v /= s);
        if x.iter().all(|v| v.is_finite()) {
            Ok(x)
        } else {
            Err("nonfinite regression coefficients".into())
        }
    }
}
