//! Constrained least squares for homogeneous convex cones. A single
//! normalized design and Gram matrix serves scalar nonnegative amplitudes
//! and small positive-semidefinite covariance blocks.
use crate::numeric::{SquareSum, count_f64};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

struct System<const N: usize> {
    columns: Vec<Vec<f64>>,
    scales: Vec<f64>,
    gram: Vec<Vec<f64>>,
    rhs: Vec<[f64; N]>,
    lipschitz: f64,
    max_cosine: f64,
}

impl<const N: usize> System<N> {
    fn new(columns: &[Vec<f64>], y: &[[f64; N]]) -> Result<Self, String> {
        if columns.is_empty()
            || y.is_empty()
            || y.iter().flatten().any(|v| !v.is_finite())
            || columns
                .iter()
                .any(|c| c.len() != y.len() || c.iter().any(|v| !v.is_finite()))
        {
            return Err("invalid constrained least-squares system".into());
        }
        let scales: Vec<_> = columns
            .iter()
            .map(|c| {
                let mut norm = SquareSum::default();
                for &v in c {
                    norm.add(v);
                }
                norm.norm()
            })
            .collect();
        if scales.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err("unresolved constrained least-squares column".into());
        }
        let columns: Vec<Vec<_>> = columns
            .iter()
            .zip(&scales)
            .map(|(c, s)| c.iter().map(|v| v / s).collect())
            .collect();
        let gram: Vec<Vec<_>> = columns
            .iter()
            .map(|c| columns.iter().map(|d| dot(c, d)).collect())
            .collect();
        let lipschitz = gram
            .iter()
            .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
        let max_cosine = gram
            .iter()
            .enumerate()
            .flat_map(|(i, row)| row[i + 1..].iter().copied())
            .map(f64::abs)
            .fold(0.0_f64, f64::max)
            .min(1.0);
        let rhs = columns
            .iter()
            .map(|c| {
                let mut value = [0.0; N];
                for (&w, sample) in c.iter().zip(y) {
                    for (v, s) in value.iter_mut().zip(sample) {
                        *v = w.mul_add(*s, *v);
                    }
                }
                value
            })
            .collect();
        Ok(Self {
            columns,
            scales,
            gram,
            rhs,
            lipschitz,
            max_cosine,
        })
    }

    fn step(
        &self,
        x: &[[f64; N]],
        output: &mut [[f64; N]],
        project: impl Fn([f64; N]) -> [f64; N],
    ) {
        for (i, out) in output.iter_mut().enumerate() {
            let mut gradient = self.rhs[i].map(|v| -v);
            for (&g, block) in self.gram[i].iter().zip(x) {
                for (v, b) in gradient.iter_mut().zip(block) {
                    *v = g.mul_add(*b, *v);
                }
            }
            *out = project(std::array::from_fn(|k| {
                x[i][k] - gradient[k] / self.lipschitz
            }));
        }
    }

    fn objective(&self, x: &[[f64; N]], y: &[[f64; N]], scratch: &mut [[f64; N]]) -> f64 {
        for (residual, target) in scratch.iter_mut().zip(y) {
            *residual = target.map(|v| -v);
        }
        for (column, block) in self.columns.iter().zip(x) {
            for (&weight, residual) in column.iter().zip(scratch.iter_mut()) {
                for (r, v) in residual.iter_mut().zip(block) {
                    *r = weight.mul_add(*v, *r);
                }
            }
        }
        scratch.iter().flatten().map(|v| v * v).sum()
    }
}

pub struct Fit<const N: usize> {
    pub values: Vec<[f64; N]>,
    pub relative_rms: f64,
    pub iterations: usize,
    pub converged: bool,
    pub max_cosine: f64,
}

/// FISTA with monotone restart, a projected-gradient stationarity check,
/// and reusable buffers. The projection must be onto a homogeneous cone:
/// positive column scaling must preserve the feasible set.
pub fn solve<const N: usize>(
    columns: &[Vec<f64>],
    y: &[[f64; N]],
    project: impl Fn([f64; N]) -> [f64; N] + Copy,
    max_iterations: usize,
) -> Result<Fit<N>, String> {
    let system = System::new(columns, y)?;
    let mut x = vec![[0.0; N]; columns.len()];
    let mut accelerated = x.clone();
    let mut next = x.clone();
    let mut check = x.clone();
    let mut scratch = vec![[0.0; N]; y.len()];
    let mut cost = system.objective(&x, y, &mut scratch);
    let mut momentum = 1.0_f64;
    let mut converged = false;
    let mut iterations = 0;
    for i in 1..=max_iterations {
        iterations = i;
        system.step(&accelerated, &mut next, project);
        let mut next_cost = system.objective(&next, y, &mut scratch);
        if next_cost > cost * (1.0 + 1e-13) {
            momentum = 1.0;
            system.step(&x, &mut next, project);
            next_cost = system.objective(&next, y, &mut scratch);
        }
        if !next_cost.is_finite() {
            return Err("nonfinite constrained fit objective".into());
        }
        system.step(&next, &mut check, project);
        let error = check
            .iter()
            .flatten()
            .zip(next.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let magnitude = next
            .iter()
            .flatten()
            .map(|v| v.abs())
            .fold(1.0_f64, f64::max);
        cost = next_cost;
        if error <= 1e-11 * magnitude {
            std::mem::swap(&mut x, &mut next);
            converged = true;
            break;
        }
        let new_momentum = 1.0_f64.midpoint((4.0 * momentum).mul_add(momentum, 1.0).sqrt());
        let beta = (momentum - 1.0) / new_momentum;
        for ((a, n), old) in accelerated.iter_mut().zip(&next).zip(&x) {
            *a = std::array::from_fn(|k| beta.mul_add(n[k] - old[k], n[k]));
        }
        std::mem::swap(&mut x, &mut next);
        momentum = new_momentum;
    }
    for (block, scale) in x.iter_mut().zip(system.scales) {
        for v in block {
            *v /= scale;
        }
    }
    if x.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite constrained fit coefficients".into());
    }
    Ok(Fit {
        values: x,
        relative_rms: (cost / count_f64(y.len())).sqrt(),
        iterations,
        converged,
        max_cosine: system.max_cosine,
    })
}
