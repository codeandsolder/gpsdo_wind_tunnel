//! Joint positive-semidefinite two-band variogram fitting.
//!
//! Each OU time
//! constant contributes a PSD covariance matrix, so a fitted model can be
//! realized as independent latent modes with signed frequency loadings.
use crate::numeric::count_f64;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ModeFit {
    pub correlation_s: f64,
    /// [first variance, second variance, covariance] in m² at zero lag.
    pub covariance_m2: [f64; 3],
    /// Contribution to the variogram at the longest observed lag, in m².
    pub longest_lag_contribution_m2: [f64; 3],
}
#[derive(Debug, Clone, Serialize)]
pub struct JointFit {
    pub modes: Vec<ModeFit>,
    pub lags_s: Vec<f64>,
    pub predicted_covariance_m2: Vec<[f64; 3]>,
    pub relative_frobenius_rms_error: f64,
    pub iterations: usize,
    pub converged: bool,
}

fn norm(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}
fn internal(v: [f64; 3]) -> [f64; 3] {
    [v[0], v[1], v[2] * 2.0_f64.sqrt()]
}
fn external(v: [f64; 3]) -> [f64; 3] {
    [v[0], v[1], v[2] / 2.0_f64.sqrt()]
}

/// Orthogonal projection in Frobenius norm onto the PSD cone. Internal
/// coordinates multiply the off-diagonal by sqrt(2).
fn project(v: [f64; 3]) -> [f64; 3] {
    let mid = f64::midpoint(v[0], v[1]);
    let diff = 0.5 * (v[0] - v[1]);
    let radius = diff.hypot(v[2] / 2.0_f64.sqrt());
    if mid >= radius {
        return v;
    }
    let eigenvalue = mid + radius;
    if eigenvalue <= 0.0 {
        return [0.0; 3];
    }
    let half = 0.5 * eigenvalue;
    [
        half * (1.0 + diff / radius),
        half * (1.0 - diff / radius),
        half * v[2] / radius,
    ]
}

fn predict(a: &[Vec<f64>], x: &[[f64; 3]]) -> Vec<[f64; 3]> {
    a.iter()
        .map(|row| {
            let mut y = [0.0; 3];
            for (&w, v) in row.iter().zip(x) {
                for k in 0..3 {
                    y[k] = f64::mul_add(w, v[k], y[k]);
                }
            }
            y
        })
        .collect()
}
fn objective(a: &[Vec<f64>], y: &[[f64; 3]], x: &[[f64; 3]]) -> f64 {
    predict(a, x)
        .into_iter()
        .zip(y)
        .map(|(p, y)| norm(std::array::from_fn(|k| p[k] - y[k])).powi(2))
        .sum()
}
fn step(a: &[Vec<f64>], y: &[[f64; 3]], x: &[[f64; 3]], lipschitz: f64) -> Vec<[f64; 3]> {
    let residual: Vec<_> = predict(a, x)
        .into_iter()
        .zip(y)
        .map(|(p, y)| std::array::from_fn::<_, 3, _>(|k| p[k] - y[k]))
        .collect();
    (0..x.len())
        .map(|j| {
            let mut gradient = [0.0; 3];
            for (row, r) in a.iter().zip(&residual) {
                for k in 0..3 {
                    gradient[k] = f64::mul_add(row[j], r[k], gradient[k]);
                }
            }
            project(std::array::from_fn(|k| x[j][k] - gradient[k] / lipschitz))
        })
        .collect()
}

struct ProjectedFit {
    values: Vec<[f64; 3]>,
    cost: f64,
    iterations: usize,
    converged: bool,
}

fn solve_projected(
    a: &[Vec<f64>],
    y: &[[f64; 3]],
    mode_count: usize,
) -> Result<ProjectedFit, String> {
    // Frobenius bound on the Hessian spectral norm is conservative but safe.
    let lipschitz = a.iter().flatten().map(|v| v * v).sum::<f64>();
    if !lipschitz.is_finite() || lipschitz <= 0.0 {
        return Err("invalid variogram least-squares system".into());
    }
    let mut x = vec![[0.0; 3]; mode_count];
    let mut accelerated = x.clone();
    let mut momentum = 1.0_f64;
    let mut cost = objective(a, y, &x);
    let mut converged = false;
    let mut iterations = 0;
    for i in 1..=20_000 {
        iterations = i;
        let mut next = step(a, y, &accelerated, lipschitz);
        let mut next_cost = objective(a, y, &next);
        if next_cost > cost {
            // Monotone restart prevents acceleration from undoing progress.
            momentum = 1.0;
            next = step(a, y, &x, lipschitz);
            next_cost = objective(a, y, &next);
        }
        if !next_cost.is_finite() {
            return Err("nonfinite joint variogram fit".into());
        }
        let new_momentum = f64::midpoint(1.0, (4.0 * momentum).mul_add(momentum, 1.0).sqrt());
        let beta = (momentum - 1.0) / new_momentum;
        accelerated = next
            .iter()
            .zip(&x)
            .map(|(n, o)| std::array::from_fn(|k| beta.mul_add(n[k] - o[k], n[k])))
            .collect();
        x = next;
        momentum = new_momentum;
        cost = next_cost;
        if i % 100 == 0 {
            // Projected-gradient mapping at the current iterate; a small
            // accelerated step alone is not a stationarity certificate.
            let check = step(a, y, &x, lipschitz);
            let residual = check
                .iter()
                .zip(&x)
                .map(|(n, o)| norm(std::array::from_fn(|k| n[k] - o[k])).powi(2))
                .sum::<f64>()
                .sqrt();
            if residual * lipschitz < 1e-8 {
                converged = true;
                break;
            }
        }
    }
    Ok(ProjectedFit {
        values: x,
        cost,
        iterations,
        converged,
    })
}

fn zero_fit(points: &[(f64, [f64; 3])], taus: &[f64]) -> JointFit {
    JointFit {
        modes: taus
            .iter()
            .map(|&correlation_s| ModeFit {
                correlation_s,
                covariance_m2: [0.0; 3],
                longest_lag_contribution_m2: [0.0; 3],
            })
            .collect(),
        lags_s: points.iter().map(|p| p.0).collect(),
        predicted_covariance_m2: vec![[0.0; 3]; points.len()],
        relative_frobenius_rms_error: 0.0,
        iterations: 0,
        converged: true,
    }
}

/// Fit the positive-semidefinite variogram model.
///
/// V(t) = sum `Q_j` (1-exp(-t/tau_j)), `Q_j` PSD, minimizing relative
/// Frobenius error at the observed lags. Long-pole variables are scaled by
/// their longest-lag response for conditioning, not implicitly extrapolated.
///
/// # Errors
/// Invalid or insufficient covariance samples, invalid pole grid or
/// nonfinite numerical result.
pub fn fit(points: &[(f64, [f64; 3])], taus: &[f64]) -> Result<JointFit, String> {
    if points.len() < 3
        || points.len() > 64
        || taus.is_empty()
        || taus.len() > 16
        || points.windows(2).any(|p| p[0].0 >= p[1].0)
        || taus.windows(2).any(|p| p[0] >= p[1])
        || points.iter().any(|(t, v)| {
            !t.is_finite()
                || *t <= 0.0
                || v.iter().any(|v| !v.is_finite())
                || v[0] < 0.0
                || v[1] < 0.0
                || v[2].abs() > f64::mul_add(v[0].sqrt() * v[1].sqrt(), 1.0 + 1e-8, 1e-30)
        })
        || taus.iter().any(|t| !t.is_finite() || *t <= 0.0)
    {
        return Err("invalid joint variogram observations or time constants".into());
    }
    let scale = points
        .iter()
        .map(|(_, v)| norm(internal(*v)))
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(zero_fit(points, taus));
    }
    if scale <= 0.0 || !scale.is_finite() {
        return Err("zero or nonfinite variogram".into());
    }
    let longest = points.last().ok_or("missing longest lag")?.0;
    let factors: Vec<_> = taus.iter().map(|tau| -(-longest / tau).exp_m1()).collect();
    if factors.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err("unresolved variogram pole".into());
    }
    let mut a = Vec::with_capacity(points.len());
    let mut y = Vec::with_capacity(points.len());
    for (t, v) in points {
        let v = internal(*v).map(|v| v / scale);
        let weight = 1.0 / norm(v).max(1e-6);
        a.push(
            taus.iter()
                .zip(&factors)
                .map(|(tau, factor)| weight * -(-t / tau).exp_m1() / factor)
                .collect::<Vec<_>>(),
        );
        y.push(v.map(|v| weight * v));
    }
    let ProjectedFit {
        values: x,
        cost,
        iterations,
        converged,
    } = solve_projected(&a, &y, taus.len())?;
    let modes: Vec<_> = taus
        .iter()
        .zip(&factors)
        .zip(&x)
        .map(|((&tau, &factor), v)| ModeFit {
            correlation_s: tau,
            covariance_m2: external(v.map(|v| v * scale / factor)),
            longest_lag_contribution_m2: external(v.map(|v| v * scale)),
        })
        .collect();
    let predicted_covariance_m2 = points
        .iter()
        .map(|(t, _)| {
            let mut result = [0.0; 3];
            for m in &modes {
                let factor = -(-t / m.correlation_s).exp_m1();
                for (r, v) in result.iter_mut().zip(m.covariance_m2) {
                    *r = f64::mul_add(factor, v, *r);
                }
            }
            result
        })
        .collect::<Vec<_>>();
    if modes
        .iter()
        .any(|m| m.covariance_m2.iter().any(|v| !v.is_finite()))
        || predicted_covariance_m2
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err("joint variogram covariance overflow".into());
    }
    Ok(JointFit {
        modes,
        lags_s: points.iter().map(|p| p.0).collect(),
        predicted_covariance_m2,
        relative_frobenius_rms_error: (cost / count_f64(points.len())).sqrt(),
        iterations,
        converged,
    })
}
