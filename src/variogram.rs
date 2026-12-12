//! Joint positive-semidefinite two-band variogram fitting.
//!
//! Each OU time
//! constant contributes a PSD covariance matrix, so a fitted model can be
//! realized as independent latent modes with signed frequency loadings.
use crate::numeric::positive_product;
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
                || v[2].abs() / (1.0 + 1e-8) > v[0].sqrt() * v[1].sqrt()
        })
        || taus.iter().any(|t| !t.is_finite() || *t <= 0.0)
    {
        return Err("invalid joint variogram observations or time constants".into());
    }
    let scale = points
        .iter()
        .flat_map(|(_, v)| v.iter().map(|x| x.abs()))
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
    let mut a = vec![Vec::with_capacity(points.len()); taus.len()];
    let mut y = Vec::with_capacity(points.len());
    for (t, v) in points {
        let v = internal(v.map(|v| v / scale));
        let weight = 1.0 / norm(v).max(1e-6);
        for ((column, tau), factor) in a.iter_mut().zip(taus).zip(&factors) {
            column.push(weight * (-(-t / tau).exp_m1() / factor));
        }
        y.push(v.map(|v| weight * v));
    }
    let crate::projected::Fit {
        values: x,
        relative_rms,
        iterations,
        converged,
        ..
    } = crate::projected::solve(&a, &y, project, 100_000)?;
    let modes: Vec<_> = taus
        .iter()
        .zip(&factors)
        .zip(&x)
        .map(|((&tau, &factor), v)| ModeFit {
            correlation_s: tau,
            covariance_m2: external(*v)
                .map(|v| positive_product([v.abs(), scale], [factor]).copysign(v)),
            longest_lag_contribution_m2: external(*v).map(|v| v * scale),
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
        relative_frobenius_rms_error: relative_rms,
        iterations,
        converged,
    })
}
