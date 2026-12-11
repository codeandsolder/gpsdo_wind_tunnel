//! Exact interval integration of scalar first-order dynamics.
use crate::noise::Interval;

/// State of dy/dt = (target - y)/tau and its interval average under ZOH.
/// At zero duration the initial state is both endpoint and mean.
pub(crate) fn first_order(start: f64, target: f64, dt: f64, tau: f64) -> Interval {
    if dt == 0.0 {
        return Interval {
            endpoint: start,
            mean: start,
        };
    }
    let r = dt / tau;
    let decay = -(-r).exp_m1();
    let mean_response = if r < 1e-4 {
        r * (0.5 + r * (-1.0 / 6.0 + r * (1.0 / 24.0 - r / 120.0)))
    } else {
        1.0 - decay / r
    };
    let d = target - start;
    Interval {
        endpoint: start + d * decay,
        mean: start + d * mean_response,
    }
}

/// Coupling from initial first-pole state to second-pole endpoint.
pub(crate) fn cascade_coupling(dt: f64, tau: [f64; 2]) -> f64 {
    let [to, tc] = tau;
    let ro = dt / to;
    let rc = dt / tc;
    let d = rc - ro;
    if d == 0.0 {
        return rc * (-rc).exp();
    }
    if d > 0.0 {
        rc * (-ro).exp() * (-(-d).exp_m1() / d)
    } else {
        rc * (-rc).exp() * (d.exp_m1() / d)
    }
}

/// Exact endpoint of two cascaded real first-order poles with constant input.
pub(crate) fn cascade(start: [f64; 2], target: f64, dt: f64, tau: [f64; 2]) -> [f64; 2] {
    let [o, c] = start;
    let [to, tc] = tau;
    let coupling = cascade_coupling(dt, tau);
    [
        o + (target - o) * -(-dt / to).exp_m1(),
        c + (target - c) * -(-dt / tc).exp_m1() + (o - target) * coupling,
    ]
}
