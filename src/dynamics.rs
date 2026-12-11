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
