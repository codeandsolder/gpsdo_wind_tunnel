//! Exact interval integration of scalar first-order dynamics.
use crate::noise::Interval;

/// State of dy/dt = (target - y)/tau and its interval average under ZOH.
/// At zero duration the initial state is both endpoint and mean.
pub fn first_order(start: f64, target: f64, dt: f64, tau: f64) -> Interval {
    if dt == 0.0 {
        return Interval {
            endpoint: start,
            mean: start,
        };
    }
    let r = dt / tau;
    let decay = -(-r).exp_m1();
    let mean_response = if r < 1e-4 {
        r * r.mul_add(r.mul_add(1.0 / 24.0 - r / 120.0, -1.0 / 6.0), 0.5)
    } else {
        1.0 - decay / r
    };
    let d = target - start;
    Interval {
        endpoint: d.mul_add(decay, start),
        mean: d.mul_add(mean_response, start),
    }
}

/// Coupling from initial first-pole state to second-pole endpoint.
pub fn cascade_coupling(dt: f64, tau: [f64; 2]) -> f64 {
    let [to, tc] = tau;
    let ro = dt / to;
    let rc = dt / tc;
    // A positive but subnormal time constant can make the ratio overflow.
    // These are the exact instantaneous-pole limits.
    if ro.is_infinite() {
        return 0.0;
    }
    if rc.is_infinite() {
        return (-ro).exp();
    }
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
pub fn cascade(start: [f64; 2], target: f64, dt: f64, tau: [f64; 2]) -> [f64; 2] {
    let [o, c] = start;
    let [to, tc] = tau;
    let coupling = cascade_coupling(dt, tau);
    [
        (target - o).mul_add(-(-dt / to).exp_m1(), o),
        (o - target).mul_add(coupling, (target - c).mul_add(-(-dt / tc).exp_m1(), c)),
    ]
}
