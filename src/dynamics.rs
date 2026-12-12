//! Exact interval integration of scalar first-order dynamics.
use crate::noise::Interval;
use crate::numeric::lerp;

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
    // Retain the small surviving initial-state contribution even when the
    // step response rounds to exactly one.
    let endpoint = if decay <= 0.5 {
        lerp(start, target, decay)
    } else {
        lerp(target, start, (-r).exp())
    };
    let mean = if mean_response <= 0.5 {
        lerp(start, target, mean_response)
    } else {
        lerp(target, start, decay / r)
    };
    Interval { endpoint, mean }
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
    let response = -(-dt / tc).exp_m1();
    let oven = first_order(o, target, dt, to).endpoint;
    if response == 0.0 {
        return [oven, c];
    }
    // The second pole is a convex combination of the initial crystal,
    // initial oven and final target. Avoid subtracting large temperatures.
    let from_oven = (coupling / response).clamp(0.0, 1.0);
    let effective = lerp(target, o, from_oven);
    let crystal = if response <= 0.5 {
        lerp(c, effective, response)
    } else {
        lerp(effective, c, (-dt / tc).exp())
    };
    [oven, crystal]
}

#[cfg(test)]
mod tests {
    use super::{cascade, first_order};

    #[test]
    fn step_between_extreme_finite_endpoints_remains_finite() {
        let v = first_order(-1e308, 1e308, 1.0, 1.0);
        assert!((v.endpoint / 1e308 - ((-2.0_f64).mul_add((-1.0_f64).exp(), 1.0))).abs() < 1e-15);
        assert!((v.mean / 1e308 - (2.0_f64.mul_add((-1.0_f64).exp(), -1.0))).abs() < 1e-15);
        let y = cascade([-1e308, -1e308], 1e308, 1.0, [1.0, 1.0]);
        assert!((y[1] / 1e308 - ((-4.0_f64).mul_add((-1.0_f64).exp(), 1.0))).abs() < 1e-15);
    }

    #[test]
    fn long_interval_retains_small_initial_state_contribution() {
        let v = first_order(1e200, 0.0, 100.0, 1.0);
        assert!((v.endpoint / 1e200 / (-100.0_f64).exp() - 1.0).abs() < 1e-14);
        assert!((v.mean / 1e198 - 1.0).abs() < 1e-14);
    }
}
