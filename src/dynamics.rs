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
    let mean_response = step_mean(r, decay);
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

fn step_mean(r: f64, response: f64) -> f64 {
    if r < 1e-4 {
        r * r.mul_add(r.mul_add(1.0 / 24.0 - r / 120.0, -1.0 / 6.0), 0.5)
    } else {
        1.0 - response / r
    }
}

// phi(r) - exp(-r), where phi(r) = (1-exp(-r))/r.
fn phi_minus_exp(r: f64) -> f64 {
    if r < 0.01 {
        r * r.mul_add(
            r.mul_add(r.mul_add(r / 144.0 - 1.0 / 30.0, 1.0 / 8.0), -1.0 / 3.0),
            0.5,
        )
    } else {
        -(-r).exp_m1() / r - (-r).exp()
    }
}

/// Conditional fractions of the second-pole response attributable to the
/// initial oven and final target, respectively. The overall response is
/// kept separate so tiny products do not underflow before scaling by input.
fn cascade_fractions(ro: f64, rc: f64, response: f64) -> [f64; 2] {
    if ro.is_infinite() {
        return [0.0, 1.0];
    }
    if rc.is_infinite() {
        return [(-ro).exp(), -(-ro).exp_m1()];
    }
    if ro == 0.0 {
        return [1.0, 0.0];
    }
    let r = ro.min(rc);
    let d = (ro - rc).abs();
    let phi = if d == 0.0 { 1.0 } else { -(-d).exp_m1() / d };
    let oven = ((rc / response) * phi * (-r).exp()).clamp(0.0, 1.0);
    let target = if oven <= 0.5 {
        1.0 - oven
    } else {
        // Symmetric two-pole step response:
        // h = r * [phi(r) - exp(-r) + exp(-r)*(1-phi(|ro-rc|))].
        // Both terms are nonnegative, avoiding cancellation when either
        // pole is slow. Divide by the second-pole response before scaling.
        ((r / response)
            * (-r)
                .exp()
                .mul_add(step_mean(d, -(-d).exp_m1()), phi_minus_exp(r)))
        .clamp(0.0, 1.0)
    };
    [oven, target]
}

/// Coefficients of initial oven and constant target at the second-pole endpoint.
pub fn cascade_transfer(dt: f64, tau: [f64; 2]) -> [f64; 2] {
    let ro = dt / tau[0];
    let rc = dt / tau[1];
    let response = -(-rc).exp_m1();
    if response == 0.0 {
        return [0.0; 2];
    }
    cascade_fractions(ro, rc, response).map(|fraction| fraction * response)
}

/// Exact endpoint of two cascaded real first-order poles with constant input.
pub fn cascade(start: [f64; 2], target: f64, dt: f64, tau: [f64; 2]) -> [f64; 2] {
    let [o, c] = start;
    let [to, tc] = tau;
    let rc = dt / tc;
    let response = -(-rc).exp_m1();
    let oven = first_order(o, target, dt, to).endpoint;
    if response == 0.0 {
        return [oven, c];
    }
    // The second pole is a convex combination of the initial crystal,
    // initial oven and final target. Avoid subtracting large temperatures.
    let [from_oven, from_target] = cascade_fractions(dt / to, rc, response);
    let effective = if from_target <= 0.5 {
        lerp(o, target, from_target)
    } else {
        lerp(target, o, from_oven)
    };
    let crystal = if response <= 0.5 {
        lerp(c, effective, response)
    } else {
        lerp(effective, c, (-rc).exp())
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
    fn slow_cascaded_poles_preserve_the_small_second_order_step_response() {
        for taus in [[1.0, 1.0], [2.0, 1.0], [1.0, 2.0]] {
            let dt = 1e-12;
            let target = 1e200;
            let expected = target * (dt / taus[0]) * (dt / taus[1]) * 0.5;
            let actual = cascade([0.0, 0.0], target, dt, taus);
            assert!((actual[1] / expected - 1.0).abs() < 1e-11);
            let weights = super::cascade_transfer(dt, taus);
            assert!((weights[1] * target / expected - 1.0).abs() < 1e-11);
        }
        let tiny = cascade([0.0, 0.0], 1e300, 1e-200, [1.0, 1.0]);
        assert!((tiny[1] / 5e-101 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn long_interval_retains_small_initial_state_contribution() {
        let v = first_order(1e200, 0.0, 100.0, 1.0);
        assert!((v.endpoint / 1e200 / (-100.0_f64).exp() - 1.0).abs() < 1e-14);
        assert!((v.mean / 1e198 - 1.0).abs() < 1e-14);
    }
}
