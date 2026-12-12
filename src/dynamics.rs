//! Exact interval integration of scalar first-order dynamics.
use crate::noise::Interval;
use crate::numeric::lerp;

/// A bounded exact-cadence cache, useful for logged intervals that are
/// usually uniform but may include arbitrary gaps or partial DAC ticks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StepCache<T> {
    last: Option<(u64, T)>,
}

impl<T: Copy> StepCache<T> {
    pub(crate) const fn new() -> Self {
        Self { last: None }
    }

    pub(crate) fn get(&mut self, dt: f64, make: impl FnOnce(f64) -> T) -> T {
        let key = dt.to_bits();
        match self.last {
            Some((cached, value)) if cached == key => value,
            _ => {
                let value = make(dt);
                self.last = Some((key, value));
                value
            }
        }
    }
}

/// Exact coefficients of a constant-input first-order system over one interval.
#[derive(Debug, Clone, Copy)]
pub struct FirstOrderStep {
    pub response: f64,
    pub decay: f64,
    pub mean_response: f64,
    pub mean_gain: f64,
}

impl FirstOrderStep {
    pub fn new(dt: f64, tau: f64) -> Self {
        let ratio = dt / tau;
        let mut step = Self::from_ratio(ratio);
        if ratio.is_infinite() {
            step.mean_gain = tau / dt;
        }
        step
    }

    pub fn from_ratio(r: f64) -> Self {
        let response = -(-r).exp_m1();
        Self {
            response,
            decay: (-r).exp(),
            mean_response: step_mean(r, response),
            mean_gain: if r == 0.0 { 1.0 } else { response / r },
        }
    }

    pub fn endpoint(self, start: f64, target: f64) -> f64 {
        blend(start, target, self.response, self.decay)
    }

    /// Endpoint and interval mean under ZOH. Retain the small surviving
    /// initial-state contribution even when the response rounds to one.
    pub fn advance(self, start: f64, target: f64) -> Interval {
        Interval {
            endpoint: self.endpoint(start, target),
            mean: blend(start, target, self.mean_response, self.mean_gain),
        }
    }
}

fn blend(start: f64, target: f64, response: f64, remaining: f64) -> f64 {
    if response <= 0.5 {
        lerp(start, target, response)
    } else {
        lerp(target, start, remaining)
    }
}

/// State of dy/dt = (target - y)/tau and its interval average under ZOH.
pub fn first_order(start: f64, target: f64, dt: f64, tau: f64) -> Interval {
    FirstOrderStep::new(dt, tau).advance(start, target)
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

/// Exact fixed-interval transition of two cascaded real first-order poles.
#[derive(Debug, Clone, Copy)]
pub struct CascadeStep {
    pub oven: FirstOrderStep,
    pub crystal: FirstOrderStep,
    fractions: [f64; 2],
}

impl CascadeStep {
    pub fn new(dt: f64, tau: [f64; 2]) -> Self {
        let ro = dt / tau[0];
        let rc = dt / tau[1];
        let oven = FirstOrderStep::from_ratio(ro);
        let crystal = FirstOrderStep::from_ratio(rc);
        let fractions = if crystal.response == 0.0 {
            [0.0; 2]
        } else {
            cascade_fractions(ro, rc, crystal.response)
        };
        Self {
            oven,
            crystal,
            fractions,
        }
    }

    /// Coefficients of initial oven and constant target at crystal endpoint.
    pub fn transfer(self) -> [f64; 2] {
        self.fractions
            .map(|fraction| fraction * self.crystal.response)
    }

    pub fn advance(self, start: [f64; 2], target: f64) -> [f64; 2] {
        let [o, c] = start;
        let oven = self.oven.endpoint(o, target);
        if self.crystal.response == 0.0 {
            return [oven, c];
        }
        let [from_oven, from_target] = self.fractions;
        let effective = blend(o, target, from_target, from_oven);
        [oven, self.crystal.endpoint(c, effective)]
    }
}

/// Exact endpoint of two cascaded real first-order poles with constant input.
pub fn cascade(start: [f64; 2], target: f64, dt: f64, tau: [f64; 2]) -> [f64; 2] {
    CascadeStep::new(dt, tau).advance(start, target)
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
            let weights = super::CascadeStep::new(dt, taus).transfer();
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
