//! Stateless random variates keyed by seed, source, channel and sample.
//! Model changes do not shift unrelated random streams.
use std::f64::consts::TAU;

const fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

const fn stream_key(seed: u64, channel: u64, sample: u64) -> u64 {
    seed ^ mix(channel.wrapping_add(0x243f_6a88_85a3_08d3))
        ^ mix(sample.wrapping_add(0x1319_8a2e_0370_7344))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "the top 52 bits are exactly representable in f64"
)]
fn stream_uniform(key: u64, source: u64) -> f64 {
    let x = mix(key ^ mix(source.wrapping_add(0x9e37_79b9_7f4a_7c15)));
    ((x >> 12) as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)
}

#[must_use = "the returned sample is the deterministic random draw"]
pub fn uniform(seed: u64, source: u64, channel: u64, sample: u64) -> f64 {
    stream_uniform(stream_key(seed, channel, sample), source)
}

#[must_use = "the returned sample is the deterministic Gaussian draw"]
pub fn normal(seed: u64, source: u64, channel: u64, sample: u64) -> f64 {
    let key = stream_key(seed, channel, sample);
    let a = stream_uniform(key, source);
    let b = stream_uniform(key, source ^ 0x8000_0000_0000_0000);
    (-2.0 * a.ln()).sqrt() * (TAU * b).cos()
}

/// Immutable exact transition for a sampled stationary OU process.
/// Reuse it for every state sharing the same cadence and time constant.
#[derive(Debug, Clone, Copy)]
pub struct OuStep {
    gain: f64,
    response: f64,
    innovation: f64,
}

impl OuStep {
    #[must_use = "the coefficients determine the discrete OU transition"]
    pub fn new(dt: f64, tau: f64) -> Self {
        Self::from_ratio(dt / tau)
    }

    pub(crate) fn from_ratio(ratio: f64) -> Self {
        let gain = (-ratio).exp();
        let response = -(-ratio).exp_m1();
        Self {
            gain,
            response,
            innovation: (-(-2.0 * ratio).exp_m1()).sqrt(),
        }
    }

    pub(crate) fn difference_variance_factor(self) -> f64 {
        2.0 * self.response
    }

    pub(crate) fn track(self, previous: Option<f64>, target: f64) -> f64 {
        previous.map_or(target, |v| {
            if self.response <= 0.5 {
                crate::numeric::lerp(v, target, self.response)
            } else {
                crate::numeric::lerp(target, v, self.gain)
            }
        })
    }
}

/// Exact sampled stationary Ornstein–Uhlenbeck process; initialize with sigma*N.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ou {
    value: Option<f64>,
}
impl Ou {
    /// The normal draw is only evaluated when its coefficient is nonzero.
    pub fn advance(&mut self, sigma: f64, step: OuStep, draw: impl FnOnce() -> f64) -> f64 {
        let (gain, innovation) = self
            .value
            .map_or((0.0, sigma), |_| (step.gain, step.innovation * sigma));
        let previous = gain * self.value.unwrap_or(0.0);
        let value = if innovation == 0.0 {
            previous
        } else {
            innovation.mul_add(draw(), previous)
        };
        self.value = Some(value);
        value
    }
}

#[must_use = "the returned value is the quantized input"]
pub fn quantize(x: f64, step: f64) -> f64 {
    if step <= 0.0 {
        return x;
    }
    // Work in the input's units rather than forming an unbounded code
    // coordinate. Ties are rounded away from zero, as with f64::round.
    let remainder = x % step;
    let magnitude = remainder.abs();
    let adjustment = if magnitude >= step - magnitude {
        (step - magnitude).copysign(x)
    } else {
        -remainder
    };
    x + adjustment
}

/// Exact joint endpoint and interval mean of a stationary OU frequency process.
#[derive(Debug, Default, Clone, Copy)]
pub struct IntegratedOu {
    endpoint: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct Interval {
    pub endpoint: f64,
    pub mean: f64,
}

impl IntegratedOu {
    /// Advance from the stationary initial distribution. The independent
    /// standard normals describe initialization, endpoint and bridge.
    #[must_use = "the returned interval area must be included in phase integration"]
    pub fn advance(
        &mut self,
        sigma: f64,
        coeff: IntegratedOuStep,
        mut draw: impl FnMut(usize) -> f64,
    ) -> Interval {
        let start = *self
            .endpoint
            .get_or_insert_with(|| if sigma == 0.0 { 0.0 } else { sigma * draw(0) });
        let z = if sigma == 0.0 || coeff.endpoint_std == 0.0 {
            0.0
        } else {
            draw(1)
        };
        let bridge = if sigma == 0.0 || coeff.bridge == 0.0 {
            0.0
        } else {
            draw(2)
        };
        let endpoint = (sigma * coeff.endpoint_std).mul_add(z, coeff.endpoint_gain * start);
        let mean = sigma.mul_add(
            coeff.bridge.mul_add(bridge, coeff.correlated * z),
            coeff.mean_gain * start,
        );
        self.endpoint = Some(endpoint);
        Interval { endpoint, mean }
    }
}

/// Exact Brownian frequency endpoint and interval mean.
#[must_use = "the returned endpoint and area are required for exact interval integration"]
pub fn random_walk_interval(start: f64, diffusion: f64, dt: f64, z: [f64; 2]) -> Interval {
    let increment = diffusion * dt.sqrt();
    Interval {
        endpoint: increment.mul_add(z[0], start),
        mean: increment.mul_add(0.5f64.mul_add(z[0], z[1] / 12.0_f64.sqrt()), start),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct IntegratedOuStep {
    pub(crate) endpoint_gain: f64,
    pub(crate) endpoint_std: f64,
    pub(crate) mean_gain: f64,
    pub(crate) correlated: f64,
    pub(crate) bridge: f64,
}
impl IntegratedOuStep {
    /// Resolve the joint endpoint/interval-mean transition.
    #[must_use = "the coefficients determine exact sampled frequency and phase noise"]
    pub fn new(dt: f64, tau: f64) -> Self {
        let ratio = dt / tau;
        if ratio == 0.0 {
            return Self {
                endpoint_gain: 1.0,
                endpoint_std: 0.0,
                mean_gain: 1.0,
                correlated: 0.0,
                bridge: 0.0,
            };
        }
        let decay = -(-ratio).exp_m1();
        let endpoint_var = -(-2.0 * ratio).exp_m1();
        let endpoint_std = endpoint_var.sqrt();
        let mean_gain = decay / ratio;
        let mean_var = if ratio < 0.01 {
            2.0 * ratio * ratio.mul_add(ratio.mul_add(7.0 / 60.0 - ratio / 24.0, -0.25), 1.0 / 3.0)
        } else {
            2.0 * (2.0f64.mul_add(-mean_gain, 1.0) + endpoint_var * 0.5 / ratio) / ratio
        };
        let correlated = mean_gain * decay / endpoint_std;
        Self {
            endpoint_gain: (-ratio).exp(),
            endpoint_std,
            mean_gain,
            correlated,
            bridge: correlated.mul_add(-correlated, mean_var).max(0.0).sqrt(),
        }
    }
}
