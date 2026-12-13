//! Stateless random variates keyed by seed, source, channel and sample.
//! Model changes do not shift unrelated random streams.
use std::f64::consts::TAU;

const fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// A stable channel identity whose hash is independent of seed and epoch.
#[derive(Debug, Clone, Copy)]
pub struct ChannelKey(u64);

impl ChannelKey {
    #[must_use = "the prepared key identifies an independent random channel"]
    pub const fn new(channel: u64) -> Self {
        Self(mix(channel.wrapping_add(0x243f_6a88_85a3_08d3)))
    }
}

/// Seed and sample contribution shared by every draw at a given epoch.
#[derive(Debug, Clone, Copy)]
pub struct RandomEpoch(u64);

impl RandomEpoch {
    #[must_use = "the prepared epoch identifies deterministic random draws"]
    pub const fn new(seed: u64, sample: u64) -> Self {
        Self(seed ^ mix(sample.wrapping_add(0x1319_8a2e_0370_7344)))
    }

    #[must_use = "the stream identifies a particular random channel at this epoch"]
    pub const fn stream(self, channel: ChannelKey) -> RandomStream {
        RandomStream(self.0 ^ channel.0)
    }
}

/// Prepared stream, retaining the exact source/channel/sample identity of
/// the public stateless random functions.
#[derive(Debug, Clone, Copy)]
pub struct RandomStream(u64);

impl RandomStream {
    #[must_use = "the returned sample is the deterministic random draw"]
    pub fn uniform(self, source: u64) -> f64 {
        stream_uniform(self.0, source)
    }

    #[must_use = "the returned sample is the deterministic Gaussian draw"]
    pub fn normal(self, source: u64) -> f64 {
        let a = self.uniform(source);
        let b = self.uniform(source ^ 0x8000_0000_0000_0000);
        (-2.0 * a.ln()).sqrt() * (TAU * b).cos()
    }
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
    RandomEpoch::new(seed, sample)
        .stream(ChannelKey::new(channel))
        .uniform(source)
}

#[must_use = "the returned sample is the deterministic Gaussian draw"]
pub fn normal(seed: u64, source: u64, channel: u64, sample: u64) -> f64 {
    RandomEpoch::new(seed, sample)
        .stream(ChannelKey::new(channel))
        .normal(source)
}

/// Immutable exact transition for a sampled stationary OU process.
/// Reuse it for every state sharing the same cadence and time constant.
#[derive(Debug, Clone, Copy)]
pub struct OuStep {
    pub(crate) gain: f64,
    pub(crate) response: f64,
    pub(crate) innovation: f64,
}

impl OuStep {
    #[must_use = "the coefficients determine the discrete OU transition"]
    pub fn new(dt: f64, tau: f64) -> Self {
        let ratio = dt / tau;
        let mut step = Self::from_ratio(ratio);
        if ratio < f64::MIN_POSITIVE && dt > 0.0 {
            step.innovation = std::f64::consts::SQRT_2 * (dt.sqrt() / tau.sqrt());
        }
        step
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
        let step = OuStep::new(dt, tau);
        let mean_gain = if ratio == 0.0 {
            1.0
        } else if ratio.is_infinite() {
            tau / dt
        } else {
            step.response / ratio
        };
        let (correlated, bridge) = if ratio < 0.01 {
            // Factor sqrt(dt/tau) before squaring it: tiny innovation
            // variances can underflow while the actual standard deviations
            // (including the independent bridge) are representable.
            let root = dt.sqrt() / tau.sqrt();
            let endpoint_factor = if ratio < f64::MIN_POSITIVE {
                std::f64::consts::SQRT_2
            } else {
                (-(-2.0 * ratio).exp_m1() / ratio).sqrt()
            };
            let correlated_factor = mean_gain.powi(2) / endpoint_factor;
            let mean_factor =
                2.0 * ratio.mul_add(ratio.mul_add(7.0 / 60.0 - ratio / 24.0, -0.25), 1.0 / 3.0);
            (
                root * correlated_factor,
                root * correlated_factor
                    .mul_add(-correlated_factor, mean_factor)
                    .max(0.0)
                    .sqrt(),
            )
        } else {
            let root_inverse = tau.sqrt() / dt.sqrt();
            let inverse = tau / dt;
            let correlated_factor = root_inverse * step.response.powi(2) / step.innovation;
            let mean_factor = 2.0
                * (step.innovation.powi(2) * 0.5)
                    .mul_add(inverse, 2.0_f64.mul_add(-mean_gain, 1.0));
            (
                root_inverse * correlated_factor,
                root_inverse
                    * correlated_factor
                        .mul_add(-correlated_factor, mean_factor)
                        .max(0.0)
                        .sqrt(),
            )
        };
        Self {
            endpoint_gain: step.gain,
            endpoint_std: step.innovation,
            mean_gain,
            correlated,
            bridge,
        }
    }
}
