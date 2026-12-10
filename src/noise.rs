//! Stateless random variates keyed by seed, source, channel and sample.
//! Model changes do not shift unrelated random streams.
use std::f64::consts::TAU;

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

pub fn uniform(seed: u64, source: u64, channel: u64, sample: u64) -> f64 {
    let x = mix(seed
        ^ mix(source.wrapping_add(0x9e3779b97f4a7c15))
        ^ mix(channel.wrapping_add(0x243f6a8885a308d3))
        ^ mix(sample.wrapping_add(0x13198a2e03707344)));
    ((x >> 12) as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)
}

pub fn normal(seed: u64, source: u64, channel: u64, sample: u64) -> f64 {
    let a = uniform(seed, source, channel, sample);
    let b = uniform(seed, source ^ 0x8000000000000000, channel, sample);
    (-2.0 * a.ln()).sqrt() * (TAU * b).cos()
}

/// Exact sampled stationary Ornstein–Uhlenbeck process; initialize with sigma*N.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ou {
    value: Option<f64>,
}
impl Ou {
    pub fn advance(&mut self, sigma: f64, tau: f64, dt: f64, z: f64) -> f64 {
        let a = (-dt / tau).exp();
        let value = self.value.map_or(sigma * z, |v| {
            a * v + (-(-2.0 * dt / tau).exp_m1()).sqrt() * sigma * z
        });
        self.value = Some(value);
        value
    }
}

pub fn quantize(x: f64, step: f64) -> f64 {
    if step > 0.0 {
        (x / step).round() * step
    } else {
        x
    }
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
    #[must_use]
    pub fn advance(&mut self, sigma: f64, tau: f64, dt: f64, z: [f64; 3]) -> Interval {
        let start = *self.endpoint.get_or_insert(sigma * z[0]);
        let ratio = dt / tau;
        let decay = -(-ratio).exp_m1();
        let endpoint_var = -(-2.0 * ratio).exp_m1();
        let endpoint_std = endpoint_var.sqrt();
        let endpoint = (1.0 - decay) * start + sigma * endpoint_std * z[1];
        // Integral of (1-exp(-u))^2. The expansion prevents cancellation.
        let integral = if ratio < 0.01 {
            ratio.powi(3) * (1.0 / 3.0 + ratio * (-0.25 + ratio * (7.0 / 60.0 - ratio / 24.0)))
        } else {
            ratio - 2.0 * decay + endpoint_var * 0.5
        };
        let mean_std_squared = 2.0 * integral / ratio.powi(2);
        let correlated = decay.powi(2) / (ratio * endpoint_std);
        let bridge = (mean_std_squared - correlated.powi(2)).max(0.0).sqrt();
        let mean = decay / ratio * start + sigma * (correlated * z[1] + bridge * z[2]);
        self.endpoint = Some(endpoint);
        Interval { endpoint, mean }
    }
}

/// Exact Brownian frequency endpoint and interval mean.
#[must_use]
pub fn random_walk_interval(start: f64, diffusion: f64, dt: f64, z: [f64; 2]) -> Interval {
    let increment = diffusion * dt.sqrt();
    Interval {
        endpoint: start + increment * z[0],
        mean: start + increment * (0.5 * z[0] + z[1] / 12.0_f64.sqrt()),
    }
}
