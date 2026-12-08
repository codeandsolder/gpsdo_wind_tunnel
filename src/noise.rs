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
