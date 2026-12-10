//! Analytic GPS-like synthetic constellation. No dependence on host wall clock.
use crate::config::{Site, Sky};
use std::f64::consts::TAU;

pub const C: f64 = 299_792_458.0;
const MU: f64 = 3.986004418e14;
pub(crate) const EARTH_RATE: f64 = 7.2921151467e-5;
pub type Vec3 = [f64; 3];

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}
pub fn scale(a: Vec3, s: f64) -> Vec3 {
    a.map(|x| x * s)
}

pub fn site_ecef(site: &Site) -> (Vec3, Vec3) {
    let (sl, cl) = site.latitude_deg.to_radians().sin_cos();
    let (so, co) = site.longitude_deg.to_radians().sin_cos();
    let a = 6_378_137.0;
    let e2 = 6.69437999014e-3;
    let n = a / (1.0 - e2 * sl * sl).sqrt();
    (
        [
            (n + site.altitude_m) * cl * co,
            (n + site.altitude_m) * cl * so,
            (n * (1.0 - e2) + site.altitude_m) * sl,
        ],
        [cl * co, cl * so, sl],
    )
}

pub(crate) fn rotate_z(v: Vec3, theta: f64) -> Vec3 {
    let (s, c) = theta.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
}

pub fn position(sky: &Sky, id: u32, t: f64) -> Vec3 {
    let plane = id / sky.satellites_per_plane;
    let slot = id % sky.satellites_per_plane;
    let a = sky.orbit_radius_m;
    let n = (MU / a.powi(3)).sqrt();
    let mean = (sky.orbit_phase_deg.to_radians()
        + TAU
            * (f64::from(slot) / f64::from(sky.satellites_per_plane)
                + f64::from(plane) / f64::from(sky.planes * sky.satellites_per_plane))
        + n * t)
        .rem_euclid(TAU);
    let e = sky.eccentricity;
    let mut eccentric = mean;
    for _ in 0..6 {
        eccentric -= (eccentric - e * eccentric.sin() - mean) / (1.0 - e * eccentric.cos());
    }
    let x = a * (eccentric.cos() - e);
    let y = a * (1.0 - e * e).sqrt() * eccentric.sin();
    let (si, ci) = sky.inclination_deg.to_radians().sin_cos();
    rotate_z(
        [x, y * ci, y * si],
        TAU * f64::from(plane) / f64::from(sky.planes) - EARTH_RATE * t,
    )
}

/// Iterate transmit time, then rotate the transmit ECEF coordinate into receive ECEF.
pub fn received_position(sky: &Sky, id: u32, t: f64, receiver: Vec3) -> Vec3 {
    let mut delay = 0.075;
    let mut pos = [0.0; 3];
    for _ in 0..3 {
        pos = rotate_z(position(sky, id, t - delay), -EARTH_RATE * delay);
        delay = norm(sub(pos, receiver)) / C;
    }
    pos
}

/// Convert a surveyed WGS84 ECEF station to a scenario site.
#[must_use]
pub fn site_from_ecef(position: Vec3) -> Option<Site> {
    if !position.iter().all(|v| v.is_finite()) || !(6.0e6..7.0e6).contains(&norm(position)) {
        return None;
    }
    let [x, y, z] = position;
    let p = x.hypot(y);
    let a = 6_378_137.0;
    let e2 = 6.694_379_990_14e-3;
    let mut latitude = z.atan2(p * (1.0 - e2));
    for _ in 0..8 {
        let n = a / (1.0 - e2 * latitude.sin().powi(2)).sqrt();
        latitude = (z + n * e2 * latitude.sin()).atan2(p);
    }
    let (s, c) = latitude.sin_cos();
    let altitude = p * c + z * s - a * (1.0 - e2 * s * s).sqrt();
    Some(Site {
        latitude_deg: latitude.to_degrees(),
        longitude_deg: y.atan2(x).to_degrees(),
        altitude_m: altitude,
        ..Site::default()
    })
}
