//! Analytic GPS-like synthetic constellation. No dependence on host wall clock.
use crate::config::{Site, Sky};
use std::f64::consts::TAU;

pub const C: f64 = 299_792_458.0;
const MU: f64 = 3.986_004_418e14;
pub(crate) const EARTH_RATE: f64 = 7.292_115_146_7e-5;
pub type Vec3 = [f64; 3];

#[must_use = "the returned vector is the sum without mutating either input"]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}
#[must_use = "the returned vector is the difference without mutating either input"]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}
#[must_use = "the returned scalar is the inner product"]
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
#[must_use = "the returned scalar is the vector magnitude"]
pub fn norm(a: Vec3) -> f64 {
    let square = dot(a, a);
    if square.is_normal() {
        square.sqrt()
    } else {
        a[0].hypot(a[1]).hypot(a[2])
    }
}
#[must_use = "the returned vector is scaled without mutating the input"]
pub fn scale(a: Vec3, s: f64) -> Vec3 {
    a.map(|x| x * s)
}

#[must_use = "the returned vectors describe the site position and local vertical"]
pub fn site_ecef(site: &Site) -> (Vec3, Vec3) {
    let (sl, cl) = site.latitude_deg.to_radians().sin_cos();
    let (so, co) = site.longitude_deg.to_radians().sin_cos();
    let a = 6_378_137.0;
    let e2 = 6.694_379_990_14e-3;
    let n = a / f64::mul_add(e2 * sl, -sl, 1.0).sqrt();
    (
        [
            (n + site.altitude_m) * cl * co,
            (n + site.altitude_m) * cl * so,
            f64::mul_add(n, 1.0 - e2, site.altitude_m) * sl,
        ],
        [cl * co, cl * so, sl],
    )
}

pub(crate) fn rotate_z(v: Vec3, theta: f64) -> Vec3 {
    let (s, c) = theta.sin_cos();
    [
        f64::mul_add(s, -v[1], c * v[0]),
        f64::mul_add(c, v[1], s * v[0]),
        v[2],
    ]
}

#[must_use = "the returned vector is the propagated satellite position"]
pub fn position(sky: &Sky, id: u32, time_s: f64) -> Vec3 {
    let plane = id / sky.satellites_per_plane;
    let slot = id % sky.satellites_per_plane;
    let semi_major = sky.orbit_radius_m;
    let mean_motion = (MU / semi_major.powi(3)).sqrt();
    let mean = mean_motion
        .mul_add(
            time_s,
            TAU.mul_add(
                f64::from(slot) / f64::from(sky.satellites_per_plane)
                    + f64::from(plane) / f64::from(sky.planes * sky.satellites_per_plane),
                sky.orbit_phase_deg.to_radians(),
            ),
        )
        .rem_euclid(TAU);
    let eccentricity = sky.eccentricity;
    let mut eccentric = mean;
    for _ in 0..6 {
        eccentric -= (eccentricity.mul_add(-eccentric.sin(), eccentric) - mean)
            / eccentricity.mul_add(-eccentric.cos(), 1.0);
    }
    let x = semi_major * (eccentric.cos() - eccentricity);
    let y = semi_major * eccentricity.mul_add(-eccentricity, 1.0).sqrt() * eccentric.sin();
    let (si, ci) = sky.inclination_deg.to_radians().sin_cos();
    rotate_z(
        [x, y * ci, y * si],
        EARTH_RATE.mul_add(-time_s, TAU * f64::from(plane) / f64::from(sky.planes)),
    )
}

/// Iterate transmit time, then rotate the transmit ECEF coordinate into receive ECEF.
#[must_use = "the returned vector is the reception-frame satellite position"]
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
#[must_use = "the returned surveyed site is absent for invalid positions"]
pub fn site_from_ecef(position: Vec3) -> Option<Site> {
    if !position.iter().all(|v| v.is_finite()) || !(6.0e6..7.0e6).contains(&norm(position)) {
        return None;
    }
    let [x, y, z] = position;
    let horizontal = x.hypot(y);
    let semi_major = 6_378_137.0;
    let e2 = 6.694_379_990_14e-3;
    let mut latitude = z.atan2(horizontal * (1.0 - e2));
    for _ in 0..8 {
        let prime_vertical = semi_major / f64::mul_add(e2, -latitude.sin().powi(2), 1.0).sqrt();
        latitude = f64::mul_add(prime_vertical * e2, latitude.sin(), z).atan2(horizontal);
    }
    let (sin_lat, cos_lat) = latitude.sin_cos();
    let altitude = f64::mul_add(
        semi_major,
        -f64::mul_add(e2 * sin_lat, -sin_lat, 1.0).sqrt(),
        f64::mul_add(z, sin_lat, horizontal * cos_lat),
    );
    Some(Site {
        latitude_deg: latitude.to_degrees(),
        longitude_deg: y.atan2(x).to_degrees(),
        altitude_m: altitude,
        ..Site::default()
    })
}
