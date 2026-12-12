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
    rotate_with(v, s, c)
}

fn rotate_with(v: Vec3, s: f64, c: f64) -> Vec3 {
    [
        f64::mul_add(s, -v[1], c * v[0]),
        f64::mul_add(c, v[1], s * v[0]),
        v[2],
    ]
}

pub(crate) fn validate(sky: &Sky) -> Result<(), String> {
    if sky.planes == 0
        || sky.satellites_per_plane == 0
        || sky.planes.saturating_mul(sky.satellites_per_plane) > 256
        || !(0.0..0.2).contains(&sky.eccentricity)
        || !sky.orbit_radius_m.is_finite()
        || sky.orbit_radius_m * (1.0 - sky.eccentricity) <= 6.5e6
        || !(sky.orbit_radius_m * (1.0 + sky.eccentricity)).is_finite()
        || !sky.inclination_deg.is_finite()
        || !sky.orbit_phase_deg.is_finite()
    {
        return Err("invalid synthetic constellation".into());
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct Slot {
    mean_phase: f64,
    ascending_node: f64,
}

/// Validated synthetic constellation with immutable, precomputed orbital
/// parameters. Each propagation evaluates only time-dependent quantities.
pub struct Constellation {
    semi_major: f64,
    eccentricity: f64,
    mean_motion: f64,
    transverse_radius: f64,
    inclination: [f64; 2],
    slots: Vec<Slot>,
}

impl Constellation {
    /// Resolve the configured circular or low-eccentricity orbital planes.
    ///
    /// # Errors
    /// Invalid constellation size, geometry or orbital elements.
    pub fn new(sky: &Sky) -> Result<Self, String> {
        validate(sky)?;
        Ok(Self::construct(sky))
    }

    pub(crate) fn from_validated(scenario: crate::config::ValidatedScenario<'_>) -> Self {
        Self::construct(&scenario.get().sky)
    }

    fn construct(sky: &Sky) -> Self {
        let semi_major = sky.orbit_radius_m;
        let eccentricity = sky.eccentricity;
        let count = sky.planes * sky.satellites_per_plane;
        let (si, ci) = sky.inclination_deg.to_radians().sin_cos();
        let phase = sky.orbit_phase_deg.to_radians().rem_euclid(TAU);
        let slots = (0..count)
            .map(|id| {
                let plane = id / sky.satellites_per_plane;
                let slot = id % sky.satellites_per_plane;
                Slot {
                    mean_phase: TAU.mul_add(
                        f64::from(slot) / f64::from(sky.satellites_per_plane)
                            + f64::from(plane) / f64::from(count),
                        phase,
                    ),
                    ascending_node: TAU * f64::from(plane) / f64::from(sky.planes),
                }
            })
            .collect();
        Self {
            semi_major,
            eccentricity,
            mean_motion: (MU / semi_major).sqrt() / semi_major,
            transverse_radius: semi_major * eccentricity.mul_add(-eccentricity, 1.0).sqrt(),
            inclination: (si, ci).into(),
            slots,
        }
    }

    // The orbital position in the frame whose x axis is the ascending
    // node and whose z axis is Earth's spin axis. Earth rotation is
    // deliberately applied separately at the requested frame epoch.
    fn node_position(&self, slot: Slot, time_s: f64) -> Vec3 {
        let mean = self
            .mean_motion
            .mul_add(time_s, slot.mean_phase)
            .rem_euclid(TAU);
        let e = self.eccentricity;
        let mut eccentric = mean;
        let mut trig = eccentric.sin_cos();
        // Newton iteration for the validated low-eccentricity domain.
        // Once the representable angle stops changing, another iteration
        // is exactly redundant. Reuse its sine and cosine at convergence.
        for _ in 0..6 {
            let (sin, cos) = trig;
            let next = eccentric - (e.mul_add(-sin, eccentric) - mean) / e.mul_add(-cos, 1.0);
            if next.to_bits() == eccentric.to_bits() {
                break;
            }
            eccentric = next;
            trig = eccentric.sin_cos();
        }
        let (sin, cos) = trig;
        let x = self.semi_major * (cos - e);
        let y = self.transverse_radius * sin;
        let [si, ci] = self.inclination;
        [x, y * ci, y * si]
    }

    /// Propagated satellite position, absent for an invalid index or time.
    #[must_use = "the propagated position may be unavailable for an invalid index or time"]
    pub fn position(&self, id: u32, time_s: f64) -> Option<Vec3> {
        let slot = *self.slots.get(id as usize)?;
        if !time_s.is_finite() {
            return None;
        }
        let pos = rotate_z(
            self.node_position(slot, time_s),
            EARTH_RATE.mul_add(-time_s, slot.ascending_node),
        );
        pos.into_iter().all(f64::is_finite).then_some(pos)
    }

    /// Iterate transmit time, then rotate the transmit ECEF coordinate into receive ECEF.
    #[must_use = "the reception-frame position may be unavailable for invalid inputs"]
    pub fn received_position(&self, id: u32, t: f64, receiver: Vec3) -> Option<Vec3> {
        let slot = *self.slots.get(id as usize)?;
        if !t.is_finite() || !receiver.into_iter().all(f64::is_finite) {
            return None;
        }
        // The transmit ECEF rotation and subsequent Earth-rotation
        // correction compose to the receive-frame rotation, independent
        // of light time. Solve distance in the node frame and rotate the
        // final position only once.
        let (sin, cos) = EARTH_RATE.mul_add(-t, slot.ascending_node).sin_cos();
        let receiver = rotate_with(receiver, -sin, cos);
        let mut delay = 0.075;
        let mut pos = [0.0; 3];
        for _ in 0..3 {
            pos = self.node_position(slot, t - delay);
            delay = norm(sub(pos, receiver)) / C;
            if !delay.is_finite() {
                return None;
            }
        }
        let pos = rotate_with(pos, sin, cos);
        pos.into_iter().all(f64::is_finite).then_some(pos)
    }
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
