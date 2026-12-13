//! ANTEX 1.4 absolute GPS antenna correction, with time-valid satellite
//! calibrations, receiver serial/type selection and azimuth/zenith PCV.
use crate::ephemeris::{Epoch, parse_epoch};
use crate::numeric::count_f64;
use crate::orbit::{Vec3, add, dot, norm, rotate_z, scale, sub};
use crate::text_input::{lossy_text, next_bytes_line};
use num_traits::ToPrimitive;
use std::collections::BTreeMap;
use std::io::BufRead;

fn numbers(s: &str) -> Result<Vec<f64>, String> {
    let out = s
        .split_ascii_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "invalid ANTEX numeric value")?;
    if out.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite ANTEX value".into());
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct Pattern {
    offset_m: Vec3,
    zenith: [f64; 3],
    dazi: f64,
    noazi: Vec<f64>,
    azimuth: Vec<Vec<f64>>,
}
impl Pattern {
    fn valid(&self) -> bool {
        let [lo, hi, step] = self.zenith;
        let intervals = (hi - lo) / step;
        if !(step > 0.0
            && lo >= 0.0
            && hi <= 180.0
            && hi >= lo
            && intervals.is_finite()
            && (intervals - intervals.round()).abs() < 1e-8
            && intervals < 1000.0)
        {
            return false;
        }
        let Some(n) = intervals.round().to_usize().and_then(|n| n.checked_add(1)) else {
            return false;
        };
        if self.noazi.len() != n || self.dazi < 0.0 {
            return false;
        }
        if self.dazi == 0.0 {
            return self.azimuth.is_empty();
        }
        let rows = 360.0 / self.dazi;
        rows.is_finite()
            && (rows - rows.round()).abs() < 1e-8
            && rows < 10000.0
            && rows.round().to_usize().and_then(|n| n.checked_add(1)) == Some(self.azimuth.len())
            && self.azimuth.iter().all(|r| r.len() == n)
    }
    fn pcv_m(&self, zenith_deg: f64, azimuth_deg: f64) -> Option<f64> {
        let [lo, hi, step] = self.zenith;
        if !zenith_deg.is_finite() || zenith_deg < lo - 1e-8 || zenith_deg > hi + 1e-8 {
            return None;
        }
        let zenith_coord = (zenith_deg.clamp(lo, hi) - lo) / step;
        let zenith_index = zenith_coord.floor().to_usize()?;
        let zenith_fraction = zenith_coord - count_f64(zenith_index);
        let interp = |row: &[f64]| {
            let lower = *row.get(zenith_index)?;
            let upper = row.get(zenith_index + 1).copied().unwrap_or(lower);
            Some((upper - lower).mul_add(zenith_fraction, lower))
        };
        if self.dazi == 0.0 {
            return interp(&self.noazi);
        }
        let azimuth_coord = azimuth_deg.rem_euclid(360.0) / self.dazi;
        let azimuth_index = azimuth_coord.floor().to_usize()?;
        let azimuth_fraction = azimuth_coord - count_f64(azimuth_index);
        let lower = interp(self.azimuth.get(azimuth_index)?)?;
        let upper = interp(self.azimuth.get(azimuth_index + 1)?)?;
        Some((upper - lower).mul_add(azimuth_fraction, lower))
    }

    fn correction_m(&self, ray: PatternRay) -> Option<f64> {
        Some(-dot(self.offset_m, ray.direction) + self.pcv_m(ray.zenith_deg, ray.azimuth_deg)?)
    }
}

#[derive(Clone, Copy)]
struct PatternRay {
    direction: Vec3,
    zenith_deg: f64,
    azimuth_deg: f64,
}

impl PatternRay {
    fn new(direction: Vec3, patterns: [&Pattern; 2]) -> Self {
        Self {
            direction,
            zenith_deg: direction[2].clamp(-1.0, 1.0).acos().to_degrees(),
            azimuth_deg: if patterns.iter().any(|p| p.dazi > 0.0) {
                direction[1].atan2(direction[0]).to_degrees()
            } else {
                0.0
            },
        }
    }
}

#[derive(Debug, Clone)]
struct Antenna {
    kind: String,
    serial: String,
    svn: String,
    start_s: f64,
    end_s: f64,
    model: String,
    patterns: BTreeMap<String, Pattern>,
}
impl Default for Antenna {
    fn default() -> Self {
        Self {
            kind: String::new(),
            serial: String::new(),
            svn: String::new(),
            start_s: f64::NEG_INFINITY,
            end_s: f64::INFINITY,
            model: String::new(),
            patterns: BTreeMap::new(),
        }
    }
}
#[derive(Debug, Clone)]
pub struct Antennas {
    satellites: BTreeMap<String, Vec<Antenna>>,
    receivers: Vec<Antenna>,
}
fn band(signal: &str) -> Option<&'static str> {
    match signal.as_bytes().first()? {
        b'1' => Some("G01"),
        b'2' => Some("G02"),
        b'5' => Some("G05"),
        _ => None,
    }
}

#[derive(Default)]
struct PatternReader {
    dazi: f64,
    zenith: [f64; 3],
    freq: Option<(String, Pattern)>,
}

impl PatternReader {
    fn consume(
        &mut self,
        label: &str,
        data: &str,
        line: &str,
        current: &mut Option<Antenna>,
    ) -> Result<(), String> {
        match label {
            "DAZI" => {
                self.dazi = *numbers(data)?.first().ok_or("ANTEX DAZI missing")?;
            }
            "ZEN1 / ZEN2 / DZEN" => {
                self.zenith = numbers(data)?
                    .try_into()
                    .map_err(|_| "expected three ANTEX zenith values")?;
            }
            "START OF FREQUENCY" => {
                let name = data.trim().to_owned();
                self.freq = if matches!(name.as_str(), "G01" | "G02" | "G05") {
                    Some((
                        name,
                        Pattern {
                            offset_m: [f64::NAN; 3],
                            zenith: self.zenith,
                            dazi: self.dazi,
                            noazi: Vec::new(),
                            azimuth: Vec::new(),
                        },
                    ))
                } else {
                    None
                };
            }
            "NORTH / EAST / UP" => {
                if let Some((_, p)) = &mut self.freq {
                    let v: [f64; 3] = numbers(data)?
                        .try_into()
                        .map_err(|_| "invalid ANTEX offset")?;
                    p.offset_m = v.map(|v| v * 1e-3);
                }
            }
            "END OF FREQUENCY" => {
                if let Some((name, p)) = self.freq.take() {
                    if !p.valid() || p.offset_m.iter().any(|v| !v.is_finite()) {
                        return Err(format!("invalid ANTEX grid for {name}"));
                    }
                    if current
                        .as_mut()
                        .ok_or("ANTEX frequency outside block")?
                        .patterns
                        .insert(name, p)
                        .is_some()
                    {
                        return Err("duplicate ANTEX frequency".into());
                    }
                }
            }
            // Grid rows extend past the standard 80-column label field.
            _ => {
                if let Some((_, p)) = &mut self.freq {
                    let prefix = line.get(..8).unwrap_or(line).trim();
                    if prefix == "NOAZI" {
                        if !p.noazi.is_empty() {
                            return Err("duplicate ANTEX NOAZI row".into());
                        }
                        p.noazi = numbers(line.get(8..).ok_or("truncated ANTEX NOAZI")?)?
                            .into_iter()
                            .map(|v| v * 1e-3)
                            .collect();
                        if p.noazi.is_empty() {
                            return Err("empty ANTEX NOAZI row".into());
                        }
                    } else if let Ok(az) = prefix.parse::<f64>() {
                        if !az.is_finite()
                            || p.dazi <= 0.0
                            || (count_f64(p.azimuth.len())).mul_add(-p.dazi, az).abs() > 1e-7
                        {
                            return Err("unordered ANTEX azimuth grid".into());
                        }
                        p.azimuth.push(
                            numbers(line.get(8..).ok_or("truncated ANTEX azimuth row")?)?
                                .into_iter()
                                .map(|v| v * 1e-3)
                                .collect(),
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

impl Antennas {
    pub(crate) fn parse(
        mut reader: impl BufRead,
        origin: Epoch,
        receiver_type: &str,
        model: &str,
    ) -> Result<Self, String> {
        let mut absolute = false;
        let mut in_header = true;
        let mut current = None::<Antenna>;
        let mut wanted = false;
        let mut patterns = PatternReader::default();
        let mut out = Self {
            satellites: BTreeMap::new(),
            receivers: Vec::new(),
        };
        let mut bytes = Vec::new();
        while next_bytes_line(&mut reader, &mut bytes)? {
            // Fixed-column labels are ASCII even when a historical
            // comment contains non-UTF8 bytes. Most receiver grid rows
            // are irrelevant to the requested antenna; skip decoding.
            let label = std::str::from_utf8(
                bytes
                    .get(60..80)
                    .or_else(|| bytes.get(60..))
                    .unwrap_or_default(),
            )
            .unwrap_or_default()
            .trim_ascii();
            if !in_header
                && !wanted
                && !matches!(
                    label,
                    "START OF ANTENNA" | "TYPE / SERIAL NO" | "END OF ANTENNA"
                )
            {
                continue;
            }
            let line = lossy_text(&bytes);
            let line = line.as_ref();
            let data = line.get(..60).unwrap_or(line);
            if in_header {
                match label {
                    "ANTEX VERSION / SYST" => {
                        if data.split_ascii_whitespace().next() != Some("1.4") {
                            return Err("expected ANTEX 1.4".into());
                        }
                    }
                    "PCV TYPE / REFANT" => absolute = data.starts_with('A'),
                    "END OF HEADER" => {
                        in_header = false;
                        if !absolute {
                            return Err("ANTEX relative calibrations unsupported".into());
                        }
                    }
                    _ => {}
                }
                continue;
            }
            match label {
                "START OF ANTENNA" => {
                    current = Some(Antenna::default());
                    wanted = false;
                    patterns = PatternReader::default();
                }
                "TYPE / SERIAL NO" => {
                    let a = current.as_mut().ok_or("ANTEX antenna type outside block")?;
                    data.get(..20)
                        .ok_or("truncated ANTEX type")?
                        .clone_into(&mut a.kind);
                    data.get(20..40)
                        .ok_or("truncated ANTEX serial")?
                        .trim()
                        .clone_into(&mut a.serial);
                    data.get(40..50).unwrap_or("").trim().clone_into(&mut a.svn);
                    wanted = (a.serial.len() == 3
                        && a.serial.starts_with('G')
                        && a.svn.starts_with('G'))
                        || a.kind.trim_end() == receiver_type.trim_end();
                }
                "END OF ANTENNA" if !wanted => {
                    current = None;
                }
                _ if !wanted => {}
                "VALID FROM" | "VALID UNTIL" => {
                    let t = parse_epoch(data.trim())?.relative(origin);
                    let a = current.as_mut().ok_or("ANTEX validity outside block")?;
                    if label == "VALID FROM" {
                        a.start_s = t;
                    } else {
                        a.end_s = t;
                    }
                }
                "SINEX CODE" => {
                    data.trim().clone_into(
                        &mut current.as_mut().ok_or("ANTEX model outside block")?.model,
                    );
                }
                "END OF ANTENNA" => {
                    let a = current.take().ok_or("unmatched ANTEX end")?;
                    wanted = false;
                    if a.patterns.is_empty() {
                        continue;
                    }
                    // Ignore incompatible historical records, but require the
                    // requested calibration release for any selected interval.
                    if a.model != model {
                        continue;
                    }
                    if a.start_s > a.end_s {
                        return Err("invalid ANTEX validity interval".into());
                    }
                    if a.serial.len() == 3 && a.serial.starts_with('G') && a.svn.starts_with('G') {
                        out.satellites.entry(a.serial.clone()).or_default().push(a);
                    } else {
                        out.receivers.push(a);
                    }
                }
                _ => patterns.consume(label, data, line, &mut current)?,
            }
        }
        if in_header || out.receivers.is_empty() || out.satellites.is_empty() {
            return Err(
                "missing requested absolute ANTEX satellite or receiver calibration".into(),
            );
        }
        Ok(out)
    }

    fn satellite(&self, sat: &str, time_s: f64) -> Option<&Antenna> {
        let mut matches = self
            .satellites
            .get(sat)?
            .iter()
            .filter(|a| time_s >= a.start_s && time_s <= a.end_s);
        let found = matches.next()?;
        matches.next().is_none().then_some(found)
    }
    fn receiver(&self, serial: &str, time_s: f64) -> Option<&Antenna> {
        let valid = self
            .receivers
            .iter()
            .filter(|a| time_s >= a.start_s && time_s <= a.end_s);
        let mut exact = valid
            .clone()
            .filter(|a| !a.serial.is_empty() && a.serial == serial);
        if let Some(found) = exact.next() {
            return exact.next().is_none().then_some(found);
        }
        let mut generic = valid.filter(|a| a.serial.is_empty());
        let found = generic.next()?;
        generic.next().is_none().then_some(found)
    }

    pub(crate) fn corrections(
        &self,
        sat: &str,
        serial: &str,
        signals: &[String; 2],
        geometry: CorrectionGeometry,
    ) -> Option<[f64; 2]> {
        let CorrectionGeometry {
            time_s,
            ray,
            local,
            body,
            arp_neu,
        } = geometry;
        let antenna = self.satellite(sat, time_s)?;
        let receiver = self.receiver(serial, time_s)?;
        let bands = [band(&signals[0])?, band(&signals[1])?];
        let sat_patterns = [
            antenna.patterns.get(bands[0])?,
            antenna.patterns.get(bands[1])?,
        ];
        let rx_patterns = [
            receiver.patterns.get(bands[0])?,
            receiver.patterns.get(bands[1])?,
        ];
        let receiver_ray = PatternRay::new(local.project(ray), rx_patterns);
        let satellite_ray = PatternRay::new(body.project(scale(ray, -1.0)), sat_patterns);
        let arp = dot(arp_neu, receiver_ray.direction);
        let mut result = [0.0; 2];
        for i in 0..2 {
            result[i] = sat_patterns[i].correction_m(satellite_ray)?
                + rx_patterns[i].correction_m(receiver_ray)?
                - arp;
        }
        Some(result)
    }
}

#[derive(Clone, Copy)]
pub struct CorrectionGeometry {
    pub time_s: f64,
    pub ray: Vec3,
    pub local: Basis,
    pub body: Basis,
    pub arp_neu: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub struct Basis {
    pub x: Vec3,
    pub y: Vec3,
    pub z: Vec3,
}
impl Basis {
    pub(crate) fn project(self, v: Vec3) -> Vec3 {
        [dot(v, self.x), dot(v, self.y), dot(v, self.z)]
    }
}
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[2].mul_add(-b[1], a[1] * b[2]),
        a[0].mul_add(-b[2], a[2] * b[0]),
        a[1].mul_add(-b[0], a[0] * b[1]),
    ]
}
pub fn unit(v: Vec3) -> Option<Vec3> {
    let n = norm(v);
    (n.is_finite() && n > 1e-12).then(|| scale(v, 1.0 / n))
}
pub fn local_basis(latitude_deg: f64, longitude_deg: f64) -> Basis {
    let (sl, cl) = latitude_deg.to_radians().sin_cos();
    let (so, co) = longitude_deg.to_radians().sin_cos();
    Basis {
        x: [-sl * co, -sl * so, cl],
        y: [-so, co, 0.0],
        z: [cl * co, cl * so, sl],
    }
}

/// Approximate Sun ECEF position for nominal yaw-steering, sufficient for
/// centimetre-scale PCO projection. No EOP, yaw manoeuvre or eclipse model.
pub fn sun_ecef(origin: Epoch, time_s: f64, gps_minus_utc_s: f64) -> Vec3 {
    let d = origin.j2000_days(time_s);
    let tt = d + 51.184 / 86400.0;
    let g = 0.985_600_3f64.mul_add(tt, 357.528).to_radians();
    let lon = 0.020f64
        .mul_add(
            (2.0 * g).sin(),
            1.915f64.mul_add(g.sin(), 0.985_647_4f64.mul_add(tt, 280.460)),
        )
        .to_radians();
    let obliquity = 0.000_000_4f64.mul_add(-tt, 23.439).to_radians();
    let r = 149_597_870_700.0
        * 0.00014f64.mul_add(-(2.0 * g).cos(), 0.01671f64.mul_add(-g.cos(), 1.00014));
    let eci = scale(
        [
            lon.cos(),
            obliquity.cos() * lon.sin(),
            obliquity.sin() * lon.sin(),
        ],
        r,
    );
    let gmst = 360.985_647_366_29f64
        .mul_add(d - gps_minus_utc_s / 86400.0, 280.460_618_37)
        .to_radians();
    rotate_z(eci, -gmst)
}

pub fn satellite_basis(position: Vec3, sun: Vec3) -> Option<Basis> {
    let z = unit(scale(position, -1.0))?;
    let solar = unit(sub(sun, position))?;
    let y = unit(cross(z, solar))?;
    let x = cross(y, z);
    Some(Basis { x, y, z })
}

/// Principal phase wind-up in cycles. Caller unwraps on each continuous arc.
/// Receiver dipoles point north and west; ray is receiver -> satellite.
pub fn windup_cycles(ray: Vec3, receiver: Basis, satellite: Basis) -> Option<f64> {
    let k = scale(ray, -1.0);
    let ds = sub(
        sub(satellite.x, scale(k, dot(k, satellite.x))),
        cross(k, satellite.y),
    );
    let west = scale(receiver.y, -1.0);
    let dr = add(
        sub(receiver.x, scale(k, dot(k, receiver.x))),
        cross(k, west),
    );
    let ds = unit(ds)?;
    let dr = unit(dr)?;
    Some(dot(k, cross(ds, dr)).atan2(dot(ds, dr)) / std::f64::consts::TAU)
}
