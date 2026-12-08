//! Recorded ECEF orbit and clock products. GPS SP3-c/d import is intentionally
//! explicit about the time scale; no UTC/GPS leap-second guess is made.
use crate::orbit::{C, EARTH_RATE, Vec3, norm, rotate_z, sub};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EphemerisPoint {
    pub time_s: f64,
    pub position_m: Vec3,
    pub clock_s: f64,
    #[serde(default)]
    pub break_before: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Track {
    pub name: String,
    pub truth: Vec<EphemerisPoint>,
    /// Empty means use truth as the receiver's nominal ephemeris.
    #[serde(default)]
    pub model: Vec<EphemerisPoint>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RecordedSky {
    pub epoch_label: String,
    pub start_offset_s: f64,
    pub max_gap_s: f64,
    pub tracks: Vec<Track>,
}
impl Default for RecordedSky {
    fn default() -> Self {
        Self {
            epoch_label: String::new(),
            start_offset_s: 1.0,
            max_gap_s: 1200.0,
            tracks: vec![],
        }
    }
}
impl RecordedSky {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_gap_s <= 0.0 || self.tracks.len() > 256 {
            return Err("invalid recorded orbit dimensions".into());
        }
        let mut names = std::collections::HashSet::new();
        for track in &self.tracks {
            if track.name.is_empty() || !names.insert(&track.name) {
                return Err("duplicate or empty satellite name".into());
            }
            for points in [&track.truth, &track.model] {
                if points.is_empty() && std::ptr::eq(points, &track.model) {
                    continue;
                }
                if points.len() < 2
                    || points.windows(2).any(|p| p[0].time_s >= p[1].time_s)
                    || points.iter().any(|p| {
                        norm(p.position_m) < 6.5e6
                            || !p.time_s.is_finite()
                            || !p.clock_s.is_finite()
                            || p.position_m.iter().any(|x| !x.is_finite())
                    })
                {
                    return Err(format!("invalid orbit/clock series for {}", track.name));
                }
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy)]
pub struct SatelliteState {
    pub position_m: Vec3,
    pub clock_s: f64,
}

/// Local Lagrange orbit interpolation (up to nine samples), linear clock
/// interpolation. Never interpolate across a flagged discontinuity or gap.
pub fn interpolate(
    points: &[EphemerisPoint],
    time_s: f64,
    max_gap_s: f64,
) -> Option<SatelliteState> {
    let upper = points.partition_point(|p| p.time_s < time_s);
    if let Some(p) = points.get(upper)
        && p.time_s == time_s
    {
        return Some(SatelliteState {
            position_m: p.position_m,
            clock_s: p.clock_s,
        });
    }
    if upper == 0 || upper >= points.len() {
        return None;
    }
    let continuous =
        |i: usize| !points[i].break_before && points[i].time_s - points[i - 1].time_s <= max_gap_s;
    if !continuous(upper) {
        return None;
    }
    let mut lo = upper - 1;
    let mut hi = upper + 1;
    // Expand toward the nearest available point, staying inside the same arc.
    while hi - lo < 9 {
        let left = lo > 0 && continuous(lo);
        let right = hi < points.len() && continuous(hi);
        if left && (!right || time_s - points[lo - 1].time_s < points[hi].time_s - time_s) {
            lo -= 1;
        } else if right {
            hi += 1;
        } else {
            break;
        }
    }
    let subset = &points[lo..hi];
    let mut pos = [0.0; 3];
    for (i, p) in subset.iter().enumerate() {
        let mut weight = 1.0;
        for (j, q) in subset.iter().enumerate() {
            if i != j {
                weight *= (time_s - q.time_s) / (p.time_s - q.time_s);
            }
        }
        for (out, &v) in pos.iter_mut().zip(&p.position_m) {
            *out += weight * v;
        }
    }
    let a = points[upper - 1];
    let b = points[upper];
    let w = (time_s - a.time_s) / (b.time_s - a.time_s);
    Some(SatelliteState {
        position_m: pos,
        clock_s: a.clock_s + w * (b.clock_s - a.clock_s),
    })
}

pub fn receive(
    time_s: f64,
    receiver: Vec3,
    mut state: impl FnMut(f64) -> Option<SatelliteState>,
) -> Option<SatelliteState> {
    let mut delay = 0.075;
    let mut result = None;
    for _ in 0..3 {
        let mut s = state(time_s - delay)?;
        s.position_m = rotate_z(s.position_m, -EARTH_RATE * delay);
        delay = norm(sub(s.position_m, receiver)) / C;
        result = Some(s);
    }
    result
}

#[derive(Debug, Clone, Copy)]
struct Epoch {
    day: i64,
    second: f64,
}
impl Epoch {
    fn relative(self, origin: Self) -> f64 {
        (self.day - origin.day) as f64 * 86400.0 + self.second - origin.second
    }
}

fn parse_epoch(line: &str) -> Result<Epoch, String> {
    let fields: Vec<_> = line[1..].split_whitespace().collect();
    if fields.len() != 6 {
        return Err("invalid SP3 epoch".into());
    }
    let integer = |i: usize| {
        fields[i]
            .parse::<i64>()
            .map_err(|_| "invalid SP3 calendar".to_string())
    };
    let year = integer(0)?;
    let month = integer(1)?;
    let day = integer(2)?;
    let hour = integer(3)?;
    let minute = integer(4)?;
    let second = fields[5]
        .parse::<f64>()
        .map_err(|_| "invalid SP3 second".to_string())?;
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let months = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1980..=2200).contains(&year)
        || !(1..=12).contains(&month)
        || day < 1
        || day > months[(month - 1) as usize]
        || !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0.0..60.0).contains(&second)
    {
        return Err("unsupported GPS calendar epoch".into());
    }
    let y = year - 1;
    let days = 365 * y + y / 4 - y / 100
        + y / 400
        + months[..(month - 1) as usize].iter().sum::<i64>()
        + day
        - 1;
    Ok(Epoch {
        day: days,
        second: (hour * 3600 + minute * 60) as f64 + second,
    })
}

struct Product {
    origin: Epoch,
    label: String,
    series: BTreeMap<String, Vec<EphemerisPoint>>,
    interval_s: f64,
    frame: String,
}
fn parse_sp3(content: &str) -> Result<Product, String> {
    let mut lines = content.lines();
    let first = lines.next().ok_or("empty SP3 file")?;
    if !first.starts_with("#c") && !first.starts_with("#d") {
        return Err("only SP3-c/d is supported".into());
    }
    let frame = first
        .get(46..51)
        .ok_or("SP3 coordinate frame missing")?
        .trim()
        .to_string();
    if frame.is_empty() {
        return Err("empty SP3 coordinate frame".into());
    }
    let interval_s = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(3))
        .ok_or("SP3 interval missing")?
        .parse::<f64>()
        .map_err(|_| "invalid SP3 interval")?;
    if !interval_s.is_finite() || interval_s <= 0.0 {
        return Err("invalid SP3 interval".into());
    }
    let mut gps = false;
    let mut origin = None;
    let mut label = String::new();
    let mut epoch = None;
    let mut series: BTreeMap<String, Vec<EphemerisPoint>> = BTreeMap::new();
    let mut broken = std::collections::HashSet::new();
    for line in lines {
        if line.starts_with("%c") {
            gps |= line.split_whitespace().any(|v| v == "GPS");
        } else if line.starts_with('*') {
            let parsed = parse_epoch(line)?;
            if origin.is_none() {
                origin = Some(parsed);
                label = line[1..].trim().to_string();
            }
            epoch = Some(parsed.relative(origin.ok_or("SP3 origin missing")?));
        } else if line.starts_with("PG") {
            let name = line
                .get(1..4)
                .ok_or("truncated satellite record")?
                .to_owned();
            let field = |start: usize, end: usize| -> Result<f64, String> {
                let x = line
                    .get(start..end)
                    .ok_or("truncated SP3 numeric field")?
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| "invalid SP3 numeric field")?;
                if !x.is_finite() {
                    return Err("nonfinite SP3 field".into());
                }
                Ok(x)
            };
            let pos = [
                field(4, 18)? * 1000.0,
                field(18, 32)? * 1000.0,
                field(32, 46)? * 1000.0,
            ];
            let clock = field(46, 60)?;
            if norm(pos) < 6.5e6 || clock.abs() >= 999999.0 {
                broken.insert(name);
                continue;
            }
            let flags = line.as_bytes();
            let event = flags.get(74) == Some(&b'E')
                || flags.get(78) == Some(&b'M')
                || broken.remove(&name);
            let time_s = epoch.ok_or("SP3 record before epoch")?;
            series.entry(name).or_default().push(EphemerisPoint {
                time_s,
                position_m: pos,
                clock_s: clock * 1e-6,
                break_before: event,
            });
        }
    }
    if !gps {
        return Err("SP3 must explicitly use GPS time".into());
    }
    let origin = origin.ok_or("SP3 epochs missing")?;
    if series.is_empty() {
        return Err("no GPS position/clock records".into());
    }
    Ok(Product {
        origin,
        label,
        series,
        interval_s,
        frame,
    })
}

/// Convert matching truth/model SP3 products into a scenario-ready recorded
/// constellation. Products must use the same named ECEF frame and GPS time.
pub fn import_sp3(truth: &str, model: Option<&str>) -> Result<RecordedSky, String> {
    let truth = parse_sp3(truth)?;
    let model = model.map(parse_sp3).transpose()?;
    if model.as_ref().is_some_and(|m| m.frame != truth.frame) {
        return Err("SP3 reference frames differ".into());
    }
    let mut tracks = Vec::new();
    for (name, points) in truth.series {
        if points.len() < 2 {
            continue;
        }
        let modeled = if let Some(m) = &model {
            let Some(p) = m.series.get(&name) else {
                continue;
            };
            if p.len() < 2 {
                continue;
            }
            let delta = m.origin.relative(truth.origin);
            p.iter()
                .map(|p| EphemerisPoint {
                    time_s: p.time_s + delta,
                    ..*p
                })
                .collect()
        } else {
            vec![]
        };
        tracks.push(Track {
            name,
            truth: points,
            model: modeled,
        });
    }
    if tracks.is_empty() {
        return Err("no matching usable GPS tracks".into());
    }
    let recorded = RecordedSky {
        epoch_label: format!("{} GPS / {}", truth.label, truth.frame),
        start_offset_s: 1.0,
        max_gap_s: 1.5
            * model
                .as_ref()
                .map_or(truth.interval_s, |m| m.interval_s.max(truth.interval_s)),
        tracks,
    };
    recorded.validate()?;
    Ok(recorded)
}
