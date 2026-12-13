//! GPS LNAV broadcast ephemeris from RINEX 3 navigation records.
//! Selection uses only messages transmitted before the receiver's cutoff.
use crate::ephemeris::{Epoch, SatelliteState, parse_epoch, valid_gps_prn};
use crate::numeric::fortran_f64;
use crate::orbit::EARTH_RATE;
use crate::text_input::next_line;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::BufRead;

const MU_GPS: f64 = 3.986_005e14;
const RELATIVITY: f64 = -4.442_807_633e-10;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ephemeris {
    pub toc_s: f64,
    pub toe_s: f64,
    pub toe_week_s: f64,
    pub transmitted_s: f64,
    pub fit_half_s: f64,
    pub healthy: bool,
    pub af0_s: f64,
    pub af1: f64,
    pub af2_per_s: f64,
    pub sqrt_a: f64,
    pub eccentricity: f64,
    pub mean_anomaly_rad: f64,
    pub delta_n_rad_s: f64,
    pub argument_perigee_rad: f64,
    pub omega0_rad: f64,
    pub omega_dot_rad_s: f64,
    pub inclination_rad: f64,
    pub inclination_rate_rad_s: f64,
    pub cuc_rad: f64,
    pub cus_rad: f64,
    pub crc_m: f64,
    pub crs_m: f64,
    pub cic_rad: f64,
    pub cis_rad: f64,
    pub tgd_s: f64,
}

impl Ephemeris {
    #[must_use = "the validity result determines whether this navigation message is usable"]
    pub fn valid(&self) -> bool {
        let fields = [
            self.toc_s,
            self.toe_s,
            self.toe_week_s,
            self.transmitted_s,
            self.fit_half_s,
            self.af0_s,
            self.af1,
            self.af2_per_s,
            self.sqrt_a,
            self.eccentricity,
            self.mean_anomaly_rad,
            self.delta_n_rad_s,
            self.argument_perigee_rad,
            self.omega0_rad,
            self.omega_dot_rad_s,
            self.inclination_rad,
            self.inclination_rate_rad_s,
            self.cuc_rad,
            self.cus_rad,
            self.crc_m,
            self.crs_m,
            self.cic_rad,
            self.cis_rad,
            self.tgd_s,
        ];
        fields.iter().all(|v| v.is_finite())
            && (0.0..0.2).contains(&self.eccentricity)
            && (4000.0..6000.0).contains(&self.sqrt_a)
            && (0.0..604_800.0).contains(&self.toe_week_s)
            && self.fit_half_s > 0.0
            && self.fit_half_s <= 86400.0
    }

    /// GPS broadcast ECEF position and physical satellite clock. TGD remains
    /// separate: it is a code-signal convention, not a physical clock offset.
    #[must_use = "the returned state contains the propagated satellite position and clock"]
    pub fn state(&self, time_s: f64) -> SatelliteState {
        let tk = time_s - self.toe_s;
        let semi_major_m = self.sqrt_a.powi(2);
        let mean = ((MU_GPS / semi_major_m.powi(3)).sqrt() + self.delta_n_rad_s)
            .mul_add(tk, self.mean_anomaly_rad);
        let eccentricity = self.eccentricity;
        let mut eccentric = mean;
        for _ in 0..8 {
            eccentric -= (eccentricity.mul_add(-eccentric.sin(), eccentric) - mean)
                / eccentricity.mul_add(-eccentric.cos(), 1.0);
        }
        let anomaly = (eccentricity.mul_add(-eccentricity, 1.0).sqrt() * eccentric.sin())
            .atan2(eccentric.cos() - eccentricity);
        let phi = anomaly + self.argument_perigee_rad;
        let (s2, c2) = (2.0 * phi).sin_cos();
        let argument_latitude = self.cuc_rad.mul_add(c2, self.cus_rad.mul_add(s2, phi));
        let radius_m = self.crc_m.mul_add(
            c2,
            self.crs_m.mul_add(
                s2,
                semi_major_m * eccentricity.mul_add(-eccentric.cos(), 1.0),
            ),
        );
        let inclination = self.cic_rad.mul_add(
            c2,
            self.cis_rad.mul_add(
                s2,
                self.inclination_rate_rad_s
                    .mul_add(tk, self.inclination_rad),
            ),
        );
        let omega = EARTH_RATE.mul_add(
            -self.toe_week_s,
            (self.omega_dot_rad_s - EARTH_RATE).mul_add(tk, self.omega0_rad),
        );
        let (su, cu) = argument_latitude.sin_cos();
        let (si, ci) = inclination.sin_cos();
        let (so, co) = omega.sin_cos();
        let x = radius_m * cu;
        let y = radius_m * su;
        let dc = time_s - self.toc_s;
        SatelliteState {
            position_m: [
                (y * ci).mul_add(-so, x * co),
                (y * ci).mul_add(co, x * so),
                y * si,
            ],
            clock_s: (RELATIVITY * eccentricity * self.sqrt_a).mul_add(
                eccentric.sin(),
                (self.af2_per_s * dc).mul_add(dc, self.af1.mul_add(dc, self.af0_s)),
            ),
            group_delay_s: self.tgd_s,
        }
    }
}

/// Closest valid TOE among healthy messages already available at the cutoff.
/// The fit interval is enforced on the evaluated transmit time.
#[must_use = "the selected message establishes causal navigation availability"]
pub fn select(messages: &[Ephemeris], time_s: f64, received_by_s: f64) -> Option<&Ephemeris> {
    messages
        .iter()
        .filter(|m| {
            m.healthy
                && m.transmitted_s <= received_by_s
                && (time_s - m.toe_s).abs() <= m.fit_half_s
        })
        .min_by(|a, b| {
            (time_s - a.toe_s)
                .abs()
                .total_cmp(&(time_s - b.toe_s).abs())
                .then_with(|| b.transmitted_s.total_cmp(&a.transmitted_s))
        })
}

fn field(line: &str, start: usize, index: usize) -> Result<f64, String> {
    let a = start + 19 * index;
    let text = line.get(a..a + 19).ok_or("truncated LNAV numeric field")?;
    fortran_f64(text, "LNAV numeric field")
}

fn read_header(reader: &mut impl BufRead, line: &mut String) -> Result<(), String> {
    if !next_line(reader, line)? {
        return Err("empty RINEX navigation file".into());
    }
    let first = line.as_str();
    let version = first
        .get(..9)
        .ok_or("missing RINEX version")?
        .trim()
        .parse::<f64>()
        .map_err(|_| "invalid RINEX version")?;
    if !(3.0..4.0).contains(&version) || !first.contains("NAV DATA") {
        return Err("only RINEX 3 navigation is supported".into());
    }
    loop {
        if !next_line(reader, line)? {
            return Err("missing navigation header end".into());
        }
        if line.contains("END OF HEADER") {
            break;
        }
    }
    Ok(())
}

pub(crate) fn parse(
    mut reader: impl BufRead,
    origin: Epoch,
) -> Result<BTreeMap<String, Vec<Ephemeris>>, String> {
    let mut line = String::new();
    read_header(&mut reader, &mut line)?;
    let mut messages: BTreeMap<String, Vec<Ephemeris>> = BTreeMap::new();
    let mut rows: [String; 7] = std::array::from_fn(|_| String::new());
    while next_line(&mut reader, &mut line)? {
        let line = line.as_str();
        if !line.starts_with('G') {
            continue;
        }
        let name = line.get(..3).ok_or("missing LNAV satellite")?.to_owned();
        if !valid_gps_prn(&name) {
            return Err("invalid GPS LNAV satellite".into());
        }
        let toc = parse_epoch(line.get(4..23).ok_or("missing LNAV epoch")?)?.relative(origin);
        let af0 = field(line, 23, 0)?;
        let af1 = field(line, 23, 1)?;
        let af2 = field(line, 23, 2)?;
        for row in &mut rows {
            if !next_line(&mut reader, row)? {
                return Err("truncated LNAV record".into());
            }
            if !row.starts_with("    ") {
                return Err("invalid LNAV continuation".into());
            }
        }
        let f = |row: usize, col: usize| field(&rows[row], 4, col);
        let week = f(4, 2)?;
        if week < 0.0 || week.fract() != 0.0 {
            return Err("invalid GPS LNAV week".into());
        }
        let toe_week = f(2, 0)?;
        let toe = origin.week_seconds(week, toe_week);
        let mut tx = origin.week_seconds(week, f(6, 0)?);
        // Message transmission and TOE may lie on opposite sides of week rollover.
        tx = ((toe - tx) / 604_800.0).round().mul_add(604_800.0, tx);
        let fit = rows[6]
            .get(23..42)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| fortran_f64(s, "LNAV fit interval"))
            .transpose()?
            .unwrap_or(0.0);
        if fit < 0.0 {
            return Err("negative LNAV fit interval".into());
        }
        let fit = if fit == 0.0 { 4.0 } else { fit };
        let message = Ephemeris {
            toc_s: toc,
            toe_s: toe,
            toe_week_s: toe_week,
            transmitted_s: tx,
            fit_half_s: fit * 1800.0,
            healthy: f(5, 1)? == 0.0,
            af0_s: af0,
            af1,
            af2_per_s: af2,
            sqrt_a: f(1, 3)?,
            eccentricity: f(1, 1)?,
            mean_anomaly_rad: f(0, 3)?,
            delta_n_rad_s: f(0, 2)?,
            argument_perigee_rad: f(3, 2)?,
            omega0_rad: f(2, 2)?,
            omega_dot_rad_s: f(3, 3)?,
            inclination_rad: f(3, 0)?,
            inclination_rate_rad_s: f(4, 0)?,
            cuc_rad: f(1, 0)?,
            cus_rad: f(1, 2)?,
            crc_m: f(3, 1)?,
            crs_m: f(0, 1)?,
            cic_rad: f(2, 1)?,
            cis_rad: f(2, 3)?,
            tgd_s: f(5, 2)?,
        };
        if !message.valid() {
            return Err(format!("invalid LNAV ephemeris for {name}"));
        }
        messages.entry(name).or_default().push(message);
    }
    if messages.is_empty() {
        return Err("no GPS LNAV records".into());
    }
    for track in messages.values_mut() {
        track.sort_by(|a, b| a.transmitted_s.total_cmp(&b.transmitted_s));
    }
    Ok(messages)
}
