//! Shared streaming RINEX 3 GPS observation decoder.
use crate::ephemeris::{Epoch, GpsPrn, parse_epoch_fields};
use crate::numeric::fortran_f64;
use std::io::BufRead;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metadata {
    pub marker: String,
    pub marker_number: String,
    pub antenna_serial: String,
    pub antenna_type: String,
    pub arp_offset_neu_m: [f64; 3],
    pub approx_ecef_m: Option<[f64; 3]>,
    pub clock_offsets_applied: Option<u8>,
}
#[derive(Debug, Clone, Copy)]
pub struct SatelliteObservation {
    pub satellite: GpsPrn,
    pub code_m: [Option<f64>; 2],
    pub phase_cycles: [Option<f64>; 2],
    pub lli: [u8; 2],
    pub cn0_dbhz: [Option<f64>; 2],
}
pub enum Event<'a> {
    Header(Metadata),
    Break,
    Epoch {
        time: Epoch,
        power_loss: bool,
        observations: &'a [SatelliteObservation],
    },
}
fn parse_triple(data: &str) -> Result<[f64; 3], String> {
    let mut fields = data.split_whitespace();
    let mut next = || {
        fortran_f64(
            fields.next().ok_or("truncated RINEX coordinate")?,
            "RINEX coordinate",
        )
    };
    let result = [next()?, next()?, next()?];
    if fields.next().is_some() {
        return Err("expected three RINEX coordinates".into());
    }
    Ok(result)
}
#[derive(Clone, Copy)]
struct Field {
    value: f64,
    lli: u8,
}
fn field(line: &str, index: usize) -> Result<Option<Field>, String> {
    let start = 3 + 16 * index;
    if start >= line.len() {
        return Ok(None);
    }
    let end = (start + 14).min(line.len());
    let text = line
        .get(start..end)
        .ok_or("non-ASCII RINEX observation field")?
        .trim();
    if text.is_empty() {
        return Ok(None);
    }
    if end < start + 14 {
        return Err("truncated nonblank RINEX observation".into());
    }
    let value = fortran_f64(text, "RINEX observation value")?;
    let lli = match line.as_bytes().get(start + 14) {
        None | Some(b' ') => 0,
        Some(v @ b'0'..=b'7') => v - b'0',
        _ => return Err("invalid RINEX LLI".into()),
    };
    Ok(Some(Field { value, lli }))
}

struct Header {
    metadata: Metadata,
    code: [Option<usize>; 2],
    phase: [Option<usize>; 2],
    cn0: [Option<usize>; 2],
}
fn select_observables(
    metadata: Metadata,
    types: &[String],
    signals: &[String; 2],
    dbhz: bool,
) -> Result<Header, String> {
    let lookup =
        |prefix: char, s: &str| types.iter().position(|v| v.strip_prefix(prefix) == Some(s));
    let code = [lookup('C', &signals[0]), lookup('C', &signals[1])];
    let phase = [lookup('L', &signals[0]), lookup('L', &signals[1])];
    if code.iter().any(Option::is_none) || phase.iter().any(Option::is_none) {
        return Err("selected GPS code/carrier observables absent from header".into());
    }
    let cn0 = if dbhz {
        [lookup('S', &signals[0]), lookup('S', &signals[1])]
    } else {
        [None; 2]
    };
    Ok(Header {
        metadata,
        code,
        phase,
        cn0,
    })
}

fn header(
    first: &str,
    lines: &mut impl Iterator<Item = std::io::Result<String>>,
    signals: &[String; 2],
) -> Result<Header, String> {
    let version = first
        .get(..9)
        .ok_or("missing RINEX version")?
        .trim()
        .parse::<f64>()
        .map_err(|_| "invalid RINEX version")?;
    if !(3.0..4.0).contains(&version) || first.as_bytes().get(20) != Some(&b'O') {
        return Err("expected RINEX 3 observation file".into());
    }
    let mut types = Vec::new();
    let mut count = None;
    let mut active = b' ';
    let mut gps = false;
    let mut dbhz = false;
    let mut metadata = Metadata::default();
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let label = line.get(60..).unwrap_or("").trim();
        let data = line.get(..60).unwrap_or(&line);
        match label {
            "SYS / # / OBS TYPES" => {
                let system = *line
                    .as_bytes()
                    .first()
                    .ok_or("empty observation type header")?;
                if system != b' ' {
                    active = system;
                }
                if active == b'G' {
                    if system == b'G' {
                        count = Some(
                            line.get(3..6)
                                .ok_or("missing GPS observation count")?
                                .trim()
                                .parse::<usize>()
                                .map_err(|_| "invalid GPS observation count")?,
                        );
                    }
                    types.extend(
                        line.get(7..60)
                            .ok_or("truncated observation type header")?
                            .split_whitespace()
                            .map(str::to_owned),
                    );
                }
            }
            "MARKER NAME" => data.trim().clone_into(&mut metadata.marker),
            "MARKER NUMBER" => data.trim().clone_into(&mut metadata.marker_number),
            "ANT # / TYPE" => {
                data.get(..20)
                    .ok_or("truncated antenna serial")?
                    .trim()
                    .clone_into(&mut metadata.antenna_serial);
                data.get(20..40)
                    .ok_or("truncated antenna type")?
                    .clone_into(&mut metadata.antenna_type);
            }
            "ANTENNA: DELTA H/E/N" => {
                let v = parse_triple(data)?;
                metadata.arp_offset_neu_m = [v[2], v[1], v[0]];
            }
            "APPROX POSITION XYZ" => metadata.approx_ecef_m = Some(parse_triple(data)?),
            "RCV CLOCK OFFS APPL" => {
                let flag = data
                    .trim()
                    .parse::<u8>()
                    .map_err(|_| "invalid clock offset flag")?;
                if flag > 1 {
                    return Err("invalid clock offset flag".into());
                }
                metadata.clock_offsets_applied = Some(flag);
            }
            "TIME OF FIRST OBS" => gps = data.split_whitespace().last() == Some("GPS"),
            "SIGNAL STRENGTH UNIT" => dbhz = data.trim() == "DBHZ",
            "SYS / SCALE FACTOR" if data.starts_with('G') => {
                // Non-unit stored observation scaling must be applied before
                // using raw metre/cycle fields; reject rather than miscalibrate.
                if data.split_whitespace().nth(1).is_some_and(|v| v != "1") {
                    return Err("non-unit GPS observation scale factor is unsupported".into());
                }
            }
            "END OF HEADER" => {
                let unique: std::collections::HashSet<_> = types.iter().collect();
                if !gps
                    || count != Some(types.len())
                    || types.len() > 128
                    || unique.len() != types.len()
                {
                    return Err("missing GPS time or inconsistent observation types".into());
                }
                return select_observables(metadata, &types, signals, dbhz);
            }
            _ => {}
        }
    }
    Err("truncated RINEX header".into())
}

fn observation(line: &str, h: &Header, sat: GpsPrn) -> Result<SatelliteObservation, String> {
    let get = |idx: Option<usize>| idx.map_or(Ok(None), |i| field(line, i));
    let code = [get(h.code[0])?, get(h.code[1])?].map(|v| v.map(|v| v.value).filter(|v| *v > 0.0));
    let phase = [get(h.phase[0])?, get(h.phase[1])?];
    let cn0 = [get(h.cn0[0])?, get(h.cn0[1])?]
        .map(|v| v.map(|v| v.value).filter(|v| (0.0..=100.0).contains(v)));
    Ok(SatelliteObservation {
        satellite: sat,
        code_m: code,
        phase_cycles: phase.map(|v| v.map(|v| v.value)),
        lli: phase.map(|v| v.map_or(0, |v| v.lli)),
        cn0_dbhz: cn0,
    })
}

// Match BufRead::lines newline semantics without allocating a String for
// every observation record.
fn next_line(reader: &mut impl BufRead, line: &mut String) -> Result<bool, String> {
    line.clear();
    if reader.read_line(line).map_err(|e| e.to_string())? == 0 {
        return Ok(false);
    }
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
    Ok(true)
}

/// Decode GPS observations from chronological RINEX 3 documents. Each
/// epoch borrows the decoder's reusable observation buffer until the
/// callback returns; copy individual observations only if needed later.
///
/// # Errors
/// Malformed header, observation record, unsupported data convention or
/// a consumer error.
pub fn read_observations(
    mut reader: impl BufRead,
    signals: &[String; 2],
    mut event: impl FnMut(Event<'_>) -> Result<(), String>,
) -> Result<(), String> {
    let mut line = String::new();
    let mut observations = Vec::new();
    let mut h = None::<Header>;
    while next_line(&mut reader, &mut line)? {
        if line
            .get(60..)
            .is_some_and(|v| v.trim() == "RINEX VERSION / TYPE")
        {
            let parsed = header(&line, &mut reader.by_ref().lines(), signals)?;
            event(Event::Header(parsed.metadata.clone()))?;
            h = Some(parsed);
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let h = h.as_ref().ok_or("RINEX data before header")?;
        let epoch = line
            .strip_prefix('>')
            .ok_or("expected RINEX epoch record")?;
        let fields = epoch.split_whitespace();
        let mut tail = fields.clone().skip(6);
        let flag = tail
            .next()
            .ok_or("truncated RINEX epoch")?
            .parse::<u8>()
            .map_err(|_| "invalid RINEX epoch flag")?;
        let count = tail
            .next()
            .ok_or("truncated RINEX epoch")?
            .parse::<usize>()
            .map_err(|_| "invalid RINEX record count")?;
        if count > 4096 {
            return Err("excessive RINEX epoch record count".into());
        }
        if flag > 6 {
            return Err("unknown RINEX epoch flag".into());
        }
        if flag >= 2 {
            // A dynamic header update could change signal field offsets.
            if flag == 4 {
                return Err("dynamic RINEX observation header changes are unsupported".into());
            }
            event(Event::Break)?;
            for _ in 0..count {
                if !next_line(&mut reader, &mut line)? {
                    return Err("truncated RINEX event".into());
                }
            }
            continue;
        }
        let time = parse_epoch_fields(fields.take(6))?;
        observations.clear();
        let mut seen = [false; GpsPrn::SLOTS];
        for _ in 0..count {
            if !next_line(&mut reader, &mut line)? {
                return Err("truncated RINEX satellite epoch".into());
            }
            let sat_bytes = line.as_bytes();
            if sat_bytes.len() < 3
                || !sat_bytes[0].is_ascii_uppercase()
                || !sat_bytes[1..3].iter().all(u8::is_ascii_digit)
            {
                return Err("invalid RINEX satellite record or epoch count".into());
            }
            if !line.starts_with('G') {
                continue;
            }
            let sat = GpsPrn::parse(line.get(..3).ok_or("truncated GPS satellite identifier")?)
                .ok_or("invalid GPS satellite record")?;
            if std::mem::replace(&mut seen[sat.index()], true) {
                return Err("duplicate GPS satellite record".into());
            }
            observations.push(observation(&line, h, sat)?);
        }
        event(Event::Epoch {
            time,
            power_loss: flag == 1,
            observations: &observations,
        })?;
    }
    if h.is_none() {
        return Err("no RINEX observation header".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    fn record(data: &str, label: &str) -> String {
        format!("{data:<60}{label}\n")
    }

    #[test]
    fn rinex_epoch_decoder_preserves_selected_fields_and_document_boundaries() -> Result<(), String>
    {
        use super::{Event, read_observations};
        let header = [
            record(
                "     3.04           OBSERVATION DATA    M: MIXED",
                "RINEX VERSION / TYPE",
            ),
            record("G    6 C1C L1C S1C C2W L2W S2W", "SYS / # / OBS TYPES"),
            record("2026 11 28 0 0 0 GPS", "TIME OF FIRST OBS"),
            record("DBHZ", "SIGNAL STRENGTH UNIT"),
            record("", "END OF HEADER"),
        ]
        .concat();
        let row = format!(
            "G99{:14.3}  {:14.3}17{:14.3}  {:14.3}  {:14.3}27",
            22_000_000.0, 110_000_000.0, 45.0, 22_000_001.0, 90_000_000.0
        );
        let text = format!("{header}> 2026 11 28 0 0 0 0 2\nE11\n{row}\n> 2026 11 28 0 0 1 3 1\nevent text\n{header}> 2026 11 28 0 0 2 1 1\nG01").replace('\n',"\r\n");
        let signals = ["1C".into(), "2W".into()];
        let mut order = Vec::new();
        read_observations(Cursor::new(text), &signals, |event| {
            match event {
                Event::Header(_) => order.push("header"),
                Event::Break => order.push("break"),
                Event::Epoch {
                    power_loss,
                    observations,
                    ..
                } => {
                    assert_eq!(observations.len(), 1);
                    let o = observations[0];
                    if power_loss {
                        order.push("power loss");
                        assert_eq!(o.satellite.to_string(), "G01");
                        assert_eq!(o.code_m, [None; 2]);
                        assert_eq!(o.phase_cycles, [None; 2]);
                    } else {
                        order.push("epoch");
                        assert_eq!(o.satellite.to_string(), "G99");
                        assert_eq!(
                            o.code_m.map(|v| v.map(f64::to_bits)),
                            [
                                Some(22_000_000.0_f64.to_bits()),
                                Some(22_000_001.0_f64.to_bits())
                            ]
                        );
                        assert_eq!(o.lli, [1, 2]);
                        assert_eq!(
                            o.cn0_dbhz.map(|v| v.map(f64::to_bits)),
                            [Some(45.0_f64.to_bits()), None]
                        );
                    }
                }
            }
            Ok(())
        })?;
        assert_eq!(order, ["header", "epoch", "break", "header", "power loss"]);
        for rows in ["G00\nG01", "G99\nG99", "G01", "G01          123\nG02"] {
            let text = format!("{header}> 2026 11 28 0 0 0 0 2\n{rows}");
            assert!(read_observations(Cursor::new(text), &signals, |_| Ok(())).is_err());
        }
        Ok(())
    }
}
