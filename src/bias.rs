//! GPS code observable-specific biases from absolute GPS-time Bias-SINEX.
//! Biases are added to the modeled pseudorange (positive OSB = positive
//! measured delay); a missing applicable bias is not treated as zero.
use crate::ephemeris::Epoch;
use crate::orbit::C;
use crate::text_input::next_lossy_line;
use std::collections::BTreeMap;
use std::io::BufRead;

#[derive(Debug, Clone)]
struct Entry {
    start_s: f64,
    end_s: f64,
    bias_m: f64,
}
#[derive(Debug, Clone)]
pub struct BiasTable {
    entries: BTreeMap<String, BTreeMap<String, Vec<Entry>>>,
    pub clock_reference: [String; 2],
    pub antenna_model: String,
}
fn epoch(value: &str) -> Result<Epoch, String> {
    let mut fields = value.split(':');
    let year = fields
        .next()
        .ok_or("missing bias year")?
        .parse()
        .map_err(|_| "invalid bias year")?;
    let day = fields
        .next()
        .ok_or("missing bias day")?
        .parse()
        .map_err(|_| "invalid bias day")?;
    let sec = fields
        .next()
        .ok_or("missing bias second")?
        .parse()
        .map_err(|_| "invalid bias second")?;
    if fields.next().is_some() {
        return Err("invalid bias epoch".into());
    }
    Epoch::year_day(year, day, sec)
}
impl BiasTable {
    pub(crate) fn parse(mut reader: impl BufRead, origin: Epoch) -> Result<Self, String> {
        let mut absolute = false;
        let mut gps = false;
        let mut model = String::new();
        let mut clock_reference = None;
        let mut section = false;
        let mut entries = BTreeMap::<String, BTreeMap<String, Vec<Entry>>>::new();
        let mut bytes = Vec::new();
        while let Some(line) = next_lossy_line(&mut reader, &mut bytes)? {
            let line = line.as_ref();
            let fields: Vec<_> = line.split_ascii_whitespace().collect();
            match fields.as_slice() {
                ["BIAS_MODE", "ABSOLUTE"] => absolute = true,
                ["TIME_SYSTEM", "G" | "GPS"] => gps = true,
                ["APC_MODEL", v] => (*v).clone_into(&mut model),
                ["SATELLITE_CLOCK_REFERENCE_OBSERVABLES", "G", a, b] => {
                    clock_reference = Some([(*a).to_owned(), (*b).to_owned()]);
                }
                ["+BIAS/SOLUTION"] => section = true,
                ["-BIAS/SOLUTION"] => section = false,
                _ => {}
            }
            if !section || fields.first() != Some(&"OSB") {
                continue;
            }
            // OSB satellite entries have a blank station field. Check fixed
            // columns rather than guessing from the number of whitespace tokens.
            if line.get(14..23).is_none_or(|v| !v.trim().is_empty()) {
                continue;
            }
            let sat = line.get(11..14).ok_or("truncated Bias-SINEX PRN")?;
            if !sat.starts_with('G') {
                continue;
            }
            let signal = line
                .get(25..29)
                .ok_or("truncated Bias-SINEX observable")?
                .trim();
            if !signal.starts_with('C') {
                continue;
            }
            if signal.len() != 3 || fields.len() < 9 {
                return Err("invalid GPS code OSB record".into());
            }
            let start = epoch(fields[4])?.relative(origin);
            let end = epoch(fields[5])?.relative(origin);
            if fields[6] != "ns" || end <= start {
                return Err("unsupported GPS code OSB unit or validity".into());
            }
            let value = fields[7]
                .parse::<f64>()
                .map_err(|_| "invalid code OSB value")?;
            if !value.is_finite() {
                return Err("nonfinite code OSB".into());
            }
            // Constant biases are supported. Refuse nonzero slope records
            // until the time-dependent product convention is implemented.
            if fields.get(9).is_some_and(|s| s.parse::<f64>() != Ok(0.0)) {
                return Err("nonconstant code OSB slope is unsupported".into());
            }
            entries
                .entry(sat.to_owned())
                .or_default()
                .entry(signal.to_owned())
                .or_default()
                .push(Entry {
                    start_s: start,
                    end_s: end,
                    bias_m: value * 1e-9 * C,
                });
        }
        if !absolute || !gps || model.is_empty() || entries.is_empty() {
            return Err(
                "expected absolute GPS-time Bias-SINEX with APC model and code OSBs".into(),
            );
        }
        let clock_reference =
            clock_reference.ok_or("GPS code clock datum missing from Bias-SINEX")?;
        for series in entries.values_mut().flat_map(BTreeMap::values_mut) {
            series.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));
            if series.windows(2).any(|p| p[0].end_s > p[1].start_s) {
                return Err("overlapping GPS code OSB intervals".into());
            }
        }
        Ok(Self {
            entries,
            clock_reference,
            antenna_model: model,
        })
    }

    pub(crate) fn code_m(&self, sat: &str, signal: &str, time_s: f64) -> Option<f64> {
        let series = self.entries.get(sat)?.get(signal)?;
        let end = series.partition_point(|v| v.start_s <= time_s);
        let entry = series.get(end.checked_sub(1)?)?;
        (time_s < entry.end_s).then_some(entry.bias_m)
    }
}
