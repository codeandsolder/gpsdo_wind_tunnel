//! Convert exact-reference station comparisons into simulator error traces.
//! Do not reconstruct a 1 Hz absolute reference from sparse published clocks.
use crate::numeric::count_f64;
use crate::replay::{ReplaySample, ReplayTrace};
use crate::station::Report;
use num_traits::ToPrimitive;
use serde::Serialize;
use std::io::BufRead;

#[derive(Debug, Clone, Copy)]
struct Row {
    t: f64,
    phase: Option<f64>,
    reference: Option<f64>,
    rate: Option<f64>,
}
#[derive(Debug, Clone, Copy)]
struct ReferenceEpoch {
    t: f64,
    phase_error: Option<f64>,
    rate_error: Option<f64>,
}
#[derive(Debug, Default)]
struct Moments {
    count: u64,
    mean: f64,
    m2: f64,
}
impl Moments {
    fn add(&mut self, v: f64) {
        self.count += 1;
        let d = v - self.mean;
        self.mean += d / count_f64(self.count);
        self.m2 = d.mul_add(v - self.mean, self.m2);
    }
    fn sigma(&self) -> Option<f64> {
        (self.count >= 2).then(|| (self.m2 / count_f64(self.count)).max(0.0).sqrt())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportReport {
    pub variant: String,
    pub training_phase_epochs: u64,
    pub training_rate_intervals: u64,
    pub training_phase_bias_s: f64,
    pub removed_training_offset: bool,
    pub heldout_phase_epochs: u64,
    pub heldout_rate_epochs: u64,
    pub missing_epochs: u64,
    pub start_product_s: f64,
    pub end_product_s: f64,
}

fn number(text: &str) -> Result<Option<f64>, String> {
    if text.is_empty() {
        return Ok(None);
    }
    let x = text
        .parse::<f64>()
        .map_err(|_| "invalid station CSV number")?;
    if !x.is_finite() {
        return Err("nonfinite station CSV number".into());
    }
    Ok(Some(x))
}

fn read_epochs(
    reader: impl BufRead,
    variant: &str,
    observation_period: f64,
    reference_period: f64,
) -> Result<Vec<ReferenceEpoch>, String> {
    let column = match variant {
        "raw" => "raw_clock_s",
        "code_bias" => "bias_clock_s",
        "antenna_and_bias" => "corrected_clock_s",
        "learned_weights" => "learned_clock_s",
        "learned_weights_wet_prior" => "learned_wet_clock_s",
        _ => return Err("unknown station replay variant".into()),
    };
    let mut lines = reader.lines();
    let header = lines
        .next()
        .ok_or("empty station CSV")?
        .map_err(|e| e.to_string())?;
    let fields: Vec<_> = header.split(',').collect();
    let lookup = |name: &str| {
        fields
            .iter()
            .position(|v| *v == name)
            .ok_or_else(|| format!("station CSV lacks {name}"))
    };
    let indices = [
        lookup("time_s")?,
        lookup(column)?,
        lookup("reference_clock_s")?,
        lookup("carrier_rate")?,
    ];
    let mut output = Vec::new();
    let mut previous_time = None;
    let mut previous_reference = None::<(f64, f64)>;
    let mut reference_origin = None;
    let mut integral = 0.0;
    let mut complete = false;
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let values: Vec<_> = line.split(',').collect();
        if values.len() != fields.len() {
            return Err("station CSV row has different column count".into());
        }
        let row = Row {
            t: number(values[indices[0]])?.ok_or("station timestamp missing")?,
            phase: number(values[indices[1]])?,
            reference: number(values[indices[2]])?,
            rate: number(values[indices[3]])?,
        };
        if previous_time.is_some_and(|p| row.t <= p) {
            return Err("unordered station CSV epochs".into());
        }
        if (row.t / observation_period - (row.t / observation_period).round()).abs() > 1e-6 {
            return Err("station CSV timestamp off observation grid".into());
        }
        if !previous_time
            .is_some_and(|p| (row.t - p - observation_period).abs() < 1e-7 * observation_period)
        {
            complete = false;
        }
        previous_time = Some(row.t);
        if let Some(rate) = row.rate {
            integral = f64::mul_add(rate, observation_period, integral);
        } else {
            complete = false;
        }
        // Preserve the published reference phase of the time grid; the
        // first exact clock record need not coincide with the SP3 origin.
        if reference_origin.is_none() && row.reference.is_some() {
            reference_origin = Some(row.t);
        }
        let Some(origin) = reference_origin else {
            continue;
        };
        let grid = (row.t - origin) / reference_period;
        if (grid - grid.round()).abs() > 1e-7 {
            // The chosen reference grid may be a multiple of the published
            // clock cadence. Intermediate published anchors are not needed.
            continue;
        }
        let phase_error = row.phase.zip(row.reference).map(|(p, r)| p - r);
        let rate_error = if complete {
            previous_reference
                .zip(row.reference)
                .and_then(|((t, r0), r1)| {
                    ((row.t - t - reference_period).abs() < 1e-7 * reference_period)
                        .then_some((integral - (r1 - r0)) / reference_period)
                })
        } else {
            None
        };
        output.push(ReferenceEpoch {
            t: row.t,
            phase_error,
            rate_error,
        });
        if output.len() > 10_000_001 {
            return Err("station replay grid exceeds sample limit".into());
        }
        previous_reference = row.reference.map(|r| (row.t, r));
        integral = 0.0;
        complete = previous_reference.is_some();
    }
    Ok(output)
}

/// Export differential station timing replay.
///
/// Code-clock disagreements and complete carrier interval errors are relative to exact station clock records. The phase prior and
/// optional offset use the frozen training fit from the station report.
///
/// # Errors
/// Invalid cadence, missing training/held-out records, unsupported variants
/// or malformed station CSV.
pub fn export(
    report: &Report,
    reader: impl BufRead,
    variant: &str,
    reference_period_s: f64,
    remove_training_offset: bool,
) -> Result<(ReplayTrace, ExportReport), String> {
    let observation_period = report.options.period_s;
    let ratio = reference_period_s / observation_period;
    if !ratio.is_finite() || ratio < 1.0 || (ratio - ratio.round()).abs() > 1e-8 {
        return Err(
            "reference replay cadence must be an integer multiple of station observations".into(),
        );
    }
    let comparison = report
        .comparison
        .iter()
        .find(|c| c.name == variant)
        .ok_or("station comparison variant missing")?;
    let phase = &comparison.training_reference_error_s;
    let bias = phase.mean.ok_or("no training phase offset")?;
    let sigma = phase.centered_rms.ok_or("no training phase dispersion")?;
    if phase.count < 2 || !bias.is_finite() || !sigma.is_finite() || sigma < 0.0 {
        return Err("invalid training phase statistics".into());
    }
    let rows = read_epochs(reader, variant, observation_period, reference_period_s)?;
    let cut = report.options.training_end_s;
    let mut rate_moments = Moments::default();
    for row in &rows {
        if row.t < cut
            && let Some(rate) = row.rate_error
        {
            rate_moments.add(rate);
        }
    }
    let rate_sigma = rate_moments.sigma().map_or(0.0, |v| v.max(1e-18));
    let heldout: Vec<_> = rows.iter().filter(|row| row.t >= cut).collect();
    let first = heldout.first().ok_or("no held-out reference epochs")?.t;
    let end = heldout.last().ok_or("no held-out reference epochs")?.t;
    let n = ((end - first) / reference_period_s).round() + 1.0;
    if !(2.0..=10_000_001.0).contains(&n) {
        return Err("invalid held-out replay dimensions".into());
    }
    let mut samples =
        vec![ReplaySample::Missing; n.to_usize().ok_or("replay dimension exceeds index range")?];
    let mut phase_count = 0;
    let mut rate_count = 0;
    for row in heldout {
        let i = ((row.t - first) / reference_period_s)
            .round()
            .to_usize()
            .ok_or("invalid replay grid index")?;
        if let Some(mut error) = row.phase_error {
            if remove_training_offset {
                error -= bias;
            }
            *samples
                .get_mut(i)
                .ok_or("replay grid index outside trace")? =
                if let Some(rate_error) = row.rate_error.filter(|_| i > 0 && rate_sigma > 0.0) {
                    rate_count += 1;
                    ReplaySample::PhaseAndRate {
                        error_s: error,
                        rate_error,
                    }
                } else {
                    ReplaySample::Phase { error_s: error }
                };
            phase_count += 1;
        }
    }
    let trace=ReplayTrace{
        label:format!("{} {variant} station-clock residual",report.options.station),
        reference:"Exact published precise-product receiver clock epochs; same-product consistency, not independent UTC".into(),
        epoch_label:format!("{} +{first} s",report.epoch_label),
        provenance:format!("{}; training end {cut} s; offset removed={remove_training_offset}",report.options.provenance),
        period_s:reference_period_s,start_s:0.0,phase_sigma_s:sigma.max(1e-15),rate_sigma,samples,
    };
    trace.validate(reference_period_s)?;
    let result = ExportReport {
        variant: variant.into(),
        training_phase_epochs: phase.count,
        training_rate_intervals: rate_moments.count,
        training_phase_bias_s: bias,
        removed_training_offset: remove_training_offset,
        heldout_phase_epochs: phase_count,
        heldout_rate_epochs: rate_count,
        missing_epochs: trace.samples.len() as u64 - phase_count,
        start_product_s: first,
        end_product_s: end,
    };
    Ok((trace, result))
}
