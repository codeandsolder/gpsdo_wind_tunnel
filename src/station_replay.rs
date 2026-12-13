//! Convert exact-reference station comparisons into simulator error traces.
//! Do not reconstruct a 1 Hz absolute reference from sparse published clocks.
use crate::numeric::Moments;
use crate::numeric_csv::{NumericCsv, number, optional_number};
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

fn read_epochs(
    reader: impl BufRead,
    variant: &str,
    observation_period: f64,
    reference_period: f64,
    mut emit: impl FnMut(ReferenceEpoch) -> Result<(), String>,
) -> Result<(), String> {
    let column = match variant {
        "raw" => "raw_clock_s",
        "code_bias" => "bias_clock_s",
        "antenna_and_bias" => "corrected_clock_s",
        "learned_weights" => "learned_clock_s",
        "learned_weights_wet_prior" => "learned_wet_clock_s",
        _ => return Err("unknown station replay variant".into()),
    };
    let mut csv = NumericCsv::new(reader)?;
    let columns = [
        csv.column("time_s")?,
        csv.column(column)?,
        csv.column("reference_clock_s")?,
        csv.column("carrier_rate")?,
    ];
    let mut previous_time = None;
    let mut previous_reference = None::<(f64, f64)>;
    let mut reference_origin = None;
    let mut integral = 0.0;
    let mut complete = false;
    while let Some([time, phase, reference, rate]) = csv.next(columns)? {
        let row = Row {
            t: number(time, "time_s")?,
            phase: optional_number(phase, column)?,
            reference: optional_number(reference, "reference_clock_s")?,
            rate: optional_number(rate, "carrier_rate")?,
        };
        if previous_time.is_some_and(|p| row.t <= p) {
            return Err("unordered station CSV epochs".into());
        }
        let coordinate = row.t / observation_period;
        if !coordinate.is_finite() || (coordinate - coordinate.round()).abs() > 1e-6 {
            return Err("station CSV timestamp off observation grid".into());
        }
        if !previous_time
            .is_some_and(|p| (row.t - p - observation_period).abs() < 1e-7 * observation_period)
        {
            complete = false;
        }
        previous_time = Some(row.t);
        if complete {
            if let Some(rate) = row.rate {
                integral = f64::mul_add(rate, observation_period, integral);
                if !integral.is_finite() {
                    return Err("nonfinite station carrier integral".into());
                }
            } else {
                complete = false;
            }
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
        if !grid.is_finite() {
            return Err("nonfinite station reference grid".into());
        }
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
        if phase_error.is_some_and(|v| !v.is_finite()) || rate_error.is_some_and(|v| !v.is_finite())
        {
            return Err("nonfinite station replay residual".into());
        }
        emit(ReferenceEpoch {
            t: row.t,
            phase_error,
            rate_error,
        })?;
        previous_reference = row.reference.map(|r| (row.t, r));
        integral = 0.0;
        complete = previous_reference.is_some();
    }
    Ok(())
}

#[derive(Default)]
struct ReplayBuilder {
    rate: Moments,
    first: Option<f64>,
    last: Option<f64>,
    samples: Vec<ReplaySample>,
    phase_count: u64,
    rate_count: u64,
}

impl ReplayBuilder {
    fn add(&mut self, row: ReferenceEpoch, cut: f64, period: f64, bias: f64) -> Result<(), String> {
        if row.t < cut {
            if let Some(rate) = row.rate_error {
                self.rate.add(rate)?;
            }
            return Ok(());
        }
        let first = *self.first.get_or_insert(row.t);
        let coordinate = (row.t - first) / period;
        let i = coordinate
            .round()
            .to_usize()
            .ok_or("invalid replay grid index")?;
        if !coordinate.is_finite()
            || (coordinate - coordinate.round()).abs() > 1e-7
            || i < self.samples.len()
            || i >= 10_000_001
        {
            return Err("invalid or excessive held-out replay grid".into());
        }
        self.samples
            .try_reserve(i + 1 - self.samples.len())
            .map_err(|e| format!("cannot allocate replay grid: {e}"))?;
        self.samples.resize(i, ReplaySample::Missing);
        let sample = if let Some(phase) = row.phase_error {
            let error_s = phase - bias;
            if !error_s.is_finite() {
                return Err("nonfinite calibrated phase error".into());
            }
            self.phase_count += 1;
            if let Some(rate_error) = row.rate_error.filter(|_| i > 0 && self.rate.n >= 2) {
                self.rate_count += 1;
                ReplaySample::PhaseAndRate {
                    error_s,
                    rate_error,
                }
            } else {
                ReplaySample::Phase { error_s }
            }
        } else {
            ReplaySample::Missing
        };
        self.samples.push(sample);
        self.last = Some(row.t);
        Ok(())
    }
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
    if !observation_period.is_finite()
        || observation_period <= 0.0
        || !reference_period_s.is_finite()
        || reference_period_s <= 0.0
        || !report.options.training_end_s.is_finite()
        || !ratio.is_finite()
        || ratio < 1.0
        || (ratio - ratio.round()).abs() > 1e-8
    {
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
    let cut = report.options.training_end_s;
    let mut builder = ReplayBuilder::default();
    let offset = if remove_training_offset { bias } else { 0.0 };
    read_epochs(
        reader,
        variant,
        observation_period,
        reference_period_s,
        |row| builder.add(row, cut, reference_period_s, offset),
    )?;
    let first = builder.first.ok_or("no held-out reference epochs")?;
    let end = builder.last.ok_or("no held-out reference epochs")?;
    let rate_sigma = if builder.rate.n >= 2 {
        builder
            .rate
            .centered_rms()
            .ok_or("missing training rate dispersion")?
            .max(1e-18)
    } else {
        0.0
    };
    let trace=ReplayTrace{
        label:format!("{} {variant} station-clock residual",report.options.station),
        reference:"Exact published precise-product receiver clock epochs; same-product consistency, not independent UTC".into(),
        epoch_label:format!("{} +{first} s",report.epoch_label),
        provenance:format!("{}; training end {cut} s; offset removed={remove_training_offset}",report.options.provenance),
        period_s:reference_period_s,start_s:0.0,phase_sigma_s:sigma.max(1e-15),rate_sigma,samples:builder.samples.into(),
    };
    trace.validate(reference_period_s)?;
    let result = ExportReport {
        variant: variant.into(),
        training_phase_epochs: phase.count,
        training_rate_intervals: builder.rate.n as u64,
        training_phase_bias_s: bias,
        removed_training_offset: remove_training_offset,
        heldout_phase_epochs: builder.phase_count,
        heldout_rate_epochs: builder.rate_count,
        missing_epochs: trace.samples.len() as u64 - builder.phase_count,
        start_product_s: first,
        end_product_s: end,
    };
    Ok((trace, result))
}
