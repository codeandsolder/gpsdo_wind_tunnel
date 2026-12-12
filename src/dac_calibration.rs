//! Static tuning calibration from chronological settled bench measurements.
use crate::numeric::code_f64;
use crate::numeric::count_f64;
use crate::{
    actuator::Actuator,
    actuator_curve::{Curve, Point},
    config::{Oscillator, Scenario},
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, io::BufRead};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Application {
    CalibrationOnly,
    MeasuredTransferAndCalibration,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZeroReference {
    /// Input already represents the actuator contribution.
    Provided,
    /// Subtract only the measured training mean at code zero.
    RemoveTrainingCodeZero,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub provenance: String,
    pub training_end_s: f64,
    pub min_training_samples_per_code: usize,
    /// Require measured knots at least this densely; a sparse curve
    /// does not qualify adjacent-code nonlinearity.
    pub max_code_gap: u64,
    /// Strict minimum calibrated slope relative to nominal LSB.
    pub min_slope_lsb: f64,
    pub zero_reference: ZeroReference,
    pub application: Application,
}
#[derive(Debug, Clone, Copy)]
pub struct Measurement {
    pub time_s: f64,
    pub code: i64,
    pub fractional_frequency: f64,
}
#[derive(Debug, Default, Clone, Copy)]
struct Stats {
    n: usize,
    mean: f64,
    m2: f64,
}
impl Stats {
    fn add(&mut self, v: f64) {
        self.n += 1;
        let d = v - self.mean;
        self.mean += d / count_f64(self.n);
        self.m2 = d.mul_add(v - self.mean, self.m2);
    }
    fn rms(self) -> Option<f64> {
        (self.n > 0).then(|| {
            self.mean
                .mul_add(self.mean, self.m2 / count_f64(self.n))
                .max(0.0)
                .sqrt()
        })
    }
    fn summary(self) -> Summary {
        Summary {
            count: self.n,
            mean: (self.n > 0).then_some(self.mean),
            centered_rms: (self.n > 0).then(|| (self.m2 / count_f64(self.n)).max(0.0).sqrt()),
            rms: self.rms(),
        }
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub count: usize,
    pub mean: Option<f64>,
    pub centered_rms: Option<f64>,
    pub rms: Option<f64>,
}
#[derive(Debug, Default, Clone, Copy)]
struct CodeStats {
    all: Stats,
    up: Stats,
    down: Stats,
}
#[derive(Debug, Clone, Serialize)]
pub struct CodeReport {
    pub code: i64,
    pub samples: usize,
    pub measured_fractional_frequency: f64,
    pub repeatability_sigma: Option<f64>,
    pub calibrated_fractional_frequency: f64,
    pub endpoint_inl_lsb: f64,
    pub next_adjacent_dnl_lsb: Option<f64>,
    pub up_down_difference: Option<f64>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub options: Options,
    pub removed_training_zero_offset: f64,
    pub measured_transfer: Curve,
    pub calibration: Curve,
    pub training_samples: usize,
    pub heldout_samples: usize,
    pub measured_knots: usize,
    pub max_observed_code_gap: u64,
    pub endpoint_gain: f64,
    pub max_abs_inl_lsb: f64,
    pub adjacent_dnl_count: usize,
    pub min_adjacent_dnl_lsb: Option<f64>,
    pub max_adjacent_dnl_lsb: Option<f64>,
    pub max_abs_up_down_difference: Option<f64>,
    pub training_calibration_projection_rms: f64,
    pub heldout_linear_error: Summary,
    pub heldout_endpoint_affine_error: Summary,
    pub heldout_measured_transfer_error: Summary,
    pub heldout_calibration_error: Summary,
    pub codes: Vec<CodeReport>,
    pub assumptions: Vec<String>,
}

/// Read unquoted numeric CSV with `time_s`, code, `fractional_frequency`.
/// Frequency must be the settled reading, not an instantaneous DAC edge.
///
/// # Errors
/// Invalid header, malformed or nonfinite measurement, excessive rows.
pub fn read_measurements(reader: impl BufRead) -> Result<Vec<Measurement>, String> {
    let mut lines = reader.lines();
    let header = lines
        .next()
        .ok_or("empty DAC CSV")?
        .map_err(|e| e.to_string())?;
    let fields: Vec<_> = header.split(',').map(str::trim).collect();
    let lookup = |name: &str| -> Result<usize, String> {
        let indices: Vec<_> = fields
            .iter()
            .enumerate()
            .filter_map(|(i, f)| (*f == name).then_some(i))
            .collect();
        if let [i] = indices.as_slice() {
            Ok(*i)
        } else {
            Err(format!("expected one CSV column {name}"))
        }
    };
    let ti = lookup("time_s")?;
    let ci = lookup("code")?;
    let fi = lookup("fractional_frequency")?;
    let mut out = Vec::new();
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let row: Vec<_> = line.split(',').map(str::trim).collect();
        if row.len() != fields.len() {
            return Err("DAC CSV row length differs from header".into());
        }
        let time_s = row[ti]
            .parse::<f64>()
            .map_err(|_| "invalid DAC timestamp")?;
        let code = row[ci].parse::<i64>().map_err(|_| "invalid DAC code")?;
        let fractional_frequency = row[fi]
            .parse::<f64>()
            .map_err(|_| "invalid DAC fractional frequency")?;
        if !time_s.is_finite() || !fractional_frequency.is_finite() {
            return Err("nonfinite DAC measurement".into());
        }
        out.push(Measurement {
            time_s,
            code,
            fractional_frequency,
        });
        if out.len() > 10_000_000 {
            return Err("DAC measurement count exceeds limit".into());
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct Block {
    first: usize,
    last: usize,
    weight: f64,
    mean: f64,
}
/// Weighted isotonic projection with a strictly positive slope lower
/// bound. Subtract the slope, apply PAVA, then add the slope back.
fn monotonic(points: &[Point], weights: &[usize], slope: f64) -> Vec<Point> {
    let mut blocks: Vec<Block> = Vec::new();
    for (i, (p, &n)) in points.iter().zip(weights).enumerate() {
        blocks.push(Block {
            first: i,
            last: i,
            weight: count_f64(n),
            mean: slope.mul_add(-(code_f64(p.code)), p.fractional_frequency),
        });
        while blocks.len() > 1 {
            let j = blocks.len() - 1;
            if blocks[j - 1].mean <= blocks[j].mean {
                break;
            }
            let b = blocks[j];
            blocks.truncate(j);
            let a = &mut blocks[j - 1];
            let w = a.weight + b.weight;
            a.mean += (b.mean - a.mean) * b.weight / w;
            a.weight = w;
            a.last = b.last;
        }
    }
    let mut calibrated = points.to_vec();
    for b in blocks {
        for p in &mut calibrated[b.first..=b.last] {
            p.fractional_frequency = slope.mul_add(code_f64(p.code), b.mean);
        }
    }
    calibrated
}

fn validate_training(
    o: &Oscillator,
    opt: &Options,
    measurements: &[Measurement],
) -> Result<f64, String> {
    Actuator::validate(o, 1.0)?;
    let limit = (o.actuator_range / o.actuator_step).floor();
    if o.actuator_step <= 0.0
        || opt.provenance.trim().is_empty()
        || !opt.training_end_s.is_finite()
        || opt.min_training_samples_per_code == 0
        || opt.max_code_gap == 0
        || !opt.min_slope_lsb.is_finite()
        || opt.min_slope_lsb <= 0.0
        || opt.min_slope_lsb > 1.0
        || measurements.len() > 10_000_000
        || measurements.windows(2).any(|p| p[0].time_s >= p[1].time_s)
        || measurements.iter().any(|m| {
            !m.time_s.is_finite()
                || !m.fractional_frequency.is_finite()
                || (code_f64(m.code)).abs() > limit
        })
    {
        return Err("invalid static DAC calibration options or measurements".into());
    }
    Ok(limit)
}

struct TrainingCurve {
    cut: usize,
    zero: f64,
    points: Vec<Point>,
    by_code: BTreeMap<i64, CodeStats>,
    max_gap: u64,
    physical: Curve,
    calibrated: Vec<Point>,
    calibration: Curve,
    slope: f64,
}
fn training_curve(
    o: &Oscillator,
    opt: &Options,
    measurements: &[Measurement],
) -> Result<TrainingCurve, String> {
    let limit = validate_training(o, opt, measurements)?;
    let cut = measurements.partition_point(|m| m.time_s < opt.training_end_s);
    if cut == 0 || cut >= measurements.len() {
        return Err("both training and held-out DAC measurements required".into());
    }
    let mut by_code = BTreeMap::<i64, CodeStats>::new();
    let mut previous = None;
    let mut direction = 0;
    for m in &measurements[..cut] {
        if let Some(p) = previous
            && m.code != p
        {
            direction = if m.code > p { 1 } else { -1 };
        }
        previous = Some(m.code);
        let s = by_code.entry(m.code).or_default();
        s.all.add(m.fractional_frequency);
        if direction > 0 {
            s.up.add(m.fractional_frequency);
        } else if direction < 0 {
            s.down.add(m.fractional_frequency);
        }
    }
    if by_code.len() < 3
        || by_code
            .values()
            .any(|s| s.all.n < opt.min_training_samples_per_code)
    {
        return Err("insufficient measured code knots or training repetitions".into());
    }
    let zero = match opt.zero_reference {
        ZeroReference::Provided => 0.0,
        ZeroReference::RemoveTrainingCodeZero => {
            by_code
                .get(&0)
                .ok_or("training code-zero measurement missing")?
                .all
                .mean
        }
    };
    let points: Vec<_> = by_code
        .iter()
        .map(|(&code, s)| Point {
            code,
            fractional_frequency: s.all.mean - zero,
        })
        .collect();
    let max_gap = points
        .windows(2)
        .map(|p| p[1].code.abs_diff(p[0].code))
        .max()
        .ok_or("missing code gaps")?;
    if max_gap > opt.max_code_gap {
        return Err("measured DAC code gaps exceed specified maximum".into());
    }
    let physical = Curve::Table {
        points: points.clone(),
    };
    physical.validate(limit, o.actuator_step, false)?;
    let weights: Vec<_> = by_code.values().map(|s| s.all.n).collect();
    let calibrated = monotonic(&points, &weights, opt.min_slope_lsb * o.actuator_step);
    let calibration = Curve::Table {
        points: calibrated.clone(),
    };
    calibration.validate(limit, o.actuator_step, true)?;
    let first = points.first().ok_or("missing first DAC point")?;
    let last = points.last().ok_or("missing last DAC point")?;
    let slope =
        (last.fractional_frequency - first.fractional_frequency) / code_f64(last.code - first.code);
    if !slope.is_finite() || slope <= 0.0 {
        return Err("DAC endpoint slope must be positive".into());
    }
    Ok(TrainingCurve {
        cut,
        zero,
        points,
        by_code,
        max_gap,
        physical,
        calibrated,
        calibration,
        slope,
    })
}

/// Fit training-only static transfer and compare chronological held-out
/// readings. Physical transfer can be nonmonotonic; inverse calibration
/// must be strictly monotonic and is a constrained approximation.
///
/// # Errors
/// Invalid data, insufficient measured knots or repeat counts, unsupported
/// rail coverage, or invalid calibration.
pub fn fit(o: &Oscillator, opt: Options, measurements: &[Measurement]) -> Result<Report, String> {
    let TrainingCurve {
        cut,
        zero,
        points,
        by_code,
        max_gap,
        physical,
        calibrated,
        calibration,
        slope,
    } = training_curve(o, &opt, measurements)?;
    let first = points.first().ok_or("missing first DAC point")?;
    let mut codes = Vec::new();
    let mut projection = 0.0;
    let mut max_inl = 0.0_f64;
    let mut dnls = Vec::new();
    let mut hysteresis = None::<f64>;
    for (i, (p, c)) in points.iter().zip(&calibrated).enumerate() {
        let s = by_code.get(&p.code).ok_or("missing code accumulator")?;
        let line = slope.mul_add(code_f64(p.code - first.code), first.fractional_frequency);
        let inl = (p.fractional_frequency - line) / slope;
        max_inl = max_inl.max(inl.abs());
        let dnl = points.get(i + 1).and_then(|next| {
            (next.code - p.code == 1)
                .then_some((next.fractional_frequency - p.fractional_frequency) / slope - 1.0)
        });
        dnls.extend(dnl);
        let difference = (s.up.n > 0 && s.down.n > 0).then_some(s.up.mean - s.down.mean);
        if let Some(v) = difference {
            hysteresis = Some(hysteresis.unwrap_or(0.0).max(v.abs()));
        }
        projection = (count_f64(s.all.n)).mul_add(
            (c.fractional_frequency - p.fractional_frequency).powi(2),
            projection,
        );
        codes.push(CodeReport {
            code: p.code,
            samples: s.all.n,
            measured_fractional_frequency: p.fractional_frequency,
            repeatability_sigma: s.all.summary().centered_rms,
            calibrated_fractional_frequency: c.fractional_frequency,
            endpoint_inl_lsb: inl,
            next_adjacent_dnl_lsb: dnl,
            up_down_difference: difference,
        });
    }
    let mut linear_error = Stats::default();
    let mut affine_error = Stats::default();
    let mut physical_error = Stats::default();
    let mut calibration_error = Stats::default();
    for m in &measurements[cut..] {
        let value = m.fractional_frequency - zero;
        let code = code_f64(m.code);
        linear_error.add(code.mul_add(-o.actuator_step, value));
        affine_error.add(slope.mul_add(
            -(code - code_f64(first.code)),
            value - first.fractional_frequency,
        ));
        physical_error.add(value - physical.value(code, o.actuator_step));
        calibration_error.add(value - calibration.value(code, o.actuator_step));
    }
    let report=Report{options:opt,removed_training_zero_offset:zero,measured_transfer:physical,calibration,
        training_samples:cut,heldout_samples:measurements.len()-cut,measured_knots:points.len(),max_observed_code_gap:max_gap,
        endpoint_gain:slope/o.actuator_step,max_abs_inl_lsb:max_inl,
        adjacent_dnl_count:dnls.len(),min_adjacent_dnl_lsb:dnls.iter().copied().reduce(f64::min),
        max_adjacent_dnl_lsb:dnls.iter().copied().reduce(f64::max),max_abs_up_down_difference:hysteresis,
        training_calibration_projection_rms:(projection/count_f64(cut)).sqrt(),
        heldout_linear_error:linear_error.summary(),heldout_endpoint_affine_error:affine_error.summary(),heldout_measured_transfer_error:physical_error.summary(),heldout_calibration_error:calibration_error.summary(),
        codes,assumptions:vec![
            "Chronological settled fractional-frequency readings. Remove training code-zero offset only when explicitly selected; this is not an automatic oscillator drift correction.".into(),
            "Weighted monotonic projection imposes the specified minimum slope on inverse calibration; the physical estimate retains measured nonmonotonicity. Sparse interpolation cannot resolve DNL between unmeasured adjacent codes.".into(),
            "Endpoint INL and adjacent DNL use the measured endpoint slope. Up/down differences use the last nonzero code direction; drift, thermal history and hysteresis are not independently separated.".into(),
            "Held-out residuals evaluate the frozen training curves; no hardware data is invented. Physical and known calibration transfer can differ in simulation.".into(),
        ]};
    Ok(report)
}

/// Apply the known calibration.
///
/// Optionally use the measured mean physical transfer as the simulation estimate. Residual `actuator_gain`
/// remains an independent uncertainty, rather than being fitted twice.
///
/// # Errors
/// Invalid resulting scenario.
pub fn apply(mut cfg: Scenario, report: &Report) -> Result<Scenario, String> {
    cfg.oscillator.actuator_calibration = report.calibration.clone();
    if matches!(
        report.options.application,
        Application::MeasuredTransferAndCalibration
    ) {
        cfg.oscillator.actuator_transfer = report.measured_transfer.clone();
    }
    cfg.validate()?;
    Ok(cfg)
}
