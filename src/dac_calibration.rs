//! Static tuning calibration from chronological settled bench measurements.
use crate::numeric::{Moments, SquareSum, code_f64, count_f64, lerp};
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
fn summary(stats: Moments) -> Summary {
    Summary {
        count: stats.n,
        mean: (stats.n > 0).then_some(stats.mean()),
        centered_rms: stats.centered_rms(),
        rms: stats.rms(),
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
    all: Moments,
    up: Moments,
    down: Moments,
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
    use crate::numeric_csv::{NumericCsv, number};
    let mut csv = NumericCsv::new(reader)?;
    let columns = [
        csv.column("time_s")?,
        csv.column("code")?,
        csv.column("fractional_frequency")?,
    ];
    let mut out = Vec::new();
    while let Some([time, code, frequency]) = csv.next(columns)? {
        out.push(Measurement {
            time_s: number(time, "time_s")?,
            code: code.parse().map_err(|_| "invalid DAC code")?,
            fractional_frequency: number(frequency, "fractional_frequency")?,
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
            a.mean = lerp(a.mean, b.mean, b.weight / w);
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
                || m.code.unsigned_abs() > (1_u64 << 52)
                || code_f64(m.code).abs() > limit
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
        s.all.add(m.fractional_frequency)?;
        if direction > 0 {
            s.up.add(m.fractional_frequency)?;
        } else if direction < 0 {
            s.down.add(m.fractional_frequency)?;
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
        ZeroReference::RemoveTrainingCodeZero => by_code
            .get(&0)
            .ok_or("training code-zero measurement missing")?
            .all
            .mean(),
    };
    let points: Vec<_> = by_code
        .iter()
        .map(|(&code, s)| Point {
            code,
            fractional_frequency: s.all.mean() - zero,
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
    let slope = difference_ratio(
        last.fractional_frequency,
        first.fractional_frequency,
        code_f64(last.code - first.code),
    );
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

// A finite difference quotient can survive an overflowing raw difference.
fn difference_ratio(a: f64, b: f64, denominator: f64) -> f64 {
    let difference = a - b;
    if difference.is_finite() {
        difference / denominator
    } else {
        a / denominator - b / denominator
    }
}

fn weighted_difference(a: f64, b: f64, weight: f64) -> f64 {
    let difference = a - b;
    if difference.is_finite() {
        difference * weight
    } else {
        a.mul_add(weight, -(b * weight))
    }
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
    let last = points.last().ok_or("missing last DAC point")?;
    let width = code_f64(last.code - first.code);
    let endpoint_line = |code: i64| {
        lerp(
            first.fractional_frequency,
            last.fractional_frequency,
            code_f64(code - first.code) / width,
        )
    };
    let mut codes = Vec::with_capacity(points.len());
    let mut projection = SquareSum::default();
    let mut max_inl = 0.0_f64;
    let mut dnls = Vec::new();
    let mut hysteresis = None::<f64>;
    for (i, (p, c)) in points.iter().zip(&calibrated).enumerate() {
        let s = by_code.get(&p.code).ok_or("missing code accumulator")?;
        let inl = difference_ratio(p.fractional_frequency, endpoint_line(p.code), slope);
        max_inl = max_inl.max(inl.abs());
        let dnl = points.get(i + 1).and_then(|next| {
            (next.code - p.code == 1).then(|| {
                difference_ratio(next.fractional_frequency, p.fractional_frequency, slope) - 1.0
            })
        });
        dnls.extend(dnl);
        let difference = (s.up.n > 0 && s.down.n > 0).then_some(s.up.mean() - s.down.mean());
        if let Some(v) = difference {
            hysteresis = Some(hysteresis.unwrap_or(0.0).max(v.abs()));
        }
        if !inl.is_finite()
            || dnl.is_some_and(|x| !x.is_finite())
            || difference.is_some_and(|x| !x.is_finite())
        {
            return Err("unrepresentable DAC calibration diagnostic".into());
        }
        projection.add(weighted_difference(
            c.fractional_frequency,
            p.fractional_frequency,
            (count_f64(s.all.n) / count_f64(cut)).sqrt(),
        ));
        codes.push(CodeReport {
            code: p.code,
            samples: s.all.n,
            measured_fractional_frequency: p.fractional_frequency,
            repeatability_sigma: s.all.centered_rms(),
            calibrated_fractional_frequency: c.fractional_frequency,
            endpoint_inl_lsb: inl,
            next_adjacent_dnl_lsb: dnl,
            up_down_difference: difference,
        });
    }
    let mut linear_error = Moments::default();
    let mut affine_error = Moments::default();
    let mut physical_error = Moments::default();
    let mut calibration_error = Moments::default();
    for m in &measurements[cut..] {
        let value = m.fractional_frequency - zero;
        let code = code_f64(m.code);
        linear_error.add(code.mul_add(-o.actuator_step, value))?;
        affine_error.add(value - endpoint_line(m.code))?;
        physical_error.add(value - physical.value(code, o.actuator_step))?;
        calibration_error.add(value - calibration.value(code, o.actuator_step))?;
    }
    let endpoint_gain = slope / o.actuator_step;
    let projection_rms = projection.norm();
    if !endpoint_gain.is_finite() || !projection_rms.is_finite() {
        return Err("unrepresentable DAC calibration gain or projection RMS".into());
    }
    let report=Report{options:opt,removed_training_zero_offset:zero,measured_transfer:physical,calibration,
        training_samples:cut,heldout_samples:measurements.len()-cut,measured_knots:points.len(),max_observed_code_gap:max_gap,
        endpoint_gain,max_abs_inl_lsb:max_inl,
        adjacent_dnl_count:dnls.len(),min_adjacent_dnl_lsb:dnls.iter().copied().reduce(f64::min),
        max_adjacent_dnl_lsb:dnls.iter().copied().reduce(f64::max),max_abs_up_down_difference:hysteresis,
        training_calibration_projection_rms:projection_rms,
        heldout_linear_error:summary(linear_error),heldout_endpoint_affine_error:summary(affine_error),heldout_measured_transfer_error:summary(physical_error),heldout_calibration_error:summary(calibration_error),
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
