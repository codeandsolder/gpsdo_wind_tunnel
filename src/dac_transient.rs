//! Identify tuning-pole settling and switching phase response from observed
//! code/phase step sequences. All columns are integrated over the actual
//! measurement intervals; no sample-rate approximation of the poles.
use crate::{
    actuator::Actuator,
    actuator_curve::{DynamicCalibration, SwitchingPole},
    config::{Oscillator, Scenario},
    dac_calibration::Application,
};
use serde::{Deserialize, Serialize};
use std::io::BufRead;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoleOptions {
    pub tau_s: f64,
    pub signed: bool,
    pub absolute: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub provenance: String,
    pub application: Application,
    pub training_end_s: f64,
    /// Explicit candidate analog time constants. Held-out data never
    /// participates in selection.
    pub actuator_tau_candidates_s: Vec<f64>,
    pub fit_baseline_drift: bool,
    pub fit_signed_impulse: bool,
    pub fit_absolute_impulse: bool,
    pub switching_poles: Vec<PoleOptions>,
}
#[derive(Debug, Clone, Copy)]
pub struct Measurement {
    pub time_s: f64,
    /// Code that is applied immediately AFTER the phase sample at this time.
    pub code: i64,
    pub phase_s: f64,
}
#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    pub actuator_tau_s: f64,
    pub training_phase_increment_rms_s: f64,
}
#[derive(Debug, Clone, Serialize)]
pub struct Validation {
    pub intervals: usize,
    pub phase_increment_rms_s: f64,
    pub mean_frequency_error: f64,
    pub accumulated_phase_error_s: f64,
    pub accumulated_phase_rms_s: f64,
}
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub options: Options,
    pub actuator_tau_s: f64,
    pub baseline_frequency: f64,
    pub baseline_drift_per_s: f64,
    pub baseline_time_s: f64,
    pub signed_impulse_s_per_lsb: f64,
    pub absolute_impulse_s_per_lsb: f64,
    pub switching_poles: Vec<SwitchingPole>,
    pub training: Validation,
    pub heldout: Validation,
    pub candidates: Vec<Candidate>,
    /// Minimum diagonal of QR after column normalization. Near zero
    /// indicates poorly distinguishable nuisance or switching components.
    pub normalized_qr_min_diagonal: f64,
    pub assumptions: Vec<String>,
}

pub fn read_measurements(reader: impl BufRead) -> Result<Vec<Measurement>, String> {
    let mut lines = reader.lines();
    let header = lines
        .next()
        .ok_or("empty transient CSV")?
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
    let pi = lookup("phase_s")?;
    let mut out = Vec::new();
    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let row: Vec<_> = line.split(',').map(str::trim).collect();
        if row.len() != fields.len() {
            return Err("transient CSV row length differs from header".into());
        }
        out.push(Measurement {
            time_s: row[ti].parse().map_err(|_| "invalid transient timestamp")?,
            code: row[ci].parse().map_err(|_| "invalid transient DAC code")?,
            phase_s: row[pi]
                .parse()
                .map_err(|_| "invalid transient phase value")?,
        });
        if out.len() > 1_000_001 {
            return Err("transient record exceeds sample limit".into());
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
enum Feature {
    Baseline,
    Drift,
    SignedImpulse,
    AbsoluteImpulse,
    SignedPole(usize),
    AbsolutePole(usize),
}
#[derive(Clone, Copy)]
struct Interval {
    dt: f64,
    centered_midpoint: f64,
    change: f64,
    target: f64,
    observed_phase_s: f64,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Twice-reorthogonalized modified Gram-Schmidt. Unit-norm columns
/// avoid coefficient units (frequency, drift, phase/LSB) dominating
/// numerical rank. A deficient design must be rejected, not assigned
/// arbitrary coefficients.
struct Qr {
    q: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
    scales: Vec<f64>,
    min_diag: f64,
}
impl Qr {
    fn new(columns: &[Vec<f64>], count: usize) -> Result<Self, String> {
        let mut q: Vec<Vec<f64>> = Vec::new();
        let n = columns.len();
        let mut r = vec![vec![0.0; n]; n];
        let mut scales = Vec::new();
        let mut min_diag = 1.0_f64;
        for (j, col) in columns.iter().enumerate() {
            let col = &col[..count];
            let scale = dot(col, col).sqrt();
            if !scale.is_finite() || scale <= 0.0 {
                return Err("unexcited transient fit column".into());
            }
            scales.push(scale);
            let mut v: Vec<_> = col.iter().map(|x| x / scale).collect();
            for _ in 0..2 {
                for (i, u) in q.iter().enumerate() {
                    let projection = dot(u, &v);
                    r[i][j] += projection;
                    for (x, y) in v.iter_mut().zip(u) {
                        *x -= projection * y;
                    }
                }
            }
            let diagonal = dot(&v, &v).sqrt();
            if !diagonal.is_finite() || diagonal < 1e-8 {
                return Err("rank-deficient transient design: excite both code directions and resolve distinct poles".into());
            }
            min_diag = min_diag.min(diagonal);
            r[j][j] = diagonal;
            v.iter_mut().for_each(|x| *x /= diagonal);
            q.push(v);
        }
        Ok(Self {
            q,
            r,
            scales,
            min_diag,
        })
    }
    fn solve(&self, y: &[f64]) -> Vec<f64> {
        let n = self.q.len();
        let mut x: Vec<_> = self.q.iter().map(|q| dot(q, y)).collect();
        for j in (0..n).rev() {
            let known = (j + 1..n).map(|k| self.r[j][k] * x[k]).sum::<f64>();
            x[j] = (x[j] - known) / self.r[j][j];
        }
        x.iter_mut().zip(&self.scales).for_each(|(v, s)| *v /= s);
        x
    }
}
fn analog(intervals: &[Interval], initial: f64, tau: f64) -> Vec<f64> {
    let mut state = initial;
    intervals
        .iter()
        .map(|i| {
            let response = crate::dynamics::first_order(state, i.target, i.dt, tau);
            state = response.endpoint;
            response.mean * i.dt
        })
        .collect()
}
fn feature_columns(
    intervals: &[Interval],
    features: &[Feature],
    poles: &[PoleOptions],
) -> Vec<Vec<f64>> {
    features
        .iter()
        .map(|f| {
            let mut remaining = 0.0;
            intervals
                .iter()
                .map(|i| match f {
                    Feature::Baseline => i.dt,
                    Feature::Drift => i.dt * i.centered_midpoint,
                    Feature::SignedImpulse => i.change,
                    Feature::AbsoluteImpulse => i.change.abs(),
                    Feature::SignedPole(p) | Feature::AbsolutePole(p) => {
                        remaining += if matches!(f, Feature::SignedPole(_)) {
                            i.change
                        } else {
                            i.change.abs()
                        };
                        let area = remaining * -(-i.dt / poles[*p].tau_s).exp_m1();
                        remaining -= area;
                        area
                    }
                })
                .collect()
        })
        .collect()
}
fn compare(
    intervals: &[Interval],
    analog: &[f64],
    columns: &[Vec<f64>],
    coefs: &[f64],
    start: usize,
    end: usize,
) -> Validation {
    let mut accumulated = 0.0;
    let mut total_dt = 0.0;
    let mut increment_ss = 0.0;
    let mut phase_ss = 0.0;
    for i in start..end {
        let predicted = analog[i]
            + columns
                .iter()
                .zip(coefs)
                .map(|(c, a)| c[i] * a)
                .sum::<f64>();
        let error = intervals[i].observed_phase_s - predicted;
        accumulated += error;
        total_dt += intervals[i].dt;
        increment_ss += error * error;
        phase_ss += accumulated * accumulated;
    }
    let count = end - start;
    Validation {
        intervals: count,
        phase_increment_rms_s: (increment_ss / count as f64).sqrt(),
        mean_frequency_error: accumulated / total_dt,
        accumulated_phase_error_s: accumulated,
        accumulated_phase_rms_s: (phase_ss / count as f64).sqrt(),
    }
}

/// Identify analog time constant and linear switching response coefficients
/// from the training portion of a continuous, fully logged DAC sequence.
/// The first code is assumed settled, with no pending switching tail.
///
/// # Errors
/// Invalid inputs, unexcited/rank-deficient design, excessive workload, or
/// nonfinite fitted coefficients.
pub fn fit(o: &Oscillator, opt: Options, measurements: &[Measurement]) -> Result<Report, String> {
    Actuator::validate(o, 1.0)?;
    let limit = (o.actuator_range / o.actuator_step).floor();
    if o.actuator_step <= 0.0
        || opt.provenance.trim().is_empty()
        || !opt.training_end_s.is_finite()
        || !(1..=128).contains(&opt.actuator_tau_candidates_s.len())
        || opt
            .actuator_tau_candidates_s
            .windows(2)
            .any(|p| p[0] >= p[1])
        || opt
            .actuator_tau_candidates_s
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.0)
        || opt.switching_poles.len() > 16
        || opt
            .switching_poles
            .windows(2)
            .any(|p| p[0].tau_s >= p[1].tau_s)
        || opt
            .switching_poles
            .iter()
            .any(|p| !p.tau_s.is_finite() || p.tau_s <= 0.0 || (!p.signed && !p.absolute))
        || !(4..=1_000_001).contains(&measurements.len())
        || measurements.windows(2).any(|p| p[0].time_s >= p[1].time_s)
        || measurements.iter().any(|m| {
            !m.time_s.is_finite() || !m.phase_s.is_finite() || (m.code as f64).abs() > limit
        })
    {
        return Err("invalid transient options or chronological code/phase record".into());
    }
    let mut features = vec![Feature::Baseline];
    if opt.fit_baseline_drift {
        features.push(Feature::Drift);
    }
    if opt.fit_signed_impulse {
        features.push(Feature::SignedImpulse);
    }
    if opt.fit_absolute_impulse {
        features.push(Feature::AbsoluteImpulse);
    }
    for (i, p) in opt.switching_poles.iter().enumerate() {
        if p.signed {
            features.push(Feature::SignedPole(i));
        }
        if p.absolute {
            features.push(Feature::AbsolutePole(i));
        }
    }
    let cut = measurements
        .partition_point(|m| m.time_s <= opt.training_end_s)
        .saturating_sub(1);
    let count = measurements.len() - 1;
    if cut < features.len() * 3
        || count.saturating_sub(cut) < features.len()
        || count
            .saturating_mul(features.len())
            .saturating_mul(opt.actuator_tau_candidates_s.len())
            > 300_000_000
        || count.saturating_mul(features.len()) > 20_000_000
    {
        return Err(
            "insufficient training/held-out intervals or excessive transient fit workload".into(),
        );
    }
    if !measurements[..=cut]
        .windows(2)
        .any(|p| p[0].code != p[1].code)
    {
        return Err("training contains no DAC transition".into());
    }
    let time0 = measurements[0].time_s;
    let center = time0 + (measurements[cut].time_s - time0) * 0.5;
    let target =
        |code: i64| o.actuator_gain * o.actuator_transfer.value(code as f64, o.actuator_step);
    let mut previous = measurements[0].code;
    let intervals: Vec<_> = measurements
        .windows(2)
        .map(|p| {
            let a = p[0];
            let b = p[1];
            let dt = b.time_s - a.time_s;
            let change = (a.code - previous) as f64;
            previous = a.code;
            Interval {
                dt,
                centered_midpoint: a.time_s - center + 0.5 * dt,
                change,
                target: target(a.code),
                observed_phase_s: b.phase_s - a.phase_s,
            }
        })
        .collect();
    if intervals.iter().any(|i| {
        ![
            i.dt,
            i.centered_midpoint,
            i.change,
            i.target,
            i.observed_phase_s,
        ]
        .iter()
        .all(|v| v.is_finite())
    }) {
        return Err("nonfinite transient interval".into());
    }
    let columns = feature_columns(&intervals, &features, &opt.switching_poles);
    let qr = Qr::new(&columns, cut)?;
    let initial = target(measurements[0].code);
    let mut best = None::<(f64, f64, Vec<f64>, Vec<f64>)>;
    let mut candidates = Vec::new();
    for &tau in &opt.actuator_tau_candidates_s {
        let analog = analog(&intervals, initial, tau);
        let y: Vec<_> = intervals[..cut]
            .iter()
            .zip(&analog)
            .map(|(i, a)| i.observed_phase_s - a)
            .collect();
        let coefficients = qr.solve(&y);
        let training = compare(&intervals, &analog, &columns, &coefficients, 0, cut);
        let rms = training.phase_increment_rms_s;
        if !rms.is_finite() || coefficients.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite transient fit".into());
        }
        candidates.push(Candidate {
            actuator_tau_s: tau,
            training_phase_increment_rms_s: rms,
        });
        if best.as_ref().is_none_or(|(cost, ..)| rms < *cost) {
            best = Some((rms, tau, coefficients, analog));
        }
    }
    let (_, tau, coefficients, analog) = best.ok_or("no valid analog time constant")?;
    let mut baseline = 0.0;
    let mut drift = 0.0;
    let mut signed = 0.0;
    let mut absolute = 0.0;
    let mut poles: Vec<_> = opt
        .switching_poles
        .iter()
        .map(|p| SwitchingPole {
            tau_s: p.tau_s,
            signed_area_s_per_lsb: 0.0,
            absolute_area_s_per_lsb: 0.0,
        })
        .collect();
    for (f, &v) in features.iter().zip(&coefficients) {
        match f {
            Feature::Baseline => baseline = v,
            Feature::Drift => drift = v,
            Feature::SignedImpulse => signed = v,
            Feature::AbsoluteImpulse => absolute = v,
            Feature::SignedPole(i) => poles[*i].signed_area_s_per_lsb = v,
            Feature::AbsolutePole(i) => poles[*i].absolute_area_s_per_lsb = v,
        }
    }
    let training = compare(&intervals, &analog, &columns, &coefficients, 0, cut);
    let heldout = compare(&intervals, &analog, &columns, &coefficients, cut, count);
    Ok(Report{options:opt,actuator_tau_s:tau,baseline_frequency:baseline,baseline_drift_per_s:drift,baseline_time_s:center,
        signed_impulse_s_per_lsb:signed,absolute_impulse_s_per_lsb:absolute,switching_poles:poles,training,heldout,candidates,
        normalized_qr_min_diagonal:qr.min_diag,
        assumptions:vec![
            "Phase samples are taken immediately before applying the logged code; every transition is logged, and each code is held to the next timestamp. First code is settled and switching tails are initially zero.".into(),
            "Physical static transfer and residual gain come from the supplied oscillator configuration. Analog tau is selected only from the training candidate grid. Signed and absolute impulse and pole coefficients are fitted by normalized QR to phase increments with a baseline frequency and optional drift nuisance.".into(),
            "All phase increments are equally weighted, not a generalized likelihood for colored phase noise. Rank-deficient excitation is rejected. Baseline nuisance parameters are not automatically applied to the oscillator.".into(),
            "Held-out prediction continues the known physical state across the training boundary, without refitting. Reported phase RMS is relative to each segment's initial phase.".into(),
        ]})
}

/// Update known dynamic calibration and optionally physical estimate, not baseline
/// oscillator frequency or drift nuisance.
///
/// # Errors
/// Invalid resulting scenario.
pub fn apply(mut cfg: Scenario, report: &Report) -> Result<Scenario, String> {
    cfg.oscillator.actuator_dynamic_calibration = DynamicCalibration {
        tau_s: report.actuator_tau_s,
        signed_impulse_s_per_lsb: report.signed_impulse_s_per_lsb,
        absolute_impulse_s_per_lsb: report.absolute_impulse_s_per_lsb,
        switching_poles: report.switching_poles.clone(),
    };
    if matches!(
        report.options.application,
        Application::MeasuredTransferAndCalibration
    ) {
        cfg.oscillator.actuator_tau_s = report.actuator_tau_s;
        cfg.oscillator.actuator_switch_signed_phase_s_per_lsb = report.signed_impulse_s_per_lsb;
        cfg.oscillator.actuator_switch_phase_s_per_lsb = report.absolute_impulse_s_per_lsb;
        cfg.oscillator.actuator_switching_poles = report.switching_poles.clone();
    }
    cfg.validate()?;
    Ok(cfg)
}
