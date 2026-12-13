//! Frequency stability and time error from uniformly spaced phase samples.
use crate::numeric::{Moments, SquareSum, count_f64};
use crate::sim::Sample;
use num_traits::ToPrimitive;
use serde::Serialize;
use std::collections::VecDeque;

#[derive(Debug, Clone, Serialize)]
pub struct Stability {
    pub tau_s: f64,
    pub overlapping_adev: f64,
    pub modified_adev: Option<f64>,
    pub tdev_s: Option<f64>,
    pub mtie_s: f64,
    pub adev_terms: usize,
}

/// Overlapping Allan deviation, modified Allan deviation, TDEV and MTIE.
/// O(N) per averaging time using second differences and monotonic deques.
#[must_use = "the returned stability metrics are absent if the averaging interval is invalid"]
pub fn stability(phase: &[f64], dt: f64, m: usize) -> Option<Stability> {
    StabilityScratch::new(phase, dt)?.evaluate(m)
}

/// Reuse the phase validation, difference storage and monotonic queues for
/// every averaging interval of one trace. Only one lag's scratch is live.
struct StabilityScratch<'a> {
    phase: &'a [f64],
    dt: f64,
    scale: f64,
    diffs: Vec<f64>,
    hi: VecDeque<usize>,
    lo: VecDeque<usize>,
}

impl<'a> StabilityScratch<'a> {
    fn new(phase: &'a [f64], dt: f64) -> Option<Self> {
        if !dt.is_finite() || dt <= 0.0 {
            return None;
        }
        let peak = phase
            .iter()
            .try_fold(0.0_f64, |peak, &x| x.is_finite().then(|| peak.max(x.abs())))?;
        // A factor of four is exact in binary arithmetic and prevents overflow
        // even for the second difference of opposite-sign maximum finite phases.
        let scale = if peak > f64::MAX / 4.0 { 4.0 } else { 1.0 };
        Some(Self {
            phase,
            dt,
            scale,
            diffs: Vec::new(),
            hi: VecDeque::new(),
            lo: VecDeque::new(),
        })
    }

    fn evaluate(&mut self, m: usize) -> Option<Stability> {
        if m == 0 || m > (self.phase.len().saturating_sub(1)) / 2 {
            return None;
        }
        let tau = count_f64(m) * self.dt;
        if !tau.is_finite() {
            return None;
        }
        let terms = self.phase.len() - 2 * m;
        let (rms, modified_rms) = self.difference_rms(m, terms)?;
        let adev = allan_deviation(rms, self.scale, tau);
        let mdev = modified_rms.map(|rms| allan_deviation(rms, self.scale, tau));
        let tdev = modified_rms.map(|rms| rms * (self.scale / 6.0_f64.sqrt()));
        let mtie = self.mtie(m)?;
        if !adev.is_finite()
            || !mtie.is_finite()
            || mdev.is_some_and(|x| !x.is_finite())
            || tdev.is_some_and(|x| !x.is_finite())
        {
            return None;
        }
        Some(Stability {
            tau_s: tau,
            overlapping_adev: adev,
            modified_adev: mdev,
            tdev_s: tdev,
            mtie_s: mtie,
            adev_terms: terms,
        })
    }

    fn difference_rms(&mut self, m: usize, terms: usize) -> Option<(f64, Option<f64>)> {
        // MDEV equals OADEV for m=1; if fewer than m second differences
        // exist, no modified estimate can be formed. Neither case needs a buffer.
        let retain = m > 1 && terms >= m;
        self.diffs.clear();
        if retain {
            self.diffs.try_reserve(terms).ok()?;
        }
        let inverse_scale = 1.0 / self.scale;
        let mut sum = SquareSum::default();
        for ((&first, &middle), &last) in self
            .phase
            .iter()
            .zip(&self.phase[m..])
            .zip(&self.phase[2 * m..])
        {
            let d = second_difference(
                first * inverse_scale,
                middle * inverse_scale,
                last * inverse_scale,
            );
            sum.add(d);
            if retain {
                self.diffs.push(d);
            }
        }
        let rms = sum.rms(terms)?;
        let modified = if m == 1 {
            Some(rms)
        } else if retain {
            Some(modified_rms(&self.diffs, m, sum.peak())?)
        } else {
            None
        };
        Some((rms, modified))
    }

    fn mtie(&mut self, m: usize) -> Option<f64> {
        self.hi.clear();
        self.lo.clear();
        let phase = self.phase;
        let mut mtie = 0.0_f64;
        for (i, &x) in phase.iter().enumerate() {
            while self.hi.back().is_some_and(|&j| phase[j] <= x) {
                self.hi.pop_back();
            }
            while self.lo.back().is_some_and(|&j| phase[j] >= x) {
                self.lo.pop_back();
            }
            self.hi.try_reserve(1).ok()?;
            self.lo.try_reserve(1).ok()?;
            self.hi.push_back(i);
            self.lo.push_back(i);
            if i >= m {
                while self.hi.front().is_some_and(|&j| j < i - m) {
                    self.hi.pop_front();
                }
                while self.lo.front().is_some_and(|&j| j < i - m) {
                    self.lo.pop_front();
                }
                if let (Some(&h), Some(&l)) = (self.hi.front(), self.lo.front()) {
                    mtie = mtie.max(phase[h] - phase[l]);
                }
            }
        }
        Some(mtie)
    }
}

fn second_difference(first: f64, middle: f64, last: f64) -> f64 {
    (last - middle) - (middle - first)
}

pub(crate) fn allan_difference(first: f64, middle: f64, last: f64, tau: f64) -> f64 {
    let d = second_difference(first, middle, last);
    if d.is_finite() {
        d / tau
    } else {
        let d = second_difference(first * 0.25, middle * 0.25, last * 0.25);
        crate::numeric::positive_product([d.abs(), 4.0], [tau]).copysign(d)
    }
}

fn allan_deviation(rms: f64, scale: f64, tau: f64) -> f64 {
    let factor = scale * std::f64::consts::FRAC_1_SQRT_2;
    let ratio = rms / tau;
    if ratio.is_finite() && ratio != 0.0 {
        ratio * factor
    } else {
        (rms * factor) / tau
    }
}

fn modified_rms(diffs: &[f64], m: usize, scale: f64) -> Option<f64> {
    if scale == 0.0 {
        return Some(0.0);
    }
    // Normalize before rolling sums; their magnitude is bounded by the
    // sample count rather than the physical units of the phase differences.
    let mut rolling = 0.0;
    let mut correction = 0.0;
    let mut update = |x: f64| {
        let y = x - correction;
        let next = rolling + y;
        correction = (next - rolling) - y;
        rolling = next;
        rolling
    };
    let mut total = 0.0;
    for &d in &diffs[..m] {
        total = update(d / scale);
    }
    let mut stats = SquareSum::default();
    stats.add(total);
    for (&removed, &added) in diffs.iter().zip(&diffs[m..]) {
        update(-removed / scale);
        stats.add(update(added / scale));
    }
    let rms = stats.rms(diffs.len() - m + 1)?;
    // The rolling sum can be as large as m. Divide before applying
    // physical units, retaining the extreme-range fallback.
    Some(crate::numeric::positive_product(
        [rms, scale],
        [count_f64(m)],
    ))
}

#[derive(Debug, Clone, Serialize)]
pub struct Metrics {
    pub phase_rms_s: f64,
    pub phase_mean_s: f64,
    pub phase_peak_abs_s: f64,
    pub frequency_mean: f64,
    pub frequency_rms: f64,
    pub crystal_rms_k: f64,
    pub fix_availability: f64,
    /// Longest interval without a newly delivered fix, clipped to the analysis window.
    /// Includes ordinary inter-fix intervals, even when no outage occurs.
    pub max_holdover_s: f64,
    pub saturation_fraction: f64,
    pub actuator_code_activity_per_s: f64,
    pub actuator_switching_phase_rate: f64,
    pub stability: Vec<Stability>,
}
pub(crate) fn validate_grid(rows: &[Sample], dt: f64) -> Result<(), String> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err("invalid sample interval".into());
    }
    let origin = rows.first().ok_or("no simulation samples")?.time_s;
    for (i, row) in rows.iter().enumerate() {
        row.validate()?;
        if ((row.time_s - origin) / dt - count_f64(i)).abs() > 1e-7
            || (row.fix_phase_s.is_some() && !row.receiver_epoch)
        {
            return Err(format!("invalid metric sample grid or fix at index {i}"));
        }
    }
    Ok(())
}

#[derive(Default)]
struct Availability {
    last_update: Option<f64>,
    max_hold: f64,
    fixes: usize,
    epochs: usize,
}

impl Availability {
    fn add(&mut self, row: &Sample) {
        let last = *self.last_update.get_or_insert(row.time_s);
        self.max_hold = self.max_hold.max(row.time_s - last);
        self.epochs += usize::from(row.receiver_epoch);
        if row.fix_phase_s.is_some() {
            self.fixes += 1;
            self.last_update = Some(row.time_s);
        }
    }

    fn fraction(&self) -> f64 {
        if self.epochs == 0 {
            0.0
        } else {
            count_f64(self.fixes) / count_f64(self.epochs)
        }
    }
}

fn stability_series(phase: &[f64], dt: f64, taus: &[f64]) -> Result<Vec<Stability>, String> {
    let mut scratch = StabilityScratch::new(phase, dt).ok_or("invalid phase stability input")?;
    let mut out = Vec::new();
    for &tau in taus {
        if !tau.is_finite() || tau < dt {
            return Err(format!("invalid averaging interval {tau} s"));
        }
        let m = (tau / dt)
            .round()
            .to_usize()
            .ok_or_else(|| format!("invalid averaging interval {tau} s"))?;
        if (tau / dt - count_f64(m)).abs() > 1e-8 {
            return Err(format!(
                "averaging interval {tau} is not a multiple of {dt}"
            ));
        }
        if m <= (phase.len() - 1) / 2 {
            out.push(
                scratch
                    .evaluate(m)
                    .ok_or_else(|| format!("nonfinite stability at {tau} s"))?,
            );
        }
    }
    Ok(out)
}

/// Retain only the phase series required for stability analysis; reduce all
/// other metrics online. Identical accumulator for a visited simulation
/// and an already materialized trace.
pub(crate) struct Accumulator {
    dt: f64,
    warmup_s: f64,
    bounds: [f64; 2],
    setpoint: f64,
    phase: Vec<f64>,
    phase_moments: Moments,
    frequency: Moments,
    crystal: Moments,
    activity: Moments,
    switching: Moments,
    availability: Availability,
    peak: f64,
    saturated: usize,
}

impl Accumulator {
    pub(crate) fn new(
        dt: f64,
        warmup_s: f64,
        bounds: [f64; 2],
        setpoint: f64,
    ) -> Result<Self, String> {
        if !dt.is_finite()
            || dt <= 0.0
            || !warmup_s.is_finite()
            || warmup_s < 0.0
            || !setpoint.is_finite()
            || !bounds.iter().all(|v| v.is_finite())
            || bounds[0] > bounds[1]
        {
            return Err("invalid metric time grid, setpoint or command bounds".into());
        }
        Ok(Self {
            dt,
            warmup_s,
            bounds,
            setpoint,
            phase: Vec::new(),
            phase_moments: Moments::default(),
            frequency: Moments::default(),
            crystal: Moments::default(),
            activity: Moments::default(),
            switching: Moments::default(),
            availability: Availability::default(),
            peak: 0.0,
            saturated: 0,
        })
    }

    pub(crate) fn add(&mut self, row: &Sample) -> Result<(), String> {
        if row.time_s < self.warmup_s {
            return Ok(());
        }
        if !self.phase.is_empty() {
            self.frequency.add(row.fractional_frequency)?;
            self.activity.add(row.actuator_code_activity)?;
            self.switching.add(row.actuator_switching_phase_s)?;
        }
        self.phase
            .try_reserve(1)
            .map_err(|e| format!("cannot retain phase samples: {e}"))?;
        self.phase.push(row.phase_s);
        self.phase_moments.add(row.phase_s)?;
        self.crystal.add(row.crystal_c - self.setpoint)?;
        self.availability.add(row);
        self.peak = self.peak.max(row.phase_s.abs());
        self.saturated +=
            usize::from(row.command <= self.bounds[0] || row.command >= self.bounds[1]);
        Ok(())
    }

    pub(crate) fn finish(self, taus: &[f64]) -> Result<Metrics, String> {
        if self.phase.len() < 3 {
            return Err("insufficient post-warmup samples".into());
        }
        let metrics = Metrics {
            phase_rms_s: self.phase_moments.rms().ok_or("missing phase moments")?,
            phase_mean_s: self.phase_moments.mean(),
            phase_peak_abs_s: self.peak,
            frequency_mean: self.frequency.mean(),
            frequency_rms: self.frequency.rms().ok_or("missing frequency moments")?,
            crystal_rms_k: self.crystal.rms().ok_or("missing crystal moments")?,
            fix_availability: self.availability.fraction(),
            max_holdover_s: self.availability.max_hold,
            saturation_fraction: count_f64(self.saturated) / count_f64(self.phase.len()),
            actuator_code_activity_per_s: self.activity.mean() / self.dt,
            actuator_switching_phase_rate: self.switching.mean() / self.dt,
            stability: stability_series(&self.phase, self.dt, taus)?,
        };
        if ![
            metrics.phase_rms_s,
            metrics.phase_mean_s,
            metrics.phase_peak_abs_s,
            metrics.frequency_mean,
            metrics.frequency_rms,
            metrics.crystal_rms_k,
            metrics.fix_availability,
            metrics.max_holdover_s,
            metrics.saturation_fraction,
            metrics.actuator_code_activity_per_s,
            metrics.actuator_switching_phase_rate,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            return Err("nonfinite metric result".into());
        }
        Ok(metrics)
    }
}

/// Compute clock, thermal, availability and stability metrics after warmup.
///
/// # Errors
/// Insufficient samples, invalid trace or invalid averaging intervals.
pub fn summarize(
    rows: &[Sample],
    dt: f64,
    warmup_s: f64,
    taus: &[f64],
    bounds: [f64; 2],
    setpoint: f64,
) -> Result<Metrics, String> {
    let mut accumulator = Accumulator::new(dt, warmup_s, bounds, setpoint)?;
    validate_grid(rows, dt)?;
    for row in rows {
        accumulator.add(row)?;
    }
    accumulator.finish(taus)
}

/// Simulate and summarize without retaining the full trace.
///
/// # Errors
/// Invalid scenario, simulation failure or invalid averaging intervals.
pub fn simulate_metrics(cfg: &crate::config::Scenario, taus: &[f64]) -> Result<Metrics, String> {
    simulate_metrics_validated(crate::config::ValidatedScenario::new(cfg)?, taus, None)
}

pub(crate) fn simulate_metrics_validated(
    validated: crate::config::ValidatedScenario<'_>,
    taus: &[f64],
    shared: Option<crate::propagation::Shared>,
) -> Result<Metrics, String> {
    simulate_and_visit_validated(validated, taus, shared, |_| Ok(()))
}

/// Simulate once, deliver every row in chronological order, and summarize
/// the post-warmup trace without retaining the full sample records.
///
/// # Errors
/// Invalid scenario, simulation failure, invalid averaging intervals, or
/// a consumer error. Delivery stops on the first error.
pub fn simulate_and_visit(
    cfg: &crate::config::Scenario,
    taus: &[f64],
    emit: impl FnMut(Sample) -> Result<(), String>,
) -> Result<Metrics, String> {
    simulate_and_visit_validated(
        crate::config::ValidatedScenario::new(cfg)?,
        taus,
        None,
        emit,
    )
}

fn simulate_and_visit_validated(
    validated: crate::config::ValidatedScenario<'_>,
    taus: &[f64],
    shared: Option<crate::propagation::Shared>,
    mut emit: impl FnMut(Sample) -> Result<(), String>,
) -> Result<Metrics, String> {
    let cfg = validated.get();
    let mut accumulator = Accumulator::new(
        cfg.step_s,
        cfg.warmup_s,
        crate::actuator::Actuator::command_bounds(&cfg.oscillator)?,
        cfg.thermal.setpoint_c,
    )?;
    crate::sim::run_validated(validated, shared, &mut |row| {
        accumulator.add(&row)?;
        emit(row)
    })?;
    accumulator.finish(taus)
}

#[must_use = "the returned averaging intervals define the stability analysis"]
pub fn default_taus(dt: f64) -> Vec<f64> {
    [
        1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000,
    ]
    .map(|m| f64::from(m) * dt)
    .to_vec()
}
