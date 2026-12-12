//! Frequency stability and time error from uniformly spaced phase samples.
use crate::numeric::count_f64;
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
/// O(N) per averaging time using prefix differences and monotonic deques.
#[must_use = "the returned stability metrics are absent if the averaging interval is invalid"]
pub fn stability(phase: &[f64], dt: f64, m: usize) -> Option<Stability> {
    if m == 0 || !dt.is_finite() || dt <= 0.0 || m > (phase.len().saturating_sub(1)) / 2 {
        return None;
    }
    let tau = count_f64(m) * dt;
    if !tau.is_finite() || phase.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let terms = phase.len() - 2 * m;
    let mut sum = 0.0;
    let mut diffs = Vec::with_capacity(terms);
    for i in 0..terms {
        let d = (phase[i + 2 * m] - phase[i + m]) - (phase[i + m] - phase[i]);
        sum = d.mul_add(d, sum);
        diffs.push(d);
    }
    let adev = (sum / (2.0 * count_f64(terms))).sqrt() / tau;
    let mdev = if diffs.len() >= m {
        let mut rolling: f64 = diffs[..m].iter().sum();
        let mut ss = rolling * rolling;
        for i in m..diffs.len() {
            rolling += diffs[i] - diffs[i - m];
            ss = rolling.mul_add(rolling, ss);
        }
        let count = diffs.len() - m + 1;
        Some((ss / (2.0 * count_f64(count))).sqrt() / (count_f64(m) * tau))
    } else {
        None
    };
    let mut hi: VecDeque<usize> = VecDeque::new();
    let mut lo: VecDeque<usize> = VecDeque::new();
    let mut mtie = 0.0_f64;
    for (i, &x) in phase.iter().enumerate() {
        while hi.back().is_some_and(|&j| phase[j] <= x) {
            hi.pop_back();
        }
        while lo.back().is_some_and(|&j| phase[j] >= x) {
            lo.pop_back();
        }
        hi.push_back(i);
        lo.push_back(i);
        if i >= m {
            while hi.front().is_some_and(|&j| j < i - m) {
                hi.pop_front();
            }
            while lo.front().is_some_and(|&j| j < i - m) {
                lo.pop_front();
            }
            if let (Some(&h), Some(&l)) = (hi.front(), lo.front()) {
                mtie = mtie.max(phase[h] - phase[l]);
            }
        }
    }
    let tdev = mdev.map(|a| tau * a / 3.0_f64.sqrt());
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

fn availability(rows: &[Sample]) -> (f64, f64) {
    let mut last_update = rows[0].time_s;
    let mut max_hold = 0.0_f64;
    let mut fixes = 0_u64;
    let mut epochs = 0_u64;
    for row in rows {
        if row.receiver_epoch {
            epochs += 1;
        }
        // The command is held until the next fix arrives, including the
        // interval ending at that fix. Clip the first gap to the analysis window.
        max_hold = max_hold.max(row.time_s - last_update);
        if row.fix_phase_s.is_some() {
            fixes += 1;
            last_update = row.time_s;
        }
    }
    let fraction = if epochs == 0 {
        0.0
    } else {
        count_f64(fixes) / count_f64(epochs)
    };
    (fraction, max_hold)
}

fn stability_series(phase: &[f64], dt: f64, taus: &[f64]) -> Result<Vec<Stability>, String> {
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
                stability(phase, dt, m).ok_or_else(|| format!("nonfinite stability at {tau} s"))?,
            );
        }
    }
    Ok(out)
}

/// Compute clock, thermal, availability and stability metrics after warmup.
///
/// # Errors
/// Insufficient samples or invalid averaging intervals.
pub fn summarize(
    rows: &[Sample],
    dt: f64,
    warmup_s: f64,
    taus: &[f64],
    bounds: [f64; 2],
    setpoint: f64,
) -> Result<Metrics, String> {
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
    validate_grid(rows, dt)?;
    let first = rows.partition_point(|s| s.time_s < warmup_s);
    let rows = &rows[first..];
    if rows.len() < 3 {
        return Err("insufficient post-warmup samples".into());
    }
    let n = count_f64(rows.len());
    let phase: Vec<_> = rows.iter().map(|s| s.phase_s).collect();
    let (fix_availability, max_hold) = availability(rows);
    let frequency_rows = &rows[1..];
    let nf = count_f64(frequency_rows.len());
    let out = stability_series(&phase, dt, taus)?;
    let metrics = Metrics {
        phase_rms_s: (phase.iter().map(|x| x * x).sum::<f64>() / n).sqrt(),
        phase_mean_s: phase.iter().sum::<f64>() / n,
        phase_peak_abs_s: phase.iter().map(|x| x.abs()).fold(0.0, f64::max),
        frequency_mean: frequency_rows
            .iter()
            .map(|r| r.fractional_frequency)
            .sum::<f64>()
            / nf,
        frequency_rms: (frequency_rows
            .iter()
            .map(|r| r.fractional_frequency.powi(2))
            .sum::<f64>()
            / nf)
            .sqrt(),
        crystal_rms_k: (rows
            .iter()
            .map(|r| (r.crystal_c - setpoint).powi(2))
            .sum::<f64>()
            / n)
            .sqrt(),
        fix_availability,
        max_holdover_s: max_hold,
        saturation_fraction: count_f64(
            rows.iter()
                .filter(|r| r.command <= bounds[0] || r.command >= bounds[1])
                .count(),
        ) / n,
        actuator_code_activity_per_s: frequency_rows
            .iter()
            .map(|r| r.actuator_code_activity)
            .sum::<f64>()
            / (nf * dt),
        actuator_switching_phase_rate: frequency_rows
            .iter()
            .map(|r| r.actuator_switching_phase_s)
            .sum::<f64>()
            / (nf * dt),
        stability: out,
    };
    if [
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
        Ok(metrics)
    } else {
        Err("nonfinite metric result".into())
    }
}

#[must_use = "the returned averaging intervals define the stability analysis"]
pub fn default_taus(dt: f64) -> Vec<f64> {
    [
        1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000,
    ]
    .map(|m| f64::from(m) * dt)
    .to_vec()
}
