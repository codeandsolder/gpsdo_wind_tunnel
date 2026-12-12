//! One-sided Welch cross spectra of uniformly sampled, possibly incomplete
//! records. A shared segment mask preserves the cross-spectral matrix.
use crate::numeric::{count_f64, positive_product};
use rustfft::{FftPlanner, num_complex::Complex};
use serde::Serialize;

#[derive(Debug, Clone, Copy)]
pub struct Signal<'a> {
    pub name: &'a str,
    pub unit: &'a str,
    pub values: &'a [Option<f64>],
}
#[derive(Debug, Clone, Copy)]
pub struct WelchConfig {
    pub step_s: f64,
    pub segment_samples: usize,
    pub hop_samples: usize,
}
#[derive(Debug, Clone, Serialize)]
pub struct AutoSpectrum {
    pub name: String,
    pub unit: String,
    /// One-sided power spectral density in unit²/Hz.
    pub density: Vec<f64>,
}
#[derive(Debug, Clone, Serialize)]
pub struct CrossSpectrum {
    pub input: String,
    pub output: String,
    /// Sxy = E[conj(X) Y], in input-unit * output-unit / Hz.
    pub real: Vec<f64>,
    pub imaginary: Vec<f64>,
    pub coherence: Vec<Option<f64>>,
    /// Least-squares frequency response estimate Sxy/Sxx; meaningful when
    /// the relationship is approximately linear and input is exogenous.
    pub transfer_real: Vec<Option<f64>>,
    pub transfer_imaginary: Vec<Option<f64>>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Spectrum {
    pub step_s: f64,
    pub segment_samples: usize,
    pub hop_samples: usize,
    pub candidate_segments: usize,
    pub accepted_segments: usize,
    pub resolution_hz: f64,
    pub equivalent_noise_bandwidth_hz: f64,
    pub frequencies_hz: Vec<f64>,
    pub auto: Vec<AutoSpectrum>,
    pub cross: Vec<CrossSpectrum>,
}

struct WelchAccumulation {
    auto: Vec<Vec<f64>>,
    cross: Vec<Vec<Complex<f64>>>,
    pairs: Vec<(usize, usize)>,
    accepted: usize,
    scales: Vec<f64>,
}

// Find complete windows and the maximum within-window range of each
// channel. Scaling by variation rather than absolute DC level avoids
// letting a constant offset in one arc erase another arc's fluctuations.
fn prepare_segments(
    signals: &[Signal<'_>],
    cfg: WelchConfig,
) -> Result<(Vec<usize>, Vec<f64>), String> {
    let n = cfg.segment_samples;
    let len = signals[0].values.len();
    let mut starts = Vec::new();
    let mut scales = vec![0.0_f64; signals.len()];
    let mut bounds = vec![(0.0, 0.0); signals.len()];
    for start in (0..=len - n).step_by(cfg.hop_samples) {
        let mut complete = true;
        for (signal, bound) in signals.iter().zip(&mut bounds) {
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for sample in &signal.values[start..start + n] {
                match sample {
                    Some(v) if v.is_finite() => {
                        min = min.min(*v);
                        max = max.max(*v);
                    }
                    Some(_) => {
                        return Err(format!(
                            "nonfinite sample in spectral signal {}",
                            signal.name
                        ));
                    }
                    None => complete = false,
                }
            }
            *bound = (min, max);
        }
        if complete {
            starts.push(start);
            for (scale, &(min, max)) in scales.iter_mut().zip(&bounds) {
                *scale = scale.max((max - min).min(f64::MAX));
            }
        }
    }
    if starts.is_empty() {
        return Err("no complete jointly valid Welch segment".into());
    }
    for scale in &mut scales {
        if *scale == 0.0 {
            *scale = 1.0;
        }
    }
    Ok((starts, scales))
}

fn accumulate(
    signals: &[Signal<'_>],
    cfg: WelchConfig,
    window: &[f64],
) -> Result<WelchAccumulation, String> {
    let n = cfg.segment_samples;
    let count = signals.len();
    let bins = n / 2 + 1;
    let (starts, scales) = prepare_segments(signals, cfg)?;
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n);
    let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
    let mut transforms = vec![vec![Complex::default(); n]; count];
    let mut auto = vec![vec![0.0; bins]; count];
    let pairs: Vec<_> = (0..count)
        .flat_map(|i| (i + 1..count).map(move |j| (i, j)))
        .collect();
    let mut cross = vec![vec![Complex::default(); bins]; pairs.len()];
    let accepted = starts.len();
    for start in starts {
        let range = start..start + n;
        for (i, s) in signals.iter().enumerate() {
            let data = &s.values[range.clone()];
            // Subtract a local reference before normalization to retain
            // small changes on a large DC offset. The prepared joint
            // segment list guarantees every sample is present.
            let reference = data[0].ok_or("missing prepared spectral sample")?;
            let scale = scales[i];
            let mut sum = 0.0;
            for (out, sample) in transforms[i].iter_mut().zip(data) {
                let sample = sample.ok_or("missing prepared spectral sample")?;
                let difference = sample - reference;
                let normalized = if difference.is_finite() {
                    difference / scale
                } else {
                    sample / scale - reference / scale
                };
                *out = Complex::from(normalized);
                sum += normalized;
            }
            let mean = sum / count_f64(n);
            for (out, w) in transforms[i].iter_mut().zip(window) {
                out.re = (out.re - mean) * w;
            }
            fft.process_with_scratch(&mut transforms[i], &mut scratch);
            for (p, value) in auto[i].iter_mut().zip(&transforms[i][..bins]) {
                *p += value.norm_sqr();
            }
        }
        for (&(i, j), spectrum) in pairs.iter().zip(&mut cross) {
            for ((out, x), y) in spectrum
                .iter_mut()
                .zip(&transforms[i][..bins])
                .zip(&transforms[j][..bins])
            {
                *out += x.conj() * y;
            }
        }
    }
    Ok(WelchAccumulation {
        auto,
        cross,
        pairs,
        accepted,
        scales,
    })
}

fn validate_welch(
    signals: &[Signal<'_>],
    cfg: WelchConfig,
) -> Result<(usize, usize, usize, usize), String> {
    let n = cfg.segment_samples;
    let hop = cfg.hop_samples;
    let count = signals.len();
    let len = signals.first().ok_or("no spectral signals")?.values.len();
    if !cfg.step_s.is_finite()
        || cfg.step_s <= 0.0
        || !(8..=1_048_576).contains(&n)
        || !n.is_power_of_two()
        || hop == 0
        || hop > n
        || len < n
        || count > 32
    {
        return Err(
            "invalid Welch dimensions: require a power-of-two segment, positive step and valid hop"
                .into(),
        );
    }
    let mut names = std::collections::HashSet::new();
    if signals
        .iter()
        .any(|s| s.values.len() != len || s.name.is_empty() || !names.insert(s.name))
    {
        return Err("spectral signals must have equal lengths and unique names".into());
    }
    let candidates = 1 + (len - n) / hop;
    let bins = n / 2 + 1;
    if count.saturating_mul(count).saturating_mul(bins) > 8_000_000 {
        return Err(
            "spectral matrix exceeds supported size; choose fewer signals or a shorter segment"
                .into(),
        );
    }
    Ok((n, hop, candidates, bins))
}

fn cross_spectra(
    signals: &[Signal<'_>],
    accumulation: &WelchAccumulation,
    cfg: WelchConfig,
    energy: f64,
) -> Result<Vec<CrossSpectrum>, String> {
    let mut cross_spectra = Vec::with_capacity(accumulation.pairs.len());
    for (&(i, j), values) in accumulation.pairs.iter().zip(&accumulation.cross) {
        let bins = values.len();
        let mut s = CrossSpectrum {
            input: signals[i].name.into(),
            output: signals[j].name.into(),
            real: Vec::with_capacity(bins),
            imaginary: Vec::with_capacity(bins),
            coherence: Vec::with_capacity(bins),
            transfer_real: Vec::with_capacity(bins),
            transfer_imaginary: Vec::with_capacity(bins),
        };
        let sx = accumulation.scales[i];
        let sy = accumulation.scales[j];
        for (k, &value) in values.iter().enumerate() {
            let sided = if k == 0 || k == cfg.segment_samples / 2 {
                1.0
            } else {
                2.0
            };
            let physical = |part: f64| {
                positive_product(
                    [part.abs(), sx, sy, cfg.step_s, sided],
                    [energy, count_f64(accumulation.accepted)],
                )
                .copysign(part)
            };
            let real = physical(value.re);
            let imaginary = physical(value.im);
            if !real.is_finite() || !imaginary.is_finite() {
                return Err("nonfinite cross spectral density".into());
            }
            let xx = accumulation.auto[i][k];
            let yy = accumulation.auto[j][k];
            s.real.push(real);
            s.imaginary.push(imaginary);
            // Coherence and transfer use normalized spectra, not the
            // exported physical PSDs (which may round to zero).
            s.coherence
                .push(if xx > 0.0 && yy > 0.0 && accumulation.accepted > 1 {
                    Some(
                        (value.norm() / xx.sqrt() / yy.sqrt())
                            .powi(2)
                            .clamp(0.0, 1.0),
                    )
                } else {
                    None
                });
            let transfer = |part: f64| {
                if xx > 0.0 {
                    let ratio = positive_product([part.abs(), sy], [xx, sx]).copysign(part);
                    ratio.is_finite().then_some(ratio)
                } else {
                    None
                }
            };
            s.transfer_real.push(transfer(value.re));
            s.transfer_imaginary.push(transfer(value.im));
        }
        cross_spectra.push(s);
    }
    Ok(cross_spectra)
}

/// Periodic Hann window, per-segment mean removal, one-sided normalization.
///
/// Every accepted segment must contain finite values for every signal.
/// Cross terms use exactly the same window and segment selection as autos.
///
/// # Errors
/// Invalid grid, mismatched signal lengths, duplicate names or no complete
/// segments. Zero power yields a missing coherence/transfer, not a fake zero.
pub fn welch(signals: &[Signal<'_>], cfg: WelchConfig) -> Result<Spectrum, String> {
    let (n, hop, candidates, bins) = validate_welch(signals, cfg)?;
    let window: Vec<_> = (0..n)
        .map(|i| {
            0.5f64.mul_add(
                -(std::f64::consts::TAU * count_f64(i) / count_f64(n)).cos(),
                0.5,
            )
        })
        .collect();
    let energy: f64 = window.iter().map(|w| w * w).sum();
    let weight_sum: f64 = window.iter().sum();
    let accumulation = accumulate(signals, cfg, &window)?;
    let cross_spectra = cross_spectra(signals, &accumulation, cfg, energy)?;
    let resolution = (1.0 / count_f64(n)) / cfg.step_s;
    let bandwidth = (energy / weight_sum.powi(2)) / cfg.step_s;
    if !resolution.is_finite()
        || resolution <= 0.0
        || !bandwidth.is_finite()
        || bandwidth <= 0.0
        || !(count_f64(bins - 1) * resolution).is_finite()
    {
        return Err("unrepresentable Welch frequency grid".into());
    }
    let autos = signals
        .iter()
        .zip(accumulation.auto)
        .zip(accumulation.scales)
        .map(|((s, mut density), amplitude)| {
            for (k, v) in density.iter_mut().enumerate() {
                let sided = if k == 0 || k == n / 2 { 1.0 } else { 2.0 };
                *v = positive_product(
                    [*v, amplitude, amplitude, cfg.step_s, sided],
                    [energy, count_f64(accumulation.accepted)],
                );
                if !v.is_finite() {
                    return Err("nonfinite auto spectral density".to_owned());
                }
            }
            Ok(AutoSpectrum {
                name: s.name.into(),
                unit: s.unit.into(),
                density,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Spectrum {
        step_s: cfg.step_s,
        segment_samples: n,
        hop_samples: hop,
        candidate_segments: candidates,
        accepted_segments: accumulation.accepted,
        resolution_hz: resolution,
        equivalent_noise_bandwidth_hz: bandwidth,
        frequencies_hz: (0..bins).map(|k| count_f64(k) * resolution).collect(),
        auto: autos,
        cross: cross_spectra,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceSpectra {
    pub plant: Spectrum,
    pub receiver: Option<Spectrum>,
    pub receiver_unavailable_reason: Option<String>,
}

type TraceChannel = (&'static str, &'static str, fn(&crate::sim::Sample) -> f64);

// A trace with a missing receiver epoch is not uniformly sampled at
// receiver cadence. Validate the flags before forming spectral channels.
fn receiver_grid(rows: &[crate::sim::Sample], cfg: &crate::config::Scenario) -> Result<(), String> {
    use num_traits::ToPrimitive as _;
    let cadence = u64::from(cfg.receiver_period_steps);
    let latency_steps = cadence * u64::from(cfg.rx.latency_epochs);
    for row in rows {
        let coordinate = row.time_s / cfg.step_s;
        let step = coordinate
            .round()
            .to_u64()
            .ok_or("receiver trace outside simulation grid")?;
        if (coordinate - count_f64(step)).abs() > 1e-7
            || row.receiver_epoch != (step != 0 && step % cadence == 0)
        {
            return Err(format!("invalid receiver epoch at {} s", row.time_s));
        }
        match (row.fix_phase_s, row.fix_age_s) {
            (None, None) => {}
            (Some(_), Some(age))
                if row.receiver_epoch
                    && step >= latency_steps
                    && age >= 0.0
                    && (age / cfg.step_s - count_f64(latency_steps)).abs() <= 1e-6 => {}
            _ => {
                return Err(format!(
                    "invalid receiver fix timestamp at {} s",
                    row.time_s
                ));
            }
        }
    }
    Ok(())
}

struct ReceiverSeries {
    measured: Vec<Option<f64>>,
    core: Vec<Option<f64>>,
    error: Vec<Option<f64>>,
}

fn receiver_series(
    rows: &[crate::sim::Sample],
    first: usize,
    cfg: &crate::config::Scenario,
) -> Result<ReceiverSeries, String> {
    let delay =
        usize::try_from(u64::from(cfg.receiver_period_steps) * u64::from(cfg.rx.latency_epochs))
            .map_err(|_| "receiver latency exceeds index range")?;
    let mut series = ReceiverSeries {
        measured: Vec::new(),
        core: Vec::new(),
        error: Vec::new(),
    };
    for (i, row) in rows
        .iter()
        .enumerate()
        .skip(first)
        .filter(|(_, row)| row.receiver_epoch)
    {
        let paired = if let Some(phase) = row.fix_phase_s {
            let time = row.time_s - row.fix_age_s.ok_or("missing validated fix age")?;
            if time < cfg.warmup_s {
                None
            } else {
                let truth = i
                    .checked_sub(delay)
                    .and_then(|i| rows.get(i))
                    .ok_or("receiver fix refers to missing plant sample")?;
                if (truth.time_s - time).abs() / cfg.step_s > 1e-6 {
                    return Err("receiver fix does not match plant epoch".into());
                }
                let error = phase - truth.core_phase_s;
                if !error.is_finite() {
                    return Err("nonfinite receiver phase error".into());
                }
                Some((phase, truth.core_phase_s, error))
            }
        } else {
            None
        };
        series.measured.push(paired.map(|v| v.0));
        series.core.push(paired.map(|v| v.1));
        series.error.push(paired.map(|v| v.2));
    }
    Ok(series)
}

/// Analyze plant and receiver spectra at their respective cadences.
///
/// The coupled clock, actuator and thermal states use the plant cadence. Receiver latency is removed
/// by matching each fix to core phase at the original measurement epoch.
///
/// # Errors
/// Invalid spectral dimensions or incomplete/invalid plant trace.
pub fn analyze_trace(
    rows: &[crate::sim::Sample],
    cfg: &crate::config::Scenario,
    segment_samples: usize,
) -> Result<TraceSpectra, String> {
    cfg.validate()?;
    crate::metrics::validate_grid(rows, cfg.step_s)?;
    receiver_grid(rows, cfg)?;
    let first = rows.partition_point(|r| r.time_s < cfg.warmup_s || r.time_s == 0.0);
    let after = &rows[first..];
    let definitions: [TraceChannel; 10] = [
        ("free_frequency", "fractional", |r| r.free_frequency),
        ("applied_frequency", "fractional", |r| r.applied_frequency),
        ("core_frequency", "fractional", |r| {
            r.core_fractional_frequency
        }),
        ("output_path_frequency", "fractional", |r| {
            r.fractional_frequency - r.core_fractional_frequency
        }),
        ("output_frequency", "fractional", |r| r.fractional_frequency),
        ("command", "fractional", |r| r.command),
        ("crystal_temperature", "K", |r| r.crystal_c),
        ("ambient_temperature", "K", |r| r.ambient_c),
        ("heater_power", "W", |r| r.heater_w),
        ("supply", "V", |r| r.supply_v),
    ];
    let values: Vec<Vec<_>> = definitions
        .iter()
        .map(|(_, _, f)| after.iter().map(|r| Some(f(r))).collect())
        .collect();
    let signals: Vec<_> = definitions
        .iter()
        .zip(&values)
        .map(|((name, unit, _), values)| Signal { name, unit, values })
        .collect();
    let plant = welch(
        &signals,
        WelchConfig {
            step_s: cfg.step_s,
            segment_samples,
            hop_samples: segment_samples / 2,
        },
    )?;
    let ReceiverSeries {
        measured,
        core,
        error,
    } = receiver_series(rows, first, cfg)?;
    let receiver_segment = (segment_samples / (cfg.receiver_period_steps as usize))
        .next_power_of_two()
        .max(8);
    let hop = receiver_segment / 2;
    let has_complete_segment = error
        .windows(receiver_segment)
        .step_by(hop)
        .any(|window| window.iter().all(Option::is_some));
    let (receiver, receiver_unavailable_reason) = if has_complete_segment {
        let rx = welch(
            &[
                Signal {
                    name: "measured_phase",
                    unit: "s",
                    values: &measured,
                },
                Signal {
                    name: "core_phase_at_measurement",
                    unit: "s",
                    values: &core,
                },
                Signal {
                    name: "receiver_phase_error",
                    unit: "s",
                    values: &error,
                },
            ],
            WelchConfig {
                step_s: cfg.step_s * f64::from(cfg.receiver_period_steps),
                segment_samples: receiver_segment,
                hop_samples: receiver_segment / 2,
            },
        )?;
        (Some(rx), None)
    } else {
        (
            None,
            Some("no complete jointly valid receiver Welch segment".into()),
        )
    };
    Ok(TraceSpectra {
        plant,
        receiver,
        receiver_unavailable_reason,
    })
}
