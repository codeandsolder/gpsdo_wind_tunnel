//! One-sided Welch cross spectra of uniformly sampled, possibly incomplete
//! records. A shared segment mask preserves the cross-spectral matrix.
use crate::numeric::count_f64;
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
}

fn accumulate(
    signals: &[Signal<'_>],
    cfg: WelchConfig,
    window: &[f64],
) -> Result<WelchAccumulation, String> {
    let n = cfg.segment_samples;
    let hop = cfg.hop_samples;
    let count = signals.len();
    let bins = n / 2 + 1;
    let len = signals.first().ok_or("no spectral signals")?.values.len();
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n);
    let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
    let mut transforms = vec![vec![Complex::default(); n]; count];
    let mut auto = vec![vec![0.0; bins]; count];
    let pairs: Vec<_> = (0..count)
        .flat_map(|i| (i + 1..count).map(move |j| (i, j)))
        .collect();
    let mut cross = vec![vec![Complex::default(); bins]; pairs.len()];
    let mut accepted = 0;
    for start in (0..=len - n).step_by(hop) {
        let range = start..start + n;
        if signals.iter().any(|s| {
            s.values[range.clone()]
                .iter()
                .any(|v| !v.is_some_and(f64::is_finite))
        }) {
            continue;
        }
        accepted += 1;
        for (i, s) in signals.iter().enumerate() {
            let data = &s.values[range.clone()];
            // Mean removal before windowing; avoids leaking DC offsets into
            // nearby bins. Missing data was rejected above.
            let mean = data.iter().flatten().sum::<f64>() / count_f64(n);
            for ((out, sample), w) in transforms[i].iter_mut().zip(data).zip(window) {
                *out = Complex::new((sample.unwrap_or_default() - mean) * w, 0.0);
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
    if accepted == 0 {
        return Err("no complete jointly valid Welch segment".into());
    }
    Ok(WelchAccumulation {
        auto,
        cross,
        pairs,
        accepted,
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
    auto: &[Vec<f64>],
    pairs: &[(usize, usize)],
    cross: Vec<Vec<Complex<f64>>>,
    accepted: usize,
    scale: impl Fn(usize) -> f64,
) -> Result<Vec<CrossSpectrum>, String> {
    let mut cross_spectra = Vec::with_capacity(pairs.len());
    for (&(i, j), values) in pairs.iter().zip(cross) {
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
        for (k, value) in values.into_iter().enumerate() {
            let v = value * scale(k);
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err("nonfinite cross spectral density".into());
            }
            let xx = auto[i][k];
            let yy = auto[j][k];
            s.real.push(v.re);
            s.imaginary.push(v.im);
            s.coherence.push(if xx > 0.0 && yy > 0.0 && accepted > 1 {
                Some((v.norm() / xx.sqrt() / yy.sqrt()).powi(2).clamp(0.0, 1.0))
            } else {
                None
            });
            let transfer = |part: f64| {
                if xx > 0.0 {
                    let ratio = part / xx;
                    ratio.is_finite().then_some(ratio)
                } else {
                    None
                }
            };
            s.transfer_real.push(transfer(v.re));
            s.transfer_imaginary.push(transfer(v.im));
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
    let WelchAccumulation {
        mut auto,
        cross,
        pairs,
        accepted,
    } = accumulate(signals, cfg, &window)?;
    let density_scale = cfg.step_s / (energy * count_f64(accepted));
    if !density_scale.is_finite() || density_scale <= 0.0 {
        return Err("unrepresentable Welch normalization".into());
    }
    let scale = |k: usize| {
        if k == 0 || k == n / 2 {
            density_scale
        } else {
            2.0 * density_scale
        }
    };
    for density in &mut auto {
        for (k, v) in density.iter_mut().enumerate() {
            *v *= scale(k);
            if !v.is_finite() {
                return Err("nonfinite auto spectral density".into());
            }
        }
    }
    let cross_spectra = cross_spectra(signals, &auto, &pairs, cross, accepted, scale)?;
    let resolution = 1.0 / (count_f64(n) * cfg.step_s);
    let bandwidth = energy / (weight_sum.powi(2) * cfg.step_s);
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
        .zip(auto)
        .map(|(s, density)| AutoSpectrum {
            name: s.name.into(),
            unit: s.unit.into(),
            density,
        })
        .collect();
    Ok(Spectrum {
        step_s: cfg.step_s,
        segment_samples: n,
        hop_samples: hop,
        candidate_segments: candidates,
        accepted_segments: accepted,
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
    let mut measured = Vec::new();
    let mut core = Vec::new();
    let mut error = Vec::new();
    for r in after.iter().filter(|r| r.receiver_epoch) {
        let paired = r.fix_phase_s.zip(r.fix_age_s).and_then(|(phase, age)| {
            let time = r.time_s - age;
            if time < cfg.warmup_s {
                return None;
            }
            let i = rows.partition_point(|row| row.time_s < cfg.step_s.mul_add(-1e-7, time));
            let truth = rows
                .get(i)
                .filter(|row| (row.time_s - time).abs() < cfg.step_s * 1e-6)?;
            Some((phase, truth.core_phase_s))
        });
        measured.push(paired.map(|(v, _)| v));
        core.push(paired.map(|(_, v)| v));
        error.push(paired.map(|(v, x)| v - x));
    }
    let receiver_segment = (segment_samples / (cfg.receiver_period_steps as usize))
        .next_power_of_two()
        .max(8);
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
    );
    let (receiver, receiver_unavailable_reason) = match rx {
        Ok(s) => (Some(s), None),
        Err(e) => (None, Some(e)),
    };
    Ok(TraceSpectra {
        plant,
        receiver,
        receiver_unavailable_reason,
    })
}
