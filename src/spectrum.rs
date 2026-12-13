//! One-sided Welch cross spectra of uniformly sampled, possibly incomplete
//! records. A shared segment mask preserves the cross-spectral matrix.
use crate::numeric::{count_f64, positive_product};
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use serde::Serialize;
use std::{collections::VecDeque, sync::Arc};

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

#[derive(Clone, Copy)]
struct Channel<'a> {
    name: &'a str,
    unit: &'a str,
}

struct WelchAccumulation {
    auto: Vec<Vec<f64>>,
    cross: Vec<Vec<Complex<f64>>>,
    pairs: Vec<(usize, usize)>,
    accepted: usize,
    scales: Vec<f64>,
}

// A shared amplitude scale for each channel preserves the complete
// spectral matrix. When a later window increases that scale, transform
// the previous accumulated autos and crosses into the new coordinates.
impl WelchAccumulation {
    fn new(count: usize, bins: usize) -> Self {
        let pairs: Vec<_> = (0..count)
            .flat_map(|i| (i + 1..count).map(move |j| (i, j)))
            .collect();
        Self {
            auto: vec![vec![0.0; bins]; count],
            cross: vec![vec![Complex::default(); bins]; pairs.len()],
            pairs,
            accepted: 0,
            scales: vec![0.0; count],
        }
    }

    fn rescale(&mut self, ranges: &[f64]) {
        let mut ratios = [1.0; 32];
        let mut changed = false;
        for (i, (&range, old)) in ranges.iter().zip(&mut self.scales).enumerate() {
            if range > *old {
                ratios[i] = *old / range;
                *old = range;
                changed = true;
            }
        }
        if !changed {
            return;
        }
        for (values, &ratio) in self.auto.iter_mut().zip(&ratios) {
            if ratio < 1.0 {
                for value in values {
                    *value = rescale_power(*value, ratio, ratio);
                }
            }
        }
        for (&(i, j), values) in self.pairs.iter().zip(&mut self.cross) {
            let (x, y) = (ratios[i], ratios[j]);
            if x < 1.0 || y < 1.0 {
                for v in values {
                    v.re = rescale_power(v.re, x, y);
                    v.im = rescale_power(v.im, x, y);
                }
            }
        }
    }

    fn add(&mut self, transforms: &[Vec<Complex<f64>>]) {
        for (spectrum, data) in self.auto.iter_mut().zip(transforms) {
            for (p, value) in spectrum.iter_mut().zip(data) {
                *p += value.norm_sqr();
            }
        }
        for (&(i, j), spectrum) in self.pairs.iter().zip(&mut self.cross) {
            for ((out, x), y) in spectrum.iter_mut().zip(&transforms[i]).zip(&transforms[j]) {
                *out += x.conj() * y;
            }
        }
        self.accepted += 1;
    }
}

fn rescale_power(value: f64, x: f64, y: f64) -> f64 {
    // All ratios are <=1; multiplying the larger value first avoids
    // underflow in a product of two small ratios that a large bin can rescue.
    (value * x.max(y)) * x.min(y)
}

struct Welch<'a> {
    channels: Vec<Channel<'a>>,
    cfg: WelchConfig,
    window: Vec<f64>,
    fft: Arc<dyn Fft<f64>>,
    scratch: Vec<Complex<f64>>,
    transforms: Vec<Vec<Complex<f64>>>,
    accumulation: WelchAccumulation,
    candidates: usize,
}

impl<'a> Welch<'a> {
    fn new(channels: Vec<Channel<'a>>, cfg: WelchConfig) -> Result<Self, String> {
        let n = cfg.segment_samples;
        let hop = cfg.hop_samples;
        let count = channels.len();
        if !cfg.step_s.is_finite()
            || cfg.step_s <= 0.0
            || !(8..=1_048_576).contains(&n)
            || !n.is_power_of_two()
            || hop == 0
            || hop > n
            || count == 0
            || count > 32
        {
            return Err("invalid Welch dimensions: require a power-of-two segment, positive step and valid hop".into());
        }
        let mut names = std::collections::HashSet::new();
        if channels
            .iter()
            .any(|s| s.name.is_empty() || !names.insert(s.name))
        {
            return Err("spectral signals must have unique nonempty names".into());
        }
        let bins = n / 2 + 1;
        if count.saturating_mul(count).saturating_mul(bins) > 8_000_000 {
            return Err(
                "spectral matrix exceeds supported size; choose fewer signals or a shorter segment"
                    .into(),
            );
        }
        let window = (0..n)
            .map(|i| {
                0.5_f64.mul_add(
                    -(std::f64::consts::TAU * count_f64(i) / count_f64(n)).cos(),
                    0.5,
                )
            })
            .collect();
        let fft = FftPlanner::new().plan_fft_forward(n);
        Ok(Self {
            channels,
            cfg,
            window,
            scratch: vec![Complex::default(); fft.get_inplace_scratch_len()],
            fft,
            transforms: vec![vec![Complex::default(); n]; count],
            accumulation: WelchAccumulation::new(count, bins),
            candidates: 0,
        })
    }

    fn segment<'b>(
        &mut self,
        data: impl Iterator<Item = &'b [Option<f64>]> + Clone,
    ) -> Result<(), String> {
        self.candidates += 1;
        let mut complete = true;
        let mut ranges = [0.0; 32];
        for ((channel, values), range) in self.channels.iter().zip(data.clone()).zip(&mut ranges) {
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for sample in values {
                match sample {
                    Some(v) if v.is_finite() => {
                        min = min.min(*v);
                        max = max.max(*v);
                    }
                    Some(_) => {
                        return Err(format!(
                            "nonfinite sample in spectral signal {}",
                            channel.name
                        ));
                    }
                    None => complete = false,
                }
            }
            *range = (max - min).min(f64::MAX);
        }
        if !complete {
            return Ok(());
        }
        self.accumulation.rescale(&ranges);
        for ((transform, data), &scale) in self
            .transforms
            .iter_mut()
            .zip(data)
            .zip(&self.accumulation.scales)
        {
            let reference = data[0].ok_or("missing prepared spectral sample")?;
            // A zero scale means every accepted sample in that channel
            // has been constant within its respective window.
            let scale = if scale == 0.0 { 1.0 } else { scale };
            let mut sum = 0.0;
            for (out, sample) in transform.iter_mut().zip(data) {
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
            let mean = sum / count_f64(self.cfg.segment_samples);
            for (out, w) in transform.iter_mut().zip(&self.window) {
                out.re = (out.re - mean) * w;
            }
            self.fft.process_with_scratch(transform, &mut self.scratch);
        }
        self.accumulation.add(&self.transforms);
        Ok(())
    }

    fn finish(mut self) -> Result<Option<Spectrum>, String> {
        if self.accumulation.accepted == 0 {
            return Ok(None);
        }
        for scale in &mut self.accumulation.scales {
            if *scale == 0.0 {
                *scale = 1.0;
            }
        }
        let energy: f64 = self.window.iter().map(|w| w * w).sum();
        let weight_sum: f64 = self.window.iter().sum();
        drop(self.window);
        drop(self.transforms);
        drop(self.scratch);
        drop(self.fft);
        finish_spectrum(
            &self.channels,
            self.cfg,
            self.candidates,
            self.accumulation,
            energy,
            weight_sum,
        )
        .map(Some)
    }
}

/// A bounded overlapping-window input buffer. The same Welch engine
/// also accepts existing slices directly, without copying their data.
struct WelchStream<'a> {
    welch: Welch<'a>,
    values: Vec<Vec<Option<f64>>>,
}

impl<'a> WelchStream<'a> {
    fn new(channels: Vec<Channel<'a>>, cfg: WelchConfig) -> Result<Self, String> {
        let welch = Welch::new(channels, cfg)?;
        let values = (0..welch.channels.len())
            .map(|_| Vec::with_capacity(cfg.segment_samples))
            .collect();
        Ok(Self { welch, values })
    }

    fn push(&mut self, row: &[Option<f64>]) -> Result<(), String> {
        if row.len() != self.values.len() {
            return Err("inconsistent spectral sample dimension".into());
        }
        for (values, &value) in self.values.iter_mut().zip(row) {
            values.push(value);
        }
        let cfg = self.welch.cfg;
        if self.values[0].len() == cfg.segment_samples {
            self.welch.segment(self.values.iter().map(Vec::as_slice))?;
            for values in &mut self.values {
                values.copy_within(cfg.hop_samples.., 0);
                values.truncate(cfg.segment_samples - cfg.hop_samples);
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<Option<Spectrum>, String> {
        drop(self.values);
        self.welch.finish()
    }
}

fn cross_spectra(
    signals: &[Channel<'_>],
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
    let len = signals.first().ok_or("no spectral signals")?.values.len();
    if len < cfg.segment_samples || signals.iter().any(|s| s.values.len() != len) {
        return Err(
            "spectral signals must have equal lengths and at least one full segment".into(),
        );
    }
    let mut welch = Welch::new(
        signals
            .iter()
            .map(|s| Channel {
                name: s.name,
                unit: s.unit,
            })
            .collect(),
        cfg,
    )?;
    for start in (0..=len - cfg.segment_samples).step_by(cfg.hop_samples) {
        welch.segment(
            signals
                .iter()
                .map(|s| &s.values[start..start + cfg.segment_samples]),
        )?;
    }
    welch
        .finish()?
        .ok_or_else(|| "no complete jointly valid Welch segment".into())
}

fn finish_spectrum(
    signals: &[Channel<'_>],
    cfg: WelchConfig,
    candidates: usize,
    accumulation: WelchAccumulation,
    energy: f64,
    weight_sum: f64,
) -> Result<Spectrum, String> {
    let n = cfg.segment_samples;
    let hop = cfg.hop_samples;
    let bins = n / 2 + 1;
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

const PLANT_CHANNELS: [TraceChannel; 10] = [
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

struct TraceAnalyzer<'a> {
    cfg: &'a crate::config::Scenario,
    plant: WelchStream<'static>,
    receiver: WelchStream<'static>,
    // At most latency_epochs+1 receiver-cadence samples, not the
    // entire plant trace or even the entire plant-rate delay history.
    truth: VecDeque<(f64, f64)>,
}

impl<'a> TraceAnalyzer<'a> {
    fn new(cfg: &'a crate::config::Scenario, segment_samples: usize) -> Result<Self, String> {
        let plant = WelchStream::new(
            PLANT_CHANNELS
                .iter()
                .map(|&(name, unit, _)| Channel { name, unit })
                .collect(),
            WelchConfig {
                step_s: cfg.step_s,
                segment_samples,
                hop_samples: segment_samples / 2,
            },
        )?;
        let n = (segment_samples / cfg.receiver_period_steps as usize)
            .next_power_of_two()
            .max(8);
        let receiver = WelchStream::new(
            vec![
                Channel {
                    name: "measured_phase",
                    unit: "s",
                },
                Channel {
                    name: "core_phase_at_measurement",
                    unit: "s",
                },
                Channel {
                    name: "receiver_phase_error",
                    unit: "s",
                },
            ],
            WelchConfig {
                step_s: cfg.step_s * f64::from(cfg.receiver_period_steps),
                segment_samples: n,
                hop_samples: n / 2,
            },
        )?;
        Ok(Self {
            cfg,
            plant,
            receiver,
            truth: VecDeque::new(),
        })
    }

    fn receiver_epoch(&mut self, row: &crate::sim::Sample) -> Result<(), String> {
        use num_traits::ToPrimitive as _;
        let cadence = u64::from(self.cfg.receiver_period_steps);
        let latency = self.cfg.rx.latency_epochs as usize;
        let latency_steps = cadence * u64::from(self.cfg.rx.latency_epochs);
        let coordinate = row.time_s / self.cfg.step_s;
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
                    && (age / self.cfg.step_s - count_f64(latency_steps)).abs() <= 1e-6 => {}
            _ => {
                return Err(format!(
                    "invalid receiver fix timestamp at {} s",
                    row.time_s
                ));
            }
        }
        if step % cadence == 0 {
            self.truth.push_back((row.time_s, row.core_phase_s));
            if self.truth.len() > latency + 1 {
                self.truth.pop_front();
            }
        }
        if !row.receiver_epoch || row.time_s < self.cfg.warmup_s {
            return Ok(());
        }
        let mut values = [None; 3];
        if let Some(phase) = row.fix_phase_s {
            let time = row.time_s - row.fix_age_s.ok_or("missing validated fix age")?;
            if time >= self.cfg.warmup_s {
                let (truth_time, core) = self
                    .truth
                    .get(
                        self.truth
                            .len()
                            .checked_sub(latency + 1)
                            .ok_or("receiver fix refers to missing plant sample")?,
                    )
                    .copied()
                    .ok_or("receiver fix refers to missing plant sample")?;
                if (truth_time - time).abs() / self.cfg.step_s > 1e-6 {
                    return Err("receiver fix does not match plant epoch".into());
                }
                let error = phase - core;
                if !error.is_finite() {
                    return Err("nonfinite receiver phase error".into());
                }
                values = [Some(phase), Some(core), Some(error)];
            }
        }
        self.receiver.push(&values)
    }

    fn push(&mut self, row: &crate::sim::Sample) -> Result<(), String> {
        self.receiver_epoch(row)?;
        if row.time_s >= self.cfg.warmup_s && row.time_s != 0.0 {
            let values = PLANT_CHANNELS.map(|(_, _, f)| Some(f(row)));
            self.plant.push(&values)?;
        }
        Ok(())
    }

    fn finish(self) -> Result<TraceSpectra, String> {
        let plant = self
            .plant
            .finish()?
            .ok_or("no complete jointly valid plant Welch segment")?;
        let receiver = self.receiver.finish()?;
        let receiver_unavailable_reason = receiver
            .is_none()
            .then(|| "no complete jointly valid receiver Welch segment".into());
        Ok(TraceSpectra {
            plant,
            receiver,
            receiver_unavailable_reason,
        })
    }
}

/// Analyze plant and receiver spectra at their respective cadences.
/// Receiver latency is removed by matching fixes to core phase at the
/// original measurement epoch.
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
    let mut analyzer = TraceAnalyzer::new(cfg, segment_samples)?;
    for row in rows {
        analyzer.push(row)?;
    }
    analyzer.finish()
}

/// Simulate and accumulate overlapping Welch windows directly. Memory is
/// bounded by segment dimensions and receiver latency, not trace length.
///
/// # Errors
/// Invalid scenario, spectral dimensions, or simulation/spectral failure.
pub fn simulate_spectra(
    cfg: &crate::config::Scenario,
    segment_samples: usize,
) -> Result<TraceSpectra, String> {
    let validated = crate::config::ValidatedScenario::new(cfg)?;
    let mut analyzer = TraceAnalyzer::new(cfg, segment_samples)?;
    crate::sim::run_validated(validated, None, &mut |row| analyzer.push(&row))?;
    analyzer.finish()
}
