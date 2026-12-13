//! Empirical receiver-output error replay.
//!
//! Input residuals are relative to an
//! explicitly identified external comparison reference, not absolute clock truth.
//! A rate record describes the interval ending at its phase epoch.
use crate::config::{Scenario, ValidatedScenario};
use crate::numeric::count_f64;
use crate::rx::{EpochSequence, Fix, FixLatency, ReceiverEpoch, ReceiverFrontEnd, TimingReceiver};
use num_traits::ToPrimitive;
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use std::sync::Arc;

#[derive(Debug, Clone, Default, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReferenceSource {
    #[default]
    Model,
    Replay {
        trace: ReplayTrace,
    },
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReplaySample {
    Missing,
    Phase { error_s: f64 },
    PhaseAndRate { error_s: f64, rate_error: f64 },
}

// Internally tagged derive buffers all fields into Serde's generic
// Content tree before decoding the variant, including an entire replay
// payload. The typed field set is independent of the order of its tag.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum SourceKind {
    Model,
    Replay,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceFields {
    kind: SourceKind,
    #[serde(default, deserialize_with = "crate::serde_fields::present")]
    trace: Option<ReplayTrace>,
}

impl<'de> Deserialize<'de> for ReferenceSource {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields = SourceFields::deserialize(deserializer)?;
        match (fields.kind, fields.trace) {
            (SourceKind::Model, None) => Ok(Self::Model),
            (SourceKind::Replay, Some(trace)) => Ok(Self::Replay { trace }),
            (SourceKind::Replay, None) => Err(D::Error::missing_field("trace")),
            (SourceKind::Model, Some(_)) => Err(D::Error::custom(
                "model source cannot contain a replay trace",
            )),
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum SampleKind {
    Missing,
    Phase,
    PhaseAndRate,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SampleFields {
    kind: SampleKind,
    #[serde(default, deserialize_with = "crate::serde_fields::present")]
    error_s: Option<f64>,
    #[serde(default, deserialize_with = "crate::serde_fields::present")]
    rate_error: Option<f64>,
}

impl<'de> Deserialize<'de> for ReplaySample {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields = SampleFields::deserialize(deserializer)?;
        match (fields.kind, fields.error_s, fields.rate_error) {
            (SampleKind::Missing, None, None) => Ok(Self::Missing),
            (SampleKind::Phase, Some(error_s), None) => Ok(Self::Phase { error_s }),
            (SampleKind::PhaseAndRate, Some(error_s), Some(rate_error)) => Ok(Self::PhaseAndRate {
                error_s,
                rate_error,
            }),
            _ => Err(D::Error::custom(
                "replay sample fields do not match its kind",
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayTrace {
    pub label: String,
    pub reference: String,
    pub epoch_label: String,
    pub provenance: String,
    pub period_s: f64,
    /// Scenario time corresponding to the first recorded epoch.
    pub start_s: f64,
    /// Receiver covariance priors, not inferred independent sample errors.
    pub phase_sigma_s: f64,
    pub rate_sigma: f64,
    pub samples: Arc<Vec<ReplaySample>>,
}

impl ReplayTrace {
    /// Validate data and require exact replay cadence. No interpolation or
    /// silent resampling of gaps, code offsets or carrier increments.
    ///
    /// # Errors
    /// Invalid metadata, cadence, nonfinite values or absent usable epochs.
    pub fn validate(&self, period_s: f64) -> Result<(), String> {
        if self.label.trim().is_empty()
            || self.reference.trim().is_empty()
            || self.epoch_label.trim().is_empty()
            || self.provenance.trim().is_empty()
            || !self.period_s.is_finite()
            || self.period_s <= 0.0
            || !period_s.is_finite()
            || (self.period_s / period_s - 1.0).abs() > 1e-10
            || !self.start_s.is_finite()
            || ((self.start_s / period_s).round() - self.start_s / period_s).abs() > 1e-8
            || !self.phase_sigma_s.is_finite()
            || self.phase_sigma_s <= 0.0
            || !self.rate_sigma.is_finite()
            || self.rate_sigma < 0.0
            || !(2..=10_000_001).contains(&self.samples.len())
        {
            return Err("invalid empirical replay metadata or cadence".into());
        }
        let mut valid = false;
        for (i, s) in self.samples.iter().enumerate() {
            match *s {
                ReplaySample::Missing => {}
                ReplaySample::Phase { error_s } if error_s.is_finite() => valid = true,
                ReplaySample::PhaseAndRate {
                    error_s,
                    rate_error,
                } if i > 0
                    && error_s.is_finite()
                    && rate_error.is_finite()
                    && self.rate_sigma > 0.0 =>
                {
                    valid = true;
                }
                _ => return Err(format!("invalid empirical replay sample {i}")),
            }
        }
        if !valid {
            return Err("empirical replay has no valid phase samples".into());
        }
        Ok(())
    }

    /// Construct a default simulator scenario at the recorded cadence.
    ///
    /// The imported trace already includes receiver timing error. Additional
    /// frontend effects are disabled by default. Keep the nominal PI natural
    /// period at least twenty receiver intervals to avoid reusing aggressive
    /// one-second controller defaults on sparse measurement records.
    ///
    /// # Errors
    /// Invalid trace metadata or a scenario outside the simulation limits.
    pub fn into_scenario(self) -> Result<Scenario, String> {
        self.validate(self.period_s)?;
        let steps = (self.period_s / self.period_s.min(1.0)).round();
        let duration_s = self
            .period_s
            .mul_add(count_f64(self.samples.len() - 1), self.start_s);
        let mut cfg = Scenario {
            step_s: self.period_s / steps,
            receiver_period_steps: steps
                .to_u32()
                .ok_or("replay cadence exceeds receiver step range")?,
            duration_s,
            warmup_s: 7200.0_f64.min(duration_s / 10.0),
            ..Scenario::default()
        };
        cfg.controller.natural_period_s = cfg.controller.natural_period_s.max(20.0 * self.period_s);
        cfg.rx.stages.clear();
        cfg.rx.calibrated_delay_s = 0.0;
        cfg.rx.timestamp_resolution_s = 0.0;
        cfg.rx.timestamp_jitter_s = 0.0;
        cfg.rx.source = ReferenceSource::Replay { trace: self };
        cfg.validate()?;
        Ok(cfg)
    }

    #[must_use = "the returned sample distinguishes missing measurements from valid replay epochs"]
    pub fn at(&self, time_s: f64) -> Option<ReplaySample> {
        let index = (time_s - self.start_s) / self.period_s;
        let rounded = index.round();
        if !index.is_finite() || rounded < 0.0 || (index - rounded).abs() > 1e-7 {
            return None;
        }
        self.samples.get(rounded.to_usize()?).copied()
    }
}

pub struct ReplayReceiver<'a> {
    cfg: &'a Scenario,
    trace: &'a ReplayTrace,
    front_end: ReceiverFrontEnd,
    previous: Option<(f64, f64)>,
    latency: FixLatency,
    epochs: EpochSequence,
}

impl<'a> ReplayReceiver<'a> {
    #[must_use = "the returned receiver contains the replay state"]
    pub(crate) fn new(validated: ValidatedScenario<'a>, trace: &'a ReplayTrace) -> Self {
        let cfg = validated.get();
        Self {
            cfg,
            trace,
            front_end: ReceiverFrontEnd::new(validated),
            previous: None,
            latency: FixLatency::new(cfg.rx.latency_epochs),
            epochs: EpochSequence::new(cfg.step_s * f64::from(cfg.receiver_period_steps)),
        }
    }
    fn measure(&mut self, epoch: ReceiverEpoch) -> Result<Option<Fix>, String> {
        let delay = self.front_end.delay(self.cfg, epoch);
        let phase = epoch.phase_s + delay;
        if !phase.is_finite() {
            return Err("nonfinite replay receiver phase".into());
        }
        if epoch.outage {
            self.previous = None;
            return Ok(None);
        }
        let previous = self.previous.replace((epoch.time_s, phase));
        let (error_s, rate_error) = match self.trace.at(epoch.time_s) {
            None | Some(ReplaySample::Missing) => return Ok(None),
            Some(ReplaySample::Phase { error_s }) => (error_s, None),
            Some(ReplaySample::PhaseAndRate {
                error_s,
                rate_error,
            }) => (error_s, Some(rate_error)),
        };
        // Rate is the exact virtual clock phase increment over the receiver
        // interval, not the last (possibly much shorter) plant frequency step.
        let frequency = rate_error.zip(previous).and_then(|(error, (time, last))| {
            ((epoch.time_s - time - epoch.dt).abs() < epoch.dt * 1e-7)
                .then_some((phase - last) / epoch.dt + error)
        });
        let (delay_phase_var, delay_rate_var) = self.front_end.noise_variance();
        let fix = Fix {
            time_s: epoch.time_s,
            phase_s: self.front_end.timestamp(self.cfg, epoch, phase + error_s),
            frequency,
            phase_sigma_s: self
                .trace
                .phase_sigma_s
                .mul_add(self.trace.phase_sigma_s, delay_phase_var)
                .sqrt(),
            frequency_sigma: frequency.map(|_| {
                self.trace
                    .rate_sigma
                    .mul_add(self.trace.rate_sigma, delay_rate_var)
                    .sqrt()
            }),
            // Aggregated empirical traces need not identify individual satellites.
            satellites: 0,
            position_delta_m: [0.0; 3],
        };
        fix.validate(epoch.time_s, None)?;
        Ok(Some(fix))
    }
}
impl TimingReceiver for ReplayReceiver<'_> {
    fn observe(&mut self, epoch: ReceiverEpoch) -> Result<Option<Fix>, String> {
        let epoch = self.epochs.advance(epoch)?;
        let fix = self.measure(epoch)?;
        Ok(self.latency.push(fix))
    }
}
