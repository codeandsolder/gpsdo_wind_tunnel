//! Reusable reduced-order perturbation ports. One physical source can feed
//! multiple transfer functions, preserving the resulting correlation.
use crate::dynamics::FirstOrderStep;
use crate::noise::{Ou, OuStep, normal};
use crate::plant::PlantSample;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Input {
    External,
    AmbientC,
    OvenC,
    CrystalC,
    HeaterW,
    Command,
    SupplyV,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    AmbientK,
    SensorK,
    HeaterW,
    SupplyV,
    OscillatorFrequency,
    ActuatorFrequency,
    ReceiverDelayS,
    OutputDelayS,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pole {
    pub gain: f64,
    pub tau_s: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transfer {
    pub target: Target,
    pub direct_gain: f64,
    #[serde(default)]
    pub poles: Vec<Pole>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TracePoint {
    pub time_s: f64,
    pub value: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Coupling {
    pub name: String,
    pub input: Input,
    /// Reference input subtracted from the physical source.
    pub reference: f64,
    pub bias: f64,
    pub sine_amplitude: f64,
    pub sine_period_s: f64,
    pub ou_sigma: f64,
    pub ou_tau_s: f64,
    /// Per-sample sigma; use OU or an explicitly bandwidth-limited trace for
    /// step-invariant colored noise.
    pub sample_sigma: f64,
    pub trace: Arc<Vec<TracePoint>>,
    pub outputs: Vec<Transfer>,
}
impl Default for Coupling {
    fn default() -> Self {
        Self {
            name: "disturbance".into(),
            input: Input::External,
            reference: 0.0,
            bias: 0.0,
            sine_amplitude: 0.0,
            sine_period_s: 86400.0,
            ou_sigma: 0.0,
            ou_tau_s: 60.0,
            sample_sigma: 0.0,
            trace: Arc::default(),
            outputs: vec![],
        }
    }
}
/// Validate all disturbance source and transfer definitions.
///
/// # Errors
/// Duplicate names, malformed traces, invalid gains or excessive source/port counts.
pub fn validate(couplings: &[Coupling]) -> Result<(), String> {
    let mut names = std::collections::HashSet::new();
    if couplings.len() > 256 {
        return Err("too many coupling sources".into());
    }
    for c in couplings {
        if c.name.is_empty()
            || !names.insert(&c.name)
            || ![
                c.reference,
                c.bias,
                c.sine_amplitude,
                c.sine_period_s,
                c.ou_sigma,
                c.ou_tau_s,
                c.sample_sigma,
            ]
            .into_iter()
            .all(f64::is_finite)
            || c.sine_period_s <= 0.0
            || c.ou_tau_s <= 0.0
            || c.ou_sigma < 0.0
            || c.sample_sigma < 0.0
            || c.outputs.len() > 64
            || c.trace
                .iter()
                .any(|p| !p.time_s.is_finite() || !p.value.is_finite())
            || c.trace
                .windows(2)
                .any(|p| p[0].time_s >= p[1].time_s || !(p[1].time_s - p[0].time_s).is_finite())
            || c.outputs.iter().any(|o| {
                !o.direct_gain.is_finite()
                    || o.poles.len() > 64
                    || o.poles
                        .iter()
                        .any(|p| !p.gain.is_finite() || !p.tau_s.is_finite() || p.tau_s <= 0.0)
            })
        {
            return Err(format!("invalid coupling {}", c.name));
        }
    }
    Ok(())
}
#[derive(Debug, Clone, Copy, Default)]
pub struct Effects {
    pub ambient_k: f64,
    pub sensor_k: f64,
    pub heater_w: f64,
    pub supply_v: f64,
    pub oscillator_frequency: f64,
    pub actuator_frequency: f64,
    pub receiver_delay_s: f64,
    pub output_delay_s: f64,
}
impl Effects {
    pub(crate) fn validate(self, time_s: f64) -> Result<(), String> {
        if [
            self.ambient_k,
            self.sensor_k,
            self.heater_w,
            self.supply_v,
            self.oscillator_frequency,
            self.actuator_frequency,
            self.receiver_delay_s,
            self.output_delay_s,
        ]
        .into_iter()
        .all(f64::is_finite)
        {
            Ok(())
        } else {
            Err(format!("nonfinite coupling effects at {time_s} s"))
        }
    }

    fn add(&mut self, target: Target, value: f64) {
        *match target {
            Target::AmbientK => &mut self.ambient_k,
            Target::SensorK => &mut self.sensor_k,
            Target::HeaterW => &mut self.heater_w,
            Target::SupplyV => &mut self.supply_v,
            Target::OscillatorFrequency => &mut self.oscillator_frequency,
            Target::ActuatorFrequency => &mut self.actuator_frequency,
            Target::ReceiverDelayS => &mut self.receiver_delay_s,
            Target::OutputDelayS => &mut self.output_delay_s,
        } += value;
    }
}
struct PoleState {
    step: FirstOrderStep,
    endpoint: Option<f64>,
}

struct SourceState {
    noise: Ou,
    noise_step: OuStep,
    outputs: Vec<Vec<PoleState>>,
}
pub struct Couplings<'a> {
    cfg: &'a [Coupling],
    state: Vec<SourceState>,
    seed: u64,
    period_s: f64,
    previous: Option<(f64, u64)>,
}
fn trace_value(trace: &[TracePoint], t: f64) -> f64 {
    let upper = trace.partition_point(|p| p.time_s < t);
    if upper == 0 {
        return trace.first().map_or(0.0, |p| p.value);
    }
    let a = trace[upper - 1];
    let Some(b) = trace.get(upper) else {
        return a.value;
    };
    crate::numeric::lerp(a.value, b.value, (t - a.time_s) / (b.time_s - a.time_s))
}
impl<'a> Couplings<'a> {
    /// Construct a validated disturbance engine.
    ///
    /// # Errors
    /// Invalid source or transfer definitions.
    pub fn new(cfg: &'a [Coupling], seed: u64, period_s: f64) -> Result<Self, String> {
        validate(cfg)?;
        if !period_s.is_finite() || period_s <= 0.0 {
            return Err("invalid coupling sampling interval".into());
        }
        Ok(Self::construct(cfg, seed, period_s))
    }

    pub(crate) fn from_validated(scenario: crate::config::ValidatedScenario<'a>) -> Self {
        let cfg = scenario.get();
        Self::construct(&cfg.couplings, scenario.seed(), cfg.step_s)
    }

    fn construct(cfg: &'a [Coupling], seed: u64, period_s: f64) -> Self {
        Self {
            cfg,
            seed,
            period_s,
            previous: None,
            state: cfg
                .iter()
                .map(|c| SourceState {
                    noise: Ou::default(),
                    noise_step: OuStep::new(period_s, c.ou_tau_s),
                    outputs: c
                        .outputs
                        .iter()
                        .map(|o| {
                            o.poles
                                .iter()
                                .map(|pole| PoleState {
                                    step: FirstOrderStep::new(period_s, pole.tau_s),
                                    endpoint: None,
                                })
                                .collect()
                        })
                        .collect(),
                })
                .collect(),
        }
    }
    /// Evaluate internal sources from the previous plant sample (causal explicit
    /// coupling); external traces are linearly interpolated in simulation time.
    /// Each real pole follows its exact zero-order-hold update. Frequency and
    /// delay outputs are sampled at the plant step; reduce the step for fast ports.
    /// The initial evaluation establishes the stationary source and pole state.
    ///
    /// # Errors
    /// Noncontiguous epoch, nonfinite source or unrepresentable effects.
    pub fn advance(
        &mut self,
        plant: PlantSample,
        command: f64,
        time_s: f64,
        sample: u64,
    ) -> Result<Effects, String> {
        if !time_s.is_finite()
            || time_s < 0.0
            || !command.is_finite()
            || self.previous.is_some_and(|(previous, key)| {
                sample <= key || ((time_s - previous) / self.period_s - 1.0).abs() > 1e-7
            })
        {
            return Err(format!("invalid coupling epoch at {time_s} s"));
        }
        self.previous = Some((time_s, sample));
        let mut effects = Effects::default();
        for (i, (c, state)) in self.cfg.iter().zip(&mut self.state).enumerate() {
            let source = match c.input {
                Input::External => 0.0,
                Input::AmbientC => plant.ambient_c,
                Input::OvenC => plant.oven_c,
                Input::CrystalC => plant.crystal_c,
                Input::HeaterW => plant.heater_w,
                Input::Command => command,
                Input::SupplyV => plant.supply_v,
            };
            let mut input = source - c.reference + c.bias + trace_value(&c.trace, time_s);
            if c.sine_amplitude != 0.0 {
                input = c.sine_amplitude.mul_add(
                    (TAU * (time_s.rem_euclid(c.sine_period_s) / c.sine_period_s)).sin(),
                    input,
                );
            }
            if c.ou_sigma != 0.0 {
                input += state.noise.advance(c.ou_sigma, state.noise_step, || {
                    normal(self.seed, 200, i as u64, sample)
                });
            }
            if c.sample_sigma != 0.0 {
                input = c
                    .sample_sigma
                    .mul_add(normal(self.seed, 201, i as u64, sample), input);
            }
            for (output, states) in c.outputs.iter().zip(&mut state.outputs) {
                let mut value = output.direct_gain * input;
                for (pole, stored) in output.poles.iter().zip(states) {
                    let target = pole.gain * input;
                    let previous = stored.endpoint.unwrap_or(target);
                    let interval = stored.step.advance(previous, target);
                    stored.endpoint = Some(interval.endpoint);
                    // Mean for frequency-like ports, endpoint for sampled
                    // temperature and delay ports.
                    value += if matches!(
                        output.target,
                        Target::OscillatorFrequency | Target::ActuatorFrequency
                    ) {
                        interval.mean
                    } else {
                        interval.endpoint
                    };
                }
                effects.add(output.target, value);
            }
        }
        effects.validate(time_s)?;
        Ok(effects)
    }
}
