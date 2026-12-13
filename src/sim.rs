//! Scheduler and signal-path composition. Timestamp zero is the initial plant
//! state; samples at t>0 represent the average frequency of the preceding step.
use crate::config::{Scenario, ValidatedScenario};
use crate::control::{Discipline, Loop};
use crate::coupling::{Couplings, Effects};
use crate::numeric::count_f64;
use crate::plant::{ClockPlant, Plant};
use crate::rx::{Fix, GnssReceiver, ReceiverEpoch, TimingReceiver};
use num_traits::ToPrimitive;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Sample {
    pub time_s: f64,
    pub phase_s: f64,
    pub core_phase_s: f64,
    pub core_fractional_frequency: f64,
    pub output_delay_s: f64,
    pub receiver_delay_s: f64,
    pub supply_v: f64,
    pub fractional_frequency: f64,
    pub free_frequency: f64,
    pub applied_frequency: f64,
    pub actuator_code_activity: f64,
    pub actuator_switching_phase_s: f64,
    pub command: f64,
    pub ambient_c: f64,
    pub oven_c: f64,
    pub crystal_c: f64,
    pub heater_w: f64,
    pub fix_phase_s: Option<f64>,
    pub fix_frequency: Option<f64>,
    pub fix_sigma_s: Option<f64>,
    pub fix_age_s: Option<f64>,
    pub satellites: usize,
    pub receiver_epoch: bool,
    pub outage: bool,
}
#[derive(Clone, Copy)]
struct SampleContext {
    t: f64,
    command: f64,
    fix: Option<Fix>,
    receiver_epoch: bool,
    outage: bool,
    effects: Effects,
    previous_output_delay_s: f64,
    dt: f64,
}
impl Sample {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if [
            self.time_s,
            self.phase_s,
            self.core_phase_s,
            self.core_fractional_frequency,
            self.output_delay_s,
            self.receiver_delay_s,
            self.supply_v,
            self.fractional_frequency,
            self.free_frequency,
            self.applied_frequency,
            self.actuator_code_activity,
            self.actuator_switching_phase_s,
            self.command,
            self.ambient_c,
            self.oven_c,
            self.crystal_c,
            self.heater_w,
        ]
        .into_iter()
        .chain(
            [
                self.fix_phase_s,
                self.fix_frequency,
                self.fix_sigma_s,
                self.fix_age_s,
            ]
            .into_iter()
            .flatten(),
        )
        .all(f64::is_finite)
        {
            Ok(())
        } else {
            Err(format!("nonfinite simulation sample at {} s", self.time_s))
        }
    }

    fn new(p: crate::plant::PlantSample, context: SampleContext) -> Self {
        let SampleContext {
            t,
            command,
            fix,
            receiver_epoch,
            outage,
            effects,
            previous_output_delay_s,
            dt,
        } = context;
        Self {
            time_s: t,
            phase_s: p.phase_s + effects.output_delay_s,
            core_phase_s: p.phase_s,
            core_fractional_frequency: p.fractional_frequency,
            output_delay_s: effects.output_delay_s,
            receiver_delay_s: effects.receiver_delay_s,
            supply_v: p.supply_v,
            fractional_frequency: p.fractional_frequency
                + if dt > 0.0 {
                    (effects.output_delay_s - previous_output_delay_s) / dt
                } else {
                    0.0
                },
            free_frequency: p.free_frequency,
            applied_frequency: p.applied_frequency,
            actuator_code_activity: p.actuator_code_activity,
            actuator_switching_phase_s: p.actuator_switching_phase_s,
            command,
            ambient_c: p.ambient_c,
            oven_c: p.oven_c,
            crystal_c: p.crystal_c,
            heater_w: p.heater_w,
            fix_phase_s: fix.map(|f| f.phase_s),
            fix_frequency: fix.and_then(|f| f.frequency),
            fix_sigma_s: fix.map(|f| f.phase_sigma_s),
            fix_age_s: fix.map(|f| t - f.time_s),
            satellites: fix.map_or(0, |f| f.satellites),
            receiver_epoch,
            outage,
        }
    }
}

/// Run a scenario with its configured plant, receiver and discipline.
///
/// # Errors
/// Invalid scenario or receiver configuration.
pub fn run(cfg: &Scenario) -> Result<Vec<Sample>, String> {
    let validated = ValidatedScenario::new(cfg)?;
    collect_trace(validated, |emit| run_validated(validated, None, emit))
}

/// Execute the configured simulation, delivering each validated sample once
/// in chronological order without allocating a trace.
///
/// # Errors
/// Invalid scenario, simulation failure, or error returned by the visitor.
pub fn visit(
    cfg: &Scenario,
    mut emit: impl FnMut(Sample) -> Result<(), String>,
) -> Result<(), String> {
    run_validated(ValidatedScenario::new(cfg)?, None, &mut emit)
}

pub(crate) fn run_validated(
    validated: ValidatedScenario<'_>,
    shared: Option<crate::propagation::Shared>,
    emit: &mut (impl FnMut(Sample) -> Result<(), String> + ?Sized),
) -> Result<(), String> {
    let cfg = validated.get();
    let mut plant = Plant::new(validated);
    let mut discipline = Loop::new(validated);
    match &cfg.rx.source {
        crate::replay::ReferenceSource::Model => simulate_validated(
            validated,
            &mut plant,
            &mut GnssReceiver::from_validated(validated, shared)?,
            &mut discipline,
            emit,
        ),
        crate::replay::ReferenceSource::Replay { trace } => simulate_validated(
            validated,
            &mut plant,
            &mut crate::replay::ReplayReceiver::new(validated, trace),
            &mut discipline,
            emit,
        ),
    }
}

/// Compose arbitrary plant, receiver and discipline implementations with a common clock.
///
/// # Errors
/// Invalid scenario or simulation configuration.
pub fn simulate(
    cfg: &Scenario,
    plant: &mut impl ClockPlant,
    rx: &mut impl TimingReceiver,
    discipline: &mut impl Discipline,
) -> Result<Vec<Sample>, String> {
    let validated = ValidatedScenario::new(cfg)?;
    collect_trace(validated, |emit| {
        simulate_validated(validated, plant, rx, discipline, emit)
    })
}

fn collect_trace(
    validated: ValidatedScenario<'_>,
    execute: impl FnOnce(&mut dyn FnMut(Sample) -> Result<(), String>) -> Result<(), String>,
) -> Result<Vec<Sample>, String> {
    let capacity = usize::try_from(step_count(validated)?)
        .map_err(|_| "simulation step count exceeds address space")?
        .checked_add(1)
        .ok_or("simulation step count exceeds address space")?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(capacity)
        .map_err(|e| format!("cannot reserve {capacity} simulation samples: {e}"))?;
    execute(&mut |row| {
        rows.push(row);
        Ok(())
    })?;
    Ok(rows)
}

pub(crate) fn step_count(validated: ValidatedScenario<'_>) -> Result<u64, String> {
    let cfg = validated.get();
    (cfg.duration_s / cfg.step_s)
        .round()
        .to_u64()
        .ok_or_else(|| "simulation step count exceeds index range".into())
}

fn simulate_validated(
    validated: ValidatedScenario<'_>,
    plant: &mut impl ClockPlant,
    rx: &mut impl TimingReceiver,
    discipline: &mut impl Discipline,
    emit: &mut (impl FnMut(Sample) -> Result<(), String> + ?Sized),
) -> Result<(), String> {
    let cfg = validated.get();
    let steps = step_count(validated)?;
    let dt = cfg.step_s;
    let rx_dt = dt * f64::from(cfg.receiver_period_steps);
    let mut command = 0.0;
    let mut previous_fix = None;
    let mut couplings = Couplings::from_validated(validated);
    let mut effects = couplings.advance(plant.state(), command, 0.0, 0)?;
    let initial = Sample::new(
        plant.state(),
        SampleContext {
            t: 0.0,
            command,
            fix: None,
            receiver_epoch: false,
            outage: false,
            effects,
            previous_output_delay_s: effects.output_delay_s,
            dt: 0.0,
        },
    );
    initial.validate()?;
    emit(initial)?;
    for n in 1..=steps {
        let t = count_f64(n) * dt;
        let previous_delay = effects.output_delay_s;
        effects = couplings.advance(plant.state(), command, t, n)?;
        let p = plant
            .advance(command, n, count_f64(n - 1) * dt, dt, effects)
            .map_err(|e| format!("plant at {t} s: {e}"))?;
        p.validate().map_err(|e| format!("plant at {t} s: {e}"))?;
        let epoch = n % u64::from(cfg.receiver_period_steps) == 0;
        let outage = cfg.outages.iter().any(|o| t >= o.start_s && t < o.end_s);
        // Any outage intersecting the interval destroys continuous carrier tracking.
        let interrupted = cfg
            .outages
            .iter()
            .any(|o| t > o.start_s && t - rx_dt < o.end_s);
        let fix = if epoch {
            rx.observe(ReceiverEpoch {
                phase_s: p.phase_s,
                fractional_frequency: p.fractional_frequency,
                temperature_c: p.ambient_c,
                extra_delay_s: effects.receiver_delay_s,
                sample: n,
                time_s: t,
                dt: rx_dt,
                outage: outage || interrupted,
            })
            .map_err(|e| format!("receiver at {t} s: {e}"))?
        } else {
            None
        };
        if let Some(fix) = fix {
            fix.validate(t, previous_fix)?;
            previous_fix = Some(fix.time_s);
        }
        command = discipline
            .advance(fix, t, dt)
            .map_err(|e| format!("discipline at {t} s: {e}"))?;
        let row = Sample::new(
            p,
            SampleContext {
                t,
                command,
                fix,
                receiver_epoch: epoch,
                outage,
                effects,
                previous_output_delay_s: previous_delay,
                dt,
            },
        );
        row.validate()?;
        emit(row)?;
    }
    Ok(())
}
