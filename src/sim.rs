//! Scheduler and signal-path composition. Timestamp zero is the initial plant
//! state; samples at t>0 represent the average frequency of the preceding step.
use crate::config::Scenario;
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
    cfg.validate()?;
    let mut plant = Plant::new(cfg);
    let mut discipline = Loop::new(cfg);
    match &cfg.rx.source {
        crate::replay::ReferenceSource::Model => simulate(
            cfg,
            &mut plant,
            &mut GnssReceiver::new(cfg)?,
            &mut discipline,
        ),
        crate::replay::ReferenceSource::Replay { trace } => simulate(
            cfg,
            &mut plant,
            &mut crate::replay::ReplayReceiver::new(cfg, trace),
            &mut discipline,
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
    cfg.validate()?;
    let steps = (cfg.duration_s / cfg.step_s)
        .round()
        .to_u64()
        .ok_or("simulation step count exceeds index range")?;
    let dt = cfg.step_s;
    let rx_dt = dt * f64::from(cfg.receiver_period_steps);
    let mut rows = Vec::with_capacity(
        usize::try_from(steps)
            .map_err(|_| "simulation step count exceeds address space")?
            .checked_add(1)
            .ok_or("simulation step count exceeds address space")?,
    );
    let mut command = 0.0;
    let mut couplings = Couplings::new(&cfg.couplings, cfg.seed);
    let mut effects = couplings.advance(plant.state(), command, 0.0, 0.0, 0);
    rows.push(Sample::new(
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
    ));
    for n in 1..=steps {
        let t = count_f64(n) * dt;
        let previous_delay = effects.output_delay_s;
        effects = couplings.advance(plant.state(), command, t, dt, n);
        let p = plant.advance(command, n, count_f64(n - 1) * dt, dt, effects);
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
        } else {
            None
        };
        command = discipline.advance(fix, t, dt);
        if ![
            p.phase_s,
            p.phase_s + effects.output_delay_s,
            effects.receiver_delay_s,
            p.fractional_frequency,
            p.free_frequency,
            p.applied_frequency,
            p.crystal_c,
            command,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(format!("simulation diverged at {t} s"));
        }
        rows.push(Sample::new(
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
        ));
    }
    Ok(rows)
}
