use super::fixtures::{no_noise, short_scenario};
use gpsdo_wind_tunnel::{
    config::{ControlMode, Outage, Scenario},
    control::Discipline,
    coupling::{Coupling, Effects, Target, Transfer},
    metrics::summarize,
    plant::{ClockPlant, PlantSample},
    rx::{Fix, ReceiverEpoch, TimingReceiver},
    sim::{run, simulate},
};

#[test]
fn free_run_integrates_fractional_frequency() -> Result<(), String> {
    let mut c = no_noise();
    c.controller.mode = ControlMode::FreeRunning;
    let rows = run(&c)?;
    let end = rows.last().ok_or("no data")?;
    assert!(
        c.duration_s
            .mul_add(-c.oscillator.initial_fractional_frequency, end.phase_s)
            .abs()
            < 1e-16
    );
    assert!((end.crystal_c - c.thermal.setpoint_c).abs() < 1e-9);
    Ok(())
}

#[test]
fn pi_rejects_initial_offset_at_multiple_receiver_cadences() -> Result<(), String> {
    for period in [1, 5, 10] {
        let mut c = no_noise();
        c.receiver_period_steps = period;
        let rows = run(&c)?;
        let m = summarize(
            &rows,
            c.step_s,
            c.warmup_s,
            &[1.0, 10.0, 100.0],
            gpsdo_wind_tunnel::actuator::Actuator::command_bounds(&c.oscillator)?,
            c.thermal.setpoint_c,
        )?;
        assert!(m.phase_rms_s < 1e-9, "cadence {period}: {}", m.phase_rms_s);
        assert!(m.frequency_rms < 1e-10);
        assert!(m.fix_availability > 0.95);
    }
    Ok(())
}

#[test]
fn kalman_discipline_converges_without_truth() -> Result<(), String> {
    let mut c = no_noise();
    c.controller.mode = ControlMode::Kalman;
    let rows = run(&c)?;
    let m = summarize(
        &rows,
        c.step_s,
        c.warmup_s,
        &[10.0],
        gpsdo_wind_tunnel::actuator::Actuator::command_bounds(&c.oscillator)?,
        c.thermal.setpoint_c,
    )?;
    assert!(m.phase_rms_s < 2e-9, "{}", m.phase_rms_s);
    Ok(())
}

#[test]
fn no_gnss_holds_previous_command_and_recovers() -> Result<(), String> {
    let mut c = no_noise();
    c.outages = vec![Outage {
        start_s: 1000.0,
        end_s: 1500.0,
    }];
    c.rx.latency_epochs = 3;
    let rows = run(&c)?;
    let hold = rows[1010].command;
    assert!(
        rows[1010..1500]
            .iter()
            .all(|r| r.fix_phase_s.is_none() && r.command.to_bits() == hold.to_bits())
    );
    assert!(rows[1510..].iter().any(|r| r.fix_phase_s.is_some()));
    Ok(())
}

#[test]
fn physical_disturbance_couples_to_multiple_ports_without_truth_leak() -> Result<(), String> {
    use gpsdo_wind_tunnel::coupling::{Coupling, Pole, Target, TracePoint, Transfer};
    let mut cfg = no_noise();
    cfg.duration_s = 1000.0;
    cfg.warmup_s = 0.0;
    cfg.controller.mode = ControlMode::FreeRunning;
    cfg.oscillator.initial_fractional_frequency = 0.0;
    cfg.couplings = vec![Coupling {
        name: "load step".into(),
        trace: vec![
            TracePoint {
                time_s: 0.0,
                value: 0.0,
            },
            TracePoint {
                time_s: 100.0,
                value: 0.0,
            },
            TracePoint {
                time_s: 101.0,
                value: 1.0,
            },
        ]
        .into(),
        outputs: vec![
            Transfer {
                target: Target::OscillatorFrequency,
                direct_gain: 1e-9,
                poles: vec![],
            },
            Transfer {
                target: Target::OutputDelayS,
                direct_gain: 0.0,
                poles: vec![Pole {
                    gain: 1e-8,
                    tau_s: 20.0,
                }],
            },
            Transfer {
                target: Target::ReceiverDelayS,
                direct_gain: 2e-9,
                poles: vec![],
            },
        ],
        ..Coupling::default()
    }];
    let rows = run(&cfg)?;
    let end = rows.last().ok_or("missing rows")?;
    assert!((end.core_phase_s - 900e-9).abs() < 1e-16);
    assert!((end.phase_s - end.core_phase_s - 1e-8).abs() < 1e-16);
    assert!((end.receiver_delay_s - 2e-9).abs() < 1e-16);
    assert!(
        1e-8f64
            .mul_add(-(1.0 - (-1.0_f64 / 20.0).exp()), rows[101].output_delay_s)
            .abs()
            < 1e-18
    );
    assert!((end.fix_phase_s.ok_or("no fix")? - end.core_phase_s - 2e-9).abs() < 2e-10);
    Ok(())
}

#[test]
fn kalman_discipline_uses_delayed_phase_and_interval_rate() -> Result<(), String> {
    use gpsdo_wind_tunnel::replay::{ReferenceSource, ReplaySample, ReplayTrace};
    for rate in [false, true] {
        let mut c = no_noise();
        c.duration_s = 43_200.0;
        c.warmup_s = 21_600.0;
        c.receiver_period_steps = 300;
        c.rx.latency_epochs = 3;
        c.oscillator.initial_fractional_frequency = 2e-8;
        c.oscillator.actuator_tau_s = 100.0;
        c.oscillator.actuator_dynamic_calibration.tau_s = 100.0;
        c.controller.mode = ControlMode::Kalman;
        c.controller.natural_period_s = 3600.0;
        c.controller.kalman_frequency_rw = 0.0;
        c.controller.kalman_phase_white_fm = 0.0;
        c.controller.kalman_measurement_floor_s = 1e-12;
        let sample = if rate {
            ReplaySample::PhaseAndRate {
                error_s: 0.0,
                rate_error: 0.0,
            }
        } else {
            ReplaySample::Phase { error_s: 0.0 }
        };
        let mut samples = vec![sample; 145];
        samples[0] = ReplaySample::Phase { error_s: 0.0 };
        c.rx.source = ReferenceSource::Replay {
            trace: ReplayTrace {
                label: "delayed controller".into(),
                reference: "ideal".into(),
                epoch_label: "relative".into(),
                provenance: "synthetic closed-loop behavioral fixture".into(),
                period_s: 300.0,
                start_s: 0.0,
                phase_sigma_s: 1e-12,
                rate_sigma: 1e-15,
                samples: samples.into(),
            },
        };
        let rows = run(&c)?;
        let m = summarize(
            &rows,
            c.step_s,
            c.warmup_s,
            &[300.0],
            gpsdo_wind_tunnel::actuator::Actuator::command_bounds(&c.oscillator)?,
            c.thermal.setpoint_c,
        )?;
        assert!(m.phase_rms_s < 1e-9, "rate={rate}: {}", m.phase_rms_s);
        assert!(m.frequency_rms < 1e-11, "rate={rate}: {}", m.frequency_rms);
        let end = rows.last().ok_or("no data")?;
        assert!((end.command + 2e-8).abs() < 1e-11);
    }
    Ok(())
}

#[test]
fn fractional_tuning_reduces_coarse_reference_limit_cycle() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        actuator::Modulation,
        replay::{ReferenceSource, ReplaySample, ReplayTrace},
    };
    let mut c = no_noise();
    c.duration_s = 43_200.0;
    c.warmup_s = 21_600.0;
    c.receiver_period_steps = 300;
    c.controller.natural_period_s = 6000.0;
    c.oscillator.initial_fractional_frequency = 1.03e-8;
    c.oscillator.actuator_step = 2.4e-10;
    c.rx.source = ReferenceSource::Replay {
        trace: ReplayTrace {
            label: "ideal sparse reference".into(),
            reference: "ideal".into(),
            epoch_label: "relative".into(),
            provenance: "synthetic closed-loop behavioral fixture".into(),
            period_s: 300.0,
            start_s: 0.0,
            phase_sigma_s: 1e-12,
            rate_sigma: 0.0,
            samples: vec![ReplaySample::Phase { error_s: 0.0 }; 145].into(),
        },
    };
    let measure = |c: &Scenario| -> Result<_, String> {
        let rows = run(c)?;
        summarize(
            &rows,
            c.step_s,
            c.warmup_s,
            &[300.0],
            gpsdo_wind_tunnel::actuator::Actuator::command_bounds(&c.oscillator)?,
            c.thermal.setpoint_c,
        )
    };
    let nearest = measure(&c)?;
    c.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.1,
    };
    let fractional = measure(&c)?;
    assert!(
        fractional.phase_rms_s < nearest.phase_rms_s * 0.1,
        "nearest {}, fractional {}",
        nearest.phase_rms_s,
        fractional.phase_rms_s
    );
    assert!(fractional.actuator_code_activity_per_s > 0.0);
    Ok(())
}

#[test]
fn visited_simulation_matches_trace_and_streamed_metrics() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        metrics::{simulate_and_visit, simulate_metrics},
        sim::visit,
    };
    let mut cfg = no_noise();
    cfg.duration_s = 256.0;
    cfg.warmup_s = 17.5;
    cfg.receiver_period_steps = 4;
    cfg.rx.latency_epochs = 2;
    cfg.oscillator.white_fm_1s = 1e-10;
    cfg.oscillator.actuator_noise = 1e-12;
    let rows = run(&cfg)?;
    let mut count = 0;
    visit(&cfg, |row| {
        assert_eq!(
            serde_json::to_value(row).map_err(|e| e.to_string())?,
            serde_json::to_value(&rows[count]).map_err(|e| e.to_string())?
        );
        count += 1;
        Ok(())
    })?;
    assert_eq!(count, rows.len());
    let taus = [1.0, 4.0, 16.0, 64.0];
    let expected = summarize(
        &rows,
        cfg.step_s,
        cfg.warmup_s,
        &taus,
        gpsdo_wind_tunnel::actuator::Actuator::command_bounds(&cfg.oscillator)?,
        cfg.thermal.setpoint_c,
    )?;
    let actual = simulate_metrics(&cfg, &taus)?;
    assert_eq!(
        serde_json::to_value(actual).map_err(|e| e.to_string())?,
        serde_json::to_value(&expected).map_err(|e| e.to_string())?
    );
    let mut delivered = 0;
    let combined = simulate_and_visit(&cfg, &taus, |row| {
        assert_eq!(
            serde_json::to_value(row).map_err(|e| e.to_string())?,
            serde_json::to_value(&rows[delivered]).map_err(|e| e.to_string())?
        );
        delivered += 1;
        Ok(())
    })?;
    assert_eq!(delivered, rows.len());
    assert_eq!(
        serde_json::to_value(combined).map_err(|e| e.to_string())?,
        serde_json::to_value(&expected).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[test]
fn simulation_visitor_stops_at_first_consumer_error() {
    use gpsdo_wind_tunnel::sim::visit;
    let mut cfg = no_noise();
    cfg.duration_s = 20.0;
    cfg.warmup_s = 0.0;
    let mut count = 0;
    let result = visit(&cfg, |_| {
        count += 1;
        if count == 3 {
            Err("consumer stopped".into())
        } else {
            Ok(())
        }
    });
    assert_eq!(result, Err("consumer stopped".into()));
    assert_eq!(count, 3);
    let mut count = 0;
    let result = gpsdo_wind_tunnel::metrics::simulate_and_visit(&cfg, &[1.0], |_| {
        count += 1;
        if count == 3 {
            Err("consumer stopped".into())
        } else {
            Ok(())
        }
    });
    assert!(matches!(result, Err(error) if error == "consumer stopped"));
    assert_eq!(count, 3);
}

#[test]
fn nonfinite_initial_coupled_output_is_not_emitted() {
    let mut cfg = short_scenario();
    cfg.couplings.push(Coupling {
        bias: 1e308,
        outputs: vec![Transfer {
            target: Target::OutputDelayS,
            direct_gain: 2.0,
            poles: vec![],
        }],
        ..Coupling::default()
    });
    let Err(error) = run(&cfg) else {
        panic!("overflowing output delay must fail");
    };
    assert!(error.contains("at 0 s"));
}

struct SyntheticPlant {
    initial: PlantSample,
}

impl ClockPlant for SyntheticPlant {
    fn state(&self) -> PlantSample {
        self.initial
    }

    fn advance(
        &mut self,
        _: f64,
        _: u64,
        _: f64,
        _: f64,
        _: Effects,
    ) -> Result<PlantSample, String> {
        Ok(self.initial)
    }
}

struct SyntheticReceiver;

impl TimingReceiver for SyntheticReceiver {
    fn observe(&mut self, epoch: ReceiverEpoch) -> Result<Option<Fix>, String> {
        Ok(Some(Fix {
            time_s: epoch.time_s,
            phase_s: f64::NAN,
            frequency: None,
            phase_sigma_s: 1e-9,
            frequency_sigma: None,
            satellites: 1,
            position_delta_m: [0.0; 3],
        }))
    }
}

struct FreeRunning;

impl Discipline for FreeRunning {
    fn advance(&mut self, _: Option<Fix>, _: f64, _: f64) -> Result<f64, String> {
        Ok(0.0)
    }
}

#[test]
fn invalid_receiver_output_is_rejected_even_by_free_running_discipline() -> Result<(), String> {
    let cfg = short_scenario();
    let validated = gpsdo_wind_tunnel::config::ValidatedScenario::new(&cfg)?;
    let mut plant = SyntheticPlant {
        initial: gpsdo_wind_tunnel::plant::Plant::new(validated).state(),
    };
    assert!(simulate(&cfg, &mut plant, &mut SyntheticReceiver, &mut FreeRunning).is_err());
    Ok(())
}

#[test]
fn scenario_validation_rejects_nonfinite_typed_parameters() {
    let invalidators: [fn(&mut Scenario); 12] = [
        |c| c.step_s = f64::NAN,
        |c| c.site.survey_error_m[1] = f64::INFINITY,
        |c| c.sky.zenith_cn0_dbhz = f64::NAN,
        |c| c.rx.calibrated_delay_s = f64::NAN,
        |c| c.rx.signals[0].carrier_bias_s = f64::NAN,
        |c| c.rx.stages[0].delay_tempco_s_per_k = f64::INFINITY,
        |c| c.oscillator.initial_phase_s = f64::NAN,
        |c| c.oscillator.flicker_tau_s[0] = f64::NAN,
        |c| c.thermal.sensor_bias_k = f64::NAN,
        |c| c.controller.damping = f64::NAN,
        |c| {
            c.couplings.push(Coupling {
                bias: f64::NAN,
                ..Coupling::default()
            });
        },
        |c| {
            c.outages.push(gpsdo_wind_tunnel::config::Outage {
                start_s: 0.0,
                end_s: f64::INFINITY,
            });
        },
    ];
    for invalidate in invalidators {
        let mut cfg = short_scenario();
        invalidate(&mut cfg);
        assert!(cfg.validate().is_err());
    }
}

#[test]
fn actuator_rejects_bad_calibration_and_invalid_intervals() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        actuator::{Actuator, Modulation},
        actuator_curve::Curve,
    };
    let mut cfg = short_scenario();
    cfg.oscillator.actuator_calibration = Curve::Table { points: vec![] };
    assert!(Actuator::new(&cfg.oscillator, 1, 8.0).is_err());
    assert!(Actuator::command_bounds(&cfg.oscillator).is_err());
    cfg.oscillator.actuator_calibration = Curve::Linear;
    cfg.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.0,
    };
    assert!(Actuator::new(&cfg.oscillator, 1, 8.0).is_err());
    cfg.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.25,
    };
    let mut actuator = Actuator::new(&cfg.oscillator, 1, 8.0)?;
    assert!(actuator.advance(0.0, 0.0, 0.0).is_err());
    assert!(actuator.advance(f64::NAN, 0.0, 1.0).is_err());
    assert!(actuator.advance(0.0, 1.0, 1.0).is_err());
    let first = actuator.advance(cfg.oscillator.actuator_step, 0.0, 1.0)?;
    assert!(first.endpoint > 0.0);
    assert!(actuator.advance(0.0, 0.5, 1.0).is_err());
    assert!(actuator.advance(0.0, 1.0, 8.0).is_err());
    let last = actuator.advance(0.0, 1.0, 7.0)?;
    assert!(last.endpoint < first.endpoint);
    Ok(())
}

struct RepeatedFix;

impl TimingReceiver for RepeatedFix {
    fn observe(&mut self, _: ReceiverEpoch) -> Result<Option<Fix>, String> {
        Ok(Some(Fix {
            time_s: 1.0,
            phase_s: 0.0,
            frequency: None,
            phase_sigma_s: 1e-9,
            frequency_sigma: None,
            satellites: 4,
            position_delta_m: [0.0; 3],
        }))
    }
}

#[test]
fn duplicate_receiver_measurements_are_rejected_before_custom_discipline() -> Result<(), String> {
    let cfg = short_scenario();
    let validated = gpsdo_wind_tunnel::config::ValidatedScenario::new(&cfg)?;
    let mut plant = gpsdo_wind_tunnel::plant::Plant::new(validated);
    assert!(simulate(&cfg, &mut plant, &mut RepeatedFix, &mut FreeRunning).is_err());
    Ok(())
}

#[test]
fn invalid_kalman_innovation_is_not_silently_discarded() -> Result<(), String> {
    use gpsdo_wind_tunnel::{config::ValidatedScenario, control::Loop};
    let mut cfg = short_scenario();
    cfg.controller.mode = ControlMode::Kalman;
    let mut controller = Loop::new(ValidatedScenario::new(&cfg)?);
    let mut fix = RepeatedFix
        .observe(ReceiverEpoch {
            phase_s: 0.0,
            fractional_frequency: 0.0,
            temperature_c: 20.0,
            extra_delay_s: 0.0,
            sample: 1,
            time_s: 1.0,
            dt: 1.0,
            outage: false,
        })?
        .ok_or("missing synthetic fix")?;
    fix.phase_sigma_s = f64::MAX;
    assert!(controller.advance(Some(fix), 1.0, 1.0).is_err());
    Ok(())
}

#[test]
fn prepared_coupling_uses_exact_interval_means_and_endpoint_states() -> Result<(), String> {
    use gpsdo_wind_tunnel::coupling::{Couplings, Pole, TracePoint};
    let cfg = short_scenario();
    let plant = gpsdo_wind_tunnel::plant::Plant::new(
        gpsdo_wind_tunnel::config::ValidatedScenario::new(&cfg)?,
    );
    let source = [Coupling {
        trace: vec![
            TracePoint {
                time_s: 0.0,
                value: 0.0,
            },
            TracePoint {
                time_s: 1.0,
                value: 1.0,
            },
        ]
        .into(),
        outputs: vec![
            Transfer {
                target: Target::OscillatorFrequency,
                direct_gain: 0.0,
                poles: vec![Pole {
                    gain: 1.0,
                    tau_s: 2.0,
                }],
            },
            Transfer {
                target: Target::OutputDelayS,
                direct_gain: 0.0,
                poles: vec![Pole {
                    gain: 1.0,
                    tau_s: 2.0,
                }],
            },
        ],
        ..Coupling::default()
    }];
    let mut coupling = Couplings::new(&source, 1, 1.0)?;
    assert!(
        coupling
            .advance(plant.state(), 0.0, 0.0, 0)?
            .oscillator_frequency
            .abs()
            < f64::MIN_POSITIVE
    );
    assert!(coupling.advance(plant.state(), 0.0, 2.0, 2).is_err());
    let first = coupling.advance(plant.state(), 0.0, 1.0, 1)?;
    let response = -(-0.5_f64).exp_m1();
    assert!((first.output_delay_s - response).abs() < 1e-14);
    assert!((first.oscillator_frequency - 2.0_f64.mul_add(-response, 1.0)).abs() < 1e-14);
    let next = coupling.advance(plant.state(), 0.0, 2.0, 2)?;
    assert!((next.output_delay_s + (-1.0_f64).exp() - 1.0).abs() < 1e-14);
    Ok(())
}

#[test]
fn colored_frequency_prior_predicts_through_delayed_measurements() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        config::OuPrior,
        replay::{ReferenceSource, ReplaySample, ReplayTrace},
    };
    let mut c = no_noise();
    c.duration_s = 14_400.0;
    c.warmup_s = 3600.0;
    c.receiver_period_steps = 10;
    c.rx.latency_epochs = 2;
    c.controller.mode = ControlMode::Kalman;
    c.controller.natural_period_s = 180.0;
    c.controller.kalman_measurement_floor_s = 1e-12;
    c.controller.kalman_phase_white_fm = 0.0;
    c.oscillator.flicker_tau_s = vec![50.0];
    c.oscillator.flicker_fm_per_pole = 2e-10;
    let mut samples = vec![
        ReplaySample::PhaseAndRate {
            error_s: 0.0,
            rate_error: 0.0
        };
        1441
    ];
    samples[0] = ReplaySample::Phase { error_s: 0.0 };
    c.rx.source = ReferenceSource::Replay {
        trace: ReplayTrace {
            label: "colored frequency prediction".into(),
            reference: "ideal".into(),
            epoch_label: "relative".into(),
            provenance: "synthetic stationary OU oscillator".into(),
            period_s: 10.0,
            start_s: 0.0,
            phase_sigma_s: 1e-12,
            rate_sigma: 1e-15,
            samples: samples.into(),
        },
    };
    let measure = |c: &Scenario| -> Result<f64, String> {
        let rows = run(c)?;
        Ok(summarize(
            &rows,
            c.step_s,
            c.warmup_s,
            &[10.0, 100.0],
            gpsdo_wind_tunnel::actuator::Actuator::command_bounds(&c.oscillator)?,
            c.thermal.setpoint_c,
        )?
        .phase_rms_s)
    };
    let mut free = 0.0;
    let mut colored = 0.0;
    c.controller.kalman_frequency_rw = 0.0;
    c.controller.kalman_ou_modes = vec![OuPrior {
        correlation_s: 50.0,
        sigma: 2e-10,
    }];
    for seed in [42, 43, 44] {
        c.seed = seed;
        c.controller.mode = ControlMode::FreeRunning;
        free += measure(&c)?;
        c.controller.mode = ControlMode::Kalman;
        colored += measure(&c)?;
    }
    assert!(colored < 0.01 * free, "colored {colored:e}, free {free:e}");
    assert!(colored / 3.0 < 10e-9);
    Ok(())
}

#[test]
fn colored_prior_validation_rejects_nonfinite_or_excessive_modes() {
    use gpsdo_wind_tunnel::config::OuPrior;
    let mut c = short_scenario();
    for (correlation_s, sigma) in [
        (0.0, 1e-10),
        (f64::NAN, 1e-10),
        (1.0, f64::INFINITY),
        (1.0, -1.0),
        (1.0, f64::MAX),
    ] {
        c.controller.kalman_ou_modes = vec![OuPrior {
            correlation_s,
            sigma,
        }];
        assert!(c.validate().is_err());
    }
    c.controller.kalman_ou_modes = vec![
        OuPrior {
            correlation_s: 10.0,
            sigma: 1e-10
        };
        33
    ];
    assert!(c.validate().is_err());
    c.controller.kalman_ou_modes.truncate(32);
    c.controller.kalman_initial_phase_sigma_s = 0.0;
    c.controller.kalman_initial_frequency_sigma = 0.0;
    assert!(c.validate().is_ok());
}
