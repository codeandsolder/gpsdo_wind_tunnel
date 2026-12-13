use gpsdo_wind_tunnel::{
    config::{ControlMode, Receiver, RfStage, Scenario},
    control::Discipline,
    coupling::{Coupling, Effects, Target, Transfer},
    dac_calibration, dac_transient,
    metrics::{stability, summarize},
    plant::{ClockPlant, PlantSample},
    rx::{Fix, GnssReceiver, ReceiverEpoch, TimingReceiver, rf_budget},
    sim::{run, simulate},
    thermal_fit,
};

#[test]
fn long_rf_cascades_do_not_overflow_or_underflow_in_linear_units() {
    for gain in [-100.0, 100.0] {
        let rx = Receiver {
            stages: (0..100)
                .map(|_| RfStage {
                    gain_db: gain,
                    noise_figure_db: 0.0,
                    ..RfStage::default()
                })
                .collect(),
            ..Receiver::default()
        };
        let budget = rf_budget(&rx);
        assert!(100.0_f64.mul_add(-gain, budget.gain_db).abs() < 1e-10);
        assert!(budget.noise_figure_db.abs() < 1e-10);

        let mut rx = rx;
        rx.stages.push(RfStage {
            noise_figure_db: 10.0,
            gain_db: 0.0,
            ..RfStage::default()
        });
        let budget = rf_budget(&rx);
        let expected = if gain < 0.0 {
            10.0_f64.mul_add(9.0_f64.log10(), 10_000.0)
        } else {
            0.0
        };
        assert!((budget.noise_figure_db - expected).abs() < 1e-10);
    }
}

#[test]
fn public_receiver_constructor_rejects_unrepresentable_constellation() {
    let mut cfg = Scenario::default();
    cfg.sky.planes = u32::MAX;
    cfg.sky.satellites_per_plane = u32::MAX;
    assert!(GnssReceiver::new(&cfg).is_err());
}

fn short_scenario() -> Scenario {
    let mut cfg = Scenario {
        duration_s: 8.0,
        warmup_s: 0.0,
        ..Scenario::default()
    };
    cfg.controller.mode = ControlMode::FreeRunning;
    cfg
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
fn metric_grid_and_nonfinite_stability_are_rejected() -> Result<(), String> {
    assert!(stability(&[0.0, f64::NAN, 1.0, 2.0, 3.0], 1.0, 2).is_none());
    assert!(stability(&[f64::MAX, 0.0, f64::MAX], 1.0, 1).is_none());
    let cfg = short_scenario();
    let mut rows = run(&cfg)?;
    let summary = |rows: &[gpsdo_wind_tunnel::sim::Sample], dt| {
        summarize(rows, dt, 0.0, &[1.0], [-1.0, 1.0], 50.0)
    };
    assert!(summary(&rows, 0.0).is_err());
    rows[2].time_s += 0.25;
    assert!(summary(&rows, 1.0).is_err());
    Ok(())
}

#[test]
fn holdover_measures_elapsed_time_including_the_recovery_interval() -> Result<(), String> {
    let cfg = short_scenario();
    let mut rows = run(&cfg)?;
    for row in &mut rows {
        row.receiver_epoch = row.time_s > 0.0;
        row.fix_phase_s = None;
    }
    for i in [1, 5, 6, 8] {
        rows[i].fix_phase_s = Some(0.0);
    }
    let m = summarize(&rows, 1.0, 0.0, &[1.0], [-1.0, 1.0], 50.0)?;
    assert!((m.max_holdover_s - 4.0).abs() < 1e-12);
    assert!((m.fix_availability - 0.5).abs() < 1e-12);
    Ok(())
}

#[test]
fn measurement_csv_supports_column_reordering_and_rejects_invalid_values() -> Result<(), String> {
    let dac = dac_calibration::read_measurements(
        "unused, fractional_frequency,code,time_s\r\ntext,1e-10,4,0\r\n".as_bytes(),
    )?;
    assert_eq!(dac[0].code, 4);
    assert!((dac[0].fractional_frequency - 1e-10).abs() < 1e-20);
    assert!(
        dac_calibration::read_measurements(
            "time_s,code,fractional_frequency,code\n0,4,1e-10,5\n".as_bytes(),
        )
        .is_err()
    );
    assert!(
        dac_transient::read_measurements(b"time_s,code,phase_s\n0,1,NaN\n".as_slice()).is_err()
    );
    assert!(
        dac_transient::read_measurements(b"time_s,code,phase_s\n1,1,0\n0,1,0\n".as_slice())
            .is_err()
    );

    let rows = thermal_fit::read_measurements(
        "oven_c,time_s,ambient_c,heater_w\n,0,20,1\n30,1,20,1\n".as_bytes(),
        false,
    )?;
    assert!(rows[0].oven_c.is_none());
    assert!(rows[1].crystal_c.is_none());
    assert!(
        thermal_fit::read_measurements(
            "oven_c,time_s,ambient_c,heater_w\n30,0,inf,1\n".as_bytes(),
            false
        )
        .is_err()
    );
    assert!(
        thermal_fit::read_measurements(
            "oven_c,time_s,ambient_c,heater_w\n30,0,20\n".as_bytes(),
            false
        )
        .is_err()
    );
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
fn welch_rejects_overflow_and_trace_analysis_rejects_invalid_cadence() -> Result<(), String> {
    use gpsdo_wind_tunnel::spectrum::{Signal, WelchConfig, analyze_trace, welch};
    let values = [Some(f64::MAX); 8];
    let cfg = WelchConfig {
        step_s: 1.0,
        segment_samples: 8,
        hop_samples: 4,
    };
    let signal = |values| Signal {
        name: "phase",
        unit: "s",
        values,
    };
    let dc = welch(&[signal(&values)], cfg)?;
    assert!(
        dc.auto[0]
            .density
            .iter()
            .all(|v| v.abs() < f64::MIN_POSITIVE)
    );
    let alternating =
        std::array::from_fn::<_, 8, _>(|i| Some(if i % 2 == 0 { f64::MAX } else { -f64::MAX }));
    assert!(welch(&[signal(&alternating)], cfg).is_err());
    let mut scenario = short_scenario();
    let rows = run(&scenario)?;
    scenario.receiver_period_steps = 0;
    assert!(analyze_trace(&rows, &scenario, 8).is_err());
    Ok(())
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
fn sp3_missing_record_and_explicit_break_are_consumed_at_the_same_boundary() -> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::{ModelInput, PreciseInput, import_products};
    let header = format!(
        "{:<46}IGS20 FIT TEST\n## 2448 0.00000000 900.00000000 0 0\n%c G  cc GPS ccc cccc\n",
        "#dP2026 12 08 00 00 00.00000000"
    );
    let record =
        |x: f64, clock: f64| format!("PG01{x:14.6}{:14.6}{:14.6}{clock:14.6}", 10000.0, 20000.0);
    let input = format!(
        "{header}*  2026 12 08 00 00 00.00000000\n{}\n*  2026 12 08 00 15 00.00000000\n{}\n*  2026 12 08 00 30 00.00000000\n{:<74}E   M\n*  2026 12 08 00 45 00.00000000\n{}\nEOF\n",
        record(10000.0, 1.0),
        "PG01      0.000000      0.000000      0.000000 999999.999999",
        record(10002.0, 3.0),
        record(10003.0, 4.0),
    );
    let sky = import_products(
        PreciseInput {
            sp3: input.as_bytes(),
            clock: None,
        },
        ModelInput::Truth,
    )?;
    let track = &sky.tracks[0].truth;
    assert!(track.state(1350.0)?.is_none());
    assert!(track.state(2250.0)?.is_some());
    let duplicate = input.replace(
        "*  2026 12 08 00 45 00.00000000",
        "*  2026 12 08 00 30 00.00000000",
    );
    assert!(
        import_products(
            PreciseInput {
                sp3: duplicate.as_bytes(),
                clock: None
            },
            ModelInput::Truth
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn metrics_preserve_large_representable_rms_without_squaring_raw_values() -> Result<(), String> {
    let cfg = short_scenario();
    let mut rows = run(&cfg)?;
    for row in &mut rows {
        row.phase_s = 1e200;
        row.fractional_frequency = 1e-200;
    }
    let report = summarize(&rows, 1.0, 0.0, &[1.0], [-1.0, 1.0], 50.0)?;
    assert!((report.phase_rms_s / 1e200 - 1.0).abs() < 1e-12);
    assert!((report.frequency_rms / 1e-200 - 1.0).abs() < 1e-12);
    assert!(report.stability[0].overlapping_adev.abs() < f64::MIN_POSITIVE);
    Ok(())
}

#[test]
fn ionosphere_free_weights_survive_extreme_precision_ratios() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        config::Signal,
        signal::{ionosphere_scale, weights},
    };
    let mut signals = [
        Signal {
            cn0_offset_db: 100.0,
            ..Signal::default()
        },
        Signal {
            carrier_hz: 1_227_600_000.0,
            cn0_offset_db: -100.0,
            ..Signal::default()
        },
        Signal {
            carrier_hz: 1_176_450_000.0,
            cn0_offset_db: -100.0,
            ..Signal::default()
        },
    ];
    let dual = weights(&signals, 0b011).ok_or("missing extreme dual-band weights")?;
    let a = ionosphere_scale(signals[0].carrier_hz);
    let b = ionosphere_scale(signals[1].carrier_hz);
    assert!((dual[0] - b / (b - a)).abs() < 1e-12);
    let all = weights(&signals, 0b111).ok_or("missing extreme three-band weights")?;
    assert!((all.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(
        signals
            .iter()
            .zip(all)
            .map(|(s, w)| w * ionosphere_scale(s.carrier_hz))
            .sum::<f64>()
            .abs()
            < 1e-12
    );
    for signal in &mut signals {
        signal.code_rms_bandwidth_hz *= 1e155;
    }
    let scaled = weights(&signals, 0b111).ok_or("missing weights after common rescaling")?;
    assert!(all.iter().zip(scaled).all(|(a, b)| (a - b).abs() < 1e-12));
    Ok(())
}

#[test]
fn quantization_works_without_representable_integer_code_coordinate() {
    use gpsdo_wind_tunnel::noise::quantize;
    assert!((quantize(1e300, 1e-300) / 1e300 - 1.0).abs() < 1e-15);
    assert!((quantize(-1e300, 1e-300) / -1e300 - 1.0).abs() < 1e-15);
    assert!((quantize(1.25, 0.5) - 1.5).abs() < 1e-15);
    assert!((quantize(-1.25, 0.5) + 1.5).abs() < 1e-15);
    assert!(quantize(0.1, 0.5).abs() < f64::MIN_POSITIVE);
}

#[test]
fn allan_deviations_preserve_extreme_representable_phase_scales() -> Result<(), String> {
    for magnitude in [1e-200, 1e200] {
        let v = stability(&[0.0, magnitude, 0.0, magnitude, 0.0], 1.0, 1)
            .ok_or("missing stability metrics")?;
        assert!((v.overlapping_adev / magnitude - 2.0_f64.sqrt()).abs() < 1e-14);
        assert!(
            (v.modified_adev.ok_or("missing MDEV")? / magnitude - 2.0_f64.sqrt()).abs() < 1e-14
        );
        assert!(
            (v.tdev_s.ok_or("missing TDEV")? / magnitude - (2.0_f64 / 3.0).sqrt()).abs() < 1e-14
        );
    }
    Ok(())
}

#[test]
fn thermal_noise_survives_extreme_but_representable_ratios() {
    use gpsdo_wind_tunnel::{config::Signal, orbit::C, signal::thermal_noise};
    let signal = Signal {
        dll_bandwidth_hz: 1e-200,
        pll_bandwidth_hz: 1e-200,
        code_rms_bandwidth_hz: 1e-200,
        coherent_integration_s: 1e200,
        ..Signal::default()
    };
    let noise = thermal_noise(&signal, 2000.0);
    // B/CN0 = 1e-400, but sqrt(B/CN0)/B_rms = 1.
    assert!((noise.code_sigma_m / (C / std::f64::consts::TAU) - 1.0).abs() < 1e-12);
    let expected = C / signal.carrier_hz / std::f64::consts::TAU * 1e-200;
    assert!((noise.carrier_sigma_m / expected - 1.0).abs() < 1e-12);
}

#[test]
fn multipath_variogram_rejects_invalid_coordinates() -> Result<(), String> {
    use gpsdo_wind_tunnel::{config::Signal, multipath::Model};
    let resolved = Model::default().resolve(&[Signal::default()])?;
    assert!(resolved.code_variogram(0, 1, 1.0, 1.0).is_err());
    assert!(resolved.code_variogram(0, 0, -1.0, 1.0).is_err());
    assert!(resolved.code_variogram(0, 0, 1.0, 0.0).is_err());
    assert!(resolved.code_variogram(0, 0, 1.0, 1.0)?[0] > 0.0);
    Ok(())
}

#[test]
fn receiver_errors_are_distinct_from_outages_and_cannot_be_hidden_by_latency() -> Result<(), String>
{
    let mut cfg = short_scenario();
    cfg.rx.latency_epochs = 4;
    cfg.rx.acquisition_s = 0.0;
    cfg.sky.zenith_cn0_dbhz = 100.0;
    let mut receiver = GnssReceiver::new(&cfg)?;
    let epoch = ReceiverEpoch {
        phase_s: 0.0,
        fractional_frequency: 0.0,
        temperature_c: cfg.thermal.ambient_c,
        extra_delay_s: 0.0,
        sample: 1,
        time_s: 1.0,
        dt: 1.0,
        outage: true,
    };
    assert!(
        receiver
            .observe(ReceiverEpoch {
                dt: f64::NAN,
                ..epoch
            })
            .is_err()
    );
    assert!(receiver.observe(epoch)?.is_none());
    assert!(receiver.observe(epoch).is_err());
    assert!(
        receiver
            .observe(ReceiverEpoch {
                time_s: 3.0,
                sample: 3,
                ..epoch
            })
            .is_err()
    );
    assert!(
        receiver
            .observe(ReceiverEpoch {
                time_s: 2.0,
                sample: 2,
                outage: false,
                phase_s: f64::MAX,
                ..epoch
            })
            .is_err()
    );
    Ok(())
}

#[test]
fn receiver_solver_distinguishes_invalid_observation_from_rank_deficiency() -> Result<(), String> {
    use gpsdo_wind_tunnel::rx::{Observation, solve};
    let mut observation = Observation {
        sat_id: 1,
        elevation_deg: 45.0,
        cn0_dbhz: 45.0,
        line_of_sight: [0.0, 0.0, 1.0],
        code_residual_m: 1.0,
        carrier_residual_m: 0.0,
        range_rate_residual_mps: None,
        code_sigma_m: 1.0,
        rate_sigma_mps: 1.0,
        ionosphere_mapping: 0.0,
        troposphere_mapping: 0.0,
        signal_mask: 1,
    };
    assert!(solve(&[observation], true, false, [0.0; 2])?.is_none());
    assert!(solve(&[observation], false, false, [0.0; 2])?.is_some());
    observation.code_sigma_m = 0.0;
    assert!(solve(&[observation], true, false, [0.0; 2]).is_err());
    assert!(solve(&[], false, false, [0.0, f64::NAN]).is_err());
    Ok(())
}

#[test]
fn fixed_ou_transitions_preserve_state_and_do_not_draw_disabled_noise() {
    use gpsdo_wind_tunnel::noise::{IntegratedOu, IntegratedOuStep, Ou, OuStep};
    let step = OuStep::new(1.0, 2.0);
    let mut ou = Ou::default();
    let mut draws = 0;
    let first = ou.advance(2.0, step, || {
        draws += 1;
        0.5
    });
    assert!((first - 1.0).abs() < 1e-14);
    let next = ou.advance(0.0, step, || {
        draws += 1;
        100.0
    });
    assert!((next - (-0.5_f64).exp()).abs() < 1e-14);
    assert_eq!(draws, 1);

    let step = IntegratedOuStep::new(1.0, 2.0);
    let mut ou = IntegratedOu::default();
    let mut initialized = 0;
    let mut draw = |index| {
        if index == 0 {
            initialized += 1;
        }
        1.0
    };
    let _ = ou.advance(1.0, step, &mut draw);
    let _ = ou.advance(1.0, step, &mut draw);
    assert_eq!(initialized, 1);
    let mut zero = IntegratedOu::default();
    let value = zero.advance(0.0, step, |_| panic!("disabled noise must not sample"));
    assert!(value.endpoint.abs() < f64::MIN_POSITIVE);
    assert!(value.mean.abs() < f64::MIN_POSITIVE);
}

#[test]
fn integrated_ou_preserves_representable_innovations_when_variance_underflows() {
    use gpsdo_wind_tunnel::noise::{IntegratedOu, IntegratedOuStep, Ou, OuStep};
    let mut ou = Ou::default();
    let step = OuStep::new(1e-200, 1e200);
    let _ = ou.advance(1.0, step, || 0.0);
    let innovation = ou.advance(1.0, step, || 1.0);
    assert!((innovation / 1e-200 - 2.0_f64.sqrt()).abs() < 1e-14);

    let mut ou = IntegratedOu::default();
    let slow = IntegratedOuStep::new(1e-200, 1e200);
    let x = ou.advance(1.0, slow, |index| if index == 2 { 1.0 } else { 0.0 });
    assert!((x.mean / 1e-200 - (1.0_f64 / 6.0).sqrt()).abs() < 1e-14);
    let fast = IntegratedOuStep::new(1e200, 1e-200);
    let mut ou = IntegratedOu::default();
    let x = ou.advance(1.0, fast, |index| if index == 2 { 1.0 } else { 0.0 });
    assert!((x.mean / 1e-200 - 2.0_f64.sqrt()).abs() < 1e-14);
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
fn welch_normalizes_before_squaring_and_keeps_transfer_below_psd_range() -> Result<(), String> {
    use gpsdo_wind_tunnel::spectrum::{Signal, WelchConfig, welch};
    let n = 64;
    let cfg = WelchConfig {
        step_s: 1.0,
        segment_samples: n,
        hop_samples: n,
    };
    for amplitude in [1e-200, 1e150] {
        let x: Vec<_> = (0..128)
            .map(|i| Some(amplitude * (std::f64::consts::TAU * f64::from(i) / 8.0).cos()))
            .collect();
        let y: Vec<_> = x.iter().map(|v| v.map(|v| 3.0 * v)).collect();
        let spectrum = welch(
            &[
                Signal {
                    name: "x",
                    unit: "V",
                    values: &x,
                },
                Signal {
                    name: "y",
                    unit: "V",
                    values: &y,
                },
            ],
            cfg,
        )?;
        let bin = 8;
        assert!((spectrum.cross[0].coherence[bin].ok_or("missing coherence")? - 1.0).abs() < 1e-12);
        assert!(
            (spectrum.cross[0].transfer_real[bin].ok_or("missing transfer")? - 3.0).abs() < 1e-12
        );
        if amplitude > 1.0 {
            let power = spectrum.auto[0].density.iter().sum::<f64>() * spectrum.resolution_hz;
            assert!(((power / amplitude) / amplitude - 0.5).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn welch_treats_nonfinite_samples_as_errors_not_missing_windows() {
    use gpsdo_wind_tunnel::spectrum::{Signal, WelchConfig, welch};
    let mut x = [Some(0.0); 16];
    x[1] = Some(f64::INFINITY);
    let signal = Signal {
        name: "x",
        unit: "V",
        values: &x,
    };
    assert!(
        welch(
            &[signal],
            WelchConfig {
                step_s: 1.0,
                segment_samples: 8,
                hop_samples: 8
            }
        )
        .is_err()
    );
}

#[test]
fn thermal_noise_matches_tracking_bandwidth_and_integration_equations() {
    use gpsdo_wind_tunnel::{config::Signal, orbit::C, signal::thermal_noise};
    use std::f64::consts::TAU;
    for (carrier, bandwidth, dll, pll, integration) in [
        (1_575_420_000.0, 1e6, 0.1, 5.0, 0.02),
        (1_176_450_000.0, 3e6, 1.5, 0.3, 0.001),
        (1_227_600_000.0, 2e6, 10.0, 20.0, 0.1),
    ] {
        let signal = Signal {
            carrier_hz: carrier,
            code_rms_bandwidth_hz: bandwidth,
            dll_bandwidth_hz: dll,
            pll_bandwidth_hz: pll,
            coherent_integration_s: integration,
            ..Signal::default()
        };
        for dbhz in [-100.0, 0.0, 20.0, 35.0, 50.0, 100.0, 1000.0] {
            let cn0 = 10_f64.powf(dbhz / 10.0);
            let expected_code = C / (TAU * bandwidth) * (dll / cn0).sqrt();
            let expected_carrier =
                C / carrier / TAU * ((pll / cn0) * (1.0 + 1.0 / (2.0 * integration * cn0))).sqrt();
            let noise = thermal_noise(&signal, dbhz);
            assert!((noise.code_sigma_m / expected_code - 1.0).abs() < 1e-14);
            assert!((noise.carrier_sigma_m / expected_carrier - 1.0).abs() < 1e-14);
        }
    }
}

#[test]
fn typed_replay_payloads_accept_arbitrary_field_order_and_reject_wrong_fields() -> Result<(), String>
{
    use gpsdo_wind_tunnel::replay::{ReferenceSource, ReplaySample};
    let json = r#"{"trace":{"label":"test","reference":"test","epoch_label":"epoch","provenance":"generated","period_s":1.0,"start_s":0.0,"phase_sigma_s":1e-9,"rate_sigma":1e-11,"samples":[{"kind":"missing"},{"error_s":1e-9,"kind":"phase"},{"rate_error":1e-12,"error_s":2e-9,"kind":"phase_and_rate"}]},"kind":"replay"}"#;
    let source: ReferenceSource = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let ReferenceSource::Replay { trace } = &source else {
        return Err("wrong source type".into());
    };
    trace.validate(1.0)?;
    assert_eq!(trace.samples.len(), 3);
    assert!(matches!(trace.samples[0], ReplaySample::Missing));
    assert!(
        matches!(trace.samples[1], ReplaySample::Phase { error_s } if (error_s-1e-9).abs()<1e-24)
    );
    assert!(
        matches!(trace.samples[2], ReplaySample::PhaseAndRate { error_s, rate_error } if (error_s-2e-9).abs()<1e-24 && (rate_error-1e-12).abs()<1e-27)
    );
    let encoded = serde_json::to_value(source).map_err(|e| e.to_string())?;
    let expected: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    assert_eq!(encoded, expected);
    for invalid in [
        r#"{"kind":"missing","error_s":null}"#,
        r#"{"kind":"missing","error_s":1}"#,
        r#"{"kind":"phase"}"#,
        r#"{"kind":"phase","error_s":1,"rate_error":1}"#,
        r#"{"kind":"phase_and_rate","error_s":1}"#,
        r#"{"kind":"phase","error_s":1,"error_s":2}"#,
        r#"{"kind":"phase","error_s":1,"extra":2}"#,
    ] {
        assert!(serde_json::from_str::<ReplaySample>(invalid).is_err());
    }
    for invalid in [
        r#"{"kind":"replay"}"#,
        r#"{"kind":"model","trace":null}"#,
        r#"{"kind":"model","extra":1}"#,
    ] {
        assert!(serde_json::from_str::<ReferenceSource>(invalid).is_err());
    }
    Ok(())
}

#[test]
fn typed_ephemeris_models_require_variant_specific_payloads() -> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::ModelTrack;
    let json = r#"{"track":{"orbit":[],"clock":[],"max_orbit_gap_s":300.0,"max_clock_gap_s":30.0,"apply_relativistic_correction":true},"kind":"precise"}"#;
    let model: ModelTrack = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let ModelTrack::Precise { track } = &model else {
        return Err("wrong model type".into());
    };
    assert!(track.apply_relativistic_correction);
    let encoded = serde_json::to_value(model).map_err(|e| e.to_string())?;
    let expected: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    assert_eq!(encoded, expected);
    for invalid in [
        r#"{"kind":"truth","track":null}"#,
        r#"{"kind":"truth","messages":[]}"#,
        r#"{"kind":"precise"}"#,
        r#"{"kind":"broadcast"}"#,
        r#"{"kind":"broadcast","messages":[],"track":null}"#,
        r#"{"kind":"truth","extra":1}"#,
    ] {
        assert!(serde_json::from_str::<ModelTrack>(invalid).is_err());
    }
    Ok(())
}

#[test]
fn study_edits_preserve_unmodified_recorded_arrays_and_isolate_changed_samples()
-> Result<(), String> {
    use gpsdo_wind_tunnel::{
        replay::{ReferenceSource, ReplaySample},
        study::{Change, apply},
    };
    use std::sync::Arc;
    let mut cfg = short_scenario();
    let source = serde_json::json!({
        "kind":"replay","trace":{
            "label":"test","reference":"test","epoch_label":"epoch","provenance":"generated",
            "period_s":cfg.step_s,"start_s":0.0,"phase_sigma_s":1e-9,"rate_sigma":1e-11,
            "samples":[{"kind":"phase","error_s":1e-9},{"kind":"phase_and_rate","error_s":2e-9,"rate_error":1e-12}]
        }
    });
    cfg.rx.source = serde_json::from_value(source).map_err(|e| e.to_string())?;
    let ReferenceSource::Replay { trace: original } = &cfg.rx.source else {
        return Err("missing original trace".into());
    };
    let changed = apply(
        &cfg,
        &[
            Change::Scale {
                path: "/controller/natural_period_s".into(),
                factor: 2.0,
            },
            Change::Scale {
                path: "/rx/source/trace/phase_sigma_s".into(),
                factor: 2.0,
            },
            Change::Scale {
                path: "/sky/ionosphere_sigma_m".into(),
                factor: 0.5,
            },
        ],
    )?;
    let ReferenceSource::Replay { trace } = &changed.rx.source else {
        return Err("missing changed trace".into());
    };
    assert!(
        Arc::ptr_eq(&original.samples, &trace.samples),
        "metadata and unrelated parameter edits must share immutable measurement storage"
    );
    assert!((trace.phase_sigma_s - 2e-9).abs() < 1e-24);
    let modified = apply(
        &changed,
        &[
            Change::Set {
                path: "/rx/source/trace/samples/1".into(),
                value: serde_json::json!({"kind":"phase","error_s":4e-9}),
            },
            Change::Scale {
                path: "/rx/source/trace/samples/1/error_s".into(),
                factor: 0.5,
            },
        ],
    )?;
    let ReferenceSource::Replay {
        trace: modified_trace,
    } = &modified.rx.source
    else {
        return Err("missing modified trace".into());
    };
    assert!(
        matches!(modified_trace.samples[1], ReplaySample::Phase { error_s } if (error_s-2e-9).abs()<1e-24)
    );
    assert!(
        matches!(original.samples[1], ReplaySample::PhaseAndRate { error_s, rate_error } if (error_s-2e-9).abs()<1e-24 && (rate_error-1e-12).abs()<1e-27)
    );
    assert!(
        matches!(trace.samples[0], ReplaySample::Phase { error_s } if (error_s-1e-9).abs()<1e-24)
    );
    Ok(())
}

#[test]
fn study_edits_respect_ancestor_replacement_and_pointer_order() -> Result<(), String> {
    use gpsdo_wind_tunnel::study::{Change, apply};
    let cfg = short_scenario();
    let set = |path: &str, value| Change::Set {
        path: path.into(),
        value,
    };
    let scale = |path: &str, factor| Change::Scale {
        path: path.into(),
        factor,
    };
    let modified = apply(
        &cfg,
        &[
            set(
                "/rx",
                serde_json::json!({"signals":[{"carrier_hz":1_575_420_000.0,"dll_bandwidth_hz":1.0}]}),
            ),
            scale("/rx/signals/0/dll_bandwidth_hz", 2.0),
            set("/sky/planes", serde_json::json!("intermediate")),
            set("/sky/planes", serde_json::json!(4)),
            scale("/sky/planes", 1.5),
            set("/controller/mode", serde_json::json!("free_running")),
        ],
    )?;
    assert_eq!(modified.sky.planes, 6);
    assert!((modified.rx.signals[0].dll_bandwidth_hz - 2.0).abs() < 1e-14);
    assert!(matches!(
        modified.controller.mode,
        gpsdo_wind_tunnel::config::ControlMode::FreeRunning
    ));
    assert!(
        apply(
            &cfg,
            &[
                set("/rx", serde_json::json!({"signals":[{}]})),
                scale("/rx/signals/0/dll_bandwidth_hz", 2.0),
            ]
        )
        .is_err(),
        "an absent descendant cannot be edited until deserialization supplies defaults"
    );
    for path in [
        "/rx/signals/00/carrier_hz",
        "/sky/recorded/tracks/+0",
        "/unknown",
        "/",
    ] {
        assert!(apply(&cfg, &[set(path, serde_json::json!(1))]).is_err());
    }
    Ok(())
}

#[test]
fn study_precise_product_edits_copy_only_the_changed_series() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        ephemeris::{ModelInput, ModelTrack, PreciseInput, import_products},
        study::{Change, apply},
    };
    use std::sync::Arc;
    let input = PreciseInput {
        sp3: include_bytes!("fixtures/code-g01.sp3").as_slice(),
        clock: Some(include_bytes!("fixtures/code-g01.clk").as_slice()),
    };
    let mut cfg = short_scenario();
    cfg.sky.recorded = import_products(input, ModelInput::Precise(input))?;
    let untouched = apply(
        &cfg,
        &[Change::Scale {
            path: "/sky/satellite_clock_sigma_s".into(),
            factor: 0.5,
        }],
    )?;
    assert!(Arc::ptr_eq(
        &cfg.sky.recorded.tracks,
        &untouched.sky.recorded.tracks
    ));
    let changed = apply(
        &cfg,
        &[Change::Scale {
            path: "/sky/recorded/tracks/0/truth/clock/0/clock_s".into(),
            factor: 2.0,
        }],
    )?;
    let original = &cfg.sky.recorded.tracks[0];
    let modified = &changed.sky.recorded.tracks[0];
    assert!(Arc::ptr_eq(&original.truth.orbit, &modified.truth.orbit));
    assert!(
        (modified.truth.clock[0].clock_s / original.truth.clock[0].clock_s - 2.0).abs() < 1e-14
    );
    let (
        ModelTrack::Precise {
            track: original_model,
        },
        ModelTrack::Precise {
            track: modified_model,
        },
    ) = (&original.model, &modified.model)
    else {
        return Err("missing precise model".into());
    };
    assert!(Arc::ptr_eq(&original_model.orbit, &modified_model.orbit));
    assert!(Arc::ptr_eq(&original_model.clock, &modified_model.clock));
    assert_eq!(
        original.truth.clock[0].clock_s.to_bits(),
        original_model.clock[0].clock_s.to_bits()
    );
    Ok(())
}

#[test]
fn study_parallelism_preserves_order_and_all_paired_results() -> Result<(), String> {
    use gpsdo_wind_tunnel::study::{Change, Intervention, Study, evaluate};
    let mut cfg = short_scenario();
    cfg.duration_s = 64.0;
    let interventions = [
        ("oscillator", "/oscillator/white_fm_1s"),
        ("supply", "/oscillator/supply_noise_v"),
        ("thermal", "/thermal/ambient_noise_k"),
        ("duplicate axis", "/oscillator/white_fm_1s"),
    ]
    .into_iter()
    .map(|(name, path)| Intervention {
        name: name.into(),
        changes: vec![Change::Scale {
            path: path.into(),
            factor: 0.5,
        }],
    })
    .collect();
    let mut study = Study {
        seeds: vec![47],
        max_parallel_simulations: 1,
        taus_s: vec![1.0, 4.0, 16.0],
        interventions,
        pair_interactions: true,
        grid: vec![],
        pareto_metrics: vec!["phase_rms_s".into()],
    };
    for seeds in [vec![47], vec![47, 13, 91], vec![47, 13, 91, 5, 21]] {
        study.seeds = seeds;
        study.max_parallel_simulations = 1;
        let serial = evaluate(&cfg, &study)?;
        study.max_parallel_simulations = 4;
        let parallel = evaluate(&cfg, &study)?;
        assert_eq!(serial.trials.len(), 4);
        assert_eq!(serial.interactions.len(), 5);
        assert_eq!(serial.skipped_interactions.len(), 1);
        assert_eq!(
            serde_json::to_value(serial).map_err(|e| e.to_string())?,
            serde_json::to_value(parallel).map_err(|e| e.to_string())?
        );
    }
    study.max_parallel_simulations = 0;
    assert!(evaluate(&cfg, &study).is_err());
    Ok(())
}

#[test]
fn stability_matches_direct_window_definitions_at_all_valid_lags() -> Result<(), String> {
    // Uneven phase changes, repeated extrema and sign changes exercise
    // both partial rolling windows and expiration of MTIE extrema.
    let phase = [
        0.0, 1.0, -2.0, -2.0, 3.0, 0.5, 0.0, -4.0, 2.0, 2.0, -1.0, 0.0, 4.0,
    ];
    let dt = 0.25;
    for scale in [1e-200, 1.0, 1e200] {
        let scaled = phase.map(|x| x * scale);
        for m in 1..=(phase.len() - 1) / 2 {
            let tau = f64::from(u32::try_from(m).map_err(|e| e.to_string())?) * dt;
            let diffs: Vec<f64> = phase
                .windows(2 * m + 1)
                .map(|w| (w[2 * m] - w[m]) - (w[m] - w[0]))
                .collect();
            let rms = |v: &[f64]| -> Result<f64, String> {
                let n = f64::from(u32::try_from(v.len()).map_err(|e| e.to_string())?);
                Ok((v.iter().map(|x| x * x).sum::<f64>() / n).sqrt())
            };
            let expected = rms(&diffs)? / (2.0_f64.sqrt() * tau);
            let result = stability(&scaled, dt, m).ok_or("missing stability metrics")?;
            assert!((result.overlapping_adev / scale - expected).abs() < 1e-13);
            let mtie = phase
                .windows(m + 1)
                .map(|w| {
                    w.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                        - w.iter().copied().fold(f64::INFINITY, f64::min)
                })
                .fold(0.0_f64, f64::max);
            assert!((result.mtie_s / scale - mtie).abs() < 1e-13);
            assert_eq!(result.adev_terms, diffs.len());
            if diffs.len() >= m {
                let count = f64::from(u32::try_from(m).map_err(|e| e.to_string())?);
                let means: Vec<_> = diffs
                    .windows(m)
                    .map(|w| w.iter().sum::<f64>() / count)
                    .collect();
                let modified = rms(&means)?;
                assert!(
                    (result.modified_adev.ok_or("missing MDEV")? / scale
                        - modified / (2.0_f64.sqrt() * tau))
                        .abs()
                        < 1e-13
                );
                assert!(
                    (result.tdev_s.ok_or("missing TDEV")? / scale - modified / 6.0_f64.sqrt())
                        .abs()
                        < 1e-13
                );
            } else {
                assert!(result.modified_adev.is_none() && result.tdev_s.is_none());
            }
        }
    }
    Ok(())
}

#[test]
fn welch_rescaling_preserves_power_and_cross_terms_across_changing_windows() -> Result<(), String> {
    use gpsdo_wind_tunnel::spectrum::{Signal, WelchConfig, welch};
    let n = 64;
    let mut x = Vec::new();
    let mut y = Vec::new();
    // The constant DC window has zero power. Later accepted windows
    // expand the x and y scales independently; one incomplete window
    // contains an enormous outlier and must contribute no power.
    for (a, b) in [
        (0.0, 0.0),
        (1.0, 2.0),
        (8.0, 1.0),
        (1e150, 1e150),
        (16.0, -4.0),
    ] {
        for i in 0..n {
            let tone = [1.0, 0.0, -1.0, 0.0][i % 4];
            x.push(Some(if a == 0.0 { 1e150 } else { a * tone }));
            y.push(Some(if b == 0.0 { -1e150 } else { b * tone }));
        }
    }
    x[3 * n] = None;
    let spectrum = welch(
        &[
            Signal {
                name: "x",
                unit: "V",
                values: &x,
            },
            Signal {
                name: "y",
                unit: "V",
                values: &y,
            },
        ],
        WelchConfig {
            step_s: 1.0,
            segment_samples: n,
            hop_samples: n,
        },
    )?;
    assert_eq!(spectrum.candidate_segments, 5);
    assert_eq!(spectrum.accepted_segments, 4);
    let input_power = (1.0 + 64.0 + 256.0) / 8.0;
    let output_power = (4.0 + 1.0 + 16.0) / 8.0;
    let cross_power: f64 = (2.0 + 8.0 - 64.0) / 8.0;
    let power = |values: &[f64]| values.iter().sum::<f64>() * spectrum.resolution_hz;
    assert!((power(&spectrum.auto[0].density) - input_power).abs() < 1e-12);
    assert!((power(&spectrum.auto[1].density) - output_power).abs() < 1e-12);
    assert!((power(&spectrum.cross[0].real) - cross_power).abs() < 1e-12);
    let bin = n / 4;
    let transfer = spectrum.cross[0].transfer_real[bin].ok_or("missing transfer")?;
    let coherence = spectrum.cross[0].coherence[bin].ok_or("missing coherence")?;
    assert!((transfer - cross_power / input_power).abs() < 1e-12);
    assert!((coherence - cross_power.powi(2) / (input_power * output_power)).abs() < 1e-12);
    Ok(())
}

#[test]
fn precise_clock_import_preserves_unsorted_records_and_rejects_duplicate_epochs()
-> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::{ModelInput, PreciseInput, import_products};
    let sp3 = include_str!("fixtures/code-g01.sp3");
    let clock = include_str!("fixtures/code-g01.clk");
    let read = |clock: &str| {
        import_products(
            PreciseInput {
                sp3: sp3.as_bytes(),
                clock: Some(clock.as_bytes()),
            },
            ModelInput::Truth,
        )
    };
    let reference = read(clock)?;
    let (header, records) = clock
        .split_once("END OF HEADER\n")
        .ok_or("missing CLK fixture header")?;
    let reverse = records.lines().rev().collect::<Vec<_>>().join("\n");
    let reversed = format!("{header}END OF HEADER\n{reverse}\n");
    let reordered = read(&reversed)?;
    assert_eq!(
        serde_json::to_value(reference).map_err(|e| e.to_string())?,
        serde_json::to_value(reordered).map_err(|e| e.to_string())?
    );
    let duplicate = format!(
        "{clock}{}",
        records
            .lines()
            .next()
            .ok_or("missing CLK fixture records")?
    );
    assert!(read(&duplicate).is_err());
    let invalid = clock.replacen("AS G01", "AS G00", 1);
    assert!(read(&invalid).is_err());
    Ok(())
}

#[test]
fn precise_and_navigation_imports_propagate_stream_errors() -> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::{ModelInput, PreciseInput, import_products};
    use std::io::{BufReader, Read};
    struct Interrupted<'a> {
        data: &'a [u8],
        fail: bool,
    }
    impl Read for Interrupted<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.data.is_empty() && self.fail {
                return Err(std::io::Error::other("product source failed"));
            }
            self.data.read(buf)
        }
    }
    let stream =
        |data: &'static [u8], fail| BufReader::with_capacity(11, Interrupted { data, fail });
    let orbit = include_bytes!("fixtures/code-g01.sp3");
    let clock = include_bytes!("fixtures/code-g01.clk");
    let nav = include_bytes!("fixtures/wroc-g01.nav");
    for failure in [0, 1, 2] {
        let result = import_products(
            PreciseInput {
                sp3: stream(orbit, failure == 0),
                clock: Some(stream(clock, failure == 1)),
            },
            ModelInput::Broadcast(stream(nav, failure == 2)),
        );
        assert!(matches!(result,Err(error) if error=="product source failed"));
    }
    let result = import_products(
        PreciseInput {
            sp3: stream(orbit, false),
            clock: Some(stream(clock, false)),
        },
        ModelInput::Broadcast(stream(nav, false)),
    )?;
    assert_eq!(result.tracks.len(), 1);
    assert_eq!(result.tracks[0].truth.clock.len(), 5);
    Ok(())
}

#[test]
fn precise_clock_import_preserves_shared_epochs_with_variable_spacing() -> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::{ModelInput, PreciseInput, import_products};
    use std::fmt::Write as _;
    let mut orbit = String::new();
    for line in include_str!("fixtures/code-g01.sp3").lines() {
        writeln!(orbit, "{line}").map_err(|e| e.to_string())?;
        if line.starts_with("PG01") {
            writeln!(orbit, "{}", line.replacen("PG01", "PG02", 1)).map_err(|e| e.to_string())?;
        }
    }
    let mut clock = String::new();
    for line in include_str!("fixtures/code-g01.clk").lines() {
        writeln!(clock, "{line}").map_err(|e| e.to_string())?;
        if line.starts_with("AS G01") {
            let other = line.replacen("AS G01", "AS G02", 1).replace("  ", " ");
            writeln!(clock, "{other}").map_err(|e| e.to_string())?;
        }
    }
    let import = |clock: &str| {
        import_products(
            PreciseInput {
                sp3: orbit.as_bytes(),
                clock: Some(clock.as_bytes()),
            },
            ModelInput::Truth,
        )
    };
    let sky = import(&clock)?;
    assert_eq!(sky.tracks.len(), 2);
    for track in sky.tracks.iter() {
        assert_eq!(track.truth.clock.len(), 5);
        for (i, p) in track.truth.clock.iter().enumerate() {
            assert_eq!(
                p.time_s.to_bits(),
                (5.0 * f64::from(u32::try_from(i).map_err(|e| e.to_string())?)).to_bits()
            );
        }
    }
    assert_eq!(
        serde_json::to_value(&sky.tracks[0].truth.clock).map_err(|e| e.to_string())?,
        serde_json::to_value(&sky.tracks[1].truth.clock).map_err(|e| e.to_string())?
    );
    assert!(
        import(&clock.replace("2026 11 28 00 00 10.000000", "2026 13 28 00 00 10.000000")).is_err()
    );
    // A longer seconds token is a different epoch, not a prefix hit.
    let changed = clock.replace(
        "AS G02       2026 11 28 00 00 05.000000",
        "AS G02       2026 11 28 00 00 05.0000001",
    );
    // Match the deliberately variable spacing used in the second record.
    let changed = changed
        .lines()
        .map(|line| {
            if line.starts_with("AS G02") {
                line.replace("05.000000 ", "05.0000001 ")
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let shifted = import(&changed)?;
    assert_eq!(
        shifted.tracks[0].truth.clock[1].time_s.to_bits(),
        5.0_f64.to_bits()
    );
    assert_eq!(
        shifted.tracks[1].truth.clock[1].time_s.to_bits(),
        5.000_000_1_f64.to_bits()
    );
    Ok(())
}
