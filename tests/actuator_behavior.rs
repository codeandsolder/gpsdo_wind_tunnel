use gpsdo_wind_tunnel::{
    actuator::{Actuator, Modulation},
    config::{Oscillator, Scenario},
};

fn dac(mode: Modulation) -> Oscillator {
    Oscillator {
        actuator_range: 2.4e-9,
        actuator_step: 2.4e-10,
        actuator_gain: 1.0,
        actuator_tau_s: 2.0,
        actuator_modulation: mode,
        ..Oscillator::default()
    }
}

#[test]
fn fractional_modulator_conserves_requested_code_area_with_variable_commands_and_rails()
-> Result<(), String> {
    for (mode, bound) in [
        (
            Modulation::ErrorFeedback {
                update_period_s: 0.1,
            },
            0.50001,
        ),
        (
            Modulation::DitheredFeedback {
                update_period_s: 0.1,
            },
            1.00001,
        ),
    ] {
        let o = dac(mode);
        let mut a = Actuator::new(&o, 1, 1000.0)?;
        let mut requested_phase = 0.0;
        let mut actual_phase = 0.0;
        let dt = 0.1;
        let mut previous_endpoint = 0.0;
        for n in 0..10_000 {
            let wanted = match n % 7 {
                0 => 0.35,
                1 => -0.75,
                2 => 10.0,
                3 => -10.0,
                4 => 5.2,
                5 => -4.3,
                _ => 0.0,
            };
            let request = wanted * o.actuator_step;
            let result = a.advance(request, f64::from(n) * dt, dt)?;
            // From the differential equation, analog integrated phase plus
            // tau times endpoint change gives the exact digital code area.
            let code = o
                .actuator_tau_s
                .mul_add(result.endpoint - previous_endpoint, result.mean * dt)
                / (dt * o.actuator_step);
            assert!((code - code.round()).abs() < 1e-10, "non-DAC code {code}");
            assert!(code.abs() <= 10.0 + 1e-10);
            previous_endpoint = result.endpoint;
            requested_phase = request.mul_add(dt, requested_phase);
            actual_phase = (code.round() * o.actuator_step).mul_add(dt, actual_phase);
            assert!((requested_phase - actual_phase).abs() <= bound * o.actuator_step * dt);
        }
    }
    Ok(())
}

#[test]
fn clocked_dac_integrates_identically_across_unaligned_plant_boundaries() -> Result<(), String> {
    for mode in [
        Modulation::ErrorFeedback {
            update_period_s: 0.17,
        },
        Modulation::Stochastic {
            update_period_s: 0.17,
        },
        Modulation::DitheredFeedback {
            update_period_s: 0.17,
        },
    ] {
        let o = Oscillator {
            actuator_switch_phase_s_per_lsb: 2e-15,
            ..dac(mode)
        };
        let mut coarse = Actuator::new(&o, 123, 12.0)?;
        let mut fine = Actuator::new(&o, 123, 12.0)?;
        let cmd = 0.37 * o.actuator_step;
        let whole = coarse.advance(cmd, 0.0, 12.0)?;
        let mut area = 0.0;
        let mut activity = 0.0;
        let mut endpoint = 0.0;
        let mut switching = 0.0;
        for i in 0..400 {
            let out = fine.advance(cmd, f64::from(i) * 0.03, 0.03)?;
            area = out.mean.mul_add(0.03, area);
            activity += out.code_activity;
            switching += out.switching_phase_s;
            endpoint = out.endpoint;
        }
        assert!(whole.mean.mul_add(-12.0, area).abs() < 1e-21);
        assert!((endpoint - whole.endpoint).abs() < 1e-21);
        assert_eq!(activity, whole.code_activity);
        assert!(activity > 0.0);
        assert!(
            o.actuator_switch_phase_s_per_lsb
                .mul_add(-activity, switching)
                .abs()
                < 1e-25
        );
        assert!((switching - whole.switching_phase_s).abs() < 1e-25);
    }
    Ok(())
}

#[test]
fn analog_pole_filters_actual_alternating_codes_instead_of_averaging_them_first()
-> Result<(), String> {
    let o = dac(Modulation::ErrorFeedback {
        update_period_s: 0.25,
    });
    let mut a = Actuator::new(&o, 1, 0.5)?;
    let command = 0.5 * o.actuator_step;
    // At 0.5 code, the first two ticks are code 1 then 0.
    let first = a.advance(command, 0.0, 0.25)?;
    let second = a.advance(command, 0.25, 0.25)?;
    let decay = (-0.25 / o.actuator_tau_s).exp();
    let expected = o.actuator_step * (1.0 - decay);
    assert!((first.endpoint - expected).abs() < 1e-23);
    assert!(expected.mul_add(-decay, second.endpoint).abs() < 1e-23);
    assert_eq!(first.code_activity, 1.0);
    assert_eq!(second.code_activity, 1.0);
    let phase = (first.mean + second.mean) * 0.25;
    assert!(
        (phase
            - o.actuator_tau_s
                .mul_add(-second.endpoint, 0.25 * o.actuator_step))
        .abs()
            < 1e-23
    );
    Ok(())
}

#[test]
fn stochastic_rounding_is_unbiased_and_not_fixed_rounding() -> Result<(), String> {
    let o = dac(Modulation::Stochastic {
        update_period_s: 0.1,
    });
    let mut a = Actuator::new(&o, 123, 1000.0)?;
    let result = a.advance(0.35 * o.actuator_step, 0.0, 1000.0)?;
    let mean_code = o
        .actuator_tau_s
        .mul_add(result.endpoint, result.mean * 1000.0)
        / (1000.0 * o.actuator_step);
    assert!((mean_code - 0.35).abs() < 0.02);
    assert!(result.code_activity > 2000.0);
    Ok(())
}

#[test]
fn nonintegral_rails_never_create_fractional_dac_codes_and_bad_cadence_is_rejected()
-> Result<(), String> {
    let o = Oscillator {
        actuator_range: 2.5e-10,
        ..dac(Modulation::Nearest)
    };
    let mut a = Actuator::new(&o, 1, 10.0)?;
    let out = a.advance(1.0, 0.0, 10.0)?;
    assert!(
        o.actuator_step
            .mul_add(-(1.0 - (-10.0 / o.actuator_tau_s).exp()), out.endpoint)
            .abs()
            < 1e-23
    );
    let mut cfg = Scenario::default();
    cfg.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.0,
    };
    assert!(cfg.validate().is_err());
    cfg.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.000_001,
    };
    assert!(cfg.validate().is_err());
    cfg.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.17,
    };
    cfg.validate()?;
    Ok(())
}

#[test]
fn isolated_probe_resolves_expected_half_code_tone_and_ideal_path_is_quiet() -> Result<(), String> {
    use gpsdo_wind_tunnel::actuator_probe::{Options, characterize};
    let mut cfg = Scenario {
        oscillator: dac(Modulation::ErrorFeedback {
            update_period_s: 0.1,
        }),
        ..Scenario::default()
    };
    cfg.oscillator.actuator_tau_s = 0.1;
    let options = Options {
        command: 0.5 * cfg.oscillator.actuator_step,
        sample_period_s: 0.005,
        duration_s: 24.0,
        warmup_s: 4.0,
        segment_samples: 2048,
    };
    let measured = characterize(&cfg, options)?;
    assert!(measured.report.mean_frequency_error.abs() < 1e-20);
    assert!((measured.report.code_activity_per_s - 10.0).abs() < 1e-12);
    let peak = measured
        .report
        .strongest_spectral_peaks
        .first()
        .ok_or("missing modulation tone")?;
    assert!((peak.frequency_hz - 5.0).abs() < measured.report.resolution_hz);
    assert!(measured.report.centered_detrended_phase_rms_s > 0.0);
    cfg.oscillator.actuator_step = 0.0;
    cfg.oscillator.actuator_modulation = Modulation::Nearest;
    let ideal = characterize(&cfg, options)?;
    assert_eq!(ideal.report.centered_detrended_phase_rms_s, 0.0);
    assert!(ideal.report.strongest_spectral_peaks.is_empty());
    assert!(ideal.report.small_angle_ssb_power_dbc.is_none());
    Ok(())
}

#[test]
fn isolated_probe_supports_dac_rates_that_exceed_day_long_simulation_budget() -> Result<(), String>
{
    use gpsdo_wind_tunnel::actuator_probe::{Options, characterize};
    let mut cfg = Scenario::default();
    cfg.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.0001,
    };
    assert!(cfg.validate().is_err(), "day-long run exceeds event budget");
    let report = characterize(
        &cfg,
        Options {
            command: 0.5 * cfg.oscillator.actuator_step,
            sample_period_s: 0.00001,
            duration_s: 0.1,
            warmup_s: 0.0,
            segment_samples: 8192,
        },
    )?;
    assert_eq!(report.report.analyzed_samples, 10000);
    assert!(report.report.code_activity_per_s > 9000.0);
    Ok(())
}

#[test]
fn randomized_feedback_breaks_half_code_periodicity_without_phase_random_walk() -> Result<(), String>
{
    use gpsdo_wind_tunnel::actuator_probe::{Options, characterize};
    let mut cfg = Scenario {
        oscillator: dac(Modulation::ErrorFeedback {
            update_period_s: 0.1,
        }),
        ..Scenario::default()
    };
    let options = Options {
        command: 0.5 * cfg.oscillator.actuator_step,
        sample_period_s: 0.005,
        duration_s: 120.0,
        warmup_s: 20.0,
        segment_samples: 16384,
    };
    let shaped = characterize(&cfg, options)?;
    cfg.oscillator.actuator_modulation = Modulation::DitheredFeedback {
        update_period_s: 0.1,
    };
    let randomized = characterize(&cfg, options)?;
    cfg.oscillator.actuator_modulation = Modulation::Stochastic {
        update_period_s: 0.1,
    };
    let stochastic = characterize(&cfg, options)?;
    let peak_at = |r: &gpsdo_wind_tunnel::actuator_probe::ResultData| {
        r.spectrum
            .iter()
            .filter(|p| (p.frequency_hz - 5.0).abs() < 2.0 * r.report.resolution_hz)
            .map(|p| p.phase_psd_rad2_per_hz)
            .fold(0.0, f64::max)
    };
    assert!(peak_at(&randomized) < peak_at(&shaped) * 0.1);
    assert!(
        randomized.report.centered_detrended_phase_rms_s
            < stochastic.report.centered_detrended_phase_rms_s * 0.1
    );
    assert!(
        randomized.report.mean_frequency_error.abs() < cfg.oscillator.actuator_step * 0.1 / 100.0
    );
    Ok(())
}

#[test]
fn calibrated_fractional_feedback_preserves_frequency_area_not_just_code_area() -> Result<(), String>
{
    use gpsdo_wind_tunnel::actuator_curve::{Curve, Point};
    let o = Oscillator {
        actuator_range: 2e-9,
        actuator_step: 1e-9,
        actuator_tau_s: 0.5,
        actuator_transfer: Curve::Table {
            points: vec![
                Point {
                    code: -2,
                    fractional_frequency: -2e-9,
                },
                Point {
                    code: -1,
                    fractional_frequency: -0.8e-9,
                },
                Point {
                    code: 0,
                    fractional_frequency: 0.0,
                },
                Point {
                    code: 1,
                    fractional_frequency: 1.6e-9,
                },
                Point {
                    code: 2,
                    fractional_frequency: 2.1e-9,
                },
            ],
        },
        ..dac(Modulation::ErrorFeedback {
            update_period_s: 0.1,
        })
    };
    let mut calibrated = o.clone();
    calibrated.actuator_calibration = o.actuator_transfer.clone();
    Actuator::validate(&calibrated, 100.0)?;
    let mut raw = Actuator::new(&o, 1, 100.0)?;
    let mut corrected = Actuator::new(&calibrated, 1, 100.0)?;
    let requested = 0.5e-9;
    let a = raw.advance(requested, 0.0, 100.0)?;
    let b = corrected.advance(requested, 0.0, 100.0)?;
    let raw_area = o.actuator_tau_s.mul_add(a.endpoint, a.mean * 100.0);
    let corrected_area = o.actuator_tau_s.mul_add(b.endpoint, b.mean * 100.0);
    assert!((raw_area / 100.0 - 0.8e-9).abs() < 1e-20);
    assert!(f64::mul_add(requested, -100.0, corrected_area).abs() <= 0.8e-9f64.mul_add(0.1, 1e-20));
    // Physical nonmonotone response is allowed; inverse calibration is not.
    let mut invalid = calibrated;
    if let Curve::Table { points } = &mut invalid.actuator_calibration {
        points[3].fractional_frequency = -0.1e-9;
    }
    assert!(Actuator::validate(&invalid, 100.0).is_err());
    Ok(())
}

#[test]
fn switching_transient_retains_tail_and_signed_changes_cancel() -> Result<(), String> {
    use gpsdo_wind_tunnel::actuator_curve::SwitchingPole;
    let o = Oscillator {
        actuator_switch_signed_phase_s_per_lsb: 2e-12,
        actuator_switch_phase_s_per_lsb: 3e-12,
        actuator_switching_poles: vec![SwitchingPole {
            tau_s: 2.0,
            signed_area_s_per_lsb: 1e-11,
            absolute_area_s_per_lsb: 4e-12,
        }],
        ..dac(Modulation::Nearest)
    };
    Actuator::validate(&o, 100.0)?;
    let mut a = Actuator::new(&o, 1, 100.0)?;
    let first = a.advance(o.actuator_step, 0.0, 1.0)?;
    let decay = (-0.5_f64).exp();
    assert!((first.switching_phase_s - 14e-12f64.mul_add(1.0 - decay, 5e-12)).abs() < 1e-24);
    let next = a.advance(0.0, 1.0, 1.0)?;
    assert!(
        (next.switching_phase_s - 14e-12f64.mul_add(decay, -6e-12).mul_add(1.0 - decay, 1e-12))
            .abs()
            < 1e-24
    );
    let tail = a.advance(0.0, 2.0, 98.0)?;
    assert_eq!(tail.code_activity, 0.0);
    assert!(
        (first.switching_phase_s + next.switching_phase_s + tail.switching_phase_s - 14e-12).abs()
            < 1e-23
    );
    Ok(())
}

#[test]
fn nonlinear_calibration_command_rails_are_asymmetric_and_controller_respects_them()
-> Result<(), String> {
    use gpsdo_wind_tunnel::{
        actuator_curve::{Curve, Point},
        sim::run,
    };
    let mut c = Scenario {
        duration_s: 3600.0,
        warmup_s: 1800.0,
        ..Scenario::default()
    };
    c.oscillator.actuator_range = 2e-8;
    c.oscillator.actuator_step = 1e-9;
    c.oscillator.actuator_calibration = Curve::Table {
        points: vec![
            Point {
                code: -20,
                fractional_frequency: -5e-9,
            },
            Point {
                code: 20,
                fractional_frequency: 10e-9,
            },
        ],
    };
    c.oscillator.actuator_transfer = c.oscillator.actuator_calibration.clone();
    let bounds = Actuator::command_bounds(&c.oscillator)?;
    assert_eq!(bounds, [-5e-9, 1e-8]);
    let rows = run(&c)?;
    assert!(
        rows.iter()
            .all(|r| (bounds[0]..=bounds[1]).contains(&r.command))
    );
    Ok(())
}

#[test]
fn calibration_outside_command_range_is_rejected_before_control() {
    use gpsdo_wind_tunnel::actuator_curve::{Curve, Point};
    let o = Oscillator {
        actuator_calibration: Curve::Table {
            points: vec![
                Point {
                    code: -10,
                    fractional_frequency: 1e-8,
                },
                Point {
                    code: 10,
                    fractional_frequency: 2e-8,
                },
            ],
        },
        ..dac(Modulation::Nearest)
    };
    assert!(Actuator::validate(&o, 100.0).is_err());
}

#[test]
fn switching_tail_survives_when_integrated_fraction_rounds_to_one() -> Result<(), String> {
    use gpsdo_wind_tunnel::actuator_curve::SwitchingPole;
    let o = Oscillator {
        actuator_switching_poles: vec![SwitchingPole {
            tau_s: 1.0,
            signed_area_s_per_lsb: 1e100,
            absolute_area_s_per_lsb: 0.0,
        }],
        ..dac(Modulation::Nearest)
    };
    let mut a = Actuator::new(&o, 1, 101.0)?;
    let _ = a.advance(o.actuator_step, 0.0, 100.0)?;
    let tail = a.advance(o.actuator_step, 100.0, 1.0)?;
    let expected = 1e100 * (-100.0_f64).exp() * -(-1.0_f64).exp_m1();
    assert!((tail.switching_phase_s / expected - 1.0).abs() < 1e-14);
    Ok(())
}

#[test]
fn sparse_calibration_preserves_fractional_rounding_at_large_code_offsets() -> Result<(), String> {
    use gpsdo_wind_tunnel::actuator_curve::{Curve, Point};
    let limit = 1_i64 << 52;
    let o = Oscillator {
        actuator_range: 4_503_599_627_370_496.0,
        actuator_step: 1.0,
        actuator_tau_s: 1e-6,
        actuator_transfer: Curve::Table {
            points: vec![
                Point {
                    code: -limit,
                    fractional_frequency: -2.0,
                },
                Point {
                    code: limit - 1,
                    fractional_frequency: 0.0,
                },
                Point {
                    code: limit,
                    fractional_frequency: 1.0,
                },
            ],
        },
        ..dac(Modulation::Stochastic {
            update_period_s: 1.0,
        })
    };
    let mut o = o;
    o.actuator_calibration = o.actuator_transfer.clone();
    let mut a = Actuator::new(&o, 1, 20_000.0)?;
    let out = a.advance(0.2, 0.0, 20_000.0)?;
    assert!((out.mean - 0.2).abs() < 0.015);
    Ok(())
}

#[test]
fn nonlinear_actuator_clips_requested_command_to_public_calibrated_bounds() -> Result<(), String> {
    use gpsdo_wind_tunnel::actuator_curve::{Curve, Point};
    let o = Oscillator {
        actuator_range: 2.0,
        actuator_step: 1.0,
        actuator_tau_s: 0.001,
        actuator_transfer: Curve::Table {
            points: vec![
                Point {
                    code: -2,
                    fractional_frequency: -4.0,
                },
                Point {
                    code: 2,
                    fractional_frequency: 4.0,
                },
            ],
        },
        ..dac(Modulation::Nearest)
    };
    let mut o = o;
    o.actuator_calibration = o.actuator_transfer.clone();
    let mut actuator = Actuator::new(&o, 1, 2.0)?;
    let positive = actuator.advance(100.0, 0.0, 1.0)?;
    let negative = actuator.advance(-100.0, 1.0, 1.0)?;
    assert!((positive.endpoint - 2.0).abs() < 1e-14);
    assert!((negative.endpoint + 2.0).abs() < 1e-14);
    Ok(())
}

#[test]
fn switching_tail_survives_unrepresentable_decay_coefficient() -> Result<(), String> {
    use gpsdo_wind_tunnel::actuator_curve::SwitchingPole;
    let o = Oscillator {
        actuator_switching_poles: vec![SwitchingPole {
            tau_s: 1.0,
            signed_area_s_per_lsb: 1e300,
            absolute_area_s_per_lsb: 0.0,
        }],
        ..dac(Modulation::Nearest)
    };
    let mut a = Actuator::new(&o, 1, 1001.0)?;
    let _ = a.advance(o.actuator_step, 0.0, 1000.0)?;
    let tail = a.advance(o.actuator_step, 1000.0, 1.0)?;
    let expected = 1e300 * (-500.0_f64).exp() * (-500.0_f64).exp() * -(-1.0_f64).exp_m1();
    assert!((tail.switching_phase_s / expected - 1.0).abs() < 1e-14);
    Ok(())
}
