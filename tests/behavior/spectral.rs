use super::fixtures::{no_noise, short_scenario};
use gpsdo_wind_tunnel::{
    config::{ControlMode, RfStage, Scenario},
    noise::normal,
    response::analyze,
    sim::run,
};

#[test]
fn frequency_response_has_expected_low_frequency_rejection() -> Result<(), String> {
    let c = Scenario::default();
    let r = analyze(&c, 512)?;
    let first = r.points.first().ok_or("no response")?;
    let last = r.points.last().ok_or("no response")?;
    assert!(first.phase_disturbance_gain.ok_or("no gain")? < 1e-4);
    assert!(first.ambient_to_crystal_gain.ok_or("no gain")? < 1e-2);
    assert!(last.measurement_phase_to_output_gain.ok_or("no gain")? < 0.1);
    assert!(
        r.gpsdo
            .ok_or("no margin")?
            .phase_margin_deg
            .ok_or("no crossing")?
            > 0.0
    );
    Ok(())
}

#[test]
fn welch_power_and_cross_spectrum_recover_tone_and_cancellation() -> Result<(), String> {
    use gpsdo_wind_tunnel::spectrum::{Signal, WelchConfig, welch};
    use std::f64::consts::TAU;
    let segment_samples = 256_u16;
    let tone_bin = 16_u16;
    let dt = 0.25;
    let shift = 0.7;
    let input: Vec<_> = (0..4 * segment_samples)
        .map(|i| Some(2.0 * (TAU * f64::from(tone_bin * i) / f64::from(segment_samples)).cos()))
        .collect();
    let output: Vec<_> = (0..4 * segment_samples)
        .map(|i| {
            Some(6.0 * (TAU * f64::from(tone_bin * i) / f64::from(segment_samples) + shift).cos())
        })
        .collect();
    let sum: Vec<_> = input
        .iter()
        .zip(&output)
        .map(|(input, output)| input.zip(*output).map(|(a, b)| a + b))
        .collect();
    let spectrum = welch(
        &[
            Signal {
                name: "x",
                unit: "V",
                values: &input,
            },
            Signal {
                name: "y",
                unit: "V",
                values: &output,
            },
            Signal {
                name: "sum",
                unit: "V",
                values: &sum,
            },
        ],
        WelchConfig {
            step_s: dt,
            segment_samples: usize::from(segment_samples),
            hop_samples: usize::from(segment_samples) / 2,
        },
    )?;
    let energy = spectrum.auto[0].density.iter().sum::<f64>() * spectrum.resolution_hz;
    assert!((energy - 2.0).abs() < 1e-12);
    let cross = &spectrum.cross[0];
    assert!(
        3.0f64
            .mul_add(
                -shift.cos(),
                cross.transfer_real[usize::from(tone_bin)].ok_or("missing transfer")?
            )
            .abs()
            < 1e-12
    );
    assert!(
        3.0f64
            .mul_add(
                -shift.sin(),
                cross.transfer_imaginary[usize::from(tone_bin)].ok_or("missing transfer")?
            )
            .abs()
            < 1e-12
    );
    assert!(
        (cross.coherence[usize::from(tone_bin)].ok_or("missing coherence")? - 1.0).abs() < 1e-12
    );
    for j in 0..spectrum.frequencies_hz.len() {
        let predicted = 2.0f64.mul_add(
            cross.real[j],
            spectrum.auto[0].density[j] + spectrum.auto[1].density[j],
        );
        assert!((predicted - spectrum.auto[2].density[j]).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn welch_white_noise_normalization_and_missing_windows() -> Result<(), String> {
    use gpsdo_wind_tunnel::spectrum::{Signal, WelchConfig, welch};
    let n = 256;
    let mut x: Vec<_> = (0..256 * 128).map(|i| Some(normal(16, 3, 0, i))).collect();
    x[10] = None;
    let y = x.clone();
    let s = welch(
        &[
            Signal {
                name: "x",
                unit: "s",
                values: &x,
            },
            Signal {
                name: "y",
                unit: "s",
                values: &y,
            },
        ],
        WelchConfig {
            step_s: 2.0,
            segment_samples: n,
            hop_samples: n,
        },
    )?;
    assert_eq!(s.candidate_segments, 128);
    assert_eq!(s.accepted_segments, 127);
    let variance = s.auto[0].density.iter().sum::<f64>() * s.resolution_hz;
    assert!((variance - 1.0).abs() < 0.05);
    assert!(
        s.cross[0]
            .coherence
            .iter()
            .flatten()
            .all(|v| (*v - 1.0).abs() < 1e-10)
    );
    assert!(
        welch(
            &[Signal {
                name: "x",
                unit: "s",
                values: &x[..n]
            }],
            WelchConfig {
                step_s: 2.0,
                segment_samples: n,
                hop_samples: n
            }
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn analytical_noise_budget_matches_white_and_random_walk_fm() -> Result<(), String> {
    let mut cfg = no_noise();
    cfg.controller.mode = ControlMode::FreeRunning;
    cfg.oscillator.initial_fractional_frequency = 0.0;
    cfg.oscillator.white_fm_1s = 2e-10;
    cfg.oscillator.rw_fm = 1e-11;
    cfg.oscillator.flicker_fm_per_pole = 3e-11;
    cfg.oscillator.flicker_tau_s = vec![0.7];
    for cadence in [1, 5, 10] {
        cfg.receiver_period_steps = cadence;
        let tau = 10.0 * f64::from(cadence);
        let budget = gpsdo_wind_tunnel::budget::analyze(&cfg, &[tau], 4096)?;
        let b = &budget.allan[0];
        let by_name = |name: &str| {
            budget
                .sources
                .iter()
                .position(|v| v == name)
                .map(|i| b.component_adev[i])
                .ok_or("missing source")
        };
        let white = by_name("white_fm")?;
        assert!((white / (cfg.oscillator.white_fm_1s / tau.sqrt()) - 1.0).abs() < 1e-6);
        let rw = by_name("random_walk_fm")?;
        assert!((rw / (cfg.oscillator.rw_fm * (tau / 3.0).sqrt()) - 1.0).abs() < 1e-6);
        let ratio = tau / 0.7;
        let expected = cfg.oscillator.flicker_fm_per_pole
            * ((4.0f64.mul_add((-ratio).exp(), 2.0f64.mul_add(ratio, -3.0))
                - (-2.0 * ratio).exp())
                / ratio.powi(2))
            .sqrt();
        let actual = by_name("flicker_fm")?;
        assert!((actual / expected - 1.0).abs() < 1e-6);
        assert!((b.component_variance_fraction.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn analytic_budget_correlates_shared_ambient_paths() -> Result<(), String> {
    let mut cfg = no_noise();
    cfg.duration_s = 3600.0;
    cfg.warmup_s = 0.0;
    cfg.thermal.ambient_noise_k = 1.0;
    cfg.thermal.ambient_noise_correlation_s = 50.0;
    cfg.oscillator.linear_tempco_per_k = 1e-9;
    cfg.rx.stages = vec![RfStage {
        delay_tempco_s_per_k: 1e-8,
        ..RfStage::default()
    }];
    cfg.receiver_period_steps = 5;
    let tau = [100.0];
    let correlated = gpsdo_wind_tunnel::budget::analyze(&cfg, &tau, 4096)?;
    cfg.rx.stages[0].delay_tempco_s_per_k = 0.0;
    let thermal = gpsdo_wind_tunnel::budget::analyze(&cfg, &tau, 4096)?;
    cfg.rx.stages[0].delay_tempco_s_per_k = 1e-8;
    cfg.oscillator.linear_tempco_per_k = 0.0;
    let rf = gpsdo_wind_tunnel::budget::analyze(&cfg, &tau, 4096)?;
    let v = |b: &gpsdo_wind_tunnel::budget::NoiseBudget| b.allan[0].total_adev.powi(2);
    assert!((v(&correlated) - v(&thermal) - v(&rf)).abs() > 0.01 * (v(&thermal) + v(&rf)));
    Ok(())
}

#[test]
fn analytical_noise_budget_preserves_tiny_nonzero_allan_deviation() -> Result<(), String> {
    let mut cfg = no_noise();
    cfg.controller.mode = ControlMode::FreeRunning;
    cfg.oscillator.white_fm_1s = 1e-200;
    let budget = gpsdo_wind_tunnel::budget::analyze(&cfg, &[10.0], 4096)?;
    assert!((budget.allan[0].total_adev / 1e-200 - 1.0 / 10.0_f64.sqrt()).abs() < 1e-6);
    Ok(())
}

#[test]
fn very_slow_thermal_and_tracking_poles_have_correct_low_frequency_response() -> Result<(), String>
{
    let mut cfg = no_noise();
    cfg.duration_s = 1e18;
    cfg.step_s = 1e12;
    cfg.warmup_s = 0.0;
    cfg.controller.mode = ControlMode::FreeRunning;
    cfg.thermal.kp_w_per_k = 0.0;
    cfg.thermal.ki_w_per_k_s = 0.0;
    cfg.thermal.oven_tau_s = 1e28;
    cfg.thermal.crystal_tau_s = 1e28;
    cfg.rx.signals[0].dll_bandwidth_hz = 1e-28;
    let response = analyze(&cfg, 16)?;
    let point = response
        .points
        .first()
        .ok_or("missing low-frequency response")?;
    let angular = std::f64::consts::TAU * point.frequency_hz;
    let expected = 1.0 / (angular * cfg.thermal.oven_tau_s).hypot(1.0).powi(2);
    assert!(
        (point
            .ambient_to_crystal_gain
            .ok_or("missing thermal response")?
            / expected
            - 1.0)
            .abs()
            < 1e-5
    );
    let expected = 1.0 / (angular / (4.0 * cfg.rx.signals[0].dll_bandwidth_hz)).hypot(1.0);
    assert!(
        (point
            .receiver_common_tracking_gain
            .ok_or("missing tracking response")?
            / expected
            - 1.0)
            .abs()
            < 1e-5
    );
    Ok(())
}

#[test]
fn receiver_spectrum_uses_measurement_epoch_and_rejects_malformed_trace() -> Result<(), String> {
    use gpsdo_wind_tunnel::spectrum::analyze_trace;
    let mut cfg = no_noise();
    cfg.duration_s = 256.0;
    cfg.warmup_s = 8.0;
    cfg.receiver_period_steps = 2;
    cfg.rx.latency_epochs = 3;
    let mut rows = run(&cfg)?;
    // Inject a known phase residual at the delivery row, relative to the
    // earlier measurement epoch, including a nonzero core phase trend.
    for i in 0..rows.len() {
        if i >= 8 && rows[i].receiver_epoch {
            rows[i].fix_phase_s = Some(rows[i - 6].core_phase_s + 2e-9);
            rows[i].fix_age_s = Some(6.0);
        }
    }
    let report = analyze_trace(&rows, &cfg, 32)?;
    let receiver = report.receiver.ok_or("missing receiver spectrum")?;
    assert!(receiver.auto[2].density.iter().all(|v| *v < 1e-40));
    let epoch = rows
        .iter()
        .position(|r| r.time_s > 20.0 && r.receiver_epoch)
        .ok_or("missing epoch")?;
    rows[epoch].fix_age_s = Some(5.0);
    assert!(analyze_trace(&rows, &cfg, 32).is_err());
    rows[epoch].fix_age_s = None;
    rows[epoch].fix_phase_s = None;
    rows[epoch].receiver_epoch = false;
    assert!(analyze_trace(&rows, &cfg, 32).is_err());
    Ok(())
}

#[test]
fn streamed_spectra_match_materialized_trace_with_multirate_latency_and_outages()
-> Result<(), String> {
    use gpsdo_wind_tunnel::spectrum::{analyze_trace, simulate_spectra};
    let mut cfg = no_noise();
    cfg.duration_s = 256.0;
    cfg.warmup_s = 19.5;
    cfg.receiver_period_steps = 4;
    cfg.rx.latency_epochs = 3;
    cfg.oscillator.white_fm_1s = 1e-10;
    cfg.outages = vec![gpsdo_wind_tunnel::config::Outage {
        start_s: 100.0,
        end_s: 120.0,
    }];
    let rows = run(&cfg)?;
    let expected = analyze_trace(&rows, &cfg, 32)?;
    let actual = simulate_spectra(&cfg, 32)?;
    assert_eq!(actual.plant.candidate_segments, 13);
    assert_eq!(actual.plant.accepted_segments, 13);
    assert_eq!(
        serde_json::to_value(expected).map_err(|e| e.to_string())?,
        serde_json::to_value(actual).map_err(|e| e.to_string())?
    );
    Ok(())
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
