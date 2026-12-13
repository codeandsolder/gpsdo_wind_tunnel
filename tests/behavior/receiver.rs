use super::fixtures::{no_noise, short_scenario};
use gpsdo_wind_tunnel::{
    config::{ControlMode, ObservationMode, Outage, Receiver, RfStage, Scenario},
    rx::{GnssReceiver, Observation, ReceiverEpoch, TimingReceiver, rf_budget, solve},
    sim::run,
};

#[test]
fn surveyed_wls_and_position_recovery() -> Result<(), String> {
    let directions = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let obs: Vec<_> = directions
        .iter()
        .map(|&l| Observation {
            sat_id: 0,
            elevation_deg: 60.0,
            cn0_dbhz: 45.0,
            line_of_sight: l,
            code_residual_m: f64::mul_add(
                l[2],
                -4.0,
                f64::mul_add(l[1], 3.0, f64::mul_add(l[0], -2.0, 7.0)),
            ),
            carrier_residual_m: 0.0,
            range_rate_residual_mps: None,
            code_sigma_m: 1.0,
            rate_sigma_mps: 1.0,
            ionosphere_mapping: 0.0,
            troposphere_mapping: 0.0,
            signal_mask: 1,
        })
        .collect();
    let (x, _) = solve(&obs, true, false, [0.0; 2])?.ok_or("singular")?;
    for (a, b) in x.into_iter().zip([7.0, 2.0, -3.0, 4.0]) {
        assert!((a - b).abs() < 1e-12);
    }
    assert!(solve(&obs[..2], true, false, [0.0; 2])?.is_none());
    Ok(())
}

#[test]
fn friis_rejects_downstream_noise_after_lna() {
    let mut rx = Receiver {
        stages: vec![
            RfStage {
                gain_db: 20.0,
                noise_figure_db: 3.0,
                ..RfStage::default()
            },
            RfStage {
                gain_db: 0.0,
                noise_figure_db: 10.0,
                ..RfStage::default()
            },
        ],
        ..Receiver::default()
    };
    let forward = rf_budget(&rx);
    let expected = 10.0 * (10.0_f64.powf(0.3) + 0.09).log10();
    assert!((forward.noise_figure_db - expected).abs() < 1e-12);
    rx.stages.reverse();
    assert!(rf_budget(&rx).noise_figure_db > forward.noise_figure_db + 7.0);
}

#[test]
fn reference_acquisition_fails_when_oscillator_is_outside_search() -> Result<(), String> {
    let mut cfg = no_noise();
    cfg.rx.acquisition_search_hz = 1.0;
    cfg.controller.mode = ControlMode::FreeRunning;
    let rows = run(&cfg)?;
    assert!(rows.iter().all(|r| r.fix_phase_s.is_none()));
    Ok(())
}

#[test]
fn frequency_combinations_preserve_clock_cancel_first_order_iono_and_minimize_code_noise()
-> Result<(), String> {
    use gpsdo_wind_tunnel::{
        config::Signal,
        signal::{self, weights},
    };
    let signals = vec![
        Signal::default(),
        Signal {
            carrier_hz: 1_227_600_000.0,
            ..Signal::default()
        },
        Signal {
            carrier_hz: 1_176_450_000.0,
            code_rms_bandwidth_hz: 3e6,
            ..Signal::default()
        },
    ];
    let dual = weights(&signals, 0b011).ok_or("missing L1/L2 weights")?;
    let expected = signals[0].carrier_hz.powi(2)
        / signals[0]
            .carrier_hz
            .mul_add(signals[0].carrier_hz, -signals[1].carrier_hz.powi(2));
    assert!((dual[0] - expected).abs() < 1e-12);
    assert!((dual[1] - (1.0 - expected)).abs() < 1e-12);
    assert_eq!(dual[2], 0.0);
    let all = weights(&signals, 0b111).ok_or("missing three-band weights")?;
    let variance = |w: [f64; 8]| {
        signals
            .iter()
            .zip(w)
            .map(|(s, w)| (w * signal::thermal_noise(s, 45.0).code_sigma_m).powi(2))
            .sum::<f64>()
    };
    for mask in [0b011, 0b101, 0b110, 0b111] {
        let w = weights(&signals, mask).ok_or("invalid combination")?;
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(
            signals
                .iter()
                .zip(w)
                .map(|(s, w)| w * signal::ionosphere_scale(s.carrier_hz))
                .sum::<f64>()
                .abs()
                < 1e-12
        );
        assert!(variance(all) <= variance(w) * (1.0 + 1e-12));
    }
    assert!(weights(&signals, 0b001).is_none());
    assert!((signal::ionosphere_mapping(1.0, 350_000.0) - 1.0).abs() < 1e-12);
    assert!(signal::ionosphere_mapping(0.0, 350_000.0) < 3.2);
    Ok(())
}

#[test]
fn shared_atmosphere_covariance_does_not_average_down() -> Result<(), String> {
    let o = Observation {
        sat_id: 0,
        elevation_deg: 90.0,
        cn0_dbhz: 45.0,
        line_of_sight: [0.0, 0.0, 1.0],
        code_residual_m: 7.0,
        carrier_residual_m: 0.0,
        range_rate_residual_mps: Some(2.0),
        code_sigma_m: 0.01,
        rate_sigma_mps: 0.02,
        ionosphere_mapping: 1.0,
        troposphere_mapping: 1.0,
        signal_mask: 1,
    };
    let obs = vec![o; 32];
    let (x, v) = solve(&obs, false, false, [3.0, 4.0])?.ok_or("correlated fit")?;
    assert!((x[0] - 7.0).abs() < 1e-9);
    assert!((v - (25.0 + 0.01_f64.powi(2) / 32.0)).abs() < 1e-8);
    let (x, v) = solve(&obs, false, true, [0.3, 0.4])?.ok_or("correlated rate fit")?;
    assert!((x[0] - 2.0).abs() < 1e-10);
    assert!((v - (0.25 + 0.02_f64.powi(2) / 32.0)).abs() < 1e-9);
    assert!(solve(&obs, true, false, [3.0, 4.0])?.is_none());
    Ok(())
}

#[test]
fn multiband_receiver_cancels_iono_and_does_not_bridge_unlocked_carrier_arcs() -> Result<(), String>
{
    use gpsdo_wind_tunnel::{
        config::Signal,
        rx::{GnssReceiver, ReceiverEpoch, TimingReceiver},
    };
    let mut cfg = no_noise();
    cfg.sky.ionosphere_sigma_m = 10.0;
    cfg.sky.zenith_cn0_dbhz = 140.0;
    // Ideal tracking isolates first-order cancellation from thermal noise.
    cfg.rx.measurement_mode = ObservationMode::CarrierSmoothedCode;
    cfg.rx.signals[0].dll_bandwidth_hz = 10.0;
    cfg.rx.signals[0].pll_bandwidth_hz = 10.0;
    let primary = cfg.rx.signals[0].clone();
    cfg.rx.signals.push(Signal {
        carrier_hz: 1_227_600_000.0,
        ..primary.clone()
    });
    // Third band slips after each lock; the remaining two must continue
    // fixing phase, but rate must be absent whenever the mask changes.
    cfg.rx.signals.push(Signal {
        carrier_hz: 1_176_450_000.0,
        cycle_slip_rate_per_s: 100.0,
        ..primary
    });
    cfg.rx.acquisition_s = 2.0;
    cfg.validate()?;
    let mut rx = GnssReceiver::new(&cfg)?;
    let mut prior = std::collections::BTreeMap::new();
    let mut masks = std::collections::BTreeSet::new();
    let mut valid = 0;
    for i in 1_u64..200 {
        let time = f64::from(u32::try_from(i).map_err(|e| e.to_string())?);
        let phase = time.mul_add(1e-11, 2e-8);
        let fix = rx.observe(ReceiverEpoch {
            phase_s: phase,
            fractional_frequency: 1e-11,
            temperature_c: cfg.thermal.ambient_c,
            extra_delay_s: 0.0,
            sample: i,
            time_s: time,
            dt: 1.0,
            outage: false,
        })?;
        if let Some(fix) = fix {
            valid += 1;
            assert!(
                (fix.phase_s - phase).abs() < 2e-12,
                "phase {}",
                fix.phase_s - phase
            );
        }
        let mut current = std::collections::BTreeMap::new();
        for o in rx.observations() {
            masks.insert(o.signal_mask);
            assert!(o.ionosphere_mapping.abs() < 1e-12);
            if prior.get(&o.sat_id) != Some(&o.signal_mask) {
                assert!(o.range_rate_residual_mps.is_none());
            }
            current.insert(o.sat_id, o.signal_mask);
        }
        prior = current;
    }
    assert!(valid > 190);
    assert!(masks.contains(&0b011) && masks.contains(&0b111));
    cfg.rx.signals.truncate(2);
    cfg.sky.zenith_cn0_dbhz = 100.0;
    cfg.rx.signals[1].cn0_offset_db = -100.0;
    let mut rx = GnssReceiver::new(&cfg)?;
    for i in 1_u64..10 {
        assert!(
            rx.observe(ReceiverEpoch {
                phase_s: 0.0,
                fractional_frequency: 0.0,
                temperature_c: cfg.thermal.ambient_c,
                extra_delay_s: 0.0,
                sample: i,
                time_s: f64::from(u32::try_from(i).map_err(|e| e.to_string())?),
                dt: 1.0,
                outage: false
            })?
            .is_none()
        );
    }
    Ok(())
}

#[test]
#[expect(
    clippy::float_cmp,
    reason = "integer-second replay grid has exact missing and resumed epochs"
)]
fn empirical_replay_respects_measurement_time_cadence_missing_data_and_outages()
-> Result<(), String> {
    use gpsdo_wind_tunnel::replay::{ReferenceSource, ReplaySample, ReplayTrace};
    let mut cfg = no_noise();
    cfg.duration_s = 12.0;
    cfg.warmup_s = 0.0;
    cfg.step_s = 0.25;
    cfg.receiver_period_steps = 4;
    cfg.controller.mode = ControlMode::FreeRunning;
    cfg.oscillator.initial_fractional_frequency = 2e-8;
    cfg.rx.latency_epochs = 2;
    cfg.outages = vec![Outage {
        start_s: 5.25,
        end_s: 5.75,
    }];
    let mut samples = vec![ReplaySample::Phase { error_s: 1e-9 }];
    samples.extend((1..=12).map(|i| {
        if i == 3 {
            ReplaySample::Missing
        } else {
            ReplaySample::PhaseAndRate {
                error_s: f64::from(i) * 1e-9,
                rate_error: 3e-10,
            }
        }
    }));
    let trace = ReplayTrace {
        label: "test".into(),
        reference: "known comparison".into(),
        epoch_label: "relative".into(),
        provenance: "synthetic behavioral fixture".into(),
        period_s: 1.0,
        start_s: 0.0,
        phase_sigma_s: 2e-9,
        rate_sigma: 4e-10,
        samples: samples.into(),
    };
    trace.validate(1.0)?;
    assert!(trace.at(1.5).is_none());
    assert!(trace.at(-1.0).is_none());
    cfg.rx.source = ReferenceSource::Replay { trace };
    let rows = run(&cfg)?;
    for r in rows.iter().filter(|r| r.receiver_epoch) {
        let t = r.time_s - 2.0;
        let expected_valid = t >= 1.0 && t != 3.0 && t != 6.0;
        assert_eq!(
            r.fix_phase_s.is_some(),
            expected_valid,
            "measurement at {t}"
        );
        if expected_valid {
            assert!((r.fix_age_s.ok_or("age")? - 2.0).abs() < 1e-12);
            assert!(
                (r.fix_phase_s.ok_or("phase")? - f64::mul_add(t, 1e-9, t * 2e-8)).abs() < 1e-17
            );
            assert!((r.fix_sigma_s.ok_or("sigma")? - 2e-9).abs() < 1e-17);
            if t == 1.0 || t == 7.0 {
                assert!(r.fix_frequency.is_none());
            } else {
                assert!((r.fix_frequency.ok_or("rate")? - 2.03e-8).abs() < 1e-17);
            }
        }
    }
    assert!(gpsdo_wind_tunnel::budget::analyze(&cfg, &[1.0], 4096).is_err());
    cfg.receiver_period_steps = 2;
    assert!(run(&cfg).is_err(), "replay must not silently resample");
    Ok(())
}

#[test]
fn receiver_qr_active_dimensions_match_analytic_clock_covariance() -> Result<(), String> {
    let o = Observation {
        sat_id: 0,
        elevation_deg: 90.0,
        cn0_dbhz: 45.0,
        line_of_sight: [0.0, 0.0, 1.0],
        code_residual_m: 7.0,
        carrier_residual_m: 0.0,
        range_rate_residual_mps: Some(-2.0),
        code_sigma_m: 2.0,
        rate_sigma_mps: 0.5,
        ionosphere_mapping: 2.0,
        troposphere_mapping: 3.0,
        signal_mask: 1,
    };
    for prior in [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]] {
        let observations = [o; 4];
        for rate in [false, true] {
            let (x, var) = solve(&observations, false, rate, prior)?.ok_or("missing clock")?;
            let (expected, independent) = if rate { (-2.0, 0.0625) } else { (7.0, 1.0) };
            let variance = (2.0_f64 * prior[0]).mul_add(
                2.0 * prior[0],
                (3.0_f64 * prior[1]).mul_add(3.0 * prior[1], independent),
            );
            assert!((x[0] - expected).abs() < 1e-12);
            assert!((var - variance).abs() < 1e-11);
            assert!(x[1..].iter().all(|v| v.abs() < f64::MIN_POSITIVE));
        }
    }
    // Symmetric direction pairs decouple clock and position, with identical
    // nuisance mappings on all rows. Their prior uncertainties add to
    // the clock variance without changing the solved physical position.
    let observations: Vec<_> = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]
    .into_iter()
    .map(|los| Observation {
        line_of_sight: los,
        code_residual_m: 7.0 - gpsdo_wind_tunnel::orbit::dot(los, [2.0, -3.0, 4.0]),
        ..o
    })
    .collect();
    for prior in [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]] {
        let (x, var) =
            solve(&observations, true, false, prior)?.ok_or("missing position solution")?;
        for (actual, expected) in x.into_iter().zip([7.0, 2.0, -3.0, 4.0]) {
            assert!((actual - expected).abs() < 1e-11);
        }
        let variance = (2.0_f64 * prior[0]).mul_add(
            2.0 * prior[0],
            (3.0_f64 * prior[1]).mul_add(3.0 * prior[1], 4.0 / 6.0),
        );
        assert!((var - variance).abs() < 1e-10);
    }
    Ok(())
}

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
