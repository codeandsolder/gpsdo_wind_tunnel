use gpsdo_wind_tunnel::{
    config::{ControlMode, ObservationMode, Outage, Receiver, RfStage, Scenario},
    metrics::{stability, summarize},
    noise::{Ou, OuStep, normal},
    orbit::{Constellation, norm, site_ecef},
    response::analyze,
    rx::{Observation, rf_budget, solve},
    sim::run,
    study::{Change, Intervention, Study, apply, evaluate},
};

fn no_noise() -> Scenario {
    let mut c = Scenario {
        duration_s: 3600.0,
        warmup_s: 1800.0,
        ..Scenario::default()
    };
    c.sky.ephemeris_sigma_m = 0.0;
    c.sky.satellite_clock_sigma_s = 0.0;
    c.sky.common_clock_sigma_s = 0.0;
    c.sky.ionosphere_sigma_m = 0.0;
    c.sky.troposphere_sigma_m = 0.0;
    c.sky.multipath.zenith_scale_m = 0.0;
    c.sky.zenith_cn0_dbhz = 100.0;
    c.rx.stages.clear();
    c.rx.calibrated_delay_s = 0.0;
    c.rx.timestamp_resolution_s = 0.0;
    c.rx.timestamp_jitter_s = 0.0;
    c.rx.signals[0].cycle_slip_rate_per_s = 0.0;
    c.rx.acquisition_s = 0.0;
    c.rx.min_satellites = 1;
    c.rx.measurement_mode = ObservationMode::Code;
    c.rx.signals[0].dll_bandwidth_hz = 2.0;
    c.oscillator.white_fm_1s = 0.0;
    c.oscillator.rw_fm = 0.0;
    c.oscillator.flicker_fm_per_pole = 0.0;
    c.oscillator.aging_per_s = 0.0;
    c.oscillator.supply_noise_v = 0.0;
    c.oscillator.actuator_noise = 0.0;
    c.oscillator.actuator_step = 0.0;
    c.oscillator.linear_tempco_per_k = 0.0;
    c.oscillator.quadratic_tempco_per_k2 = 0.0;
    c.oscillator.cubic_tempco_per_k3 = 0.0;
    c.thermal.ambient_daily_amplitude_k = 0.0;
    c.thermal.ambient_noise_k = 0.0;
    c.thermal.sensor_noise_k = 0.0;
    c.thermal.sensor_resolution_k = 0.0;
    c.thermal.heater_step_w = 0.0;
    c.controller.natural_period_s = 300.0;
    c
}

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
fn orbit_radius_and_wgs84_geometry() -> Result<(), String> {
    let c = Scenario::default();
    let constellation = Constellation::new(&c.sky)?;
    for t in [0.0, 1000.0, 10000.0, 80000.0] {
        let r = norm(constellation.position(0, t).ok_or("missing orbit")?);
        assert!(r >= f64::mul_add(c.sky.orbit_radius_m, 1.0 - c.sky.eccentricity, -1e-6));
        assert!(r <= f64::mul_add(c.sky.orbit_radius_m, 1.0 + c.sky.eccentricity, 1e-6));
    }
    let (p, u) = site_ecef(&c.site);
    assert!((norm(u) - 1.0).abs() < 1e-12);
    assert!((6.35e6..6.39e6).contains(&norm(p)));
    assert!(constellation.position(u32::MAX, 0.0).is_none());
    assert!(constellation.position(0, f64::NAN).is_none());
    let mut invalid = c.sky;
    invalid.satellites_per_plane = 0;
    assert!(Constellation::new(&invalid).is_err());
    Ok(())
}

#[test]
fn allan_deviation_reference_signals() -> Result<(), String> {
    let constant: Vec<_> = (0..100).map(|i| f64::from(i) * 0.125).collect();
    let m = stability(&constant, 1.0, 4).ok_or("missing metric")?;
    assert!(m.overlapping_adev.abs() < 1e-15);
    assert!((m.mtie_s - 0.5).abs() < 1e-15);
    let drift: Vec<_> = (0..100).map(|i| 0.5 * f64::from(i).powi(2)).collect();
    for k in [1_usize, 2, 5, 10] {
        let m = stability(&drift, 1.0, k).ok_or("missing metric")?;
        assert!(
            (m.overlapping_adev
                - f64::from(u32::try_from(k).map_err(|e| e.to_string())?) / 2.0_f64.sqrt())
            .abs()
                < 1e-12
        );
        assert!((m.modified_adev.ok_or("missing mdev")? - m.overlapping_adev).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn ou_stationary_variance_and_correlation() {
    let mut ou = Ou::default();
    let step = OuStep::new(1.0, 3.0);
    let mut ss = 0.0;
    let mut cross = 0.0;
    let mut last = 0.0;
    for i in 0..100_000 {
        let x = ou.advance(2.0, step, || normal(17, 2, 0, i));
        if i > 0 {
            ss = f64::mul_add(x, x, ss);
            cross = f64::mul_add(x, last, cross);
        }
        last = x;
    }
    assert!((ss / 99999.0 - 4.0).abs() < 0.15);
    assert!((cross / ss - (-1.0_f64 / 3.0).exp()).abs() < 0.02);
}

#[test]
fn pair_interaction_and_seed_reproducibility() -> Result<(), String> {
    let mut c = no_noise();
    c.duration_s = 1000.0;
    c.warmup_s = 0.0;
    c.controller.mode = ControlMode::FreeRunning;
    c.oscillator.white_fm_1s = 1e-9;
    let study = Study {
        max_parallel_simulations: 4,
        seeds: vec![8, 9],
        taus_s: vec![1.0, 10.0],
        interventions: vec![
            Intervention {
                name: "white fm".into(),
                changes: vec![Change::Scale {
                    path: "/oscillator/white_fm_1s".into(),
                    factor: 0.0,
                }],
            },
            Intervention {
                name: "timestamp".into(),
                changes: vec![Change::Scale {
                    path: "/rx/timestamp_jitter_s".into(),
                    factor: 0.0,
                }],
            },
        ],
        pair_interactions: true,
        grid: vec![],
        pareto_metrics: vec![],
    };
    let res = evaluate(&c, &study)?;
    let base = res.baseline[0].stability[0].overlapping_adev;
    assert!((0.8e-9..1.2e-9).contains(&base));
    assert!(res.trials[0].metrics[0].stability[0].overlapping_adev < 1e-17);
    assert_eq!(res.trials[1].metrics[0].stability[0].overlapping_adev, base);
    assert!(
        res.interactions[0]
            .effects
            .iter()
            .all(|e| e.mean_improvement.abs() < 1e-14)
    );
    assert!(
        apply(
            &c,
            &[Change::Scale {
                path: "/does_not_exist".into(),
                factor: 0.5
            }]
        )
        .is_err()
    );
    Ok(())
}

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
fn recorded_ephemeris_interpolates_and_refuses_gaps() -> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::{
        ClockPoint, OrbitPoint, interpolate_clock, interpolate_orbit,
    };
    let mut points: Vec<_> = (0..12)
        .map(|i| {
            let t = f64::from(i) * 30.0;
            OrbitPoint {
                time_s: t,
                position_m: [f64::mul_add(t * t, 0.02, 26e6), 1000.0 * t, 3.0 * t],
                break_before: false,
            }
        })
        .collect();
    let t = 143.5;
    let (position, velocity) = interpolate_orbit(&points, t, 60.0)?.ok_or("missing")?;
    let clocks: Vec<_> = (0..60)
        .map(|i| {
            let time_s = f64::from(i) * 5.0;
            ClockPoint {
                time_s,
                clock_s: f64::mul_add(time_s, 1e-10, 1e-6),
                break_before: false,
            }
        })
        .collect();
    let clock = interpolate_clock(&clocks, t, 7.5)?.ok_or("missing clock")?;
    assert!(0.04f64.mul_add(-t, velocity[0]).abs() < 1e-8);
    assert!((position[0] - f64::mul_add(t * t, 0.02, 26e6)).abs() < 1e-7);
    assert!(1000.0f64.mul_add(-t, position[1]).abs() < 1e-7);
    assert!((clock - f64::mul_add(t, 1e-10, 1e-6)).abs() < 1e-18);
    points[5].break_before = true;
    assert!(interpolate_orbit(&points, t, 60.0)?.is_none());
    assert!(interpolate_orbit(&points, -1.0, 60.0)?.is_none());
    assert!(interpolate_orbit(&points, 400.0, 60.0)?.is_none());
    Ok(())
}

#[test]
fn sp3_import_handles_epoch_alignment_and_units() -> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::{ModelInput, ModelTrack, PreciseInput, import_products};
    let header = |day: i32| {
        format!(
            "{:<46}IGS20 FIT TEST\n## 2448 0.00000000 900.00000000 0 0\n%c G  cc GPS ccc cccc\n",
            format!("#dP2026 12 {day:02} 00 00 00.00000000")
        )
    };
    let record =
        |x: f64, clock: f64| format!("PG01{x:14.6}{:14.6}{:14.6}{clock:14.6}\n", 10000.0, 20000.0);
    let truth = format!(
        "{}*  2026 12 07 23 45 00.00000000\n{}*  2026 12 08 00 00 00.00000000\n{}*  2026 12 08 00 15 00.00000000\n{}EOF\n",
        header(7),
        record(10000.0, 1.0),
        record(10001.0, 2.0),
        record(10002.0, 3.0)
    );
    let model = format!(
        "{}*  2026 12 08 00 00 00.00000000\n{}*  2026 12 08 00 15 00.00000000\n{}EOF\n",
        header(8),
        record(10001.1, 2.1),
        record(10002.1, 3.1)
    );
    let sky = import_products(
        PreciseInput {
            sp3: truth.as_bytes(),
            clock: None,
        },
        ModelInput::Precise(PreciseInput {
            sp3: model.as_bytes(),
            clock: None,
        }),
    )?;
    assert_eq!(sky.tracks.len(), 1);
    let t = &sky.tracks[0];
    let ModelTrack::Precise { track } = &t.model else {
        return Err("missing model".into());
    };
    assert!((track.orbit[0].time_s - 900.0).abs() < 1e-9);
    assert!((t.truth.orbit[0].position_m[0] - 10e6).abs() < 1e-9);
    assert!((t.truth.clock[1].clock_s - 2e-6).abs() < 1e-18);
    assert!(
        import_products(
            PreciseInput {
                sp3: truth.replace(" GPS ", " UTC ").as_bytes(),
                clock: None
            },
            ModelInput::Truth
        )
        .is_err()
    );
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
fn reference_acquisition_fails_when_oscillator_is_outside_search() -> Result<(), String> {
    let mut cfg = no_noise();
    cfg.rx.acquisition_search_hz = 1.0;
    cfg.controller.mode = ControlMode::FreeRunning;
    let rows = run(&cfg)?;
    assert!(rows.iter().all(|r| r.fix_phase_s.is_none()));
    Ok(())
}

#[test]
fn integrated_frequency_noise_matches_continuous_time_allan_variance() -> Result<(), String> {
    use gpsdo_wind_tunnel::noise::{IntegratedOu, IntegratedOuStep, random_walk_interval};
    let mut ou = IntegratedOu::default();
    let mut x = 0.0;
    let mut rw = 0.0;
    let mut rw_phase = 0.0;
    let mut ou_phase = vec![0.0];
    let mut brownian_phase = vec![0.0];
    let dt = 2.0;
    let tau = 0.7;
    let step = IntegratedOuStep::new(dt, tau);
    for i in 0..100_000 {
        let z = |key| normal(314, key, 0, i);
        let sample = ou.advance(1.0, step, |i| z(i as u64));
        x = f64::mul_add(sample.mean, dt, x);
        ou_phase.push(x);
        let sample = random_walk_interval(rw, 1.0, dt, [z(3), z(4)]);
        rw = sample.endpoint;
        rw_phase = sample.mean.mul_add(dt, rw_phase);
        brownian_phase.push(rw_phase);
    }
    for m in [1_usize, 5, 20] {
        let interval = f64::from(u32::try_from(m).map_err(|e| e.to_string())?) * dt;
        let r = interval / tau;
        let expected =
            (4.0f64.mul_add((-r).exp(), 2.0f64.mul_add(r, -3.0)) - (-2.0 * r).exp()) / r.powi(2);
        let actual = stability(&ou_phase, dt, m)
            .ok_or("missing OU stability")?
            .overlapping_adev
            .powi(2);
        assert!(
            (actual / expected - 1.0).abs() < 0.05,
            "OU {interval}: {actual} vs {expected}"
        );
        let actual = stability(&brownian_phase, dt, m)
            .ok_or("missing RW stability")?
            .overlapping_adev
            .powi(2);
        assert!(
            (actual / (interval / 3.0) - 1.0).abs() < 0.05,
            "RW {interval}: {actual}"
        );
    }
    let mut long = IntegratedOu::default();
    let step = IntegratedOuStep::new(0.01, 1e12);
    for i in 0..100 {
        let s = long.advance(1.0, step, |index| match index {
            0 => 0.0,
            1 => normal(1, 1, 1, i),
            _ => normal(2, 2, 2, i),
        });
        assert!(s.mean.is_finite() && s.endpoint.is_finite());
    }
    Ok(())
}

#[test]
fn actual_broadcast_navigation_matches_precise_orbit_and_is_causal() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        ephemeris::{ModelInput, ModelTrack, PreciseInput, import_products},
        orbit::{norm, site_from_ecef, sub},
    };
    let sky = import_products(
        PreciseInput {
            sp3: include_bytes!("fixtures/code-g01.sp3").as_slice(),
            clock: Some(include_bytes!("fixtures/code-g01.clk").as_slice()),
        },
        ModelInput::Broadcast(include_bytes!("fixtures/wroc-g01.nav").as_slice()),
    )?;
    let track = sky.tracks.first().ok_or("missing G01")?;
    let ModelTrack::Broadcast { messages } = &track.model else {
        return Err("missing broadcast model".into());
    };
    assert_eq!(messages.len(), 1);
    let eph = &messages[0];
    assert!(eph.toe_s.abs() < 1e-10);
    assert!((eph.transmitted_s + 7200.0).abs() < 1e-10);
    assert!(track.model_state(0.0, -7201.0)?.is_none());
    assert!(track.model_state(7201.0, 7201.0)?.is_none());
    assert_eq!(track.truth.clock.len(), 5);
    assert!((track.truth.max_clock_gap_s - 7.5).abs() < 1e-10);
    assert!((track.truth.clock[1].clock_s - 0.118_320_110_131e-3).abs() < 1e-18);
    for t in [0.0, 5.0, 17.5, 20.0] {
        let truth = track.truth.state(t)?.ok_or("missing precise state")?;
        let brdc = track
            .model_state(t, t - 30.0)?
            .ok_or("missing broadcast state")?;
        let error = norm(sub(truth.position_m, brdc.position_m));
        assert!(error < 10.0, "orbit disagreement at {t}: {error} m");
        assert!((truth.clock_s - brdc.clock_s).abs() < 20e-9);
    }
    assert!(track.truth.state(21.0)?.is_none(), "no clock extrapolation");
    let xyz = [3_835_750.923, 1_177_250.306, 4_941_605.437];
    let site = site_from_ecef(xyz).ok_or("invalid station")?;
    let (recovered, _) = site_ecef(&site);
    assert!(norm(sub(xyz, recovered)) < 1e-6);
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
fn categorical_grid_and_pareto_are_real_simulations() -> Result<(), String> {
    use gpsdo_wind_tunnel::study::GridAxis;
    use serde_json::json;
    let mut cfg = no_noise();
    cfg.controller.mode = ControlMode::FreeRunning;
    cfg.duration_s = 1200.0;
    cfg.warmup_s = 600.0;
    let study = Study {
        max_parallel_simulations: 4,
        seeds: vec![1],
        taus_s: vec![10.0],
        interventions: vec![],
        grid: vec![
            GridAxis {
                path: "/controller/mode".into(),
                values: vec![json!("free_running"), json!("pi")],
            },
            GridAxis {
                path: "/oscillator/initial_fractional_frequency".into(),
                values: vec![json!(1e-8), json!(0.0)],
            },
        ],
        pair_interactions: true,
        pareto_metrics: vec!["phase_rms_s".into(), "frequency_rms".into()],
    };
    let result = evaluate(&cfg, &study)?;
    assert_eq!(result.trials.len(), 4);
    assert_eq!(result.skipped_interactions.len(), 6);
    assert!(result.interactions.is_empty());
    assert!(result.trials[0].metrics[0].phase_rms_s > 1e-6);
    assert!(
        result.trials[2].metrics[0].phase_rms_s < result.trials[0].metrics[0].phase_rms_s * 0.01
    );
    assert!(result.trials[1].metrics[0].phase_rms_s < 1e-18);
    assert!(
        result
            .pareto
            .iter()
            .any(|point| point.name == result.trials[1].name)
    );
    assert!(
        !result
            .pareto
            .iter()
            .any(|point| point.name == result.trials[0].name)
    );
    let mut invalid = study.clone();
    invalid.grid.push(GridAxis {
        path: "/controller".into(),
        values: vec![json!({"mode":"pi"})],
    });
    assert!(evaluate(&cfg, &invalid).is_err());
    let mut invalid = study;
    invalid.grid[1].path = "/duration_s".into();
    assert!(evaluate(&cfg, &invalid).is_err());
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

fn multipath_rinex_fixture(
    f: [f64; 2],
    observable: impl Fn(f64) -> ([f64; 2], [f64; 2]),
) -> Result<String, String> {
    use gpsdo_wind_tunnel::orbit::C;
    use std::fmt::Write as _;
    let mut rinex = String::new();
    for (data, label) in [
        (
            "     3.04           OBSERVATION DATA    G: GPS",
            "RINEX VERSION / TYPE",
        ),
        ("G    6 C1C L1C S1C C2W L2W S2W", "SYS / # / OBS TYPES"),
        (
            "  2026    11    28     0     0    0.0000000     GPS",
            "TIME OF FIRST OBS",
        ),
        ("DBHZ", "SIGNAL STRENGTH UNIT"),
        ("", "END OF HEADER"),
    ] {
        writeln!(rinex, "{data:<60}{label}").map_err(|e| e.to_string())?;
    }
    for t in [0, 1, 2, 3, 4, 5, 7, 8, 9, 10] {
        let (p, l) = observable(f64::from(t));
        let lli = if t == 3 {
            1
        } else if t == 8 {
            2
        } else {
            0
        };
        writeln!(rinex, "> 2026 11 28 00 00 {t:02}.0000000  0  1").map_err(|e| e.to_string())?;
        writeln!(
            rinex,
            "G01{:14.3}  {:14.3}{lli}7{:14.3}  {:14.3}  {:14.3}07{:14.3}  ",
            p[0],
            l[0] * f[0] / C,
            47.0,
            p[1],
            l[1] * f[1] / C,
            42.0
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(rinex)
}

#[test]
fn raw_rinex_multipath_calibration_cancels_geometry_and_refuses_cross_arc_differences()
-> Result<(), String> {
    use gpsdo_wind_tunnel::{
        calibration::{CalibrationConfig, analyze, multipath_combinations},
        signal::ionosphere_scale,
    };
    use std::io::Cursor;
    let f = [1_575_420_000.0, 1_227_600_000.0];
    let a = f.map(ionosphere_scale);
    let observable = |t: f64| {
        let geometry = t.mul_add(t, 123.456f64.mul_add(t, 20_000_000.0));
        let iono = 0.3f64.mul_add(t, 10.0);
        let code = [
            0.1f64.mul_add(t, f64::mul_add(a[0], iono, geometry) + 1.5),
            0.2f64.mul_add(-t, f64::mul_add(a[1], iono, geometry) - 0.7),
        ];
        let phase = [
            f64::mul_add(a[0], -iono, geometry) + 100.0,
            f64::mul_add(a[1], -iono, geometry) - 50.0,
        ];
        (code, phase)
    };
    let (p, l) = observable(0.0);
    let first = multipath_combinations(p, l, f);
    let (p, l) = observable(10.0);
    let last = multipath_combinations(p, l, f);
    assert!((last[0] - first[0] - 1.0).abs() < 1e-7);
    assert!((last[1] - first[1] + 2.0).abs() < 1e-7);
    let rinex = multipath_rinex_fixture(f, observable)?;
    let report = analyze(
        [Cursor::new(rinex)],
        CalibrationConfig {
            signals: ["1C".into(), "2W".into()],
            period_s: 1.0,
            lags: vec![1, 2, 3],
        },
    )?;
    assert_eq!(report.epochs, 10);
    assert_eq!(report.matched_observations, 9);
    assert_eq!(report.carrier_arcs, 4);
    assert_eq!(report.flagged_lock_losses, 1);
    assert_eq!(report.rejected_half_cycle, 1);
    assert_eq!(report.lags[0].aggregate.count, 5);
    assert_eq!(report.lags[1].aggregate.count, 2);
    assert_eq!(report.lags[2].aggregate.count, 0);
    let mean = report.lags[0]
        .aggregate
        .mean
        .ok_or("missing calibration differences")?;
    assert!((mean[0] - 0.1 / 2.0_f64.sqrt()).abs() < 0.002);
    assert!((mean[1] + 0.2 / 2.0_f64.sqrt()).abs() < 0.002);
    assert!(
        (report
            .cn0_second_minus_first_mean_db
            .ok_or("missing C/N0")?
            + 5.0)
            .abs()
            < 1e-12
    );
    assert_eq!(
        report.lags[0]
            .by_min_cn0_dbhz
            .get(&40)
            .ok_or("missing C/N0 bin")?
            .count,
        5
    );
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
fn signed_multipath_modes_reproduce_cross_band_and_carrier_covariance() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        config::Signal,
        multipath::{BandGain, Mixing, Mode, Model},
    };
    let signals = vec![
        Signal::default(),
        Signal {
            carrier_hz: 1_227_600_000.0,
            ..Signal::default()
        },
    ];
    let mix = |a, b| Mixing::Bands {
        gains: vec![
            BandGain {
                carrier_hz: signals[0].carrier_hz,
                gain: a,
            },
            BandGain {
                carrier_hz: signals[1].carrier_hz,
                gain: b,
            },
        ],
    };
    let model = Model {
        zenith_scale_m: 1.0,
        modes: vec![
            Mode {
                correlation_s: 2.0,
                code: mix(2.0, -1.0),
                carrier: mix(0.2, 0.5),
            },
            Mode {
                correlation_s: 50.0,
                code: mix(1.0, 3.0),
                carrier: mix(0.0, -0.3),
            },
        ],
    };
    let resolved = model.resolve(&signals)?;
    let mut weights = [0.0; 8];
    weights[0] = 2.0;
    weights[1] = -1.0;
    let v = resolved.combination_variance(weights, 1.0, 1.0);
    assert!((v.code_m2 - 26.0).abs() < 1e-12);
    let expected = 2.0
        * 0.3_f64.powi(2).mul_add(
            -(-0.02_f64).exp_m1(),
            0.1_f64.powi(2) * -(-0.5_f64).exp_m1(),
        );
    assert!((v.carrier_difference_m2 - expected).abs() < 1e-12);
    assert!(resolved.code_variogram(0, 1, 1.0, 1.0)?[2] < 0.0);
    assert!(resolved.code_variogram(0, 1, 1000.0, 1.0)?[2] > 0.0);
    let mut state = resolved.sampling(1.0)?.state(1);
    let mut sum = 0.0;
    let mut rate = 0.0;
    let mut previous = None;
    for i in 0..100_000 {
        let m = state.advance(gpsdo_wind_tunnel::noise::RandomEpoch::new(71, i));
        sum += 2.0f64.mul_add(m.code_m[0], -m.code_m[1]).powi(2);
        let y = 2.0f64.mul_add(m.carrier_m[0], -m.carrier_m[1]);
        if let Some(last) = previous {
            let d: f64 = y - last;
            rate = d.mul_add(d, rate);
        }
        previous = Some(y);
    }
    assert!((sum / 100_000.0 / v.code_m2 - 1.0).abs() < 0.05);
    assert!((rate / 99_999.0 / expected - 1.0).abs() < 0.05);
    let mut reversed = signals.clone();
    reversed.reverse();
    let reverse = model.resolve(&reversed)?;
    let mut state_a = resolved.sampling(1.0)?.state(1);
    let mut state_b = reverse.sampling(1.0)?.state(1);
    for i in 0..10 {
        let a = state_a.advance(gpsdo_wind_tunnel::noise::RandomEpoch::new(71, i));
        let b = state_b.advance(gpsdo_wind_tunnel::noise::RandomEpoch::new(71, i));
        assert_eq!(a.code_m[0], b.code_m[1]);
        assert_eq!(a.carrier_m[1], b.carrier_m[0]);
    }
    Ok(())
}

#[test]
fn joint_variogram_fit_recovers_signed_covariance_without_nonphysical_modes() -> Result<(), String>
{
    let taus = [0.01_f64, 5.0, 120.0];
    let covariance = [[0.01, 0.04, 0.0], [0.2, 0.05, -0.1], [0.09, 0.36, 0.18]];
    let points: Vec<_> = [
        0.1_f64, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 1000.0,
    ]
    .into_iter()
    .map(|t| {
        let mut v = [0.0; 3];
        for (&tau, m) in taus.iter().zip(covariance) {
            for (x, y) in v.iter_mut().zip(m) {
                *x = f64::mul_add(y, -(-t / tau).exp_m1(), *x);
            }
        }
        (t, v)
    })
    .collect();
    let fit = gpsdo_wind_tunnel::variogram::fit(&points, &taus)?;
    assert!(
        fit.relative_frobenius_rms_error < 1e-5,
        "{}",
        fit.relative_frobenius_rms_error
    );
    for mode in &fit.modes {
        let [a, b, c] = mode.covariance_m2;
        assert!(a >= 0.0 && b >= 0.0 && c * c <= f64::mul_add(a, b, 1e-12));
    }
    assert!(fit.modes[1].covariance_m2[2] < 0.0);
    assert!(fit.modes[2].covariance_m2[2] > 0.0);
    for ((_, expected), actual) in points.iter().zip(&fit.predicted_covariance_m2) {
        for (x, y) in expected.iter().zip(actual) {
            assert!((x - y).abs() < 2e-5);
        }
    }
    Ok(())
}

#[test]
fn residual_model_supports_frequency_subsets_and_zero_covariance_fit() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        config::Signal,
        multipath::{BandGain, Mixing, Mode, Model},
    };
    let l1 = Signal::default();
    let l5 = Signal {
        carrier_hz: 1_176_450_000.0,
        ..l1.clone()
    };
    let model = Model {
        zenith_scale_m: 0.1,
        modes: vec![Mode {
            correlation_s: 100.0,
            code: Mixing::Bands {
                gains: vec![
                    BandGain {
                        carrier_hz: l1.carrier_hz,
                        gain: 2.0,
                    },
                    BandGain {
                        carrier_hz: l5.carrier_hz,
                        gain: -3.0,
                    },
                ],
            },
            carrier: Mixing::All { gain: 0.0 },
        }],
    };
    let single = model.resolve(std::slice::from_ref(&l1))?;
    let dual = model.resolve(&[l1, l5])?;
    let mut single_state = single.sampling(1.0)?.state(1);
    let mut dual_state = dual.sampling(1.0)?.state(1);
    for i in 0..50 {
        let a = single_state.advance(gpsdo_wind_tunnel::noise::RandomEpoch::new(1, i));
        let b = dual_state.advance(gpsdo_wind_tunnel::noise::RandomEpoch::new(1, i));
        assert_eq!(a.code_m[0], b.code_m[0]);
    }
    let fit = gpsdo_wind_tunnel::variogram::fit(
        &[(1.0, [0.0; 3]), (10.0, [0.0; 3]), (100.0, [0.0; 3])],
        &[0.1, 10.0],
    )?;
    assert!(fit.converged && fit.relative_frobenius_rms_error == 0.0);
    for mode in &fit.modes {
        assert_eq!(mode.covariance_m2, [0.0; 3]);
    }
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
fn integer_intervention_rejects_rounded_source() -> Result<(), String> {
    let mut c = Scenario {
        seed: (1_u64 << 53) + 1,
        ..Scenario::default()
    };
    let changes = [Change::Scale {
        path: "/seed".into(),
        factor: 1.0,
    }];
    assert!(apply(&c, &changes).is_err());
    c.seed = 1_u64 << 53;
    assert_eq!(apply(&c, &changes)?.seed, c.seed);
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
fn variogram_rejects_non_psd_covariance_at_small_absolute_scales() {
    let points = [
        (1.0, [1e-100, 1e-100, 2e-100]),
        (2.0, [1e-100, 1e-100, 2e-100]),
        (3.0, [1e-100, 1e-100, 2e-100]),
    ];
    assert!(gpsdo_wind_tunnel::variogram::fit(&points, &[1.0]).is_err());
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
fn study_seed_override_matches_independent_configured_runs() -> Result<(), String> {
    use gpsdo_wind_tunnel::metrics::simulate_metrics;
    let mut cfg = Scenario {
        duration_s: 128.0,
        warmup_s: 8.0,
        ..Scenario::default()
    };
    cfg.rx.timestamp_jitter_s = 1e-9;
    let study = Study {
        max_parallel_simulations: 4,
        seeds: vec![13, 27, 44],
        taus_s: vec![1.0, 4.0, 16.0],
        interventions: vec![],
        pair_interactions: false,
        grid: vec![],
        pareto_metrics: vec![],
    };
    let report = evaluate(&cfg, &study)?;
    for (&seed, actual) in study.seeds.iter().zip(&report.baseline) {
        cfg.seed = seed;
        let expected = simulate_metrics(&cfg, &study.taus_s)?;
        assert_eq!(
            serde_json::to_value(actual).map_err(|e| e.to_string())?,
            serde_json::to_value(expected).map_err(|e| e.to_string())?
        );
    }
    assert_ne!(
        report.baseline[0].phase_rms_s.to_bits(),
        report.baseline[1].phase_rms_s.to_bits()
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
fn synthetic_receive_position_satisfies_kepler_and_light_time() -> Result<(), String> {
    use gpsdo_wind_tunnel::orbit::{C, sub};
    use std::f64::consts::TAU;
    let mut cfg = no_noise();
    cfg.sky.planes = 1;
    cfg.sky.satellites_per_plane = 1;
    cfg.sky.inclination_deg = 0.0;
    cfg.sky.orbit_phase_deg = 27.0;
    let radius = cfg.sky.orbit_radius_m;
    let mean_motion = (3.986_004_418e14 / radius).sqrt() / radius;
    let receiver = site_ecef(&cfg.site).0;
    for e in [0.0, 0.01, 0.199] {
        cfg.sky.eccentricity = e;
        let orbit = Constellation::new(&cfg.sky)?;
        for time in [-1000.0, 0.0, 2345.0, 86400.0] {
            let position = orbit
                .received_position(0, time, receiver)
                .ok_or("missing reception position")?;
            let delay = norm(sub(position, receiver)) / C;
            let (s, c) = (7.292_115_146_7e-5 * time).sin_cos();
            let x = c.mul_add(position[0], -s * position[1]);
            let y = s.mul_add(position[0], c * position[1]);
            let anomaly = (y / (radius * e.mul_add(-e, 1.0).sqrt())).atan2(x / radius + e);
            let expected = mean_motion.mul_add(time - delay, 27.0_f64.to_radians());
            let actual = e.mul_add(-anomaly.sin(), anomaly);
            let delta = (actual - expected + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
            assert!(delta.abs() < 1e-12);
            assert!((norm(position) / radius - e.mul_add(-anomaly.cos(), 1.0)).abs() < 1e-14);
        }
    }
    Ok(())
}

#[test]
fn prepared_random_stream_preserves_frozen_seed_channel_source_samples() {
    use gpsdo_wind_tunnel::noise::{ChannelKey, RandomEpoch, uniform};
    // Values captured from the pre-preparation stateless stream mapping.
    // Uniform values are exact; Gaussian transcendental rounding may vary.
    let cases = [
        (
            0_u64,
            0,
            0,
            0,
            0x3fed_191f_18a9_b79b,
            -0.372_462_638_049_697,
        ),
        (
            71_u64,
            14,
            1,
            100,
            0x3fee_df71_ad01_17e3,
            -0.266_588_421_266_908_1,
        ),
        (
            99_u64,
            15,
            (1_u64 << 32) + 7,
            u64::MAX,
            0x3fe8_b932_15c8_db93,
            0.610_587_611_729_886,
        ),
        (
            u64::MAX,
            17,
            0xfedc_ba98_7654_3210,
            1_234_567,
            0x3fe2_326f_f227_0395,
            1.044_412_992_104_024,
        ),
    ];
    for (seed, source, channel, sample, bits, gaussian) in cases {
        let stream = RandomEpoch::new(seed, sample).stream(ChannelKey::new(channel));
        assert_eq!(stream.uniform(source).to_bits(), bits);
        assert_eq!(uniform(seed, source, channel, sample).to_bits(), bits);
        assert!((stream.normal(source) - gaussian).abs() < 1e-14);
    }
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
fn prepared_precise_sampler_interpolates_irregular_arcs_and_preserves_gaps() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        ephemeris::{ClockPoint, OrbitPoint, ProductTrack},
        orbit::{C, dot, sub},
    };
    let position = |t: f64| {
        [
            0.02_f64.mul_add(t * t, 26e6),
            1000.0 * t,
            0.0001_f64.mul_add(t.powi(3), 3.0 * t),
        ]
    };
    let velocity = |t: f64| [0.04 * t, 1000.0, 0.0003_f64.mul_add(t * t, 3.0)];
    let times = [
        0.0, 30.0, 71.0, 100.0, 132.0, 165.0, 203.0, 235.0, 269.0, 300.0, 330.0, 363.0, 396.0,
        432.0, 465.0, 500.0,
    ];
    let track = ProductTrack {
        orbit: times
            .iter()
            .enumerate()
            .map(|(i, &t)| OrbitPoint {
                time_s: t,
                position_m: position(t),
                break_before: i == 8,
            })
            .collect::<Vec<_>>()
            .into(),
        clock: times
            .iter()
            .map(|&t| ClockPoint {
                time_s: t,
                clock_s: 1e-10_f64.mul_add(t, 1e-6),
                break_before: false,
            })
            .collect::<Vec<_>>()
            .into(),
        max_orbit_gap_s: 60.0,
        max_clock_gap_s: 60.0,
        apply_relativistic_correction: true,
    };
    let mut sampler = track.sampler();
    for t in [
        0.0, 20.0, 20.01, 20.02, 33.0, 99.0, 231.0, 235.0, 269.0, 300.5, 499.0, 500.0, 35.0,
    ] {
        let state = sampler.state(t)?.ok_or("missing continuous state")?;
        assert!(norm(sub(state.position_m, position(t))) < 1e-6);
        let expected_clock =
            1e-10_f64.mul_add(t, 1e-6) - 2.0 * dot(position(t), velocity(t)) / C.powi(2);
        assert!((state.clock_s - expected_clock).abs() < 1e-15);
    }
    for t in [-1.0, 250.0, 268.99, 501.0] {
        assert!(sampler.state(t)?.is_none());
    }
    assert!(sampler.state(f64::NAN).is_err());
    Ok(())
}

#[test]
fn recorded_clock_interpolation_distinguishes_invalid_values_from_missing_data()
-> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::{ClockPoint, interpolate_clock};
    let mut clocks = [
        ClockPoint {
            time_s: 0.0,
            clock_s: -1e308,
            break_before: false,
        },
        ClockPoint {
            time_s: 10.0,
            clock_s: 1e308,
            break_before: false,
        },
    ];
    let center = interpolate_clock(&clocks, 5.0, 10.0)?.ok_or("missing clock")?;
    assert!(center.abs() < 1e293);
    clocks[1].break_before = true;
    assert!(interpolate_clock(&clocks, 5.0, 10.0)?.is_none());
    clocks[1].break_before = false;
    clocks[1].clock_s = f64::INFINITY;
    assert!(interpolate_clock(&clocks, 5.0, 10.0).is_err());
    assert!(interpolate_clock(&clocks, f64::NAN, 10.0).is_err());
    Ok(())
}

#[test]
fn prepared_clock_brackets_handle_exact_boundaries_gaps_and_reversed_queries() -> Result<(), String>
{
    use gpsdo_wind_tunnel::ephemeris::{ClockPoint, OrbitPoint, ProductTrack};
    let product = ProductTrack {
        orbit: (0..5)
            .map(|i| OrbitPoint {
                time_s: f64::from(i) * 10.0,
                position_m: [26e6, f64::from(i) * 1000.0, 0.0],
                break_before: false,
            })
            .collect::<Vec<_>>()
            .into(),
        clock: (0..5)
            .map(|i| ClockPoint {
                time_s: f64::from(i) * 10.0,
                clock_s: f64::from(i) * 1e-9,
                break_before: i == 2,
            })
            .collect::<Vec<_>>()
            .into(),
        max_orbit_gap_s: 10.0,
        max_clock_gap_s: 10.0,
        apply_relativistic_correction: false,
    };
    let mut sampler = product.sampler();
    for (time, valid) in [
        (5.0, true),
        (9.99, true),
        (10.0, true),
        (10.01, false),
        (19.99, false),
        (20.0, true),
        (20.01, true),
        (30.0, true),
        (40.0, true),
        (40.01, false),
        (35.0, true),
        (15.0, false),
        (10.0, true),
        (0.0, true),
        (-0.1, false),
        (25.0, true),
    ] {
        let state = sampler.state(time)?;
        assert_eq!(state.is_some(), valid, "coverage at {time}");
        if let Some(state) = state {
            assert!(time.mul_add(-1e-10, state.clock_s).abs() < 1e-22);
        }
    }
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
fn orbit_sampler_selects_nearest_nodes_at_irregular_stencil_boundaries() -> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::{ClockPoint, OrbitPoint, ProductTrack, interpolate_orbit};
    // Deliberately non-polynomial orbit data makes a wrong stencil
    // observable, rather than allowing every stencil to fit a parabola.
    let times = [
        0.0, 7.0, 20.0, 28.0, 45.0, 63.0, 70.0, 79.0, 92.0, 108.0, 123.0, 137.0, 146.0, 161.0,
        177.0, 189.0, 202.0, 220.0, 250.0, 269.0, 280.0, 300.0,
    ];
    let track = ProductTrack {
        orbit: times
            .iter()
            .enumerate()
            .map(|(i, &t)| OrbitPoint {
                time_s: t,
                position_m: [
                    f64::sin(t).mul_add(100.0, 26e6),
                    t * 1000.0,
                    f64::cos(t) * 300.0,
                ],
                break_before: i == 17,
            })
            .collect::<Vec<_>>()
            .into(),
        clock: times
            .iter()
            .map(|&t| ClockPoint {
                time_s: t,
                clock_s: 0.0,
                break_before: false,
            })
            .collect::<Vec<_>>()
            .into(),
        max_orbit_gap_s: 40.0,
        max_clock_gap_s: 40.0,
        apply_relativistic_correction: false,
    };
    let mut sampler = track.sampler();
    let mut queries: Vec<_> = (0..=1200).map(|i| f64::from(i) * 0.25).collect();
    // Exact ties and their adjacent representable points, in both
    // directions; include gaps, exact product points and reversed jumps.
    for pair in times.windows(10) {
        let tie = pair[0].midpoint(pair[9]);
        queries.extend([tie.next_down(), tie, tie.next_up()]);
    }
    queries.extend(times);
    queries.extend([-1.0, 301.0]);
    let reversed = queries.iter().rev().copied().collect::<Vec<_>>();
    queries.extend(reversed);
    for t in queries {
        let expected = interpolate_orbit(&track.orbit, t, track.max_orbit_gap_s)?
            .map(|(p, _)| p.map(f64::to_bits));
        let actual = sampler.state(t)?.map(|p| p.position_m.map(f64::to_bits));
        assert_eq!(actual, expected, "time {t}");
    }
    Ok(())
}
