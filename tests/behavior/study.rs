use super::fixtures::{no_noise, short_scenario};
use gpsdo_wind_tunnel::{
    config::{ControlMode, Scenario},
    study::{Change, Intervention, Study, apply, evaluate},
};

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
        sp3: include_bytes!("../fixtures/code-g01.sp3").as_slice(),
        clock: Some(include_bytes!("../fixtures/code-g01.clk").as_slice()),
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
