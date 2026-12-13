use super::fixtures::no_noise;
use gpsdo_wind_tunnel::{
    config::Scenario,
    orbit::{Constellation, norm, site_ecef},
};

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
fn actual_broadcast_navigation_matches_precise_orbit_and_is_causal() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        ephemeris::{ModelInput, ModelTrack, PreciseInput, import_products},
        orbit::{norm, site_from_ecef, sub},
    };
    let sky = import_products(
        PreciseInput {
            sp3: include_bytes!("../fixtures/code-g01.sp3").as_slice(),
            clock: Some(include_bytes!("../fixtures/code-g01.clk").as_slice()),
        },
        ModelInput::Broadcast(include_bytes!("../fixtures/wroc-g01.nav").as_slice()),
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
fn precise_clock_import_preserves_unsorted_records_and_rejects_duplicate_epochs()
-> Result<(), String> {
    use gpsdo_wind_tunnel::ephemeris::{ModelInput, PreciseInput, import_products};
    let sp3 = include_str!("../fixtures/code-g01.sp3");
    let clock = include_str!("../fixtures/code-g01.clk");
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
    let orbit = include_bytes!("../fixtures/code-g01.sp3");
    let clock = include_bytes!("../fixtures/code-g01.clk");
    let nav = include_bytes!("../fixtures/wroc-g01.nav");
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
    for line in include_str!("../fixtures/code-g01.sp3").lines() {
        writeln!(orbit, "{line}").map_err(|e| e.to_string())?;
        if line.starts_with("PG01") {
            writeln!(orbit, "{}", line.replacen("PG01", "PG02", 1)).map_err(|e| e.to_string())?;
        }
    }
    let mut clock = String::new();
    for line in include_str!("../fixtures/code-g01.clk").lines() {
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
    let changed = clock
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
