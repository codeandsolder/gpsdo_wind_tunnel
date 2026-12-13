use gpsdo_wind_tunnel::{
    orbit::C,
    station::{Inputs, Options, analyze, neutral_delay},
};
use std::{fmt::Write as _, io::Cursor};

fn record(data: &str, label: &str) -> String {
    format!("{data:<60}{label}\n")
}

struct StationFixture {
    sp3: String,
    clk: String,
    bias: String,
    antex: String,
    rinex: String,
    options: Options,
}
fn synthetic_observations(
    rays: &[[f64; 3]],
    range: f64,
    sat_clock: f64,
    antenna_type: &str,
) -> Result<String, std::fmt::Error> {
    let f = [1_575_420_000.0_f64, 1_227_600_000.0];
    let receiver_clock = |t: f64| 1e-10f64.mul_add(t, 10e-9);
    let mut rinex = record(
        "     3.04           OBSERVATION DATA    G: GPS",
        "RINEX VERSION / TYPE",
    );
    for (data, label) in [
        ("TEST".to_owned(), "MARKER NAME"),
        ("12345M001".into(), "MARKER NUMBER"),
        (
            format!("{:<20}{antenna_type:<20}", "SERIAL"),
            "ANT # / TYPE",
        ),
        ("0".into(), "RCV CLOCK OFFS APPL"),
        (
            "G    6 C1C L1C S1C C2W L2W S2W".into(),
            "SYS / # / OBS TYPES",
        ),
        ("2026 11 28 0 0 0 GPS".into(), "TIME OF FIRST OBS"),
        ("DBHZ".into(), "SIGNAL STRENGTH UNIT"),
        (String::new(), "END OF HEADER"),
    ] {
        rinex += &record(&data, label);
    }
    for t in 1..=11 {
        writeln!(rinex, "> 2026 11 28 00 00 {t:02}.0000000  0  4")?;
        for (i, ray) in rays.iter().enumerate() {
            let (trop, _) = neutral_delay(0.0, 0.0, 1013.25, 0.1, ray[0]);
            let base = C.mul_add(receiver_clock(f64::from(t)) - sat_clock, range) + trop;
            let iono = 0.1f64.mul_add(f64::from(t), 5.0);
            let d = iono * (f[0] / f[1]).powi(2);
            let p1 = 0.1f64.mul_add(-ray[0], 4e-9f64.mul_add(C, base + iono));
            let p2 = 0.2f64.mul_add(-ray[0], base + d);
            let l1 = (0.1f64.mul_add(-ray[0], base - iono) + 30.0) * f[0] / C;
            let l2 = (0.2f64.mul_add(-ray[0], base - d) + 80.0) * f[1] / C;
            // Lose all carrier arcs at one epoch, but code remains available.
            let lli = i32::from(t == 8);
            writeln!(
                rinex,
                "G{:02}{p1:14.3}  {l1:14.3}{lli}7{:14.3}  {p2:14.3}  {l2:14.3}{lli}7{:14.3}  ",
                i + 1,
                45.0,
                44.0
            )?;
        }
    }
    Ok(rinex)
}

fn synthetic_calibration_products(antenna_type: &str) -> Result<(String, String), std::fmt::Error> {
    let mut bias = String::from(
        " BIAS_MODE ABSOLUTE\n TIME_SYSTEM G\n APC_MODEL IGS20_TEST\n SATELLITE_CLOCK_REFERENCE_OBSERVABLES G C1W C2W\n+BIAS/SOLUTION\n",
    );
    for i in 1..=4 {
        writeln!(
            bias,
            " OSB  G{i:03} G{i:02}           C1C       2026:332:00000 2026:333:00000 ns       4.0 0.1"
        )?;
        writeln!(
            bias,
            " OSB  G{i:03} G{i:02}           C2W       2026:332:00000 2026:333:00000 ns       0.0 0.1"
        )?;
    }
    bias.push_str("-BIAS/SOLUTION\n");
    let mut antex = record("1.4 M", "ANTEX VERSION / SYST")
        + &record("A", "PCV TYPE / REFANT")
        + &record("", "END OF HEADER");
    for i in 0..=4 {
        antex += &record("", "START OF ANTENNA");
        let name = if i == 0 {
            format!("{antenna_type:<20}{:<20}", "")
        } else {
            format!(
                "{:<20}{:<20}{:<10}",
                "BLOCK TEST",
                format!("G{i:02}"),
                format!("G{i:03}")
            )
        };
        antex += &record(&name, "TYPE / SERIAL NO");
        antex += &record("IGS20_TEST", "SINEX CODE");
        antex += &record("0.0", "DAZI");
        antex += &record("0.0 90.0 90.0", "ZEN1 / ZEN2 / DZEN");
        for (band, up) in [("G01", 100.0), ("G02", 200.0)] {
            antex += &record(band, "START OF FREQUENCY");
            let offset = if i == 0 { up } else { 0.0 };
            antex += &record(&format!("0.0 0.0 {offset}"), "NORTH / EAST / UP");
            antex.push_str("   NOAZI   0.0   0.0\n");
            antex += &record(band, "END OF FREQUENCY");
        }
        antex += &record("", "END OF ANTENNA");
    }
    Ok((bias, antex))
}

fn station_fixture() -> Result<StationFixture, Box<dyn std::error::Error>> {
    let station = [6_378_137.0, 0.0, 0.0];
    let range = 20_000_000.0;
    let earth_angle = 7.292_115_146_7e-5 * range / C;
    let (sin, cos) = earth_angle.sin_cos();
    let antenna_type = "TESTANT         NONE";
    let rays = [
        [1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0],
        [0.6, 0.0, 0.8],
        [0.5, -(0.75_f64).sqrt(), 0.0],
    ];
    let mut positions = Vec::new();
    for ray in rays {
        let p: [f64; 3] = std::array::from_fn(|i| f64::mul_add(range, ray[i], station[i]));
        positions.push([
            f64::mul_add(sin, -p[1], cos * p[0]),
            f64::mul_add(cos, p[1], sin * p[0]),
            p[2],
        ]);
    }
    let mut sp3 = format!(
        "{:<46}IGS20 FIT TEST\n## 2446 518400.00000000 1.00000000 0 0\n%c G  cc GPS ccc cccc\n",
        "#dP2026 11 28 00 00 00.00000000"
    );
    let mut clk = record("GPS", "TIME SYSTEM ID")
        + &record("18", "LEAP SECONDS")
        + &record("G TEST IGS20_TEST", "SYS / PCVS APPLIED")
        + &record("TEST00POL 12345M001 6378137000 0 0", "SOLN STA NAME / NUM")
        + &record("", "END OF HEADER");
    let sat_clock = 2e-6;
    let receiver_clock = |t: f64| 1e-10f64.mul_add(t, 10e-9);
    for t in 0..=12 {
        writeln!(sp3, "*  2026 11 28 00 00 {t:02}.00000000")?;
        for (i, p) in positions.iter().enumerate() {
            writeln!(
                sp3,
                "PG{:02}{:14.6}{:14.6}{:14.6}{:14.6}",
                i + 1,
                p[0] / 1000.0,
                p[1] / 1000.0,
                p[2] / 1000.0,
                sat_clock * 1e6
            )?;
            writeln!(
                clk,
                "AS G{:02} 2026 11 28 00 00 {t:02}.000000 1 {sat_clock:.15e}",
                i + 1
            )?;
        }
        if t % 2 == 1 {
            writeln!(
                clk,
                "AR TEST00POL 2026 11 28 00 00 {t:02}.000000 1 {:.15e}",
                receiver_clock(f64::from(t))
            )?;
        }
    }
    sp3.push_str("EOF\n");
    let (bias, antex) = synthetic_calibration_products(antenna_type)?;
    let rinex = synthetic_observations(&rays, range, sat_clock, antenna_type)?;
    let options = Options {
        station: "TEST00POL".into(),
        antenna_type: antenna_type.into(),
        signals: ["1C".into(), "2W".into()],
        clock_reference: ["C1W".into(), "C2W".into()],
        period_s: 1.0,
        training_end_s: 6.0,
        elevation_mask_deg: 15.0,
        min_cn0_dbhz: 30.0,
        min_satellites: 4,
        pressure_hpa: Some(1013.25),
        zenith_wet_m: 0.1,
        zenith_wet_sigma_m: 0.05,
        carrier_outlier_m: 0.1,
        provenance: "Synthetic controlled observation fixture".into(),
    };
    Ok(StationFixture {
        sp3,
        clk,
        bias,
        antex,
        rinex,
        options,
    })
}

/// A fixed surveyed station with independently specified code biases,
/// receiver antenna offsets, neutral delay, dispersive code/phase and
/// a drifting clock. The simulated satellite positions are static; the
/// transmit ECEF coordinates are constructed to give known receive ranges.
#[test]
fn station_solution_removes_dispersive_bias_and_antenna_errors_and_respects_clock_epochs()
-> Result<(), Box<dyn std::error::Error>> {
    let StationFixture {
        sp3,
        clk,
        bias,
        antex,
        rinex,
        options,
    } = station_fixture()?;
    let mut csv = Vec::new();
    let inputs = || Inputs {
        sp3: &sp3,
        clock: &clk,
        bias: &bias,
        antenna: &antex,
    };
    let report = analyze(inputs(), options.clone(), [Cursor::new(&rinex)], &mut csv)?;
    assert_eq!(report.code_fixes, 11);
    assert_eq!(report.carrier_rate_fixes, 9);
    assert_eq!(report.comparison[2].heldout_reference_error_s.count, 3);
    assert!(
        report.comparison[0]
            .heldout_reference_error_s
            .rms
            .ok_or("raw rms")?
            > 5e-9
    );
    assert!(
        report.comparison[2]
            .heldout_reference_error_s
            .rms
            .ok_or("corrected rms")?
            < 2e-11
    );
    assert_eq!(report.carrier_increment_error_s.count, 1);
    assert!(
        report
            .carrier_increment_error_s
            .rms
            .ok_or("carrier error")?
            < 2e-11
    );
    let csv = String::from_utf8(csv)?;
    let lines: Vec<_> = csv.lines().collect();
    let missing_clock_columns: Vec<_> = lines[2].split(',').collect();
    assert!(
        missing_clock_columns[1].is_empty(),
        "station clock must not be interpolated"
    );
    let slip_columns: Vec<_> = lines[8].split(',').collect();
    assert!(
        slip_columns[8].is_empty(),
        "carrier arc must break on loss-of-lock"
    );
    let mut bad = options;
    bad.clock_reference = ["C1C".into(), "C2W".into()];
    assert!(analyze(inputs(), bad, [Cursor::new(&rinex)], Vec::new()).is_err());
    Ok(())
}

#[test]
fn station_replay_respects_sparse_clock_epochs_and_carrier_arcs()
-> Result<(), Box<dyn std::error::Error>> {
    let StationFixture {
        sp3,
        clk,
        bias,
        antex,
        rinex,
        options,
    } = station_fixture()?;
    let mut csv = Vec::new();
    let report = analyze(
        Inputs {
            sp3: &sp3,
            clock: &clk,
            bias: &bias,
            antenna: &antex,
        },
        options,
        [Cursor::new(&rinex)],
        &mut csv,
    )?;
    let csv = String::from_utf8(csv)?;
    let (trace, export) = gpsdo_wind_tunnel::station_replay::export(
        &report,
        Cursor::new(&csv),
        "antenna_and_bias",
        2.0,
        false,
    )?;
    assert_eq!(trace.samples.len(), 3);
    assert_eq!(export.heldout_phase_epochs, 3);
    assert_eq!(export.heldout_rate_epochs, 1);
    assert!(matches!(
        trace.samples[0],
        gpsdo_wind_tunnel::replay::ReplaySample::Phase { .. }
    ));
    assert!(matches!(
        trace.samples[1],
        gpsdo_wind_tunnel::replay::ReplaySample::Phase { .. }
    ));
    assert!(matches!(
        trace.samples[2],
        gpsdo_wind_tunnel::replay::ReplaySample::PhaseAndRate { .. }
    ));
    Ok(())
}

#[test]
fn station_signal_profiles_recover_relative_band_gain() -> Result<(), Box<dyn std::error::Error>> {
    let StationFixture {
        sp3,
        clk,
        rinex,
        options,
        ..
    } = station_fixture()?;
    let profile =
        gpsdo_wind_tunnel::station::analyze_profiles(&sp3, &clk, options, [Cursor::new(&rinex)])?;
    assert_eq!(
        profile
            .training_signal_profile
            .iter()
            .map(|b| b.observed_rows)
            .sum::<u64>(),
        20
    );
    assert_eq!(
        profile
            .heldout_signal_profile
            .iter()
            .map(|b| b.observed_rows)
            .sum::<u64>(),
        24
    );
    let profile: gpsdo_wind_tunnel::station_profile::ProfileInput =
        serde_json::from_value(serde_json::to_value(profile)?)?;
    let mut base = gpsdo_wind_tunnel::config::Scenario::default();
    base.rx.signals.push(gpsdo_wind_tunnel::config::Signal {
        carrier_hz: 1_227_600_000.0,
        ..Default::default()
    });
    let (cfg, validation) =
        gpsdo_wind_tunnel::station_profile::apply(base.clone(), std::slice::from_ref(&profile), 1)?;
    let mut corrupt = profile.clone();
    corrupt.heldout_signal_profile[0].cn0_dbhz[0].mean = Some(f64::INFINITY);
    assert!(gpsdo_wind_tunnel::station_profile::apply(base.clone(), &[corrupt], 1).is_err());
    let mut corrupt = profile;
    for bin in corrupt.training_signal_profile.iter_mut().take(2) {
        bin.observed_rows = u64::MAX;
        bin.cn0_dbhz[0].count = u64::MAX;
        bin.cn0_dbhz[0].mean = Some(42.0);
    }
    assert!(gpsdo_wind_tunnel::station_profile::apply(base, &[corrupt], 1).is_err());
    assert!((cfg.rx.signals[1].cn0_offset_db + 1.0).abs() < 1e-12);
    assert!(
        validation
            .bands
            .iter()
            .all(|b| b.heldout_rms_error_db.is_some_and(|v| v < 1e-12))
    );
    Ok(())
}

#[test]
fn elevation_pattern_uses_explicit_endpoints_and_changes_receiver_lock() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        config::Scenario,
        elevation::{Gain, GainPoint},
        rx::{GnssReceiver, ReceiverEpoch, TimingReceiver},
    };
    let gain = Gain::Table {
        points: vec![
            GainPoint {
                elevation_deg: 0.0,
                relative_db: -60.0,
            },
            GainPoint {
                elevation_deg: 30.0,
                relative_db: -60.0,
            },
            GainPoint {
                elevation_deg: 40.0,
                relative_db: 0.0,
            },
            GainPoint {
                elevation_deg: 90.0,
                relative_db: 0.0,
            },
        ],
    };
    gain.validate()?;
    assert!((gain.relative_db(35_f64.to_radians().sin()) + 30.0).abs() < 1e-10);
    assert!((gain.relative_db(1.0)).abs() < 1e-12);
    let mut invalid = gain.clone();
    if let Gain::Table { points } = &mut invalid {
        points[3].relative_db = 1.0;
    }
    assert!(invalid.validate().is_err());
    let mut cfg = Scenario::default();
    cfg.sky.zenith_cn0_dbhz = 60.0;
    cfg.rx.acquisition_s = 1.0;
    cfg.rx.signals[0].cycle_slip_rate_per_s = 0.0;
    cfg.rx.signals[0].elevation_gain = gain;
    cfg.validate()?;
    let mut rx = GnssReceiver::new(&cfg)?;
    let mut tracked = 0;
    for t in 1..60 {
        let _ = rx.observe(ReceiverEpoch {
            phase_s: 0.0,
            fractional_frequency: 0.0,
            temperature_c: cfg.thermal.ambient_c,
            extra_delay_s: 0.0,
            sample: t,
            time_s: f64::from(u32::try_from(t).map_err(|e| e.to_string())?),
            dt: 1.0,
            outage: false,
        })?;
        for o in rx.observations() {
            assert!(o.elevation_deg > 30.0);
            tracked += 1;
        }
    }
    assert!(tracked > 0);
    Ok(())
}

#[test]
fn sparse_replay_import_default_controller_remains_stable() -> Result<(), String> {
    use gpsdo_wind_tunnel::{
        metrics::summarize,
        replay::{ReplaySample, ReplayTrace},
        sim::run,
    };
    let cfg = ReplayTrace {
        label: "coarse reference".into(),
        reference: "ideal".into(),
        epoch_label: "relative".into(),
        provenance: "synthetic closed-loop behavioral fixture".into(),
        period_s: 300.0,
        start_s: 0.0,
        phase_sigma_s: 1e-9,
        rate_sigma: 0.0,
        samples: vec![ReplaySample::Phase { error_s: 0.0 }; 216].into(),
    }
    .into_scenario()?;
    let rows = run(&cfg)?;
    let metrics = summarize(
        &rows,
        cfg.step_s,
        cfg.warmup_s,
        &[1000.0],
        gpsdo_wind_tunnel::actuator::Actuator::command_bounds(&cfg.oscillator)?,
        cfg.thermal.setpoint_c,
    )?;
    assert!(metrics.phase_rms_s < 1e-6, "{}", metrics.phase_rms_s);
    assert!(metrics.frequency_rms < 1e-9, "{}", metrics.frequency_rms);
    assert!(metrics.fix_availability > 0.99);
    Ok(())
}

#[test]
fn rinex_epoch_decoder_preserves_selected_fields_and_document_boundaries() -> Result<(), String> {
    use gpsdo_wind_tunnel::rinex::{Event, read_observations};
    let header = [
        record(
            "     3.04           OBSERVATION DATA    M: MIXED",
            "RINEX VERSION / TYPE",
        ),
        record("G    6 C1C L1C S1C C2W L2W S2W", "SYS / # / OBS TYPES"),
        record("2026 11 28 0 0 0 GPS", "TIME OF FIRST OBS"),
        record("DBHZ", "SIGNAL STRENGTH UNIT"),
        record("", "END OF HEADER"),
    ]
    .concat();
    let row = format!(
        "G99{:14.3}  {:14.3}17{:14.3}  {:14.3}  {:14.3}27",
        22_000_000.0, 110_000_000.0, 45.0, 22_000_001.0, 90_000_000.0
    );
    let text = format!("{header}> 2026 11 28 0 0 0 0 2\nE11\n{row}\n> 2026 11 28 0 0 1 3 1\nevent text\n{header}> 2026 11 28 0 0 2 1 1\nG01").replace('\n',"\r\n");
    let signals = ["1C".into(), "2W".into()];
    let mut order = Vec::new();
    read_observations(Cursor::new(text), &signals, |event| {
        match event {
            Event::Header(_) => order.push("header"),
            Event::Break => order.push("break"),
            Event::Epoch {
                power_loss,
                observations,
                ..
            } => {
                assert_eq!(observations.len(), 1);
                let o = observations[0];
                if power_loss {
                    order.push("power loss");
                    assert_eq!(o.satellite.to_string(), "G01");
                    assert_eq!(o.code_m, [None; 2]);
                    assert_eq!(o.phase_cycles, [None; 2]);
                } else {
                    order.push("epoch");
                    assert_eq!(o.satellite.to_string(), "G99");
                    assert_eq!(
                        o.code_m.map(|v| v.map(f64::to_bits)),
                        [
                            Some(22_000_000.0_f64.to_bits()),
                            Some(22_000_001.0_f64.to_bits())
                        ]
                    );
                    assert_eq!(o.lli, [1, 2]);
                    assert_eq!(
                        o.cn0_dbhz.map(|v| v.map(f64::to_bits)),
                        [Some(45.0_f64.to_bits()), None]
                    );
                }
            }
        }
        Ok(())
    })?;
    assert_eq!(order, ["header", "epoch", "break", "header", "power loss"]);
    for rows in ["G00\nG01", "G99\nG99", "G01", "G01          123\nG02"] {
        let text = format!("{header}> 2026 11 28 0 0 0 0 2\n{rows}");
        assert!(read_observations(Cursor::new(text), &signals, |_| Ok(())).is_err());
    }
    Ok(())
}

#[test]
fn station_antenna_parser_rejects_malformed_azimuth_and_duplicate_noazi()
-> Result<(), Box<dyn std::error::Error>> {
    let StationFixture {
        sp3,
        clk,
        bias,
        antex,
        rinex,
        options,
    } = station_fixture()?;
    // The test receiver and satellites are azimuth-independent. Inject
    // malformed grid records that must not become usable corrections.
    for replacement in [
        "   NOAZI   0.0   0.0\n   NOAZI   0.0   0.0\n",
        "   NOAZI   0.0   0.0\n     NaN   0.0   0.0\n",
        "   NOAZI\n   NOAZI   0.0   0.0\n",
    ] {
        let malformed = antex.replacen("   NOAZI   0.0   0.0\n", replacement, 1);
        assert!(
            analyze(
                Inputs {
                    sp3: &sp3,
                    clock: &clk,
                    bias: &bias,
                    antenna: &malformed
                },
                options.clone(),
                [Cursor::new(&rinex)],
                Vec::new()
            )
            .is_err()
        );
    }
    Ok(())
}
