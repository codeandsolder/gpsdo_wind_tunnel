use gpsdo_wind_tunnel::{dac_calibration, dac_transient, thermal_fit};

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
fn variogram_rejects_non_psd_covariance_at_small_absolute_scales() {
    let points = [
        (1.0, [1e-100, 1e-100, 2e-100]),
        (2.0, [1e-100, 1e-100, 2e-100]),
        (3.0, [1e-100, 1e-100, 2e-100]),
    ];
    assert!(gpsdo_wind_tunnel::variogram::fit(&points, &[1.0]).is_err());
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
fn multipath_variogram_rejects_invalid_coordinates() -> Result<(), String> {
    use gpsdo_wind_tunnel::{config::Signal, multipath::Model};
    let resolved = Model::default().resolve(&[Signal::default()])?;
    assert!(resolved.code_variogram(0, 1, 1.0, 1.0).is_err());
    assert!(resolved.code_variogram(0, 0, -1.0, 1.0).is_err());
    assert!(resolved.code_variogram(0, 0, 1.0, 0.0).is_err());
    assert!(resolved.code_variogram(0, 0, 1.0, 1.0)?[0] > 0.0);
    Ok(())
}
