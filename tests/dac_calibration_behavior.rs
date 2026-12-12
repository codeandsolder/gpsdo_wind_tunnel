use gpsdo_wind_tunnel::{
    actuator_curve::Curve,
    config::Scenario,
    dac_calibration::{
        Application, Measurement, Options, ZeroReference, apply, fit, read_measurements,
    },
};

#[test]
fn measured_nonmonotonic_dac_is_preserved_and_monotonic_calibration_is_held_out()
-> Result<(), String> {
    let mut cfg = Scenario::default();
    cfg.oscillator.actuator_range = 2e-9;
    cfg.oscillator.actuator_step = 1e-9;
    let true_values = [-2.0e-9, -0.8e-9, 0.0, -0.2e-9, 2.1e-9];
    let offset = 8e-9;
    let mut measurements = Vec::new();
    for (sequence, order) in [
        [-2_i64, -1, 0, 1, 2],
        [2, 1, 0, -1, -2],
        [-2, -1, 0, 1, 2],
        [2, 1, 0, -1, -2],
    ]
    .into_iter()
    .enumerate()
    {
        for code in order {
            let value = true_values[usize::try_from(code + 2).map_err(|e| e.to_string())?];
            measurements.push(Measurement {
                time_s: f64::from(u32::try_from(measurements.len()).map_err(|e| e.to_string())?),
                code,
                fractional_frequency: offset + value + if sequence >= 2 { 1e-11 } else { 0.0 },
            });
        }
    }
    let opt = Options {
        provenance: "Controlled settled DAC sweep".into(),
        training_end_s: 10.0,
        min_training_samples_per_code: 2,
        max_code_gap: 1,
        min_slope_lsb: 0.01,
        zero_reference: ZeroReference::RemoveTrainingCodeZero,
        application: Application::MeasuredTransferAndCalibration,
    };
    let report = fit(&cfg.oscillator, opt, &measurements)?;
    assert!((report.removed_training_zero_offset - offset).abs() < 1e-23);
    assert_eq!(report.measured_knots, 5);
    assert_eq!(report.adjacent_dnl_count, 4);
    assert!(report.min_adjacent_dnl_lsb.ok_or("missing DNL")? < -1.0);
    assert!(
        (report
            .heldout_measured_transfer_error
            .rms
            .ok_or("missing heldout")?
            - 1e-11)
            .abs()
            < 1e-23
    );
    assert!(
        report
            .heldout_calibration_error
            .rms
            .ok_or("missing fit residual")?
            < report
                .heldout_linear_error
                .rms
                .ok_or("missing linear residual")?
    );
    let Curve::Table { points } = &report.measured_transfer else {
        return Err("missing physical estimate".into());
    };
    assert!(points[3].fractional_frequency < points[2].fractional_frequency);
    let Curve::Table { points } = &report.calibration else {
        return Err("missing calibration".into());
    };
    assert!(
        points
            .windows(2)
            .all(|p| p[1].fractional_frequency > p[0].fractional_frequency)
    );
    let applied = apply(cfg, &report)?;
    assert!(matches!(
        applied.oscillator.actuator_transfer,
        Curve::Table { .. }
    ));
    Ok(())
}

#[test]
fn sparse_sweep_does_not_claim_unmeasured_adjacent_dnl() -> Result<(), String> {
    let mut cfg = Scenario::default();
    cfg.oscillator.actuator_range = 4e-9;
    cfg.oscillator.actuator_step = 1e-9;
    let csv =
        "time_s,code,fractional_frequency\n0,-4,-4e-9\n1,0,0\n2,4,4e-9\n3,-3,-3e-9\n4,1,1e-9\n";
    let samples = read_measurements(std::io::Cursor::new(csv))?;
    let mut opt = Options {
        provenance: "Controlled sparse sweep".into(),
        training_end_s: 3.0,
        min_training_samples_per_code: 1,
        max_code_gap: 3,
        min_slope_lsb: 0.01,
        zero_reference: ZeroReference::Provided,
        application: Application::CalibrationOnly,
    };
    assert!(fit(&cfg.oscillator, opt.clone(), &samples).is_err());
    opt.max_code_gap = 4;
    let report = fit(&cfg.oscillator, opt, &samples)?;
    assert_eq!(report.adjacent_dnl_count, 0);
    assert!(report.min_adjacent_dnl_lsb.is_none());
    assert!(report.heldout_calibration_error.rms.ok_or("no heldout")? < 1e-23);
    let applied = apply(cfg, &report)?;
    assert!(matches!(
        applied.oscillator.actuator_transfer,
        Curve::Linear
    ));
    Ok(())
}

#[test]
fn monotonic_projection_and_endpoint_diagnostics_survive_large_measured_values()
-> Result<(), String> {
    let mut cfg = Scenario::default();
    cfg.oscillator.actuator_range = 8e307;
    cfg.oscillator.actuator_step = 4e307;
    let readings = [
        (-2, -1.2e308),
        (-1, 1e308),
        (0, -1e308),
        (1, 1.1e308),
        (2, 1.2e308),
    ];
    let samples: Vec<_> = (0_u32..10)
        .zip(readings.into_iter().cycle())
        .map(|(i, (code, fractional_frequency))| Measurement {
            time_s: f64::from(i),
            code,
            fractional_frequency,
        })
        .collect();
    let opt = Options {
        provenance: "Scaled nonmonotone sweep".into(),
        training_end_s: 5.0,
        min_training_samples_per_code: 1,
        max_code_gap: 1,
        min_slope_lsb: 0.1,
        zero_reference: ZeroReference::Provided,
        application: Application::CalibrationOnly,
    };
    let report = fit(&cfg.oscillator, opt, &samples)?;
    assert!((report.endpoint_gain - 1.5).abs() < 1e-14);
    let expected = 1.02e308 * (2.0_f64 / 5.0).sqrt();
    assert!((report.training_calibration_projection_rms / expected - 1.0).abs() < 1e-14);
    assert!(
        report
            .heldout_endpoint_affine_error
            .rms
            .ok_or("missing affine RMS")?
            .is_finite()
    );
    assert!(report.min_adjacent_dnl_lsb.ok_or("missing DNL")? < -4.0);
    Ok(())
}
