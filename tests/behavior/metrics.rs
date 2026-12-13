use super::fixtures::short_scenario;
use gpsdo_wind_tunnel::{
    metrics::{stability, summarize},
    sim::run,
};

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
