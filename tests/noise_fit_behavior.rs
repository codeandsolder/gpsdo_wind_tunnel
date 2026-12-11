use gpsdo_wind_tunnel::{
    config::Scenario,
    noise::{IntegratedOu, normal, random_walk_interval},
    noise_fit::{Component, Options, PhaseNoise, apply, identify, read_phase},
};

fn options() -> Options {
    Options {
        provenance: "Controlled phase record with known noise".into(),
        application: gpsdo_wind_tunnel::noise_fit::Application::PlantOnly,
        phase_column: "phase_s".into(),
        sample_period_s: 1.0,
        training_duration_s: 120_000.0,
        taus_s: vec![
            1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0,
        ],
        ou_tau_s: vec![5.0, 100.0],
        phase_noise: PhaseNoise::Fit,
        remove_linear_frequency_drift: false,
        min_disjoint_intervals: 20,
    }
}

#[test]
fn measured_phase_fit_predicts_independent_noise_and_updates_only_fm() -> Result<(), String> {
    let mut phase = 0.0;
    let mut rw = 0.0;
    let mut ou = [IntegratedOu::default(); 2];
    let mut samples = Vec::new();
    for i in 0..200_000 {
        let z = |s, c| normal(52, s, c, i);
        let r = random_walk_interval(rw, 1e-13, 1.0, [z(2, 0), z(2, 1)]);
        rw = r.endpoint;
        let y = ou[0]
            .advance(2e-11, 5.0, 1.0, [z(3, 0), z(3, 1), z(3, 2)])
            .mean
            + ou[1]
                .advance(7e-12, 100.0, 1.0, [z(4, 0), z(4, 1), z(4, 2)])
                .mean;
        phase += 3e-11 * z(1, 0) + r.mean + y;
        samples.push(Some(phase + 5e-11 * z(5, 0)));
    }
    for i in 40_000..40_100 {
        samples[i] = None;
    }
    for i in 160_000..160_100 {
        samples[i] = None;
    }
    let mut report = identify(&samples, options())?;
    assert!(
        report.converged,
        "fit did not converge after {}",
        report.iterations
    );
    assert!(
        report.training_relative_variance_rms < 0.1,
        "{}",
        report.training_relative_variance_rms
    );
    assert!(
        report.heldout_relative_variance_rms < 0.25,
        "{}",
        report.heldout_relative_variance_rms
    );
    let fitted = |pred: fn(&Component) -> bool| {
        report
            .components
            .iter()
            .find(|c| pred(&c.component))
            .map(|c| c.amplitude)
            .ok_or("missing fitted component")
    };
    let pm = fitted(|c| matches!(c, Component::WhitePhase))?;
    let white = fitted(|c| matches!(c, Component::WhiteFm))?;
    assert!((pm / 5e-11 - 1.0).abs() < 0.20, "white phase {pm}");
    assert!((white / 3e-11 - 1.0).abs() < 0.35, "white FM {white}");
    assert_eq!(report.training_valid_samples, 119_900);
    assert_eq!(report.heldout_valid_samples, 79_900);
    assert_eq!(report.points[0].training_terms, 119_896);
    let cfg = Scenario::default();
    let new = apply(cfg.clone(), &report)?;
    assert_eq!(new.oscillator.white_fm_1s, white);
    assert_eq!(new.oscillator.flicker_tau_s, vec![5.0, 100.0]);
    assert_eq!(new.oscillator.flicker_relative_amplitudes.len(), 2);
    assert_eq!(new.rx.timestamp_jitter_s, cfg.rx.timestamp_jitter_s);
    assert_eq!(new.oscillator.aging_per_s, cfg.oscillator.aging_per_s);
    assert_eq!(new.oscillator.actuator_step, cfg.oscillator.actuator_step);
    report.options.application = gpsdo_wind_tunnel::noise_fit::Application::ControllerPriorOnly;
    let prior = apply(cfg.clone(), &report)?;
    assert_eq!(prior.oscillator.white_fm_1s, cfg.oscillator.white_fm_1s);
    assert_eq!(prior.controller.kalman_phase_white_fm, white);
    assert_eq!(prior.controller.kalman_ou_modes.len(), 2);
    assert_eq!(prior.controller.kalman_ou_modes[0].correlation_s, 5.0);
    assert_eq!(
        prior.controller.kalman_measurement_floor_s,
        cfg.controller.kalman_measurement_floor_s
    );

    Ok(())
}

#[test]
fn missing_timestamps_are_not_interpolated_and_noiseless_drift_is_removed() -> Result<(), String> {
    let mut opt = options();
    opt.training_duration_s = 100.0;
    opt.taus_s = vec![1.0, 2.0, 4.0, 8.0];
    opt.ou_tau_s.clear();
    opt.phase_noise = PhaseNoise::None;
    opt.min_disjoint_intervals = 2;
    opt.remove_linear_frequency_drift = true;
    let mut csv = String::from("time_s,phase_s,unused\n");
    use std::fmt::Write as _;
    for t in 0..200 {
        if (40..50).contains(&t) || (140..150).contains(&t) {
            continue;
        }
        let x = f64::from(t);
        writeln!(
            csv,
            "{},{:.17e},0",
            x + 123.0,
            1e-8 * x + 0.5 * 2e-13 * x * x
        )
        .map_err(|e| e.to_string())?;
    }
    let samples = read_phase(std::io::Cursor::new(csv), &opt)?;
    assert_eq!(samples.len(), 200);
    assert!(samples[40..50].iter().all(Option::is_none));
    let report = identify(&samples, opt)?;
    assert!((report.removed_training_frequency_drift_per_s - 2e-13).abs() < 1e-23);
    assert_eq!(report.points[0].training_terms, 86);
    assert_eq!(report.points[0].heldout_terms, 86);
    assert!(
        report
            .points
            .iter()
            .all(|p| p.training_adev < 1e-20 && p.heldout_adev < 1e-20)
    );
    Ok(())
}

#[test]
fn sparse_record_cannot_claim_long_tau_qualification() {
    let mut opt = options();
    opt.training_duration_s = 100.0;
    opt.taus_s = vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
    opt.min_disjoint_intervals = 3;
    let samples = vec![Some(0.0); 200];
    assert!(identify(&samples, opt).is_err());
}
