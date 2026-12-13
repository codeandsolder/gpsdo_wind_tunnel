use gpsdo_wind_tunnel::{
    config::Scenario,
    noise::{IntegratedOu, IntegratedOuStep, normal, random_walk_interval},
    noise_fit::{Application, Component, Options, PhaseNoise, apply, identify, read_phase},
};
use std::fmt::Write as _;

fn options() -> Options {
    Options {
        provenance: "Controlled phase record with known noise".into(),
        application: Application::PlantOnly,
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
    let steps = [
        IntegratedOuStep::new(1.0, 5.0),
        IntegratedOuStep::new(1.0, 100.0),
    ];
    let mut samples = Vec::new();
    for i in 0..200_000 {
        let z = |s, c| normal(52, s, c, i);
        let r = random_walk_interval(rw, 1e-13, 1.0, [z(2, 0), z(2, 1)]);
        rw = r.endpoint;
        let y = ou[0]
            .advance(2e-11, steps[0], |index| z(3, index as u64))
            .mean
            + ou[1]
                .advance(7e-12, steps[1], |index| z(4, index as u64))
                .mean;
        phase += 3e-11f64.mul_add(z(1, 0), r.mean) + y;
        samples.push(Some(5e-11f64.mul_add(z(5, 0), phase)));
    }
    samples[40_000..40_100].fill(None);
    samples[160_000..160_100].fill(None);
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
    check_application(cfg, &new, white, &mut report)
}

fn check_application(
    cfg: Scenario,
    new: &Scenario,
    white: f64,
    report: &mut gpsdo_wind_tunnel::noise_fit::Report,
) -> Result<(), String> {
    // Each destination is independent; both uses the same fitted
    // amplitudes, never observation PM or deterministic drift.
    let json = |value: &Scenario| serde_json::to_value(value).map_err(|e| e.to_string());
    let original = json(&cfg)?;
    let plant_only = json(new)?;
    assert_eq!(plant_only["controller"], original["controller"]);

    report.options.application = Application::ControllerPriorOnly;
    let prior = apply(cfg.clone(), report)?;
    let prior_only = json(&prior)?;
    assert_eq!(prior_only["oscillator"], original["oscillator"]);
    assert_eq!(prior.controller.kalman_phase_white_fm, white);
    let modes = report
        .components
        .iter()
        .filter_map(|c| match c.component {
            Component::OuFm { correlation_s } if c.amplitude > 0.0 => {
                Some((correlation_s, c.amplitude))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(prior.controller.kalman_ou_modes.len(), modes.len());
    for (mode, (tau, sigma)) in prior.controller.kalman_ou_modes.iter().zip(modes) {
        assert_eq!(mode.correlation_s, tau);
        assert_eq!(mode.sigma, sigma);
    }
    assert_eq!(
        prior.controller.kalman_measurement_floor_s,
        cfg.controller.kalman_measurement_floor_s
    );
    report.options.application = Application::PlantAndControllerPrior;
    let both = json(&apply(cfg.clone(), report)?)?;
    assert_eq!(both["oscillator"], plant_only["oscillator"]);
    assert_eq!(both["controller"], prior_only["controller"]);
    assert_eq!(both["rx"], original["rx"]);
    assert_eq!(both["thermal"], original["thermal"]);

    report.converged = false;
    assert!(apply(cfg.clone(), report).is_err());
    report.converged = true;
    report.components[0].amplitude = f64::NAN;
    assert!(apply(cfg, report).is_err());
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
    for t in 0..200 {
        if (40..50).contains(&t) || (140..150).contains(&t) {
            continue;
        }
        let x = f64::from(t);
        writeln!(
            csv,
            "{},{:.17e},0",
            x + 123.0,
            f64::mul_add(0.5 * 2e-13 * x, x, 1e-8 * x)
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

#[test]
fn fitted_noise_amplitudes_are_invariant_under_rescaling_phase_units() -> Result<(), String> {
    let mut opt = options();
    opt.training_duration_s = 8192.0;
    opt.taus_s = vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
    opt.ou_tau_s.clear();
    opt.phase_noise = PhaseNoise::None;
    let mut phase = 0.0;
    let ordinary: Vec<_> = (0..16384)
        .map(|i| {
            phase += normal(19, 3, 0, i);
            Some(phase)
        })
        .collect();
    let reference = identify(&ordinary, opt.clone())?;
    for scale in [1e-200, 1e150] {
        let samples: Vec<_> = ordinary.iter().map(|p| p.map(|x| x * scale)).collect();
        let fitted = identify(&samples, opt.clone())?;
        assert!(fitted.converged);
        for (a, b) in fitted.components.iter().zip(&reference.components) {
            assert!((a.amplitude / scale - b.amplitude).abs() < 1e-7);
        }
        for (a, b) in fitted.points.iter().zip(&reference.points) {
            assert!((a.training_adev / scale - b.training_adev).abs() < 1e-12);
            assert!((a.predicted_adev / scale - b.predicted_adev).abs() < 1e-7);
        }
    }
    Ok(())
}

#[test]
fn fit_options_example_requires_explicit_application_destination() -> Result<(), String> {
    let example = include_str!("../examples/oscillator-fit.json");
    let parsed: Options = serde_json::from_str(example).map_err(|e| e.to_string())?;
    assert!(matches!(
        parsed.application,
        Application::PlantAndControllerPrior
    ));
    let mut json = serde_json::to_value(parsed).map_err(|e| e.to_string())?;
    json.as_object_mut()
        .ok_or("expected options object")?
        .remove("application");
    assert!(serde_json::from_value::<Options>(json).is_err());
    Ok(())
}
