use gpsdo_wind_tunnel::{
    config::Scenario,
    dac_transient::{Measurement, Options, PoleOptions, apply, fit},
};

#[test]
fn identify_settling_and_signed_rectified_switching_from_heldout_phase_steps() -> Result<(), String>
{
    let mut cfg = Scenario::default();
    cfg.oscillator.actuator_range = 10e-9;
    cfg.oscillator.actuator_step = 1e-9;
    let tau = 0.2_f64;
    let pole_tau = 0.045_f64;
    let signed = 2e-12;
    let absolute = -3e-13;
    let pole_signed = 1.3e-11;
    let pole_absolute = 5e-12;
    let dt = 0.01;
    let baseline = 7e-9;
    let drift = 2e-13;
    let mut samples = Vec::new();
    let mut x = 0.0;
    let mut phase = 0.0;
    let mut previous = 0;
    let mut tail = 0.0;
    let codes = [0_i32, 3, -2, 7, -5, 0, 1, -1, 4, 0];
    for i in 0_u16..3001 {
        let t = f64::from(i) * dt;
        let code = codes[usize::from((i / 13 + i / 79) % 10)];
        samples.push(Measurement {
            time_s: t,
            code: i64::from(code),
            phase_s: phase,
        });
        let change = f64::from(code - previous);
        let target = f64::from(code) * 1e-9;
        let e = (-dt / tau).exp();
        let decay = (-dt / pole_tau).exp();
        tail += f64::mul_add(pole_absolute, change.abs(), pole_signed * change);
        // Closed-form integral of a step and the exponential tail.
        phase += f64::mul_add(
            drift * dt,
            f64::mul_add(dt, 0.5, t),
            f64::mul_add(
                baseline,
                dt,
                f64::mul_add(
                    absolute,
                    change.abs(),
                    f64::mul_add(
                        signed,
                        change,
                        f64::mul_add(
                            tail,
                            1.0 - decay,
                            ((x - target) * tau).mul_add(1.0 - e, target * dt),
                        ),
                    ),
                ),
            ),
        );
        x = (x - target).mul_add(e, target);
        tail *= decay;
        previous = code;
    }
    let options = Options {
        provenance: "Synthetic controlled phase step response".into(),
        application:
            gpsdo_wind_tunnel::dac_calibration::Application::MeasuredTransferAndCalibration,
        training_end_s: 20.0,
        actuator_tau_candidates_s: vec![0.1, 0.15, 0.2, 0.25, 0.3],
        fit_baseline_drift: true,
        fit_signed_impulse: true,
        fit_absolute_impulse: true,
        switching_poles: vec![PoleOptions {
            tau_s: pole_tau,
            signed: true,
            absolute: true,
        }],
    };
    let report = fit(&cfg.oscillator, options.clone(), &samples)?;
    assert_eq!(report.actuator_tau_s, tau);
    assert!((report.signed_impulse_s_per_lsb - signed).abs() < 1e-21);
    assert!((report.absolute_impulse_s_per_lsb - absolute).abs() < 1e-21);
    assert!((report.switching_poles[0].signed_area_s_per_lsb - pole_signed).abs() < 1e-21);
    assert!((report.switching_poles[0].absolute_area_s_per_lsb - pole_absolute).abs() < 1e-21);
    assert!((report.baseline_drift_per_s - drift).abs() < 1e-21);
    assert!(report.heldout.phase_increment_rms_s < 1e-22);
    assert!(report.heldout.accumulated_phase_rms_s < 1e-20);
    let new = apply(cfg.clone(), &report)?;
    assert_eq!(
        new.oscillator.initial_fractional_frequency,
        cfg.oscillator.initial_fractional_frequency
    );
    assert_eq!(new.oscillator.aging_per_s, cfg.oscillator.aging_per_s);
    // A one-direction staircase cannot distinguish signed from rectified
    // impulse response, and must not yield arbitrary coefficients.
    let mut bad = samples;
    for (i, m) in bad.iter_mut().enumerate() {
        m.code = i64::try_from(i / 300).map_err(|e| e.to_string())?;
    }
    assert!(fit(&cfg.oscillator, options, &bad).is_err());
    Ok(())
}
