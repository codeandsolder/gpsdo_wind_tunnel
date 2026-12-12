use gpsdo_wind_tunnel::{
    config::Scenario,
    thermal_fit::{Measurement, Options, apply, fit},
};

fn fixture() -> Vec<Measurement> {
    let to = 80.0_f64;
    let tc = 25.0_f64;
    let gain = 18.0;
    let bo = 0.3;
    let bc = -0.2;
    let mut oven = 25.0;
    let mut crystal = 24.0;
    let mut t = 0.0;
    let mut rows = Vec::new();
    for i in 0..1800 {
        let ambient = 1.5f64.mul_add((t / 180.0_f64).sin(), 22.0);
        let heater = match (i / 110) % 5 {
            0 => 0.5,
            1 => 2.0,
            2 => 0.2,
            3 => 1.5,
            _ => 0.9,
        };
        rows.push(Measurement {
            time_s: t,
            ambient_c: ambient,
            heater_w: heater,
            oven_c: (i % 71 != 1).then_some(oven + bo),
            crystal_c: (i % 43 != 1).then_some(crystal + bc),
        });
        let dt = if i % 3 == 0 { 0.8 } else { 1.1 };
        let target = f64::mul_add(gain, heater, ambient);
        let a = (-dt / to).exp();
        let b = (-dt / tc).exp();
        crystal = ((oven - target) * to / (to - tc))
            .mul_add(a - b, f64::mul_add((crystal - target), b, target));
        oven = (oven - target).mul_add(a, target);
        t += dt;
    }
    rows
}
fn options() -> Options {
    Options {
        provenance: "Controlled two-node heating fixture".into(),
        training_end_s: 1100.0,
        oven_tau_candidates_s: vec![60.0, 80.0, 100.0],
        crystal_tau_candidates_s: vec![15.0, 25.0, 40.0],
        oven_measurement_sigma_k: 0.01,
        crystal_measurement_sigma_k: 0.01,
        fit_oven_sensor_offset: true,
        fit_crystal_sensor_offset: true,
        apply_oven_sensor_offset: true,
    }
}

#[test]
fn two_node_calibration_recovers_heater_gain_and_sensor_offsets_on_heldout_data()
-> Result<(), String> {
    let cfg = Scenario::default();
    let report = fit(&cfg, options(), &fixture())?;
    assert_eq!(report.oven_tau_s, 80.0);
    assert_eq!(report.crystal_tau_s, Some(25.0));
    assert!((report.heater_k_per_w - 18.0).abs() < 1e-9);
    assert!((report.oven_sensor_offset_k - 0.3).abs() < 1e-9);
    assert!((report.crystal_sensor_offset_k.ok_or("crystal offset")? + 0.2).abs() < 1e-9);
    assert!(report.heldout.oven.rms_k < 1e-10);
    assert!(report.heldout.crystal.ok_or("crystal validation")?.rms_k < 1e-10);
    let applied = apply(cfg.clone(), &report)?;
    assert!((applied.thermal.sensor_bias_k - 0.3).abs() < 1e-9);
    assert_eq!(applied.thermal.initial_oven_c, cfg.thermal.initial_oven_c);
    assert_eq!(applied.thermal.kp_w_per_k, cfg.thermal.kp_w_per_k);
    Ok(())
}

#[test]
fn oven_only_measurements_do_not_infer_crystal_time_constant() -> Result<(), String> {
    let cfg = Scenario::default();
    let mut opt = options();
    opt.crystal_tau_candidates_s.clear();
    opt.fit_crystal_sensor_offset = false;
    let report = fit(&cfg, opt, &fixture())?;
    assert_eq!(report.oven_tau_s, 80.0);
    assert!(report.crystal_tau_s.is_none());
    assert!(report.heldout.crystal.is_none());
    let applied = apply(cfg.clone(), &report)?;
    assert_eq!(applied.thermal.crystal_tau_s, cfg.thermal.crystal_tau_s);
    Ok(())
}
