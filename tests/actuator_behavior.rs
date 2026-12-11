use gpsdo_wind_tunnel::{
    actuator::{Actuator, Modulation},
    config::{Oscillator, Scenario},
};

fn dac(mode: Modulation) -> Oscillator {
    Oscillator {
        actuator_range: 2.4e-9,
        actuator_step: 2.4e-10,
        actuator_gain: 1.0,
        actuator_tau_s: 2.0,
        actuator_modulation: mode,
        ..Oscillator::default()
    }
}

#[test]
fn fractional_modulator_conserves_requested_code_area_with_variable_commands_and_rails() {
    let o = dac(Modulation::ErrorFeedback {
        update_period_s: 0.1,
    });
    let mut a = Actuator::new(&o, 1);
    let mut requested_phase = 0.0;
    let mut actual_phase = 0.0;
    let dt = 0.1;
    let mut previous_endpoint = 0.0;
    for n in 0..10_000 {
        let wanted = match n % 7 {
            0 => 0.35,
            1 => -0.75,
            2 => 10.0,
            3 => -10.0,
            4 => 5.2,
            5 => -4.3,
            _ => 0.0,
        };
        let request = wanted * o.actuator_step;
        let result = a.advance(request, f64::from(n) * dt, dt);
        // From the differential equation, analog integrated phase plus
        // tau times endpoint change gives the exact digital code area.
        let code = (result.mean * dt + o.actuator_tau_s * (result.endpoint - previous_endpoint))
            / (dt * o.actuator_step);
        assert!((code - code.round()).abs() < 1e-10, "non-DAC code {code}");
        assert!(code.abs() <= 10.0 + 1e-10);
        previous_endpoint = result.endpoint;
        requested_phase += request * dt;
        actual_phase += code.round() * o.actuator_step * dt;
        assert!((requested_phase - actual_phase).abs() <= 0.50001 * o.actuator_step * dt);
    }
}

#[test]
fn clocked_dac_integrates_identically_across_unaligned_plant_boundaries() {
    for mode in [
        Modulation::ErrorFeedback {
            update_period_s: 0.17,
        },
        Modulation::Stochastic {
            update_period_s: 0.17,
        },
    ] {
        let o = Oscillator {
            actuator_switch_phase_s_per_lsb: 2e-15,
            ..dac(mode)
        };
        let mut coarse = Actuator::new(&o, 123);
        let mut fine = Actuator::new(&o, 123);
        let cmd = 0.37 * o.actuator_step;
        let whole = coarse.advance(cmd, 0.0, 12.0);
        let mut area = 0.0;
        let mut activity = 0.0;
        let mut endpoint = 0.0;
        let mut switching = 0.0;
        for i in 0..400 {
            let out = fine.advance(cmd, f64::from(i) * 0.03, 0.03);
            area += out.mean * 0.03;
            activity += out.code_activity;
            switching += out.switching_phase_s;
            endpoint = out.endpoint;
        }
        assert!((area - whole.mean * 12.0).abs() < 1e-21);
        assert!((endpoint - whole.endpoint).abs() < 1e-21);
        assert_eq!(activity, whole.code_activity);
        assert!(activity > 0.0);
        assert!((switching - o.actuator_switch_phase_s_per_lsb * activity).abs() < 1e-25);
        assert!((switching - whole.switching_phase_s).abs() < 1e-25);
    }
}

#[test]
fn analog_pole_filters_actual_alternating_codes_instead_of_averaging_them_first() {
    let o = dac(Modulation::ErrorFeedback {
        update_period_s: 0.25,
    });
    let mut a = Actuator::new(&o, 1);
    let command = 0.5 * o.actuator_step;
    // At 0.5 code, the first two ticks are code 1 then 0.
    let first = a.advance(command, 0.0, 0.25);
    let second = a.advance(command, 0.25, 0.25);
    let decay = (-0.25 / o.actuator_tau_s).exp();
    let expected = o.actuator_step * (1.0 - decay);
    assert!((first.endpoint - expected).abs() < 1e-23);
    assert!((second.endpoint - expected * decay).abs() < 1e-23);
    assert!(first.code_activity == 1.0 && second.code_activity == 1.0);
    let phase = (first.mean + second.mean) * 0.25;
    assert!((phase - (0.25 * o.actuator_step - o.actuator_tau_s * second.endpoint)).abs() < 1e-23);
}

#[test]
fn stochastic_rounding_is_unbiased_and_not_fixed_rounding() {
    let o = dac(Modulation::Stochastic {
        update_period_s: 0.1,
    });
    let mut a = Actuator::new(&o, 123);
    let result = a.advance(0.35 * o.actuator_step, 0.0, 1000.0);
    let mean_code =
        (result.mean * 1000.0 + o.actuator_tau_s * result.endpoint) / (1000.0 * o.actuator_step);
    assert!((mean_code - 0.35).abs() < 0.02);
    assert!(result.code_activity > 2000.0);
}

#[test]
fn nonintegral_rails_never_create_fractional_dac_codes_and_bad_cadence_is_rejected()
-> Result<(), String> {
    let o = Oscillator {
        actuator_range: 2.5e-10,
        ..dac(Modulation::Nearest)
    };
    let mut a = Actuator::new(&o, 1);
    let out = a.advance(1.0, 0.0, 10.0);
    assert!(
        (out.endpoint - o.actuator_step * (1.0 - (-10.0 / o.actuator_tau_s).exp())).abs() < 1e-23
    );
    let mut cfg = Scenario::default();
    cfg.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.0,
    };
    assert!(cfg.validate().is_err());
    cfg.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.000001,
    };
    assert!(cfg.validate().is_err());
    cfg.oscillator.actuator_modulation = Modulation::ErrorFeedback {
        update_period_s: 0.17,
    };
    cfg.validate()?;
    Ok(())
}
