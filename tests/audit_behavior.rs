use gpsdo_wind_tunnel::{
    config::{ControlMode, Receiver, RfStage, Scenario},
    control::Discipline,
    coupling::{Coupling, Effects, Target, Transfer},
    dac_calibration, dac_transient,
    metrics::{stability, summarize},
    plant::{ClockPlant, PlantSample},
    rx::{Fix, GnssReceiver, ReceiverEpoch, TimingReceiver, rf_budget},
    sim::{run, simulate},
    thermal_fit,
};

#[test]
fn long_rf_cascades_do_not_overflow_or_underflow_in_linear_units() {
    for gain in [-100.0, 100.0] {
        let rx = Receiver {
            stages: (0..100)
                .map(|_| RfStage {
                    gain_db: gain,
                    noise_figure_db: 0.0,
                    ..RfStage::default()
                })
                .collect(),
            ..Receiver::default()
        };
        let budget = rf_budget(&rx);
        assert!((budget.gain_db - 100.0 * gain).abs() < 1e-10);
        assert!(budget.noise_figure_db.abs() < 1e-10);

        let mut rx = rx;
        rx.stages.push(RfStage {
            noise_figure_db: 10.0,
            gain_db: 0.0,
            ..RfStage::default()
        });
        let budget = rf_budget(&rx);
        let expected = if gain < 0.0 {
            10_000.0 + 10.0 * 9.0_f64.log10()
        } else {
            0.0
        };
        assert!((budget.noise_figure_db - expected).abs() < 1e-10);
    }
}

#[test]
fn public_receiver_constructor_rejects_unrepresentable_constellation() {
    let mut cfg = Scenario::default();
    cfg.sky.planes = u32::MAX;
    cfg.sky.satellites_per_plane = u32::MAX;
    assert!(GnssReceiver::new(&cfg).is_err());
}

fn short_scenario() -> Scenario {
    let mut cfg = Scenario {
        duration_s: 8.0,
        warmup_s: 0.0,
        ..Scenario::default()
    };
    cfg.controller.mode = ControlMode::FreeRunning;
    cfg
}

#[test]
fn nonfinite_initial_coupled_output_is_not_emitted() {
    let mut cfg = short_scenario();
    cfg.couplings.push(Coupling {
        bias: 1e308,
        outputs: vec![Transfer {
            target: Target::OutputDelayS,
            direct_gain: 2.0,
            poles: vec![],
        }],
        ..Coupling::default()
    });
    let Err(error) = run(&cfg) else {
        panic!("overflowing output delay must fail");
    };
    assert!(error.contains("at 0 s"));
}

struct SyntheticPlant {
    initial: PlantSample,
}
impl ClockPlant for SyntheticPlant {
    fn state(&self) -> PlantSample {
        self.initial
    }

    fn advance(&mut self, _: f64, _: u64, _: f64, _: f64, _: Effects) -> PlantSample {
        self.initial
    }
}
struct SyntheticReceiver;
impl TimingReceiver for SyntheticReceiver {
    fn observe(&mut self, epoch: ReceiverEpoch) -> Option<Fix> {
        Some(Fix {
            time_s: epoch.time_s,
            phase_s: f64::NAN,
            frequency: None,
            phase_sigma_s: 1e-9,
            frequency_sigma: None,
            satellites: 1,
            position_delta_m: [0.0; 3],
        })
    }
}
struct FreeRunning;
impl Discipline for FreeRunning {
    fn advance(&mut self, _: Option<Fix>, _: f64, _: f64) -> f64 {
        0.0
    }
}

#[test]
fn invalid_receiver_output_is_rejected_even_by_free_running_discipline() -> Result<(), String> {
    let cfg = short_scenario();
    let validated = gpsdo_wind_tunnel::config::ValidatedScenario::new(&cfg)?;
    let mut plant = SyntheticPlant {
        initial: gpsdo_wind_tunnel::plant::Plant::new(validated).state(),
    };
    assert!(simulate(&cfg, &mut plant, &mut SyntheticReceiver, &mut FreeRunning).is_err());
    Ok(())
}

#[test]
fn metric_grid_and_nonfinite_stability_are_rejected() -> Result<(), String> {
    assert!(stability(&[0.0, f64::NAN, 1.0, 2.0, 3.0], 1.0, 2).is_none());
    assert!(stability(&[f64::MAX, 0.0, f64::MAX], 1.0, 1).is_none());
    let cfg = short_scenario();
    let mut rows = run(&cfg)?;
    let summary = |rows, dt| summarize(rows, dt, 0.0, &[1.0], [-1.0, 1.0], 50.0);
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
    assert!(dac_transient::read_measurements("time_s,code,phase_s\n0,1,NaN\n".as_bytes()).is_err());
    assert!(
        dac_transient::read_measurements("time_s,code,phase_s\n1,1,0\n0,1,0\n".as_bytes()).is_err()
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
