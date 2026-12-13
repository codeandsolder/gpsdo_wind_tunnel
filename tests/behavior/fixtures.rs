use gpsdo_wind_tunnel::config::{ControlMode, ObservationMode, Scenario};

pub(super) fn no_noise() -> Scenario {
    let mut c = Scenario {
        duration_s: 3600.0,
        warmup_s: 1800.0,
        ..Scenario::default()
    };
    c.sky.ephemeris_sigma_m = 0.0;
    c.sky.satellite_clock_sigma_s = 0.0;
    c.sky.common_clock_sigma_s = 0.0;
    c.sky.ionosphere_sigma_m = 0.0;
    c.sky.troposphere_sigma_m = 0.0;
    c.sky.multipath.zenith_scale_m = 0.0;
    c.sky.zenith_cn0_dbhz = 100.0;
    c.rx.stages.clear();
    c.rx.calibrated_delay_s = 0.0;
    c.rx.timestamp_resolution_s = 0.0;
    c.rx.timestamp_jitter_s = 0.0;
    c.rx.signals[0].cycle_slip_rate_per_s = 0.0;
    c.rx.acquisition_s = 0.0;
    c.rx.min_satellites = 1;
    c.rx.measurement_mode = ObservationMode::Code;
    c.rx.signals[0].dll_bandwidth_hz = 2.0;
    c.oscillator.white_fm_1s = 0.0;
    c.oscillator.rw_fm = 0.0;
    c.oscillator.flicker_fm_per_pole = 0.0;
    c.oscillator.aging_per_s = 0.0;
    c.oscillator.supply_noise_v = 0.0;
    c.oscillator.actuator_noise = 0.0;
    c.oscillator.actuator_step = 0.0;
    c.oscillator.linear_tempco_per_k = 0.0;
    c.oscillator.quadratic_tempco_per_k2 = 0.0;
    c.oscillator.cubic_tempco_per_k3 = 0.0;
    c.thermal.ambient_daily_amplitude_k = 0.0;
    c.thermal.ambient_noise_k = 0.0;
    c.thermal.sensor_noise_k = 0.0;
    c.thermal.sensor_resolution_k = 0.0;
    c.thermal.heater_step_w = 0.0;
    c.controller.natural_period_s = 300.0;
    c
}

pub(super) fn short_scenario() -> Scenario {
    let mut cfg = Scenario {
        duration_s: 8.0,
        warmup_s: 0.0,
        ..Scenario::default()
    };
    cfg.controller.mode = ControlMode::FreeRunning;
    cfg
}
