//! SI units except where a field explicitly specifies a different unit.
use crate::numeric::count_f64;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Scenario {
    pub duration_s: f64,
    pub step_s: f64,
    pub receiver_period_steps: u32,
    pub warmup_s: f64,
    pub seed: u64,
    pub site: Site,
    pub sky: Sky,
    pub rx: Receiver,
    pub oscillator: Oscillator,
    pub thermal: Thermal,
    pub controller: Controller,
    pub outages: Vec<Outage>,
    pub couplings: Vec<crate::coupling::Coupling>,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            duration_s: 86_400.0,
            step_s: 1.0,
            receiver_period_steps: 1,
            warmup_s: 7_200.0,
            seed: 1,
            site: Site::default(),
            sky: Sky::default(),
            rx: Receiver::default(),
            oscillator: Oscillator::default(),
            thermal: Thermal::default(),
            controller: Controller::default(),
            outages: vec![],
            couplings: vec![],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Site {
    pub latitude_deg: f64,
    pub longitude_deg: f64,
    pub altitude_m: f64,
    /// Surveyed position minus actual position, in ECEF meters.
    pub survey_error_m: [f64; 3],
    pub elevation_mask_deg: f64,
}
impl Default for Site {
    fn default() -> Self {
        Self {
            latitude_deg: 52.4,
            longitude_deg: 16.9,
            altitude_m: 80.0,
            survey_error_m: [0.0; 3],
            elevation_mask_deg: 10.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Sky {
    pub planes: u32,
    pub satellites_per_plane: u32,
    pub orbit_radius_m: f64,
    pub inclination_deg: f64,
    pub orbit_phase_deg: f64,
    pub eccentricity: f64,
    pub ephemeris_sigma_m: f64,
    pub ephemeris_correlation_s: f64,
    pub satellite_clock_sigma_s: f64,
    pub satellite_clock_correlation_s: f64,
    pub common_clock_sigma_s: f64,
    pub common_clock_correlation_s: f64,
    /// Zenith ionospheric residual at GPS L1, not slant delay.
    pub ionosphere_sigma_m: f64,
    pub ionosphere_shell_height_m: f64,
    pub troposphere_sigma_m: f64,
    pub atmosphere_correlation_s: f64,
    pub multipath: crate::multipath::Model,
    pub zenith_cn0_dbhz: f64,
    pub recorded: crate::ephemeris::RecordedSky,
}
impl Default for Sky {
    fn default() -> Self {
        Self {
            planes: 6,
            satellites_per_plane: 4,
            orbit_radius_m: 26_560_000.0,
            inclination_deg: 55.0,
            orbit_phase_deg: 13.0,
            eccentricity: 0.01,
            ephemeris_sigma_m: 0.7,
            ephemeris_correlation_s: 7200.0,
            satellite_clock_sigma_s: 1.5e-9,
            satellite_clock_correlation_s: 1800.0,
            common_clock_sigma_s: 0.3e-9,
            common_clock_correlation_s: 3600.0,
            ionosphere_sigma_m: 0.5,
            ionosphere_shell_height_m: 350_000.0,
            troposphere_sigma_m: 0.1,
            atmosphere_correlation_s: 900.0,
            multipath: crate::multipath::Model::default(),
            zenith_cn0_dbhz: 46.0,
            recorded: crate::ephemeris::RecordedSky::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RfStage {
    pub name: String,
    pub gain_db: f64,
    pub noise_figure_db: f64,
    pub implementation_loss_db: f64,
    pub delay_s: f64,
    pub delay_tempco_s_per_k: f64,
    pub delay_noise_s: f64,
    pub delay_correlation_s: f64,
}
impl Default for RfStage {
    fn default() -> Self {
        Self {
            name: "stage".into(),
            gain_db: 0.0,
            noise_figure_db: 0.0,
            implementation_loss_db: 0.0,
            delay_s: 0.0,
            delay_tempco_s_per_k: 0.0,
            delay_noise_s: 0.0,
            delay_correlation_s: 60.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationMode {
    Code,
    CarrierSmoothedCode,
}

/// Independent signal tracking parameters for one RF frequency. Shared RF
/// delay and noise figure remain in `Receiver::stages`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Signal {
    pub carrier_hz: f64,
    pub code_rms_bandwidth_hz: f64,
    pub dll_bandwidth_hz: f64,
    pub pll_bandwidth_hz: f64,
    pub coherent_integration_s: f64,
    /// Relative received C/N0 (including signal-specific front-end loss).
    pub cn0_offset_db: f64,
    pub elevation_gain: crate::elevation::Gain,
    /// Uncalibrated residual code and carrier delays after signal-specific
    /// satellite/receiver bias correction, in seconds.
    pub code_bias_s: f64,
    pub carrier_bias_s: f64,
    pub cycle_slip_rate_per_s: f64,
}
impl Default for Signal {
    fn default() -> Self {
        Self {
            carrier_hz: 1_575_420_000.0,
            code_rms_bandwidth_hz: 1.0e6,
            dll_bandwidth_hz: 0.5,
            pll_bandwidth_hz: 10.0,
            coherent_integration_s: 0.02,
            cn0_offset_db: 0.0,
            elevation_gain: crate::elevation::Gain::default(),
            code_bias_s: 0.0,
            carrier_bias_s: 0.0,
            cycle_slip_rate_per_s: 1e-5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Receiver {
    pub source: crate::replay::ReferenceSource,
    pub stages: Vec<RfStage>,
    /// One signal uses single-frequency timing. Two or more select a
    /// first-order ionosphere-free combination of simultaneously locked bands.
    pub signals: Vec<Signal>,
    pub acquisition_cn0_dbhz: f64,
    pub tracking_cn0_dbhz: f64,
    pub acquisition_s: f64,
    pub acquisition_search_hz: f64,
    pub tracking_residual_limit_hz: f64,
    pub tracking_slew_limit_hz_per_s: f64,
    pub measurement_mode: ObservationMode,
    pub hatch_window_s: f64,
    pub min_satellites: u32,
    pub timestamp_resolution_s: f64,
    pub timestamp_jitter_s: f64,
    pub calibrated_delay_s: f64,
    pub interference_loss_db: f64,
    pub latency_epochs: u32,
    pub nav_decode_latency_s: f64,
    pub estimate_position: bool,
}
impl Receiver {
    fn validate(&self, period_s: f64) -> Result<(), String> {
        if self.min_satellites == 0
            || self.acquisition_cn0_dbhz < self.tracking_cn0_dbhz
            || self.latency_epochs > 10000
            || self.stages.len() > 128
            || self.signals.is_empty()
            || self.signals.len() > crate::signal::MAX_SIGNALS
            || self.signals.iter().any(|b| {
                ![
                    b.carrier_hz,
                    b.code_rms_bandwidth_hz,
                    b.dll_bandwidth_hz,
                    b.pll_bandwidth_hz,
                    b.coherent_integration_s,
                    b.cn0_offset_db,
                    b.code_bias_s,
                    b.carrier_bias_s,
                    b.cycle_slip_rate_per_s,
                ]
                .into_iter()
                .all(f64::is_finite)
                    || !(1e8..=1e10).contains(&b.carrier_hz)
                    || b.code_rms_bandwidth_hz <= 0.0
                    || b.dll_bandwidth_hz <= 0.0
                    || b.pll_bandwidth_hz <= 0.0
                    || b.coherent_integration_s <= 0.0
                    || b.coherent_integration_s > period_s
                    || b.cn0_offset_db.abs() > 100.0
                    || b.cycle_slip_rate_per_s < 0.0
            })
            || self.signals.iter().enumerate().any(|(i, b)| {
                self.signals[..i]
                    .iter()
                    .any(|a| (a.carrier_hz / b.carrier_hz - 1.0).abs() < 1e-4)
            })
            || crate::signal::weights(&self.signals, crate::signal::full_mask(self.signals.len()))
                .is_none()
            || self.stages.iter().any(|x| {
                ![
                    x.gain_db,
                    x.noise_figure_db,
                    x.implementation_loss_db,
                    x.delay_s,
                    x.delay_tempco_s_per_k,
                    x.delay_noise_s,
                    x.delay_correlation_s,
                ]
                .into_iter()
                .all(f64::is_finite)
                    || x.noise_figure_db < 0.0
                    || x.implementation_loss_db < 0.0
                    || x.delay_noise_s < 0.0
                    || x.delay_correlation_s <= 0.0
                    || x.gain_db.abs() > 100.0
                    || x.noise_figure_db > 100.0
            })
        {
            return Err("invalid receiver RF stage or signal parameters".into());
        }
        for signal in &self.signals {
            signal.elevation_gain.validate()?;
        }
        Ok(())
    }
}

impl Default for Receiver {
    fn default() -> Self {
        Self {
            source: crate::replay::ReferenceSource::Model,
            stages: vec![
                RfStage {
                    name: "antenna_lna".into(),
                    gain_db: 22.0,
                    noise_figure_db: 1.0,
                    ..RfStage::default()
                },
                RfStage {
                    name: "cable".into(),
                    gain_db: -3.0,
                    noise_figure_db: 3.0,
                    delay_s: 25e-9,
                    delay_tempco_s_per_k: 15e-12,
                    ..RfStage::default()
                },
                RfStage {
                    name: "front_end_adc".into(),
                    gain_db: 20.0,
                    noise_figure_db: 5.0,
                    implementation_loss_db: 1.0,
                    ..RfStage::default()
                },
            ],
            signals: vec![Signal::default()],
            acquisition_cn0_dbhz: 30.0,
            tracking_cn0_dbhz: 26.0,
            acquisition_s: 5.0,
            acquisition_search_hz: 10000.0,
            tracking_residual_limit_hz: 1000.0,
            tracking_slew_limit_hz_per_s: 1000.0,
            measurement_mode: ObservationMode::CarrierSmoothedCode,
            hatch_window_s: 100.0,
            min_satellites: 4,
            timestamp_resolution_s: 0.5e-9,
            timestamp_jitter_s: 0.2e-9,
            calibrated_delay_s: 25e-9,
            interference_loss_db: 0.0,
            latency_epochs: 0,
            nav_decode_latency_s: 30.0,
            estimate_position: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Oscillator {
    pub nominal_hz: f64,
    pub initial_phase_s: f64,
    pub initial_fractional_frequency: f64,
    /// One-second averaged white FM standard deviation.
    pub white_fm_1s: f64,
    /// Random-walk FM diffusion, fractional frequency / sqrt(second).
    pub rw_fm: f64,
    /// Standard deviation of each log-spaced OU flicker approximation pole.
    pub flicker_fm_per_pole: f64,
    pub flicker_tau_s: Vec<f64>,
    /// Per-pole amplitude relative to the common flicker scale; empty means all unity.
    pub flicker_relative_amplitudes: Vec<f64>,
    pub aging_per_s: f64,
    pub turnover_c: f64,
    pub linear_tempco_per_k: f64,
    pub quadratic_tempco_per_k2: f64,
    pub cubic_tempco_per_k3: f64,
    pub supply_tempco_per_v: f64,
    pub supply_noise_v: f64,
    pub supply_correlation_s: f64,
    pub actuator_range: f64,
    pub actuator_step: f64,
    pub actuator_modulation: crate::actuator::Modulation,
    /// Actual measured steady-state DAC transfer, before residual gain error.
    pub actuator_transfer: crate::actuator_curve::Curve,
    /// Known calibration used to choose codes and predict nominal tuning.
    pub actuator_calibration: crate::actuator_curve::Curve,
    pub actuator_dynamic_calibration: crate::actuator_curve::DynamicCalibration,
    pub actuator_switch_signed_phase_s_per_lsb: f64,
    pub actuator_switching_poles: Vec<crate::actuator_curve::SwitchingPole>,
    /// Signed equivalent clock phase increment per absolute DAC LSB change.
    pub actuator_switch_phase_s_per_lsb: f64,
    pub actuator_gain: f64,
    pub actuator_tau_s: f64,
    pub actuator_noise: f64,
}
impl Oscillator {
    #[must_use = "the returned amplitude sets the noise power of this pole"]
    pub fn flicker_amplitude(&self, index: usize) -> f64 {
        self.flicker_fm_per_pole
            * self
                .flicker_relative_amplitudes
                .get(index)
                .copied()
                .unwrap_or(1.0)
    }
}
impl Default for Oscillator {
    fn default() -> Self {
        Self {
            nominal_hz: 26e6,
            initial_phase_s: 0.0,
            initial_fractional_frequency: 1e-8,
            white_fm_1s: 2e-11,
            rw_fm: 2e-13,
            flicker_fm_per_pole: 3e-12,
            flicker_tau_s: vec![1.0, 10.0, 100.0, 1000.0, 10000.0],
            flicker_relative_amplitudes: Vec::new(),
            aging_per_s: 1e-15,
            turnover_c: 55.0,
            linear_tempco_per_k: 1e-10,
            quadratic_tempco_per_k2: 5e-11,
            cubic_tempco_per_k3: 0.0,
            supply_tempco_per_v: 1e-9,
            supply_noise_v: 1e-3,
            supply_correlation_s: 30.0,
            actuator_range: 1e-6,
            actuator_step: 2.4e-10,
            actuator_modulation: crate::actuator::Modulation::default(),
            actuator_transfer: crate::actuator_curve::Curve::default(),
            actuator_calibration: crate::actuator_curve::Curve::default(),
            actuator_dynamic_calibration: crate::actuator_curve::DynamicCalibration::default(),
            actuator_switch_signed_phase_s_per_lsb: 0.0,
            actuator_switching_poles: Vec::new(),
            actuator_switch_phase_s_per_lsb: 0.0,
            actuator_gain: 1.0,
            actuator_tau_s: 2.0,
            actuator_noise: 1e-12,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Thermal {
    pub ambient_c: f64,
    pub ambient_daily_amplitude_k: f64,
    pub ambient_noise_k: f64,
    pub ambient_noise_correlation_s: f64,
    pub ambient_period_s: f64,
    pub initial_oven_c: f64,
    pub setpoint_c: f64,
    pub oven_tau_s: f64,
    pub crystal_tau_s: f64,
    pub heater_k_per_w: f64,
    pub heater_max_w: f64,
    pub heater_min_w: f64,
    pub heater_step_w: f64,
    pub sensor_noise_k: f64,
    pub sensor_bias_k: f64,
    pub sensor_resolution_k: f64,
    pub kp_w_per_k: f64,
    pub ki_w_per_k_s: f64,
}
impl Default for Thermal {
    fn default() -> Self {
        Self {
            ambient_c: 22.0,
            ambient_daily_amplitude_k: 5.0,
            ambient_noise_k: 0.2,
            ambient_noise_correlation_s: 300.0,
            ambient_period_s: 86400.0,
            initial_oven_c: 55.0,
            setpoint_c: 55.0,
            oven_tau_s: 100.0,
            crystal_tau_s: 20.0,
            heater_k_per_w: 30.0,
            heater_max_w: 3.0,
            heater_min_w: 0.0,
            heater_step_w: 0.001,
            sensor_noise_k: 0.003,
            sensor_bias_k: 0.0,
            sensor_resolution_k: 0.001,
            kp_w_per_k: 0.2,
            ki_w_per_k_s: 0.001,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlMode {
    FreeRunning,
    Pi,
    Kalman,
}

/// Independent stationary frequency component in the controller prior.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OuPrior {
    pub correlation_s: f64,
    pub sigma: f64,
}

pub(crate) const MAX_CONTROLLER_OU_MODES: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Controller {
    pub mode: ControlMode,
    pub natural_period_s: f64,
    pub damping: f64,
    pub kalman_frequency_rw: f64,
    pub kalman_ou_modes: Vec<OuPrior>,
    pub kalman_phase_white_fm: f64,
    pub kalman_measurement_floor_s: f64,
    pub kalman_initial_frequency_sigma: f64,
    pub kalman_initial_phase_sigma_s: f64,
}
impl Controller {
    fn validate_prior(&self) -> Result<(), String> {
        if self.kalman_ou_modes.len() > MAX_CONTROLLER_OU_MODES
            || self.kalman_ou_modes.iter().any(|p| {
                !p.correlation_s.is_finite()
                    || p.correlation_s <= 0.0
                    || !p.sigma.is_finite()
                    || p.sigma <= 0.0
                    || !p.sigma.powi(2).is_finite()
            })
            || !self.kalman_initial_phase_sigma_s.powi(2).is_finite()
            || !self.kalman_initial_frequency_sigma.powi(2).is_finite()
        {
            return Err("invalid Kalman prior or unrepresentable initial covariance".into());
        }
        Ok(())
    }
}

impl Default for Controller {
    fn default() -> Self {
        Self {
            mode: ControlMode::Pi,
            natural_period_s: 1800.0,
            damping: 0.8,
            kalman_frequency_rw: 2e-13,
            kalman_ou_modes: Vec::new(),
            kalman_phase_white_fm: 2e-11,
            kalman_measurement_floor_s: 1e-9,
            kalman_initial_frequency_sigma: 1e-7,
            kalman_initial_phase_sigma_s: 1e-6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outage {
    pub start_s: f64,
    pub end_s: f64,
}

/// Borrowed scenario whose numerical and workload invariants have been checked.
#[derive(Clone, Copy)]
pub struct ValidatedScenario<'a> {
    scenario: &'a Scenario,
    seed: u64,
}

impl<'a> ValidatedScenario<'a> {
    /// Validate a scenario before constructing simulation components.
    ///
    /// # Errors
    /// The scenario violates a numerical or workload invariant.
    pub fn new(scenario: &'a Scenario) -> Result<Self, String> {
        scenario.validate()?;
        Ok(Self {
            scenario,
            seed: scenario.seed,
        })
    }

    /// Access the immutable validated configuration.
    #[must_use = "the returned reference is the validated configuration"]
    pub const fn get(self) -> &'a Scenario {
        self.scenario
    }

    /// The seed is independent of all validated configuration invariants.
    pub(crate) const fn with_seed(self, seed: u64) -> Self {
        Self { seed, ..self }
    }

    pub(crate) const fn seed(self) -> u64 {
        self.seed
    }
}

impl Scenario {
    /// Validate numerical invariants and bound allocations before simulation.
    ///
    /// # Errors
    /// Invalid, nonfinite or mutually inconsistent scenario parameters or workload dimensions.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_scalar_domains()?;
        let sky = &self.sky;
        sky.recorded.validate()?;
        crate::coupling::validate(&self.couplings)?;
        let receiver = &self.rx;
        if let crate::replay::ReferenceSource::Replay { trace } = &receiver.source {
            trace.validate(self.step_s * f64::from(self.receiver_period_steps))?;
            if trace.start_s > self.duration_s
                || f64::mul_add(
                    trace.period_s,
                    count_f64(trace.samples.len() - 1),
                    trace.start_s,
                ) < self.step_s * f64::from(self.receiver_period_steps)
            {
                return Err("empirical replay does not overlap receiver epochs".into());
            }
        }

        let oscillator = &self.oscillator;
        let thermal = &self.thermal;
        let epochs = self.duration_s / self.step_s;
        if epochs > 10_000_000.0
            || epochs < 3.0
            || (epochs - epochs.round()).abs() > 1e-7
            || self.warmup_s >= 2.0f64.mul_add(-self.step_s, self.duration_s)
            || self.receiver_period_steps == 0
            || f64::from(self.receiver_period_steps) > epochs
            || self.site.latitude_deg.abs() > 90.0
            || !(0.0..90.0).contains(&self.site.elevation_mask_deg)
            || thermal.heater_max_w < thermal.heater_min_w
            || (!oscillator.flicker_relative_amplitudes.is_empty()
                && oscillator.flicker_relative_amplitudes.len() != oscillator.flicker_tau_s.len())
            || oscillator
                .flicker_relative_amplitudes
                .iter()
                .any(|&a| a < 0.0 || !(a * oscillator.flicker_fm_per_pole).is_finite())
            || oscillator.flicker_tau_s.len() > 128
            || oscillator
                .flicker_tau_s
                .iter()
                .any(|&x| !x.is_finite() || x <= 0.0)
            || self.outages.iter().any(|x| {
                !x.start_s.is_finite()
                    || !x.end_s.is_finite()
                    || x.start_s < 0.0
                    || x.end_s <= x.start_s
            })
        {
            return Err("configuration outside supported numerical domain".into());
        }
        self.controller.validate_prior()?;
        crate::orbit::validate(sky)?;
        crate::actuator::Actuator::validate(oscillator, self.duration_s)?;
        receiver.validate(self.step_s * f64::from(self.receiver_period_steps))?;
        sky.multipath.resolve(&receiver.signals)?;
        Ok(())
    }
    fn validate_scalar_domains(&self) -> Result<(), String> {
        let sky = &self.sky;
        let receiver = &self.rx;
        let oscillator = &self.oscillator;
        let thermal = &self.thermal;
        let controller = &self.controller;
        let positive = [
            self.step_s,
            self.duration_s,
            sky.orbit_radius_m,
            sky.ephemeris_correlation_s,
            sky.satellite_clock_correlation_s,
            sky.common_clock_correlation_s,
            sky.atmosphere_correlation_s,
            sky.ionosphere_shell_height_m,
            receiver.acquisition_search_hz,
            receiver.tracking_residual_limit_hz,
            receiver.tracking_slew_limit_hz_per_s,
            receiver.hatch_window_s,
            oscillator.nominal_hz,
            oscillator.supply_correlation_s,
            oscillator.actuator_range,
            oscillator.actuator_tau_s,
            thermal.ambient_noise_correlation_s,
            thermal.ambient_period_s,
            thermal.oven_tau_s,
            thermal.crystal_tau_s,
            thermal.heater_k_per_w,
            controller.natural_period_s,
            controller.damping,
            controller.kalman_measurement_floor_s,
        ];
        let nonnegative = [
            self.warmup_s,
            sky.ephemeris_sigma_m,
            sky.satellite_clock_sigma_s,
            sky.common_clock_sigma_s,
            sky.ionosphere_sigma_m,
            sky.troposphere_sigma_m,
            receiver.acquisition_s,
            receiver.nav_decode_latency_s,
            receiver.timestamp_resolution_s,
            receiver.timestamp_jitter_s,
            receiver.interference_loss_db,
            oscillator.white_fm_1s,
            oscillator.rw_fm,
            oscillator.flicker_fm_per_pole,
            oscillator.supply_noise_v,
            oscillator.actuator_step,
            oscillator.actuator_gain,
            oscillator.actuator_noise,
            thermal.ambient_daily_amplitude_k,
            thermal.ambient_noise_k,
            thermal.heater_step_w,
            thermal.sensor_noise_k,
            thermal.sensor_resolution_k,
            thermal.kp_w_per_k,
            thermal.ki_w_per_k_s,
            controller.kalman_frequency_rw,
            controller.kalman_phase_white_fm,
            controller.kalman_initial_frequency_sigma,
            controller.kalman_initial_phase_sigma_s,
        ];
        let signed = [
            self.site.latitude_deg,
            self.site.longitude_deg,
            self.site.altitude_m,
            self.site.elevation_mask_deg,
            sky.inclination_deg,
            sky.orbit_phase_deg,
            sky.eccentricity,
            sky.zenith_cn0_dbhz,
            receiver.acquisition_cn0_dbhz,
            receiver.tracking_cn0_dbhz,
            receiver.calibrated_delay_s,
            oscillator.initial_phase_s,
            oscillator.initial_fractional_frequency,
            oscillator.aging_per_s,
            oscillator.turnover_c,
            oscillator.linear_tempco_per_k,
            oscillator.quadratic_tempco_per_k2,
            oscillator.cubic_tempco_per_k3,
            oscillator.supply_tempco_per_v,
            thermal.ambient_c,
            thermal.initial_oven_c,
            thermal.setpoint_c,
            thermal.heater_max_w,
            thermal.heater_min_w,
            thermal.sensor_bias_k,
        ];
        if positive.iter().any(|&x| !x.is_finite() || x <= 0.0)
            || nonnegative.iter().any(|&x| !x.is_finite() || x < 0.0)
            || signed
                .iter()
                .chain(&self.site.survey_error_m)
                .any(|x| !x.is_finite())
        {
            return Err("configuration outside supported scalar numerical domain".into());
        }
        Ok(())
    }
}
