//! Observation-domain GNSS receiver: dynamic geometry, error processes, RF cascade,
//! tracking-state surrogates and surveyed-position or joint position/clock WLS.
use crate::config::{ObservationMode, Receiver, Scenario};
use crate::noise::{Ou, normal, quantize, uniform};
use crate::orbit::{self, C, Vec3, add, dot, norm, scale, sub};
use std::collections::VecDeque;
use std::f64::consts::TAU;

#[derive(Debug, Clone, Copy)]
pub struct RfBudget {
    pub gain_db: f64,
    pub noise_figure_db: f64,
    pub implementation_loss_db: f64,
}
pub fn rf_budget(rx: &Receiver) -> RfBudget {
    let mut gain = 1.0;
    let mut factor = 1.0;
    let mut loss = 0.0;
    for stage in &rx.stages {
        factor += (10.0_f64.powf(stage.noise_figure_db / 10.0) - 1.0) / gain;
        gain *= 10.0_f64.powf(stage.gain_db / 10.0);
        loss += stage.implementation_loss_db;
    }
    RfBudget {
        gain_db: 10.0 * gain.log10(),
        noise_figure_db: 10.0 * factor.log10(),
        implementation_loss_db: loss,
    }
}

#[derive(Debug, Default)]
struct Channel {
    orbit: [Ou; 3],
    clock: Ou,
    multipath: Ou,
    dll_noise: Ou,
    pll_noise: Ou,
    acquisition_elapsed: f64,
    locked: bool,
    code_track: Option<f64>,
    carrier_track: Option<f64>,
    prev_carrier: Option<f64>,
    physical_carrier: Option<f64>,
    residual_rate_hz: Option<f64>,
    hatch: Option<f64>,
    hatch_age: f64,
}
impl Channel {
    fn lose_lock(&mut self) {
        self.locked = false;
        self.acquisition_elapsed = 0.0;
        self.code_track = None;
        self.carrier_track = None;
        self.prev_carrier = None;
        self.physical_carrier = None;
        self.residual_rate_hz = None;
        self.hatch = None;
        self.hatch_age = 0.0;
        self.dll_noise = Ou::default();
        self.pll_noise = Ou::default();
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Observation {
    pub sat_id: u32,
    pub elevation_deg: f64,
    pub cn0_dbhz: f64,
    pub line_of_sight: Vec3,
    /// Observation minus predicted geometric range, in meters.
    pub code_residual_m: f64,
    pub carrier_residual_m: f64,
    pub range_rate_residual_mps: Option<f64>,
    pub code_sigma_m: f64,
    pub rate_sigma_mps: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Fix {
    pub time_s: f64,
    pub phase_s: f64,
    pub frequency: Option<f64>,
    pub phase_sigma_s: f64,
    pub frequency_sigma: Option<f64>,
    pub satellites: usize,
    pub position_delta_m: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub struct ReceiverEpoch {
    pub phase_s: f64,
    pub fractional_frequency: f64,
    pub temperature_c: f64,
    pub extra_delay_s: f64,
    pub sample: u64,
    pub time_s: f64,
    pub dt: f64,
    pub outage: bool,
}
pub trait TimingReceiver {
    fn observe(&mut self, epoch: ReceiverEpoch) -> Option<Fix>;
}

pub struct GnssReceiver<'a> {
    cfg: &'a Scenario,
    channels: Vec<Channel>,
    site: Vec3,
    assumed_site: Vec3,
    up: Vec3,
    budget: RfBudget,
    iono: Ou,
    tropo: Ou,
    common_clock: Ou,
    rf_delay: Vec<Ou>,
    observations: Vec<Observation>,
    queue: VecDeque<Option<Fix>>,
}

impl<'a> GnssReceiver<'a> {
    pub fn new(cfg: &'a Scenario) -> Self {
        let (site, up) = orbit::site_ecef(&cfg.site);
        let count = if cfg.sky.recorded.tracks.is_empty() {
            (cfg.sky.planes * cfg.sky.satellites_per_plane) as usize
        } else {
            cfg.sky.recorded.tracks.len()
        };
        Self {
            cfg,
            channels: (0..count).map(|_| Channel::default()).collect(),
            site,
            assumed_site: add(site, cfg.site.survey_error_m),
            up,
            budget: rf_budget(&cfg.rx),
            iono: Ou::default(),
            tropo: Ou::default(),
            common_clock: Ou::default(),
            rf_delay: vec![Ou::default(); cfg.rx.stages.len()],
            observations: Vec::with_capacity(count),
            queue: VecDeque::new(),
        }
    }

    pub fn observations(&self) -> &[Observation] {
        &self.observations
    }

    fn measure(&mut self, epoch: ReceiverEpoch) -> Option<Fix> {
        let ReceiverEpoch {
            phase_s,
            fractional_frequency,
            temperature_c,
            extra_delay_s,
            sample,
            time_s,
            dt,
            outage,
        } = epoch;
        let s = &self.cfg.sky;
        let r = &self.cfg.rx;
        let seed = self.cfg.seed;
        let z = |source, channel| normal(seed, source, channel, sample);
        let iono = self.iono.advance(
            s.ionosphere_sigma_m,
            s.atmosphere_correlation_s,
            dt,
            z(1, 0),
        );
        let tropo = self.tropo.advance(
            s.troposphere_sigma_m,
            s.atmosphere_correlation_s,
            dt,
            z(2, 0),
        );
        let common = self.common_clock.advance(
            s.common_clock_sigma_s,
            s.common_clock_correlation_s,
            dt,
            z(3, 0),
        );
        let mut delay = extra_delay_s - r.calibrated_delay_s;
        for (i, (state, stage)) in self.rf_delay.iter_mut().zip(&r.stages).enumerate() {
            delay += stage.delay_s
                + stage.delay_tempco_s_per_k * (temperature_c - self.cfg.thermal.ambient_c)
                + state.advance(
                    stage.delay_noise_s,
                    stage.delay_correlation_s,
                    dt,
                    z(4, i as u64),
                );
        }
        self.observations.clear();
        for (i, ch) in self.channels.iter_mut().enumerate() {
            let id = i as u32;
            let key = i as u64;
            let error = std::array::from_fn(|axis| {
                ch.orbit[axis].advance(
                    s.ephemeris_sigma_m,
                    s.ephemeris_correlation_s,
                    dt,
                    z(10 + axis as u64, key),
                )
            });
            let clock = ch.clock.advance(
                s.satellite_clock_sigma_s,
                s.satellite_clock_correlation_s,
                dt,
                z(13, key),
            );
            let mp = ch.multipath.advance(
                s.multipath_sigma_m,
                s.multipath_correlation_s,
                dt,
                z(14, key),
            );
            let (predicted, truth, clock_residual) = if let Some(track) = s.recorded.tracks.get(i) {
                let epoch = time_s + s.recorded.start_offset_s;
                let model = if track.model.is_empty() {
                    &track.truth
                } else {
                    &track.model
                };
                let truth = crate::ephemeris::receive(epoch, self.site, |t| {
                    crate::ephemeris::interpolate(&track.truth, t, s.recorded.max_gap_s)
                });
                let predicted = crate::ephemeris::receive(epoch, self.assumed_site, |t| {
                    crate::ephemeris::interpolate(model, t, s.recorded.max_gap_s)
                });
                let Some((truth, predicted)) = truth.zip(predicted) else {
                    ch.lose_lock();
                    continue;
                };
                (
                    predicted.position_m,
                    truth.position_m,
                    truth.clock_s - predicted.clock_s,
                )
            } else {
                {
                    let nominal = orbit::received_position(s, id, time_s, self.site);
                    let predicted = if self.cfg.site.survey_error_m.iter().all(|&x| x == 0.0) {
                        nominal
                    } else {
                        orbit::received_position(s, id, time_s, self.assumed_site)
                    };
                    (predicted, nominal, 0.0)
                }
            };
            let actual = add(truth, error);
            let true_vector = sub(actual, self.site);
            let true_distance = norm(true_vector);
            let sin_el = dot(scale(true_vector, 1.0 / true_distance), self.up).clamp(-1.0, 1.0);
            if outage || sin_el < self.cfg.site.elevation_mask_deg.to_radians().sin() {
                ch.lose_lock();
                continue;
            }
            let cn0_dbhz = s.zenith_cn0_dbhz + 10.0 * sin_el.max(0.01).log10()
                - self.budget.noise_figure_db
                - self.budget.implementation_loss_db
                - r.interference_loss_db;
            if cn0_dbhz < r.tracking_cn0_dbhz || (!ch.locked && cn0_dbhz < r.acquisition_cn0_dbhz) {
                ch.lose_lock();
                continue;
            }
            if ch.locked
                && uniform(seed, 15, key, sample) < -(-r.cycle_slip_rate_per_s * dt).exp_m1()
            {
                ch.lose_lock();
            }
            if !ch.locked {
                if (fractional_frequency * r.carrier_hz).abs() > r.acquisition_search_hz {
                    ch.lose_lock();
                    continue;
                }
                ch.acquisition_elapsed += dt;
                if ch.acquisition_elapsed < r.acquisition_s {
                    continue;
                }
                ch.locked = true;
            }
            let estimated_vector = sub(predicted, self.assumed_site);
            let los = scale(estimated_vector, 1.0 / norm(estimated_vector));
            // Exact stable range difference: (|a|^2-|b|^2)/(|a|+|b|).
            let geometric = dot(
                sub(true_vector, estimated_vector),
                add(true_vector, estimated_vector),
            ) / (true_distance + norm(estimated_vector));
            let nondispersive = geometric
                + C * (phase_s - clock - clock_residual - common + delay)
                + tropo / sin_el;
            let code = nondispersive + iono / sin_el + mp / sin_el;
            let carrier = nondispersive - iono / sin_el + s.carrier_multipath_ratio * mp / sin_el;
            let residual_rate = ch
                .physical_carrier
                .map_or(fractional_frequency * r.carrier_hz, |last| {
                    (carrier - last) / dt * r.carrier_hz / C
                });
            if residual_rate.abs() > r.tracking_residual_limit_hz
                || ch.residual_rate_hz.is_some_and(|last| {
                    (residual_rate - last).abs() / dt > r.tracking_slew_limit_hz_per_s
                })
            {
                ch.lose_lock();
                continue;
            }
            ch.physical_carrier = Some(carrier);
            ch.residual_rate_hz = Some(residual_rate);
            let cn0 = 10.0_f64.powf(cn0_dbhz / 10.0);
            let wavelength = C / r.carrier_hz;
            // Small-error thermal approximations; effective code RMS bandwidth represents
            // modulation, correlator and front-end bandwidth, not RF carrier frequency.
            let code_sigma =
                C / (TAU * r.code_rms_bandwidth_hz) * (r.dll_bandwidth_hz / cn0).sqrt();
            let carrier_sigma = wavelength / TAU
                * (r.pll_bandwidth_hz / cn0 * (1.0 + 1.0 / (2.0 * r.coherent_integration_s * cn0)))
                    .sqrt();
            let dll_tau = 1.0 / (4.0 * r.dll_bandwidth_hz);
            let pll_tau = 1.0 / (4.0 * r.pll_bandwidth_hz);
            let track = |prev: Option<f64>, target: f64, tau: f64| {
                prev.map_or(target, |v| v + -(-dt / tau).exp_m1() * (target - v))
            };
            let code_track = track(ch.code_track, code, dll_tau);
            let carrier_track = track(ch.carrier_track, carrier, pll_tau);
            ch.code_track = Some(code_track);
            ch.carrier_track = Some(carrier_track);
            let raw_code = code_track + ch.dll_noise.advance(code_sigma, dll_tau, dt, z(16, key));
            let raw_carrier =
                carrier_track + ch.pll_noise.advance(carrier_sigma, pll_tau, dt, z(17, key));
            let delta = ch.prev_carrier.map(|previous| raw_carrier - previous);
            let rate = delta.map(|d| d / dt);
            let code_residual = match r.measurement_mode {
                ObservationMode::Code => raw_code,
                ObservationMode::CarrierSmoothedCode => {
                    ch.hatch_age = (ch.hatch_age + dt).min(r.hatch_window_s);
                    let alpha = (dt / ch.hatch_age).min(1.0);
                    ch.hatch.zip(delta).map_or(raw_code, |(old, d)| {
                        alpha * raw_code + (1.0 - alpha) * (old + d)
                    })
                }
            };
            ch.hatch = Some(code_residual);
            ch.prev_carrier = Some(raw_carrier);
            // Do not assume smoothed samples are independent: model a thermal floor plus
            // satellite/propagation terms for epoch weighting, not a calibrated covariance.
            let sigma = (code_sigma.powi(2)
                + s.ephemeris_sigma_m.powi(2)
                + (C * s.satellite_clock_sigma_s).powi(2)
                + (s.ionosphere_sigma_m / sin_el).powi(2)
                + (s.multipath_sigma_m / sin_el).powi(2)
                + (s.troposphere_sigma_m / sin_el).powi(2))
            .sqrt()
            .max(1e-6);
            let rate_sigma = (2.0 * carrier_sigma.powi(2)
                + 2.0
                    * s.ephemeris_sigma_m.powi(2)
                    * (-(-dt / s.ephemeris_correlation_s).exp_m1())
                + 2.0
                    * (C * s.satellite_clock_sigma_s).powi(2)
                    * (-(-dt / s.satellite_clock_correlation_s).exp_m1())
                + 2.0
                    * ((s.ionosphere_sigma_m / sin_el).powi(2)
                        + (s.troposphere_sigma_m / sin_el).powi(2))
                    * (-(-dt / s.atmosphere_correlation_s).exp_m1()))
            .sqrt()
                / dt;
            self.observations.push(Observation {
                sat_id: id,
                elevation_deg: sin_el.asin().to_degrees(),
                cn0_dbhz,
                line_of_sight: los,
                code_residual_m: code_residual,
                carrier_residual_m: raw_carrier,
                range_rate_residual_mps: rate,
                code_sigma_m: sigma,
                rate_sigma_mps: rate_sigma.max(1e-9),
            });
        }
        if self.observations.len() < r.min_satellites as usize {
            return None;
        }
        let (solution, var) = solve(&self.observations, r.estimate_position, false)?;
        let frequency = solve(&self.observations, r.estimate_position, true);
        let phase = quantize(
            solution[0] / C + r.timestamp_jitter_s * z(18, 0),
            r.timestamp_resolution_s,
        );
        Some(Fix {
            time_s,
            phase_s: phase,
            frequency: frequency.map(|(v, _)| v[0] / C),
            phase_sigma_s: (var / C.powi(2)
                + r.timestamp_jitter_s.powi(2)
                + r.timestamp_resolution_s.powi(2) / 12.0
                + s.common_clock_sigma_s.powi(2))
            .sqrt(),
            frequency_sigma: frequency.map(|(_, v)| {
                (v / C.powi(2)
                    + 2.0
                        * s.common_clock_sigma_s.powi(2)
                        * (-(-dt / s.common_clock_correlation_s).exp_m1())
                        / dt.powi(2))
                .sqrt()
            }),
            satellites: self.observations.len(),
            position_delta_m: [solution[1], solution[2], solution[3]],
        })
    }
}

impl TimingReceiver for GnssReceiver<'_> {
    fn observe(&mut self, epoch: ReceiverEpoch) -> Option<Fix> {
        let fix = self.measure(epoch);
        self.queue.push_back(fix);
        if self.queue.len() > self.cfg.rx.latency_epochs as usize {
            self.queue.pop_front().flatten()
        } else {
            None
        }
    }
}

/// Weighted normal equations with a pivoted inverse for a small, dimensionless
/// geometry system. Position columns are -LOS; clock is expressed in meters.
pub fn solve(obs: &[Observation], position: bool, rate: bool) -> Option<([f64; 4], f64)> {
    let n = if position { 4 } else { 1 };
    let mut a = [[0.0; 9]; 4];
    let mut count = 0;
    for o in obs {
        let (v, sigma) = if rate {
            (
                if let Some(v) = o.range_rate_residual_mps {
                    v
                } else {
                    continue;
                },
                o.rate_sigma_mps,
            )
        } else {
            (o.code_residual_m, o.code_sigma_m)
        };
        let row = [
            1.0,
            -o.line_of_sight[0],
            -o.line_of_sight[1],
            -o.line_of_sight[2],
        ];
        let w = 1.0 / sigma.powi(2);
        for i in 0..n {
            for j in 0..n {
                a[i][j] += w * row[i] * row[j];
            }
            a[i][8] += w * row[i] * v;
        }
        count += 1;
    }
    if count < n {
        return None;
    }
    let norm = a[0][0];
    for i in 0..n {
        a[i][4 + i] = 1.0;
    }
    for k in 0..n {
        let pivot = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[pivot][k].abs() < 1e-12 * norm || norm <= 0.0 {
            return None;
        }
        a.swap(pivot, k);
        let d = a[k][k];
        for v in &mut a[k] {
            *v /= d;
        }
        let row = a[k];
        for i in 0..n {
            if i != k {
                let f = a[i][k];
                for j in 0..9 {
                    a[i][j] -= f * row[j];
                }
            }
        }
    }
    let x = std::array::from_fn(|i| if i < n { a[i][8] } else { 0.0 });
    Some((x, a[0][4]))
}
