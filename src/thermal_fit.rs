//! Identify the exact two-node thermal plant.
//!
//! Logged ambient, heater power and temperature observations are used. Heater gain and optional sensor
//! offsets are linear parameters at each candidate time-constant pair.
use crate::numeric::Moments;
use crate::{
    config::Scenario,
    dynamics::{CascadeStep, StepCache},
    regression::Qr,
};
use serde::{Deserialize, Serialize};
use std::io::BufRead;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub provenance: String,
    pub training_end_s: f64,
    pub oven_tau_candidates_s: Vec<f64>,
    /// Empty means no crystal sensor; the existing crystal pole is not fitted.
    pub crystal_tau_candidates_s: Vec<f64>,
    pub oven_measurement_sigma_k: f64,
    pub crystal_measurement_sigma_k: f64,
    pub fit_oven_sensor_offset: bool,
    pub fit_crystal_sensor_offset: bool,
    /// Only apply a fitted oven offset if the ambient reference is calibrated.
    pub apply_oven_sensor_offset: bool,
}
#[derive(Debug, Clone, Copy)]
pub struct Measurement {
    pub time_s: f64,
    /// Inputs held over [`time_s,next` timestamp).
    pub ambient_c: f64,
    pub heater_w: f64,
    pub oven_c: Option<f64>,
    pub crystal_c: Option<f64>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    pub oven_tau_s: f64,
    pub crystal_tau_s: Option<f64>,
    pub training_normalized_rms: Option<f64>,
    pub rejected: Option<String>,
}
#[derive(Debug, Clone, Copy, Serialize)]
pub struct SensorError {
    pub count: usize,
    pub bias_k: f64,
    pub rms_k: f64,
}
#[derive(Debug, Clone, Serialize)]
pub struct Validation {
    pub oven: SensorError,
    pub crystal: Option<SensorError>,
    pub normalized_rms: f64,
}
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub options: Options,
    pub oven_tau_s: f64,
    pub crystal_tau_s: Option<f64>,
    pub heater_k_per_w: f64,
    pub oven_sensor_offset_k: f64,
    pub crystal_sensor_offset_k: Option<f64>,
    pub initial_oven_c: f64,
    pub initial_crystal_c: Option<f64>,
    pub normalized_qr_min_diagonal: f64,
    pub training: Validation,
    pub heldout: Validation,
    pub candidates: Vec<Candidate>,
    pub assumptions: Vec<String>,
}

/// Read unquoted numeric thermal CSV. Empty temperatures are unobserved;
/// ambient and heater values must be present at every logged transition.
///
/// # Errors
/// Invalid header, missing inputs, malformed samples or excessive length.
pub fn read_measurements(
    reader: impl BufRead,
    fit_crystal: bool,
) -> Result<Vec<Measurement>, String> {
    use crate::numeric_csv::{NumericCsv, number, optional_number};
    let mut csv = NumericCsv::new(reader)?;
    let oven = csv.column("oven_c")?;
    let columns = [
        csv.column("time_s")?,
        csv.column("ambient_c")?,
        csv.column("heater_w")?,
        oven,
        if fit_crystal {
            csv.column("crystal_c")?
        } else {
            oven
        },
    ];
    let mut out = Vec::new();
    while let Some([time, ambient, heater, oven, crystal]) = csv.next(columns)? {
        out.push(Measurement {
            time_s: number(time, "time_s")?,
            ambient_c: number(ambient, "ambient_c")?,
            heater_w: number(heater, "heater_w")?,
            oven_c: optional_number(oven, "oven_c")?,
            crystal_c: if fit_crystal {
                optional_number(crystal, "crystal_c")?
            } else {
                None
            },
        });
        if out.len() > 1_000_001 {
            return Err("thermal record exceeds sample limit".into());
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
enum Basis {
    Ambient,
    Heater,
    OvenOffset,
    CrystalOffset,
}
struct BasisState {
    basis: Basis,
    state: [f64; 2],
    offset: [f64; 2],
}

impl BasisState {
    const fn new(basis: Basis, initial: [f64; 2]) -> Self {
        let (state, offset) = match basis {
            Basis::Ambient => (initial, [0.0, 0.0]),
            Basis::Heater => ([0.0, 0.0], [0.0, 0.0]),
            Basis::OvenOffset => ([-1.0, 0.0], [1.0, 0.0]),
            Basis::CrystalOffset => ([0.0, -1.0], [0.0, 1.0]),
        };
        Self {
            basis,
            state,
            offset,
        }
    }

    fn observed(&self) -> [f64; 2] {
        [
            self.state[0] + self.offset[0],
            self.state[1] + self.offset[1],
        ]
    }

    fn advance(&mut self, step: CascadeStep, row: Measurement) {
        let input = match self.basis {
            Basis::Ambient => row.ambient_c,
            Basis::Heater => row.heater_w,
            _ => 0.0,
        };
        self.state = step.advance(self.state, input);
    }
}

struct Responses {
    ambient: Vec<[f64; 2]>,
    columns: Vec<Vec<[f64; 2]>>,
}

// Each physical interval has a single exact transition shared by all
// linear basis trajectories. Prepare it once, not once per feature.
fn response(rows: &[Measurement], initial: [f64; 2], taus: [f64; 2], basis: &[Basis]) -> Responses {
    let mut ambient_state = BasisState::new(Basis::Ambient, initial);
    let mut ambient = Vec::with_capacity(rows.len());
    ambient.push(ambient_state.observed());
    let mut states: Vec<_> = basis
        .iter()
        .copied()
        .map(|b| BasisState::new(b, initial))
        .collect();
    let mut outputs: Vec<_> = states
        .iter()
        .map(|state| {
            let mut output = Vec::with_capacity(rows.len());
            output.push(state.observed());
            output
        })
        .collect();
    let mut cache = StepCache::new();
    for p in rows.windows(2) {
        let step = cache.get(p[1].time_s - p[0].time_s, |dt| CascadeStep::new(dt, taus));
        ambient_state.advance(step, p[0]);
        ambient.push(ambient_state.observed());
        for (state, output) in states.iter_mut().zip(&mut outputs) {
            state.advance(step, p[0]);
            output.push(state.observed());
        }
    }
    Responses {
        ambient,
        columns: outputs,
    }
}

#[derive(Clone, Copy)]
struct Observation {
    index: usize,
    sensor: usize,
    value: f64,
    weight: f64,
}
fn sensor_error(stats: Moments) -> Option<SensorError> {
    Some(SensorError {
        count: stats.n,
        bias_k: stats.mean(),
        rms_k: stats.rms()?,
    })
}
fn compare(
    obs: &[Observation],
    base: &[[f64; 2]],
    columns: &[Vec<[f64; 2]>],
    coefficients: &[f64],
) -> Result<Validation, String> {
    let mut s = [Moments::default(); 2];
    let mut normalized = Moments::default();
    for o in obs {
        let prediction = base[o.index][o.sensor]
            + columns
                .iter()
                .zip(coefficients)
                .map(|(c, a)| c[o.index][o.sensor] * a)
                .sum::<f64>();
        let error = prediction - o.value;
        s[o.sensor].add(error)?;
        normalized.add(error * o.weight)?;
    }
    Ok(Validation {
        oven: sensor_error(s[0]).ok_or("missing oven observations")?,
        crystal: sensor_error(s[1]),
        normalized_rms: normalized
            .rms()
            .ok_or("missing normalized thermal residuals")?,
    })
}
struct Fit {
    taus: [f64; 2],
    coefficients: Vec<f64>,
    min_diag: f64,
    training: Validation,
}
fn fit_candidate(
    rows: &[Measurement],
    initial: [f64; 2],
    taus: [f64; 2],
    basis: &[Basis],
    training: &[Observation],
) -> Result<Fit, String> {
    let Responses {
        ambient: base,
        columns,
    } = response(rows, initial, taus, basis);
    let design: Vec<Vec<_>> = columns
        .iter()
        .map(|c| {
            training
                .iter()
                .map(|o| c[o.index][o.sensor] * o.weight)
                .collect()
        })
        .collect();
    let y: Vec<_> = training
        .iter()
        .map(|o| (o.value - base[o.index][o.sensor]) * o.weight)
        .collect();
    let qr = Qr::new(&design, training.len())?;
    let coefficients = qr.solve(&y)?;
    if coefficients.iter().any(|v| !v.is_finite()) || coefficients[0] <= 0.0 {
        return Err("nonpositive heater gain or nonfinite thermal coefficients".into());
    }
    let train = compare(training, &base, &columns, &coefficients)?;

    Ok(Fit {
        taus,
        coefficients,
        min_diag: qr.min_diag,
        training: train,
    })
}

fn validate_measurements(opt: &Options, rows: &[Measurement]) -> Result<bool, String> {
    let crystal = !opt.crystal_tau_candidates_s.is_empty();
    let grid_ok = |g: &[f64]| {
        g.len() <= 128
            && g.windows(2).all(|p| p[0] < p[1])
            && g.iter().all(|v| v.is_finite() && *v > 0.0)
    };
    if opt.provenance.trim().is_empty()
        || !opt.training_end_s.is_finite()
        || opt.oven_tau_candidates_s.is_empty()
        || !grid_ok(&opt.oven_tau_candidates_s)
        || !grid_ok(&opt.crystal_tau_candidates_s)
        || !opt.oven_measurement_sigma_k.is_finite()
        || opt.oven_measurement_sigma_k <= 0.0
        || !opt.crystal_measurement_sigma_k.is_finite()
        || opt.crystal_measurement_sigma_k <= 0.0
        || (!crystal && opt.fit_crystal_sensor_offset)
        || (opt.apply_oven_sensor_offset && !opt.fit_oven_sensor_offset)
        || !(8..=1_000_001).contains(&rows.len())
        || rows
            .windows(2)
            .any(|p| p[0].time_s >= p[1].time_s || !(p[1].time_s - p[0].time_s).is_finite())
        || rows.iter().any(|m| {
            !m.time_s.is_finite()
                || !m.ambient_c.is_finite()
                || !m.heater_w.is_finite()
                || m.heater_w < 0.0
                || m.oven_c.is_some_and(|v| !v.is_finite())
                || m.crystal_c.is_some_and(|v| !v.is_finite())
        })
    {
        return Err("invalid thermal fit data or options".into());
    }
    Ok(crystal)
}

struct PreparedFit {
    crystal: bool,
    initial: [f64; 2],
    basis: Vec<Basis>,
    training: Vec<Observation>,
    heldout: Vec<Observation>,
    crystal_grid: Vec<f64>,
}
fn prepare_fit(cfg: &Scenario, opt: &Options, rows: &[Measurement]) -> Result<PreparedFit, String> {
    let crystal = validate_measurements(opt, rows)?;
    let initial_oven = rows[0].oven_c.ok_or("initial oven measurement missing")?;
    let initial_crystal = if crystal {
        rows[0]
            .crystal_c
            .ok_or("initial crystal measurement missing")?
    } else {
        initial_oven
    };
    let initial = [initial_oven, initial_crystal];
    let mut basis = vec![Basis::Heater];
    if opt.fit_oven_sensor_offset {
        basis.push(Basis::OvenOffset);
    }
    if opt.fit_crystal_sensor_offset {
        basis.push(Basis::CrystalOffset);
    }
    let mut training = Vec::new();
    let mut heldout = Vec::new();
    for (i, row) in rows.iter().enumerate().skip(1) {
        let dst = if row.time_s <= opt.training_end_s {
            &mut training
        } else {
            &mut heldout
        };
        if let Some(value) = row.oven_c {
            dst.push(Observation {
                index: i,
                sensor: 0,
                value,
                weight: 1.0 / opt.oven_measurement_sigma_k,
            });
        }
        if crystal && let Some(value) = row.crystal_c {
            dst.push(Observation {
                index: i,
                sensor: 1,
                value,
                weight: 1.0 / opt.crystal_measurement_sigma_k,
            });
        }
    }
    for data in [&training, &heldout] {
        if data.iter().filter(|o| o.sensor == 0).count() < basis.len() * 3
            || (crystal && data.iter().filter(|o| o.sensor == 1).count() < basis.len() * 3)
        {
            return Err("insufficient measured temperatures in training or heldout".into());
        }
    }
    let crystal_grid = if crystal {
        opt.crystal_tau_candidates_s.clone()
    } else {
        vec![cfg.thermal.crystal_tau_s]
    };
    if rows
        .len()
        .saturating_mul(opt.oven_tau_candidates_s.len())
        .saturating_mul(crystal_grid.len())
        .saturating_mul(basis.len() + 1)
        > 100_000_000
    {
        return Err("thermal candidate workload exceeds limit".into());
    }
    Ok(PreparedFit {
        crystal,
        initial,
        basis,
        training,
        heldout,
        crystal_grid,
    })
}

/// Fit the two-node oven/crystal model. Chronological training selects
/// the time constants; held-out observations only evaluate the chosen fit.
///
/// # Errors
/// Invalid measurement record, missing initial temperatures, inadequate
/// excitation, invalid grid, excessive work or no physical candidate.
pub fn fit(cfg: &Scenario, opt: Options, rows: &[Measurement]) -> Result<Report, String> {
    let PreparedFit {
        crystal,
        initial,
        basis,
        training,
        heldout,
        crystal_grid,
    } = prepare_fit(cfg, &opt, rows)?;
    let [initial_oven, initial_crystal] = initial;
    let last_training = training.last().ok_or("missing training temperature")?.index;
    let training_rows = &rows[..=last_training];
    let mut best = None::<Fit>;
    let mut candidates = Vec::new();
    for &to in &opt.oven_tau_candidates_s {
        for &tc in &crystal_grid {
            match fit_candidate(training_rows, initial, [to, tc], &basis, &training) {
                Ok(fit) => {
                    let rms = fit.training.normalized_rms;
                    candidates.push(Candidate {
                        oven_tau_s: to,
                        crystal_tau_s: crystal.then_some(tc),
                        training_normalized_rms: Some(rms),
                        rejected: None,
                    });
                    if best
                        .as_ref()
                        .is_none_or(|b| rms < b.training.normalized_rms)
                    {
                        best = Some(fit);
                    }
                }
                Err(e) => candidates.push(Candidate {
                    oven_tau_s: to,
                    crystal_tau_s: crystal.then_some(tc),
                    training_normalized_rms: None,
                    rejected: Some(e),
                }),
            }
        }
    }
    let best = best.ok_or("no physically identifiable thermal candidate")?;
    let Responses {
        ambient: base,
        columns,
    } = response(rows, initial, best.taus, &basis);
    let heldout = compare(&heldout, &base, &columns, &best.coefficients)?;
    let mut oven_offset = 0.0;
    let mut crystal_offset = 0.0;
    for (&b, &v) in basis.iter().zip(&best.coefficients) {
        match b {
            Basis::OvenOffset => oven_offset = v,
            Basis::CrystalOffset => crystal_offset = v,
            _ => {}
        }
    }
    Ok(Report{options:opt,oven_tau_s:best.taus[0],crystal_tau_s:crystal.then_some(best.taus[1]),heater_k_per_w:best.coefficients[0],
        oven_sensor_offset_k:oven_offset,crystal_sensor_offset_k:crystal.then_some(crystal_offset),
        initial_oven_c:initial_oven-oven_offset,initial_crystal_c:crystal.then_some(initial_crystal-crystal_offset),
        normalized_qr_min_diagonal:best.min_diag,training:best.training,heldout,candidates,
        assumptions:vec![
            "Ambient and heater power are known zero-order-held inputs, with every change logged. Temperature observations may be missing, but initial measured oven and (if fitted) crystal temperature are required.".into(),
            "Exact two-node cascade, constant positive heater gain, optional additive sensor offsets relative to the ambient measurement. Sensor offsets and ambient-reference bias are not independently identifiable.".into(),
            "Candidate time constants selected solely by training weighted temperature RMS; linear coefficients estimated by normalized QR. Crystal pole is not identifiable from oven-only measurements and is preserved when not fitted.".into(),
            "Held-out prediction continues from the training state without reinitialization. Initial conditions are reported but not applied to a different experiment; oven sensor offset is applied only if explicitly selected.".into(),
        ]})
}

/// Update calibrated thermal parameters; preserve controller settings and
/// initial conditions for the intended simulation.
///
/// # Errors
/// Invalid resulting scenario.
pub fn apply(mut cfg: Scenario, report: &Report) -> Result<Scenario, String> {
    cfg.thermal.oven_tau_s = report.oven_tau_s;
    if let Some(tau) = report.crystal_tau_s {
        cfg.thermal.crystal_tau_s = tau;
    }
    cfg.thermal.heater_k_per_w = report.heater_k_per_w;
    if report.options.apply_oven_sensor_offset {
        cfg.thermal.sensor_bias_k = report.oven_sensor_offset_k;
    }
    cfg.validate()?;
    Ok(cfg)
}
