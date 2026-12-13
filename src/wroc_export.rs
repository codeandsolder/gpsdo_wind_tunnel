//! Import archived differential WROC reductions without `NumPy` or Python.
use crate::numeric::Moments;
use crate::replay::{ReplaySample, ReplayTrace};
use ndarray::Array1;
use ndarray_npy::NpzReader;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

type Archive = NpzReader<BufReader<File>>;
type ExportResult<T> = Result<T, Box<dyn Error>>;

#[derive(Debug, Serialize)]
pub struct ExportReport {
    pub mode: String,
    pub calibration_seconds: usize,
    pub heldout_seconds: usize,
    pub phase_sigma_s: f64,
    pub rate_sigma: f64,
    pub phase_epochs: usize,
    pub rate_epochs: usize,
    pub heldout_phase_mean_s: f64,
    pub heldout_phase_rms_s: f64,
    pub source_digests: Vec<String>,
}

fn archive(path: &Path) -> ExportResult<Archive> {
    Ok(NpzReader::new(BufReader::new(File::open(path)?))?)
}

fn digest(path: &Path) -> ExportResult<String> {
    let mut hash = Sha256::new();
    let mut input = BufReader::new(File::open(path)?);
    let mut buf = [0_u8; 8192];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    let name = path.file_name().ok_or("missing archive filename")?;
    Ok(format!(
        "{} sha256={:x}",
        name.to_string_lossy(),
        hash.finalize()
    ))
}

fn check_grid(reader: &mut Archive, start: usize, len: usize) -> ExportResult<()> {
    let time: Array1<i64> = reader.by_name("time")?;
    if time.len() != len
        || time
            .iter()
            .copied()
            .enumerate()
            .any(|(i, t)| i.checked_add(start).and_then(|x| i64::try_from(x).ok()) != Some(t))
    {
        return Err("expected exact one-second WROC time grid".into());
    }
    Ok(())
}

fn difference(reader: &mut Archive, model: &str, reference: &str) -> ExportResult<Vec<f64>> {
    let model: Array1<f64> = reader.by_name(model)?;
    let reference: Array1<f64> = reader.by_name(reference)?;
    if model.len() != reference.len() {
        return Err("model and reference shape mismatch".into());
    }
    model
        .iter()
        .zip(reference.iter())
        .map(|(&m, &r)| {
            if m.is_infinite() || r.is_infinite() {
                return Err("infinite WROC archive clock value".into());
            }
            if m.is_nan() || r.is_nan() {
                return Ok(f64::NAN);
            }
            let d = m - r;
            // Scale first only when the unscaled difference overflows.
            Ok(if d.is_finite() {
                d * 1e-9
            } else {
                r.mul_add(-1e-9, m * 1e-9)
            })
        })
        .collect()
}

fn calibration_sigma(moments: Moments, name: &str) -> ExportResult<f64> {
    if moments.n < 100 {
        return Err(format!("insufficient calibration {name} samples").into());
    }
    let sigma = moments
        .sample_sigma()
        .ok_or("missing calibration dispersion")?;
    if !sigma.is_finite() {
        return Err(format!("nonfinite calibration {name} dispersion").into());
    }
    Ok(sigma.max(1e-15))
}

struct MatchedProducts {
    model: &'static str,
    reference: &'static str,
    phase: Vec<f64>,
    rate: Vec<f64>,
    has_rate: bool,
    provenance: Vec<String>,
}

fn read_matched_products(archive_dir: &Path, mode: &str) -> ExportResult<MatchedProducts> {
    let (model, reference, rates) = match mode {
        "broadcast" => ("broadcast", "final", Some(("l1_broadcast", "l1_final"))),
        "rapid" => ("rapid", "final", None),
        "rts" => ("rts_irtg_rot", "final", None),
        "dual_broadcast" => ("dual_broadcast", "dual_final", None),
        "dual_rts" => ("dual_rts", "dual_final", Some(("rts", "final"))),
        _ => return Err(format!("unknown WROC replay mode {mode}").into()),
    };
    let source = archive_dir.join(if model.starts_with("dual_") {
        "highrate-dual_broadcast.npz"
    } else {
        "highrate-broadcast.npz"
    });
    let mut reader = archive(&source)?;
    let phase = difference(&mut reader, model, reference)?;
    check_grid(&mut reader, 0, phase.len())?;
    if phase.is_empty() || phase.len() > 10_000_001 {
        return Err("empty or excessive phase product".into());
    }
    let mut provenance = vec![digest(&source)?];
    let mut rate = vec![f64::NAN; phase.len()];
    if let Some((m, r)) = rates {
        let carrier = archive_dir.join("highrate-carrier-matched.npz");
        let mut reader = archive(&carrier)?;
        let intervals = difference(&mut reader, m, r)?;
        if intervals.len() != phase.len() - 1 {
            return Err("carrier intervals do not align with code epochs".into());
        }
        check_grid(&mut reader, 1, intervals.len())?;
        rate[1..].copy_from_slice(&intervals);
        provenance.push(digest(&carrier)?);
    }
    Ok(MatchedProducts {
        model,
        reference,
        phase,
        rate,
        has_rate: rates.is_some(),
        provenance,
    })
}

/// Convert the preserved WROC NPZ products into an exact-grid replay trace.
/// The first replay epoch never carries a rate across the calibration boundary.
///
/// # Errors
/// Invalid mode, malformed archive, misaligned epochs or insufficient samples.
pub fn export(
    archive_dir: &Path,
    mode: &str,
    calibration_end_s: usize,
) -> ExportResult<(ReplayTrace, ExportReport)> {
    let MatchedProducts {
        model,
        reference,
        phase,
        rate,
        has_rate,
        provenance,
    } = read_matched_products(archive_dir, mode)?;
    if calibration_end_s < 100 || phase.len().saturating_sub(calibration_end_s) < 100 {
        return Err(
            "calibration and held-out intervals must each contain at least 100 seconds".into(),
        );
    }
    let mut cal_phase = Moments::default();
    let mut cal_rate = Moments::default();
    for (&p, &r) in phase[..calibration_end_s]
        .iter()
        .zip(&rate[..calibration_end_s])
    {
        if p.is_finite() {
            cal_phase.add(p)?;
            if r.is_finite() {
                cal_rate.add(r)?;
            }
        }
    }
    let phase_sigma_s = calibration_sigma(cal_phase, "phase")?;
    let rate_sigma = if has_rate {
        calibration_sigma(cal_rate, "rate")?
    } else {
        0.0
    };
    let mut heldout = Moments::default();
    let mut rate_epochs = 0;
    let samples: Vec<_> = phase[calibration_end_s..]
        .iter()
        .zip(&rate[calibration_end_s..])
        .enumerate()
        .map(|(i, (&p, &r))| {
            if !p.is_finite() {
                return Ok(ReplaySample::Missing);
            }
            heldout.add(p)?;
            if i > 0 && r.is_finite() {
                rate_epochs += 1;
                Ok(ReplaySample::PhaseAndRate {
                    error_s: p,
                    rate_error: r,
                })
            } else {
                Ok(ReplaySample::Phase { error_s: p })
            }
        })
        .collect::<Result<_, String>>()?;
    if heldout.n == 0 {
        return Err("no usable held-out phase samples".into());
    }
    let report = ExportReport {
        mode: mode.to_owned(),
        calibration_seconds: calibration_end_s,
        heldout_seconds: samples.len(),
        phase_sigma_s,
        rate_sigma,
        phase_epochs: heldout.n,
        rate_epochs,
        heldout_phase_mean_s: heldout.mean(),
        heldout_phase_rms_s: heldout.rms().ok_or("missing held-out phase RMS")?,
        source_digests: provenance,
    };
    let trace = ReplayTrace {
        label: format!("WROC 2026-332 {model} minus {reference}"),
        reference: format!("Matched retrospective {reference} product; not independent UTC truth"),
        epoch_label: format!("2026-11-28 GPS +{calibration_end_s} s"),
        provenance: format!(
            "{}; covariance calibrated before {calibration_end_s} GPS day seconds",
            report.source_digests.join("; ")
        ),
        period_s: 1.0,
        start_s: 0.0,
        phase_sigma_s,
        rate_sigma,
        samples: samples.into(),
    };
    trace.validate(1.0)?;
    Ok((trace, report))
}
