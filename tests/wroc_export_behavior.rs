use gpsdo_wind_tunnel::{replay::ReplaySample, wroc_export::export};
use ndarray::Array1;
use ndarray_npy::NpzWriter;
use std::fs::{File, create_dir, remove_dir_all};
use std::path::{Path, PathBuf};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "gpsdo-wroc-export-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = remove_dir_all(&self.0);
    }
}

fn phase_archive(path: &Path, scale: f64) {
    let n = 240;
    let times = Array1::from_iter(0_i64..n);
    let mut model =
        Array1::from_iter((0_i64..n).map(|i| if i % 2 == 0 { 3.0 * scale } else { -scale }));
    model[122] = f64::NAN;
    let reference = Array1::from_elem(times.len(), scale);
    let mut writer =
        NpzWriter::new_compressed(File::create(path.join("highrate-dual_broadcast.npz")).unwrap());
    writer.add_array("time", &times).unwrap();
    writer.add_array("dual_rts", &model).unwrap();
    writer.add_array("dual_broadcast", &model).unwrap();
    writer.add_array("dual_final", &reference).unwrap();
    writer.finish().unwrap();
}

fn carrier_archive(path: &Path, shift: i64) {
    let times = Array1::from_iter((1 + shift)..(240 + shift));
    let model = Array1::from_elem(times.len(), 4.0);
    let reference = Array1::from_elem(times.len(), 1.0);
    let mut writer =
        NpzWriter::new_compressed(File::create(path.join("highrate-carrier-matched.npz")).unwrap());
    writer.add_array("time", &times).unwrap();
    writer.add_array("rts", &model).unwrap();
    writer.add_array("final", &reference).unwrap();
    writer.finish().unwrap();
}

#[test]
fn export_preserves_calibration_boundary_and_missing_phase() {
    let dir = Fixture::new();
    phase_archive(&dir.0, 1.0);
    carrier_archive(&dir.0, 0);
    let (trace, report) = export(&dir.0, "dual_rts", 120).unwrap();
    assert_eq!(trace.samples.len(), 120);
    assert_eq!(report.phase_epochs, 119);
    assert_eq!(report.rate_epochs, 118);
    assert!(
        2e-9f64
            .mul_add(-(120.0_f64 / 119.0).sqrt(), trace.phase_sigma_s)
            .abs()
            < 1e-22
    );
    assert_eq!(trace.rate_sigma, 1e-15);
    assert!(
        matches!(trace.samples[0], ReplaySample::Phase { error_s } if (error_s-2e-9).abs() < 1e-22)
    );
    assert!(
        matches!(trace.samples[1], ReplaySample::PhaseAndRate { error_s, rate_error } if (error_s+2e-9).abs() < 1e-22 && (rate_error-3e-9).abs() < 1e-22)
    );
    assert!(matches!(trace.samples[2], ReplaySample::Missing));
    assert_eq!(report.source_digests.len(), 2);
    assert!(
        trace
            .provenance
            .contains("covariance calibrated before 120")
    );
    trace.validate(1.0).unwrap();
}

#[test]
fn carrier_grid_must_align_but_phase_only_mode_needs_no_carrier() {
    let dir = Fixture::new();
    phase_archive(&dir.0, 1.0);
    carrier_archive(&dir.0, 1);
    assert!(export(&dir.0, "dual_rts", 120).is_err());
    let (trace, report) = export(&dir.0, "dual_broadcast", 120).unwrap();
    assert_eq!(report.rate_epochs, 0);
    assert_eq!(report.source_digests.len(), 1);
    assert!(
        trace
            .samples
            .iter()
            .all(|sample| !matches!(sample, ReplaySample::PhaseAndRate { .. }))
    );
    assert!(export(&dir.0, "dual_broadcast", 141).is_err());
}

#[test]
fn export_preserves_representable_large_rms_and_rejects_infinite_input() {
    let dir = Fixture::new();
    phase_archive(&dir.0, 1e200);
    let (trace, report) = export(&dir.0, "dual_broadcast", 120).unwrap();
    assert!((report.heldout_phase_rms_s / 2e191 - 1.0).abs() < 1e-12);
    assert!((trace.phase_sigma_s / (2e191 * (120.0_f64 / 119.0).sqrt()) - 1.0).abs() < 1e-12);

    phase_archive(&dir.0, f64::INFINITY);
    assert!(export(&dir.0, "dual_broadcast", 120).is_err());
}
