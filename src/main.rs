//! Command-line simulator and experiment runner.
use gpsdo_wind_tunnel::{
    config::Scenario,
    metrics::{default_taus, simulate_and_visit},
    output::OptionalCell,
    sim::{Sample, run},
    study::{Study, evaluate},
};
use num_traits::ToPrimitive;
use serde::{Serialize, de::DeserializeOwned};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

fn read<T: DeserializeOwned>(path: &str) -> Result<T, Box<dyn std::error::Error>> {
    Ok(serde_json::from_reader(std::io::BufReader::new(
        std::fs::File::open(path)?,
    ))?)
}
fn write_json(path: &Path, v: &impl Serialize) -> Result<(), Box<dyn std::error::Error>> {
    let mut w = BufWriter::new(std::fs::File::create(path)?);
    serde_json::to_writer_pretty(&mut w, v)?;
    w.write_all(b"\n")?;
    w.flush()?;
    Ok(())
}
fn write_trace_header(w: &mut impl Write) -> std::io::Result<()> {
    writeln!(
        w,
        "time_s,phase_s,fractional_frequency,free_frequency,applied_frequency,command,ambient_c,oven_c,crystal_c,heater_w,fix_phase_s,fix_frequency,fix_sigma_s,fix_age_s,satellites,receiver_epoch,outage,core_phase_s,core_fractional_frequency,output_delay_s,receiver_delay_s,supply_v,actuator_code_activity,actuator_switching_phase_s"
    )
}

fn write_trace_row(w: &mut impl Write, r: &Sample) -> std::io::Result<()> {
    writeln!(
        w,
        "{},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{},{},{},{},{},{},{},{},{},{},{},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e},{:.15e}",
        r.time_s,
        r.phase_s,
        r.fractional_frequency,
        r.free_frequency,
        r.applied_frequency,
        r.command,
        r.ambient_c,
        r.oven_c,
        r.crystal_c,
        r.heater_w,
        OptionalCell(r.fix_phase_s),
        OptionalCell(r.fix_frequency),
        OptionalCell(r.fix_sigma_s),
        OptionalCell(r.fix_age_s),
        r.satellites,
        r.receiver_epoch,
        r.outage,
        r.core_phase_s,
        r.core_fractional_frequency,
        r.output_delay_s,
        r.receiver_delay_s,
        r.supply_v,
        r.actuator_code_activity,
        r.actuator_switching_phase_s
    )
}

// Stage the complete run before publishing any result file. In particular,
// a simulation or consumer error cannot overwrite a previously good trace.
struct RunStage(std::path::PathBuf);

impl RunStage {
    fn new(out: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(out)?;
        for index in 0..1024 {
            let path = out.join(format!(".run-{}-{index}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::other(
            "cannot create a unique run staging directory",
        ))
    }

    fn publish(&self, out: &Path) -> std::io::Result<()> {
        for name in ["scenario.json", "trace.csv", "metrics.json"] {
            std::fs::rename(self.0.join(name), out.join(name))?;
        }
        Ok(())
    }
}

impl Drop for RunStage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const fn usage() -> &'static str {
    "gpsdo_wind_tunnel default | default-study | import-sp3 TRUTH.sp3 [MODEL.sp3] SCENARIO.json | export-wroc-reference ARCHIVE OUTPUT.json MODE [CALIBRATION_END_S] | import-replay TRACE.json SCENARIO.json | fit-variogram CALIBRATION.json auto|TAUS_S OUTPUT.json | fit-oscillator BASE.json OPTIONS.json PHASE.csv OUTPUT_DIR | fit-thermal BASE.json OPTIONS.json TEMPERATURES.csv OUTPUT_DIR | fit-dac-transient BASE.json OPTIONS.json PHASE.csv OUTPUT_DIR | calibrate-dac BASE.json OPTIONS.json MEASUREMENTS.csv OUTPUT_DIR | actuator-probe SCENARIO.json OPTIONS.json OUTPUT_DIR | station-replay REPORT.json EPOCHS.csv VARIANT PERIOD_S preserve|remove_offset OUTPUT_DIR | station-signal-profile SP3 CLK OPTIONS.json OUTPUT.json FILE... | apply-station-profile BASE.json MIN_BIN_COUNT OUTPUT_DIR REPORT.json... | station-observations SP3 CLK BIA ANTEX OPTIONS.json OUTPUT_DIR FILE... | calibrate-rinex SIGNAL1 SIGNAL2 PERIOD_S LAGS OUTPUT.json FILE... | import-products TRUTH.sp3 SCENARIO.json [--truth-clock CLK] [--model-orbit SP3 --model-clock CLK | --broadcast NAV] [--site-ecef X Y Z] | budget SCENARIO.json OUTPUT_DIR | spectrum SCENARIO.json SEGMENT_SAMPLES OUTPUT_DIR | response SCENARIO.json OUTPUT_DIR | run SCENARIO.json OUTPUT_DIR | study SCENARIO.json STUDY.json OUTPUT_DIR"
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "default" => default()?,
        [cmd] if cmd == "default-study" => default_study()?,
        [cmd, archive, out, mode, rest @ ..] if cmd == "export-wroc-reference" => {
            export_wroc_reference(archive, out, mode, rest)?;
        }
        [cmd, trace, out] if cmd == "import-replay" => import_replay(trace, out)?,
        [cmd, base, options, phase, out] if cmd == "fit-oscillator" => {
            fit_oscillator(base, options, phase, out)?;
        }
        [cmd, base, options, temperatures, out] if cmd == "fit-thermal" => {
            fit_thermal(base, options, temperatures, out)?;
        }
        [cmd, base, options, phase, out] if cmd == "fit-dac-transient" => {
            fit_dac_transient(base, options, phase, out)?;
        }
        [cmd, base, options, measurements, out] if cmd == "calibrate-dac" => {
            calibrate_dac(base, options, measurements, out)?;
        }
        [cmd, path, poles, out] if cmd == "fit-variogram" => fit_variogram(path, poles, out)?,
        [cmd, scenario, options, out] if cmd == "actuator-probe" => {
            actuator_probe(scenario, options, out)?;
        }
        [cmd, report, epochs, variant, period, offset, out] if cmd == "station-replay" => {
            station_replay(report, epochs, variant, period, offset, out)?;
        }
        [cmd, sp3, clock, options, out, files @ ..] if cmd == "station-signal-profile" => {
            station_signal_profile(sp3, clock, options, out, files)?;
        }
        [cmd, base, min, out, reports @ ..] if cmd == "apply-station-profile" => {
            apply_station_profile(base, min, out, reports)?;
        }
        [cmd, sp3, clock, bias, antenna, options, out, files @ ..]
            if cmd == "station-observations" =>
        {
            station_observations([sp3, clock, bias, antenna], options, out, files)?;
        }
        [cmd, first, second, period, lags, out, files @ ..] if cmd == "calibrate-rinex" => {
            calibrate_rinex(first, second, period, lags, out, files)?;
        }
        [cmd, truth, out, args @ ..] if cmd == "import-products" => import_files(truth, out, args)?,
        [cmd, truth, out] if cmd == "import-sp3" => {
            import(truth, None, out)?;
        }
        [cmd, truth, model, out] if cmd == "import-sp3" => {
            import(truth, Some(model), out)?;
        }
        [cmd, path, out] if cmd == "run" => run_command(path, out)?,
        [cmd, path, out] if cmd == "budget" => budget(path, out)?,
        [cmd, path, segment, out] if cmd == "spectrum" => spectrum(path, segment, out)?,
        [cmd, path, out] if cmd == "response" => response(path, out)?,
        [cmd, path, study, out] if cmd == "study" => study_command(path, study, out)?,
        _ => return Err(usage().into()),
    }
    Ok(())
}

fn observation_readers(
    files: &[String],
) -> Result<Vec<Box<dyn BufRead>>, Box<dyn std::error::Error>> {
    if files.is_empty() || files.iter().filter(|name| name.as_str() == "-").count() > 1 {
        return Err("provide RINEX observation files, using - at most once for stdin".into());
    }
    files
        .iter()
        .map(|name| -> Result<Box<dyn BufRead>, std::io::Error> {
            if name == "-" {
                Ok(Box::new(std::io::stdin().lock()))
            } else {
                Ok(Box::new(BufReader::new(std::fs::File::open(name)?)))
            }
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(Into::into)
}

fn default() -> Result<(), Box<dyn std::error::Error>> {
    println!("{}", serde_json::to_string_pretty(&Scenario::default())?);
    Ok(())
}

fn default_study() -> Result<(), Box<dyn std::error::Error>> {
    println!("{}", serde_json::to_string_pretty(&Study::default())?);
    Ok(())
}

fn export_wroc_reference(
    archive: &str,
    out: &str,
    mode: &str,
    rest: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let end = match rest {
        [] => 21600,
        [end] => end.parse()?,
        _ => return Err(usage().into()),
    };
    let (trace, report) = gpsdo_wind_tunnel::wroc_export::export(Path::new(archive), mode, end)?;
    let path = Path::new(out);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    write_json(path, &trace)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn import_replay(trace: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    let trace: gpsdo_wind_tunnel::replay::ReplayTrace = read(trace)?;
    let cfg = trace.into_scenario()?;
    write_json(Path::new(out), &cfg)?;
    Ok(())
}

fn fit_oscillator(
    base: &str,
    options: &str,
    phase: &str,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use gpsdo_wind_tunnel::noise_fit::{Options, apply, identify, read_phase};
    let cfg: Scenario = read(base)?;
    let options: Options = read(options)?;
    let samples = read_phase(
        std::io::BufReader::new(std::fs::File::open(phase)?),
        &options,
    )?;
    let report = identify(&samples, options)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("report.json"), &report)?;
    let cfg = apply(cfg, &report)?;
    write_json(&out.join("scenario.json"), &cfg)?;
    Ok(())
}

fn fit_thermal(
    base: &str,
    options: &str,
    temperatures: &str,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use gpsdo_wind_tunnel::thermal_fit::{Options, apply, fit, read_measurements};
    let cfg: Scenario = read(base)?;
    let options: Options = read(options)?;
    let samples = read_measurements(
        std::io::BufReader::new(std::fs::File::open(temperatures)?),
        !options.crystal_tau_candidates_s.is_empty(),
    )?;
    let report = fit(&cfg, options, &samples)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("report.json"), &report)?;
    let cfg = apply(cfg, &report)?;
    write_json(&out.join("scenario.json"), &cfg)?;
    Ok(())
}

fn fit_dac_transient(
    base: &str,
    options: &str,
    phase: &str,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use gpsdo_wind_tunnel::dac_transient::{Options, apply, fit, read_measurements};
    let cfg: Scenario = read(base)?;
    let options: Options = read(options)?;
    let samples = read_measurements(std::io::BufReader::new(std::fs::File::open(phase)?))?;
    let report = fit(&cfg.oscillator, options, &samples)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("report.json"), &report)?;
    let cfg = apply(cfg, &report)?;
    write_json(&out.join("scenario.json"), &cfg)?;
    Ok(())
}

fn calibrate_dac(
    base: &str,
    options: &str,
    measurements: &str,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use gpsdo_wind_tunnel::dac_calibration::{Options, apply, fit, read_measurements};
    let cfg: Scenario = read(base)?;
    let options: Options = read(options)?;
    let measurements =
        read_measurements(std::io::BufReader::new(std::fs::File::open(measurements)?))?;
    let report = fit(&cfg.oscillator, options, &measurements)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("report.json"), &report)?;
    let cfg = apply(cfg, &report)?;
    write_json(&out.join("scenario.json"), &cfg)?;
    Ok(())
}

fn fit_variogram(path: &str, poles: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    #[derive(serde::Deserialize)]
    struct Lags {
        lags: Vec<gpsdo_wind_tunnel::calibration::LagStatistics>,
    }
    let data: Lags = read(path)?;
    let taus = if poles == "auto" {
        None
    } else {
        Some(
            poles
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<f64>, _>>()?,
        )
    };
    let fit = gpsdo_wind_tunnel::calibration::refit_lags(&data.lags, taus.as_deref())?
        .ok_or("insufficient covariance observations")?;
    write_json(Path::new(out), &fit)?;
    println!(
        "relative Frobenius RMS error: {:.5}, converged: {}",
        fit.relative_frobenius_rms_error, fit.converged
    );
    Ok(())
}

fn actuator_probe(
    scenario: &str,
    options: &str,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let cfg: Scenario = read(scenario)?;
    let options: gpsdo_wind_tunnel::actuator_probe::Options = read(options)?;
    let result = gpsdo_wind_tunnel::actuator_probe::characterize(&cfg, options)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("report.json"), &result.report)?;
    let mut writer = BufWriter::new(std::fs::File::create(out.join("spectrum.csv"))?);
    writeln!(writer, "frequency_hz,phase_psd_rad2_per_hz,ssb_dbc_per_hz")?;
    for p in &result.spectrum {
        writeln!(
            writer,
            "{:.15e},{:.15e},{}",
            p.frequency_hz,
            p.phase_psd_rad2_per_hz,
            p.ssb_dbc_per_hz
                .map_or_else(String::new, |v| format!("{v:.15e}"))
        )?;
    }
    writer.flush()?;
    Ok(())
}

fn station_replay(
    report: &str,
    epochs: &str,
    variant: &str,
    period: &str,
    offset: &str,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let report: gpsdo_wind_tunnel::station::Report = read(report)?;
    let remove = match offset {
        "preserve" => false,
        "remove_offset" => true,
        _ => return Err("select preserve or remove_offset".into()),
    };
    let (trace, summary) = gpsdo_wind_tunnel::station_replay::export(
        &report,
        std::io::BufReader::new(std::fs::File::open(epochs)?),
        variant,
        period.parse()?,
        remove,
    )?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("trace.json"), &trace)?;
    write_json(&out.join("export.json"), &summary)?;
    Ok(())
}

fn station_signal_profile(
    sp3: &str,
    clock: &str,
    options: &str,
    out: &str,
    files: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let options: gpsdo_wind_tunnel::station::Options = read(options)?;
    let sp3 = std::fs::read_to_string(sp3)?;
    let clock = std::fs::read_to_string(clock)?;
    let readers = observation_readers(files)?;
    let report = gpsdo_wind_tunnel::station::analyze_profiles(&sp3, &clock, options, readers)?;
    write_json(Path::new(out), &report)?;
    Ok(())
}

fn apply_station_profile(
    base: &str,
    min: &str,
    out: &str,
    reports: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let cfg: Scenario = read(base)?;
    let profiles = reports
        .iter()
        .map(|r| read::<gpsdo_wind_tunnel::station_profile::ProfileInput>(r))
        .collect::<Result<Vec<_>, _>>()?;
    let (cfg, validation) =
        gpsdo_wind_tunnel::station_profile::apply(cfg, &profiles, min.parse()?)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("scenario.json"), &cfg)?;
    write_json(&out.join("validation.json"), &validation)?;
    Ok(())
}

fn station_observations(
    [sp3, clock, bias, antenna]: [&str; 4],
    options: &str,
    out: &str,
    files: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    use gpsdo_wind_tunnel::station::{Inputs, Options, analyze};
    let options: Options = read(options)?;
    let sp3 = std::fs::read_to_string(sp3)?;
    let clock = std::fs::read_to_string(clock)?;
    // Comments in historical products can contain non-UTF-8
    // characters; numeric records and identifiers remain ASCII.
    let bias = String::from_utf8_lossy(&std::fs::read(bias)?).into_owned();
    let antenna = String::from_utf8_lossy(&std::fs::read(antenna)?).into_owned();
    let readers = observation_readers(files)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    let writer = BufWriter::new(std::fs::File::create(out.join("epochs.csv"))?);
    let report = analyze(
        Inputs {
            sp3: &sp3,
            clock: &clock,
            bias: &bias,
            antenna: &antenna,
        },
        options,
        readers,
        writer,
    )?;
    write_json(&out.join("report.json"), &report)?;
    println!(
        "{} matched code fixes and {} carrier-rate fixes",
        report.code_fixes, report.carrier_rate_fixes
    );
    Ok(())
}

fn calibrate_rinex(
    first: &str,
    second: &str,
    period: &str,
    lags: &str,
    out: &str,
    files: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = gpsdo_wind_tunnel::calibration::CalibrationConfig {
        signals: [first.to_owned(), second.to_owned()],
        period_s: period.parse()?,
        lags: lags
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?,
    };
    let readers = observation_readers(files)?;
    let report = gpsdo_wind_tunnel::calibration::analyze(readers, cfg)?;
    write_json(Path::new(out), &report)?;
    println!(
        "{} matched observations in {} carrier arcs",
        report.matched_observations, report.carrier_arcs
    );
    Ok(())
}

fn run_command(path: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    let cfg: Scenario = read(path)?;
    let out = Path::new(out);
    let stage = RunStage::new(out)?;
    let metrics = {
        let mut writer = BufWriter::new(std::fs::File::create(stage.0.join("trace.csv"))?);
        write_trace_header(&mut writer)?;
        let metrics = simulate_and_visit(&cfg, &default_taus(cfg.step_s), |row| {
            write_trace_row(&mut writer, &row).map_err(|e| format!("cannot write trace: {e}"))
        })?;
        writer.flush()?;
        metrics
    };
    write_json(&stage.0.join("scenario.json"), &cfg)?;
    write_json(&stage.0.join("metrics.json"), &metrics)?;
    stage.publish(out)?;
    println!("{}", serde_json::to_string_pretty(&metrics)?);
    Ok(())
}

fn budget(path: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    let cfg: Scenario = read(path)?;
    let period = cfg.step_s * f64::from(cfg.receiver_period_steps);
    let taus: Vec<_> = default_taus(period)
        .into_iter()
        .filter(|t| *t <= cfg.duration_s * 0.5)
        .collect();
    let bins = taus.last().map_or(Ok(4096), |t| {
        (t / period * 16.0)
            .ceil()
            .to_usize()
            .map(|n| n.max(4096))
            .ok_or("budget integration size exceeds index range")
    })?;
    let budget = gpsdo_wind_tunnel::budget::analyze(&cfg, &taus, bins)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("budget.json"), &budget)?;
    write_json(&out.join("scenario.json"), &cfg)?;
    println!(
        "{} sources, {} averaging intervals",
        budget.sources.len(),
        budget.allan.len()
    );
    Ok(())
}

fn spectrum(path: &str, segment: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    let cfg: Scenario = read(path)?;
    let rows = run(&cfg)?;
    let spectra = gpsdo_wind_tunnel::spectrum::analyze_trace(&rows, &cfg, segment.parse()?)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("spectrum.json"), &spectra)?;
    write_json(&out.join("scenario.json"), &cfg)?;
    println!(
        "{} complete plant segments",
        spectra.plant.accepted_segments
    );
    Ok(())
}

fn response(path: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    let cfg: Scenario = read(path)?;
    let response = gpsdo_wind_tunnel::response::analyze(&cfg, 1024)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("response.json"), &response)?;
    write_json(&out.join("scenario.json"), &cfg)?;
    println!("frequency response written to {}", out.display());
    Ok(())
}

fn study_command(path: &str, study: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    let cfg: Scenario = read(path)?;
    let study: Study = read(study)?;
    let result = evaluate(&cfg, &study)?;
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    write_json(&out.join("scenario.json"), &cfg)?;
    write_json(&out.join("study.json"), &study)?;
    write_json(&out.join("results.json"), &result)?;
    let mut w = BufWriter::new(std::fs::File::create(out.join("ranking.csv"))?);
    writeln!(
        w,
        "metric,rank,intervention,baseline,modified,improvement,standard_error,relative_improvement"
    )?;
    if let Some(first) = result.trials.first() {
        for (i, e) in first.effects.iter().enumerate() {
            let mut ranks: Vec<_> = result.trials.iter().collect();
            ranks.sort_by(|a, b| {
                b.effects[i]
                    .mean_improvement
                    .total_cmp(&a.effects[i].mean_improvement)
            });
            for (rank, trial) in ranks.iter().enumerate() {
                let x = &trial.effects[i];
                let fmt = |v: Option<f64>| v.map_or_else(String::new, |x| x.to_string());
                writeln!(
                    w,
                    "{},{},\"{}\",{},{},{},{},{}",
                    e.metric,
                    rank + 1,
                    trial.name.replace('"', "\"\""),
                    x.baseline_mean,
                    x.modified_mean,
                    x.mean_improvement,
                    fmt(x.improvement_standard_error),
                    fmt(x.relative_improvement)
                )?;
            }
        }
    }
    w.flush()?;
    println!(
        "{} interventions, {} seeds, {} interactions",
        result.trials.len(),
        result.seeds.len(),
        result.interactions.len()
    );
    Ok(())
}

fn import(
    truth: &str,
    model: Option<&String>,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use gpsdo_wind_tunnel::ephemeris::{ModelInput, PreciseInput, import_products};
    let truth = std::fs::read_to_string(truth)?;
    let model = model.map(std::fs::read_to_string).transpose()?;
    let recorded = import_products(
        PreciseInput {
            sp3: &truth,
            clock: None,
        },
        model.as_deref().map_or(ModelInput::Truth, |sp3| {
            ModelInput::Precise(PreciseInput { sp3, clock: None })
        }),
    )?;
    write_recorded(recorded, None, out)
}

fn import_files(truth: &str, out: &str, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use gpsdo_wind_tunnel::ephemeris::{ModelInput, PreciseInput, import_products};
    let mut truth_clock = None;
    let mut model_orbit = None;
    let mut model_clock = None;
    let mut nav = None;
    let mut site = None;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--truth-clock" => {
                truth_clock = Some(std::fs::read_to_string(
                    args.next().ok_or("missing truth clock")?,
                )?);
            }
            "--model-orbit" => {
                model_orbit = Some(std::fs::read_to_string(
                    args.next().ok_or("missing model orbit")?,
                )?);
            }
            "--model-clock" => {
                model_clock = Some(std::fs::read_to_string(
                    args.next().ok_or("missing model clock")?,
                )?);
            }
            "--broadcast" => {
                nav = Some(std::fs::read_to_string(
                    args.next().ok_or("missing broadcast nav")?,
                )?);
            }
            "--site-ecef" => {
                let mut xyz = [0.0; 3];
                for v in &mut xyz {
                    *v = args
                        .next()
                        .ok_or("missing ECEF coordinate")?
                        .parse::<f64>()?;
                }
                site = Some(xyz);
            }
            _ => return Err(format!("unknown import option {flag}").into()),
        }
    }
    let truth = std::fs::read_to_string(truth)?;
    let model = match (
        nav.as_deref(),
        model_orbit.as_deref(),
        model_clock.as_deref(),
    ) {
        (Some(nav), None, None) => ModelInput::Broadcast(nav),
        (None, Some(sp3), clock) => ModelInput::Precise(PreciseInput { sp3, clock }),
        (None, None, None) => ModelInput::Truth,
        _ => {
            return Err(
                "select either broadcast navigation or a precise model orbit/clock pair".into(),
            );
        }
    };
    let recorded = import_products(
        PreciseInput {
            sp3: &truth,
            clock: truth_clock.as_deref(),
        },
        model,
    )?;
    write_recorded(recorded, site, out)
}

fn write_recorded(
    mut recorded: gpsdo_wind_tunnel::ephemeris::RecordedSky,
    site: Option<[f64; 3]>,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let (start, end) = recorded
        .coverage()
        .ok_or("no common orbit/clock coverage")?;
    let start = start + 1.0; // allow transmit-time iteration at the first epoch
    let mut cfg = Scenario::default();
    cfg.duration_s = (end - start).floor().min(86400.0);
    cfg.warmup_s = 7200.0_f64.min(cfg.duration_s / 10.0);
    recorded.start_offset_s = start;
    cfg.sky.recorded = recorded;
    if let Some(xyz) = site {
        cfg.site =
            gpsdo_wind_tunnel::orbit::site_from_ecef(xyz).ok_or("invalid station ECEF position")?;
    }
    cfg.sky.ephemeris_sigma_m = 0.0;
    cfg.sky.satellite_clock_sigma_s = 0.0;
    cfg.validate()?;
    write_json(Path::new(out), &cfg)
}

#[cfg(test)]
mod tests {
    use super::{RunStage, run_command};
    use gpsdo_wind_tunnel::{
        config::Scenario,
        metrics::{default_taus, summarize},
        sim::run,
    };
    use std::fs;

    #[test]
    fn run_publishes_complete_trace_and_preserves_previous_result_on_failure()
    -> Result<(), Box<dyn std::error::Error>> {
        let scratch = RunStage::new(&std::env::temp_dir())?;
        let input = scratch.0.join("input.json");
        let out = scratch.0.join("results");
        let cfg = Scenario {
            duration_s: 128.0,
            warmup_s: 8.0,
            ..Scenario::default()
        };
        fs::write(&input, serde_json::to_vec(&cfg)?)?;
        let input = input.to_str().ok_or("non-UTF8 input path")?;
        let output = out.to_str().ok_or("non-UTF8 output path")?;
        run_command(input, output)?;
        let resolved: Scenario = super::read(input)?;
        let rows = run(&resolved)?;
        let expected = summarize(
            &rows,
            cfg.step_s,
            cfg.warmup_s,
            &default_taus(cfg.step_s),
            gpsdo_wind_tunnel::actuator::Actuator::command_bounds(&cfg.oscillator)?,
            cfg.thermal.setpoint_c,
        )?;
        let actual: serde_json::Value =
            serde_json::from_slice(&fs::read(out.join("metrics.json"))?)?;
        assert_eq!(
            fs::read_to_string(out.join("metrics.json"))?,
            format!("{}\n", serde_json::to_string_pretty(&expected)?)
        );
        let trace = fs::read_to_string(out.join("trace.csv"))?;
        let mut lines = trace.lines();
        assert_eq!(lines.next().ok_or("missing header")?.split(',').count(), 24);
        for (line, row) in lines.zip(&rows) {
            let mut cells = line.split(',');
            let time = cells.next().ok_or("missing time")?.parse::<f64>()?;
            let phase = cells.next().ok_or("missing phase")?.parse::<f64>()?;
            assert_eq!(time.to_bits(), row.time_s.to_bits());
            assert!((phase - row.phase_s).abs() <= row.phase_s.abs() * 1e-14);
        }
        assert_eq!(trace.lines().count(), rows.len() + 1);
        // A valid scenario that overflows a coupled output only after
        // emitting the first half of the trace.
        use gpsdo_wind_tunnel::coupling::{Coupling, Target, TracePoint, Transfer};
        let mut invalid = cfg;
        invalid.couplings.push(Coupling {
            trace: vec![
                TracePoint {
                    time_s: 0.0,
                    value: 0.0,
                },
                TracePoint {
                    time_s: 63.0,
                    value: 0.0,
                },
                TracePoint {
                    time_s: 64.0,
                    value: 2.0,
                },
            ]
            .into(),
            outputs: vec![Transfer {
                target: Target::OutputDelayS,
                direct_gain: 1e308,
                poles: vec![],
            }],
            ..Coupling::default()
        });
        invalid.validate()?;
        fs::write(input, serde_json::to_vec(&invalid)?)?;
        let Err(error) = run_command(input, output) else {
            return Err("unrepresentable coupling should abort the run".into());
        };
        assert!(error.to_string().contains("at 64 s"));
        assert_eq!(fs::read_to_string(out.join("trace.csv"))?, trace);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&fs::read(out.join("metrics.json"))?)?,
            actual
        );
        assert_eq!(fs::read_dir(&out)?.count(), 3);
        Ok(())
    }
}
