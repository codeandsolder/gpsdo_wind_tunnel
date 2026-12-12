//! Convert measured conditional per-band C/N0 profiles to receiver gain
//! tables. This is link-budget calibration, not acquisition probability.
use crate::calibration::frequency;
use crate::config::Scenario;
use crate::elevation::{Gain, GainPoint};
use crate::numeric::count_f64;
use crate::rx::rf_budget;
use crate::station::ProfileBin;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct ProfileInput {
    pub options: crate::station::Options,
    pub training_signal_profile: Vec<ProfileBin>,
    pub heldout_signal_profile: Vec<ProfileBin>,
}
#[derive(Debug, Clone, Serialize)]
pub struct BandValidation {
    pub carrier_hz: f64,
    pub reference_cn0_dbhz: f64,
    pub training_bins: usize,
    pub heldout_bins: usize,
    pub heldout_count: u64,
    pub heldout_mean_error_db: Option<f64>,
    pub heldout_rms_error_db: Option<f64>,
}
#[derive(Debug, Clone, Serialize)]
pub struct ProfileValidation {
    pub bands: Vec<BandValidation>,
    pub assumption: String,
}

#[expect(
    clippy::float_cmp,
    reason = "bin centers are exact half-decade integer elevations"
)]
fn points(bins: &[ProfileBin], band: usize, min_count: u64) -> Result<(f64, Gain), String> {
    let mut values = Vec::new();
    for bin in bins {
        let stat = &bin.cn0_dbhz[band];
        if stat.count >= min_count {
            let mean = stat.mean.ok_or("missing measured C/N0 mean")?;
            if !mean.is_finite()
                || !(0.0..=100.0).contains(&mean)
                || !(0..=80).contains(&bin.elevation_min_deg)
            {
                return Err("invalid measured C/N0 bin".into());
            }
            values.push((f64::from(bin.elevation_min_deg) + 5.0, mean));
        }
    }
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    if values.len() < 2 || values.windows(2).any(|p| p[0].0 == p[1].0) {
        return Err("insufficient distinct measured elevation bins".into());
    }
    let reference = values.last().ok_or("missing elevation reference")?.1;
    let mut points = vec![GainPoint {
        elevation_deg: 0.0,
        relative_db: values[0].1 - reference,
    }];
    points.extend(values.iter().map(|&(e, cn0)| GainPoint {
        elevation_deg: e,
        relative_db: cn0 - reference,
    }));
    points.push(GainPoint {
        elevation_deg: 90.0,
        relative_db: 0.0,
    });
    let gain = Gain::Table { points };
    gain.validate()?;
    Ok((reference, gain))
}

/// Apply training-only measured band profiles to a base scenario.
///
/// The inferred common zenith input compensates the base RF cascade so the
/// post-cascade nominal C/N0 matches the observed reference. Relative band
/// gains are measured, and the tracking loop and multipath parameters remain
/// untouched. Each configured band must have an explicit measured profile.
///
/// # Errors
/// Missing frequency coverage, invalid profiles or invalid output scenario.
pub fn apply(
    mut cfg: Scenario,
    profiles: &[ProfileInput],
    min_count: u64,
) -> Result<(Scenario, ProfileValidation), String> {
    if profiles.is_empty() || min_count == 0 {
        return Err("provide calibration profiles and a positive bin count".into());
    }
    let mut selected = Vec::new();
    for signal in &cfg.rx.signals {
        // Prefer the profile with most training observations for each
        // frequency. Repeated L1 rows in overlapping reports are not pooled.
        let mut best = None::<(&ProfileInput, usize, u64)>;
        for profile in profiles {
            for i in 0..2 {
                if frequency(&profile.options.signals[i]) != Some(signal.carrier_hz) {
                    continue;
                }
                let count = profile
                    .training_signal_profile
                    .iter()
                    .map(|b| b.cn0_dbhz[i].count)
                    .sum::<u64>();
                if best.is_none_or(|(_, _, old)| count > old) {
                    best = Some((profile, i, count));
                }
            }
        }
        let (profile, band, _) =
            best.ok_or_else(|| format!("no measured C/N0 profile for {} Hz", signal.carrier_hz))?;
        let (reference, gain) = points(&profile.training_signal_profile, band, min_count)?;
        selected.push((profile, band, reference, gain));
    }
    let common = selected.first().ok_or("no scenario signals")?.2;
    let budget = rf_budget(&cfg.rx);
    cfg.sky.zenith_cn0_dbhz = common
        + budget.noise_figure_db
        + budget.implementation_loss_db
        + cfg.rx.interference_loss_db;
    let mut validation = Vec::new();
    for (signal, (profile, band, reference, gain)) in cfg.rx.signals.iter_mut().zip(selected) {
        let mut count = 0_u64;
        let mut sum = 0.0;
        let mut square = 0.0;
        let mut bins = 0;
        for bin in &profile.heldout_signal_profile {
            let s = &bin.cn0_dbhz[band];
            if s.count < min_count {
                continue;
            }
            let observed = s.mean.ok_or("missing held-out C/N0 mean")?;
            let pred = reference
                + gain.relative_db((f64::from(bin.elevation_min_deg) + 5.0).to_radians().sin());
            let e = pred - observed;
            count += s.count;
            sum = f64::mul_add(e, count_f64(s.count), sum);
            square = f64::mul_add(e * e, count_f64(s.count), square);
            bins += 1;
        }
        let train = profile
            .training_signal_profile
            .iter()
            .filter(|b| b.cn0_dbhz[band].count >= min_count)
            .count();
        signal.cn0_offset_db = reference - common;
        signal.elevation_gain = gain;
        validation.push(BandValidation {
            carrier_hz: signal.carrier_hz,
            reference_cn0_dbhz: reference,
            training_bins: train,
            heldout_bins: bins,
            heldout_count: count,
            heldout_mean_error_db: (count > 0).then_some(sum / count_f64(count)),
            heldout_rms_error_db: (count > 0).then(|| (square / count_f64(count)).sqrt()),
        });
    }
    cfg.validate()?;
    Ok((cfg,ProfileValidation{bands:validation,assumption:"Conditional measured mean C/N0 at elevation-bin centers; flat extension to 0 and 90 degrees; no inferred untracked-satellite acquisition probability. Held-out RMS is count-weighted error of bin means, not individual observation RMS.".into()}))
}
