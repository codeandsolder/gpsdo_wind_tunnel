//! Scoped edits of scenario records. Independent branches need not be
//! serialized, and recorded arrays are shared until actually edited.
use crate::config::{Receiver, Scenario, Sky};
use crate::coupling::Coupling;
use crate::ephemeris::{ModelTrack, ProductTrack, RecordedSky, Track};
use crate::replay::{ReferenceSource, ReplayTrace};
use crate::study::Change;
use num_traits::ToPrimitive;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Copy)]
struct Edit<'a> {
    path: &'a str,
    change: &'a Change,
}

pub fn apply(base: &Scenario, changes: &[Change]) -> Result<Scenario, String> {
    let edits = changes
        .iter()
        .map(|change| {
            let path = match change {
                Change::Set { path, .. } | Change::Scale { path, .. } => path,
            };
            if !path.starts_with('/') || path == "/" {
                return Err(format!("expected a non-root JSON pointer: {path}"));
            }
            Ok(Edit { path, change })
        })
        .collect::<Result<Vec<_>, String>>()?;
    patch_scenario(base, &edits)
}

fn change_value(entry: &mut Value, change: &Change, path: &str) -> Result<(), String> {
    match change {
        Change::Set { value, .. } => *entry = value.clone(),
        Change::Scale { factor, .. } => {
            if !factor.is_finite() || *factor < 0.0 {
                return Err("invalid intervention factor".into());
            }
            let original = entry
                .as_f64()
                .ok_or_else(|| format!("parameter is not numeric: {path}"))?;
            if entry.is_u64() || entry.is_i64() {
                let scaled = original * factor;
                if entry.as_u64().is_some_and(|n| n > (1_u64 << 53))
                    || entry
                        .as_i64()
                        .is_some_and(|n| n.unsigned_abs() > (1_u64 << 53))
                    || scaled.fract() != 0.0
                    || scaled.abs() > 2_f64.powi(53)
                {
                    return Err(format!(
                        "integer parameter cannot be scaled exactly: {path}"
                    ));
                }
                if scaled < 0.0 {
                    *entry = serde_json::Value::from(
                        scaled.to_i64().ok_or("scaled integer out of range")?,
                    );
                } else {
                    *entry = serde_json::Value::from(
                        scaled.to_u64().ok_or("scaled integer out of range")?,
                    );
                }
            } else {
                *entry = serde_json::Value::from(original * factor);
            }
        }
    }
    Ok(())
}

fn patch_json<T: Clone + Serialize + DeserializeOwned>(
    base: &T,
    edits: &[Edit<'_>],
) -> Result<T, String> {
    let Some(first) = edits.first() else {
        return Ok(base.clone());
    };
    // A replacement of the entire branch does not need its old value.
    let (mut value, remaining) = if let Edit {
        path: "",
        change: Change::Set { value, .. },
    } = first
    {
        (value.clone(), &edits[1..])
    } else {
        (
            serde_json::to_value(base).map_err(|e| e.to_string())?,
            edits,
        )
    };
    for edit in remaining {
        let entry = value
            .pointer_mut(edit.path)
            .ok_or_else(|| format!("unknown parameter {}", edit.path))?;
        change_value(entry, edit.change, edit.path)?;
    }
    serde_json::from_value(value).map_err(|e| e.to_string())
}

fn branch<T: Clone + Serialize + DeserializeOwned>(
    base: &T,
    edits: &[Edit<'_>],
    descend: impl FnOnce(&T, &[Edit<'_>]) -> Result<T, String>,
) -> Result<T, String> {
    if edits.is_empty() {
        Ok(base.clone())
    } else if edits.iter().any(|e| e.path.is_empty()) {
        // Ancestor replacements can change which descendants exist.
        // Keep their ordered edits in one JSON subtree, validating only
        // the final typed value rather than intermediate replacements.
        patch_json(base, edits)
    } else {
        descend(base, edits)
    }
}

fn groups<'a>(edits: &[Edit<'a>]) -> Result<BTreeMap<&'a str, Vec<Edit<'a>>>, String> {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for edit in edits {
        let path = edit
            .path
            .strip_prefix('/')
            .ok_or("invalid descendant JSON pointer")?;
        let (key, tail) = path
            .split_once('/')
            .map_or((path, ""), |(key, _)| (key, &path[key.len()..]));
        groups.entry(key).or_default().push(Edit {
            path: tail,
            ..*edit
        });
    }
    Ok(groups)
}

// Enumerate fields exhaustively: a new scenario field must be routed
// explicitly at compile time. Ordinary small subtrees use Serde; only
// branches containing shared recorded payloads need specialized descent.
macro_rules! patch_field {
    ($value:expr, $edits:expr) => {
        patch_json($value, $edits)
    };
    ($value:expr, $edits:expr, $patch:expr) => {
        $patch($value, $edits)
    };
}

macro_rules! record {
    ($name:ident, $ty:ident { $($field:ident $(=> $patch:expr)?),* $(,)? }) => {
        fn $name(base: &$ty, edits: &[Edit<'_>]) -> Result<$ty, String> {
            branch(base, edits, |base, edits| {
                let $ty { $($field),* } = base;
                let mut groups = groups(edits)?;
                let result = $ty {
                    $($field: patch_field!($field, &groups.remove(stringify!($field)).unwrap_or_default() $(, $patch)?)?),*
                };
                if let Some(key) = groups.keys().next() {
                    return Err(format!("unknown parameter field {key}"));
                }
                Ok(result)
            })
        }
    };
}

fn sequence<T>(
    values: &mut [T],
    edits: &[Edit<'_>],
    patch: impl Fn(&T, &[Edit<'_>]) -> Result<T, String>,
) -> Result<(), String> {
    for (key, group) in groups(edits)? {
        // Match serde_json pointer syntax: no plus sign or leading zeros.
        let index = key
            .parse::<usize>()
            .ok()
            .filter(|i| i.to_string() == key)
            .ok_or_else(|| format!("invalid array index {key}"))?;
        let value = values
            .get_mut(index)
            .ok_or_else(|| format!("unknown array index {key}"))?;
        *value = patch(value, &group)?;
    }
    Ok(())
}

fn vec_patch<T: Clone + Serialize + DeserializeOwned>(
    base: &Vec<T>,
    edits: &[Edit<'_>],
    patch: impl Fn(&T, &[Edit<'_>]) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    branch(base, edits, |base, edits| {
        let mut values = base.clone();
        sequence(&mut values, edits, patch)?;
        Ok(values)
    })
}

fn shared_patch<T: Clone + Serialize + DeserializeOwned>(
    base: &Arc<Vec<T>>,
    edits: &[Edit<'_>],
    patch: impl Fn(&T, &[Edit<'_>]) -> Result<T, String>,
) -> Result<Arc<Vec<T>>, String> {
    branch(base, edits, |base, edits| {
        let mut values = base.clone();
        sequence(Arc::make_mut(&mut values).as_mut_slice(), edits, patch)?;
        Ok(values)
    })
}

record!(patch_scenario, Scenario {
    duration_s, step_s, receiver_period_steps, warmup_s, seed, site,
    sky => patch_sky, rx => patch_receiver, oscillator, thermal, controller, outages,
    couplings => |base, edits| vec_patch(base, edits, patch_coupling),
});
record!(patch_sky, Sky {
    planes, satellites_per_plane, orbit_radius_m, inclination_deg, orbit_phase_deg,
    eccentricity, ephemeris_sigma_m, ephemeris_correlation_s, satellite_clock_sigma_s,
    satellite_clock_correlation_s, common_clock_sigma_s, common_clock_correlation_s,
    ionosphere_sigma_m, ionosphere_shell_height_m, troposphere_sigma_m, atmosphere_correlation_s,
    multipath, zenith_cn0_dbhz, recorded => patch_recorded,
});
record!(patch_receiver, Receiver {
    source => patch_source, stages, signals, acquisition_cn0_dbhz, tracking_cn0_dbhz,
    acquisition_s, acquisition_search_hz, tracking_residual_limit_hz, tracking_slew_limit_hz_per_s,
    measurement_mode, hatch_window_s, min_satellites, timestamp_resolution_s, timestamp_jitter_s,
    calibrated_delay_s, interference_loss_db, latency_epochs, nav_decode_latency_s, estimate_position,
});
record!(patch_coupling, Coupling {
    name, input, reference, bias, sine_amplitude, sine_period_s, ou_sigma, ou_tau_s, sample_sigma,
    trace => |base, edits| shared_patch(base, edits, patch_json), outputs,
});
record!(patch_recorded, RecordedSky {
    epoch_label, start_offset_s, tracks => |base, edits| shared_patch(base, edits, patch_track),
});
record!(patch_track, Track { name, truth => patch_product, model => patch_model });
record!(patch_product, ProductTrack {
    orbit => |base, edits| shared_patch(base, edits, patch_json),
    clock => |base, edits| shared_patch(base, edits, patch_json),
    max_orbit_gap_s, max_clock_gap_s, apply_relativistic_correction,
});
record!(patch_trace, ReplayTrace {
    label, reference, epoch_label, provenance, period_s, start_s, phase_sigma_s, rate_sigma,
    samples => |base, edits| shared_patch(base, edits, patch_json),
});

// The tag and payload are not independent when a variant changes. Only
// route into an existing payload if all edits stay inside that payload.
fn payload<'a>(edits: &[Edit<'a>], name: &str) -> Option<Vec<Edit<'a>>> {
    edits
        .iter()
        .map(|edit| {
            let path = edit.path.strip_prefix(name)?;
            (path.is_empty() || path.starts_with('/')).then_some(Edit { path, ..*edit })
        })
        .collect()
}

fn patch_source(base: &ReferenceSource, edits: &[Edit<'_>]) -> Result<ReferenceSource, String> {
    branch(base, edits, |base, edits| {
        if let ReferenceSource::Replay { trace } = base
            && let Some(edits) = payload(edits, "/trace")
        {
            Ok(ReferenceSource::Replay {
                trace: patch_trace(trace, &edits)?,
            })
        } else {
            patch_json(base, edits)
        }
    })
}

fn patch_model(base: &ModelTrack, edits: &[Edit<'_>]) -> Result<ModelTrack, String> {
    branch(base, edits, |base, edits| {
        match base {
            ModelTrack::Precise { track } => {
                if let Some(edits) = payload(edits, "/track") {
                    return Ok(ModelTrack::Precise {
                        track: patch_product(track, &edits)?,
                    });
                }
            }
            ModelTrack::Broadcast { messages } => {
                if let Some(edits) = payload(edits, "/messages") {
                    return Ok(ModelTrack::Broadcast {
                        messages: shared_patch(messages, &edits, patch_json)?,
                    });
                }
            }
            ModelTrack::Truth => {}
        }
        patch_json(base, edits)
    })
}
