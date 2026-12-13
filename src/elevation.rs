//! Relative received C/N0 pattern. Measured tables are interpolated in dB;
//! explicit endpoints avoid an implicit extrapolation outside calibration.
use serde::{Deserialize, Serialize};
use std::cell::OnceCell;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GainPoint {
    pub elevation_deg: f64,
    pub relative_db: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Gain {
    SinPower { exponent: f64 },
    Table { points: Vec<GainPoint> },
}
impl Default for Gain {
    fn default() -> Self {
        Self::SinPower { exponent: 1.0 }
    }
}
/// Lazily prepare the two elevation coordinates shared by all bands at
/// one satellite epoch. Table-only patterns do not evaluate logarithms.
pub(crate) struct Elevation {
    sin_el: f64,
    degrees: OnceCell<f64>,
    log_sin: OnceCell<f64>,
}

impl Elevation {
    pub(crate) const fn new(sin_el: f64) -> Self {
        Self {
            sin_el,
            degrees: OnceCell::new(),
            log_sin: OnceCell::new(),
        }
    }

    pub(crate) fn degrees(&self) -> f64 {
        *self
            .degrees
            .get_or_init(|| self.sin_el.clamp(0.0, 1.0).asin().to_degrees())
    }

    fn log_sin(&self) -> f64 {
        *self.log_sin.get_or_init(|| self.sin_el.max(0.01).log10())
    }
}

impl Gain {
    /// Validate a relative pattern normalized at zenith.
    ///
    /// # Errors
    /// Invalid exponent, table endpoints, values or ordering.
    #[expect(
        clippy::float_cmp,
        reason = "table schema requires exact zenith and horizon endpoints"
    )]
    pub fn validate(&self) -> Result<(), String> {
        match self{
            Self::SinPower{exponent} if (0.0..=20.0).contains(exponent)=>Ok(()),
            Self::Table{points} if (2..=1024).contains(&points.len())&&
                points.first().is_some_and(|p|p.elevation_deg==0.0)&&
                points.last().is_some_and(|p|p.elevation_deg==90.0&&p.relative_db==0.0)&&
                points.iter().all(|p|p.elevation_deg.is_finite()&&(-100.0..=100.0).contains(&p.relative_db))&&
                points.windows(2).all(|p|p[0].elevation_deg<p[1].elevation_deg)=>Ok(()),
            _=>Err("invalid elevation C/N0 pattern: require finite bounded values and ordered 0..90 degree table normalized at zenith".into()),
        }
    }

    /// Relative power gain in dB at a valid visible elevation.
    #[must_use = "the returned gain contributes to the link budget"]
    pub fn relative_db(&self, sin_el: f64) -> f64 {
        self.relative_at(&Elevation::new(sin_el))
    }

    pub(crate) fn relative_at(&self, elevation: &Elevation) -> f64 {
        match self {
            Self::SinPower { exponent } => 10.0 * exponent * elevation.log_sin(),
            Self::Table { points } => {
                let elevation = elevation.degrees();
                let upper = points.partition_point(|p| p.elevation_deg < elevation);
                if upper == 0 {
                    return points.first().map_or(f64::NAN, |p| p.relative_db);
                }
                let Some(b) = points.get(upper) else {
                    return points.last().map_or(f64::NAN, |p| p.relative_db);
                };
                let a = points[upper - 1];
                let w = (elevation - a.elevation_deg) / (b.elevation_deg - a.elevation_deg);
                w.mul_add(b.relative_db - a.relative_db, a.relative_db)
            }
        }
    }
}
