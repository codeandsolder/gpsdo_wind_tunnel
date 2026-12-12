//! Shared allocation-free numeric output formatting.
/// Format a present numeric CSV cell without allocating a temporary string.
pub struct OptionalCell(pub Option<f64>);

impl std::fmt::Display for OptionalCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(value) = self.0 {
            write!(f, "{value:.15e}")?;
        }
        Ok(())
    }
}
