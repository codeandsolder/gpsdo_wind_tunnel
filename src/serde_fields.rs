//! Helpers for typed streaming deserialization of tagged payloads.
use serde::{Deserialize, Deserializer};

/// An omitted field defaults to None, but a present field must contain a
/// value of its actual type (including rejecting an explicit JSON null).
pub fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}
