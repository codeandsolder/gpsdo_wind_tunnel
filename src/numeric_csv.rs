//! Shared reader for unquoted numeric measurement CSVs.
use std::io::BufRead;

pub(crate) struct NumericCsv<R> {
    reader: R,
    fields: Vec<String>,
    buffer: String,
    line: usize,
}

impl<R: BufRead> NumericCsv<R> {
    pub(crate) fn new(mut reader: R) -> Result<Self, String> {
        let mut header = String::new();
        if reader.read_line(&mut header).map_err(|e| e.to_string())? == 0 {
            return Err("empty measurement CSV".into());
        }
        let fields = header
            .trim_end_matches(['\r', '\n'])
            .split(',')
            .map(|s| s.trim().to_owned())
            .collect();
        Ok(Self {
            reader,
            fields,
            buffer: String::new(),
            line: 1,
        })
    }

    pub(crate) fn column(&self, name: &str) -> Result<usize, String> {
        let mut matches = self
            .fields
            .iter()
            .enumerate()
            .filter(|(_, s)| s.as_str() == name);
        match (matches.next(), matches.next()) {
            (Some((i, _)), None) => Ok(i),
            _ => Err(format!("expected one CSV column {name}")),
        }
    }

    /// The selected column indices come from the header; a fixed array avoids
    /// allocating a separate vector of fields for every sample.
    pub(crate) fn next<const N: usize>(
        &mut self,
        columns: [usize; N],
    ) -> Result<Option<[&str; N]>, String> {
        self.buffer.clear();
        if self
            .reader
            .read_line(&mut self.buffer)
            .map_err(|e| format!("CSV line {}: {e}", self.line + 1))?
            == 0
        {
            return Ok(None);
        }
        self.line += 1;
        let mut selected = [""; N];
        let mut count = 0;
        for (i, value) in self
            .buffer
            .trim_end_matches(['\r', '\n'])
            .split(',')
            .enumerate()
        {
            count += 1;
            for (dst, column) in selected.iter_mut().zip(columns) {
                if column == i {
                    *dst = value.trim();
                }
            }
        }
        if count != self.fields.len() || columns.iter().any(|&i| i >= count) {
            return Err(format!(
                "CSV line {}: expected {} columns, got {count}",
                self.line,
                self.fields.len()
            ));
        }
        Ok(Some(selected))
    }
}

pub(crate) fn number(value: &str, name: &str) -> Result<f64, String> {
    let v = value
        .parse::<f64>()
        .map_err(|_| format!("invalid numeric column {name}"))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("nonfinite numeric column {name}"))
    }
}

pub(crate) fn optional_number(value: &str, name: &str) -> Result<Option<f64>, String> {
    if value.is_empty() {
        Ok(None)
    } else {
        number(value, name).map(Some)
    }
}
