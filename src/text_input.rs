//! Reusable line buffers for streamed scientific text products.
use std::{borrow::Cow, io::BufRead};

// Match BufRead::lines newline semantics without allocating a String for
// every observation record.
pub fn next_line(reader: &mut impl BufRead, line: &mut String) -> Result<bool, String> {
    line.clear();
    if reader.read_line(line).map_err(|e| e.to_string())? == 0 {
        return Ok(false);
    }
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
    Ok(true)
}

// Historical calibration comments can contain non-UTF8 bytes. Preserve
// the previous lossy decoding convention without retaining the whole file.
pub fn next_lossy_line<'a>(
    reader: &mut impl BufRead,
    bytes: &'a mut Vec<u8>,
) -> Result<Option<Cow<'a, str>>, String> {
    bytes.clear();
    if reader.read_until(b'\n', bytes).map_err(|e| e.to_string())? == 0 {
        return Ok(None);
    }
    if bytes.last() == Some(&b'\n') {
        bytes.pop();
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
    }
    Ok(Some(String::from_utf8_lossy(bytes)))
}
