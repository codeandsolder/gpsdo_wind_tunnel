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

// Read physical byte columns before decoding historical comments, which
// may contain invalid UTF8. Reuse the line storage for every record.
pub fn next_bytes_line(reader: &mut impl BufRead, bytes: &mut Vec<u8>) -> Result<bool, String> {
    bytes.clear();
    if reader.read_until(b'\n', bytes).map_err(|e| e.to_string())? == 0 {
        return Ok(false);
    }
    if bytes.last() == Some(&b'\n') {
        bytes.pop();
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
    }
    Ok(true)
}

pub fn lossy_text(bytes: &[u8]) -> Cow<'_, str> {
    // The UTF8 validator has a word-at-a-time ASCII fast path; only
    // invoke the replacement decoder for genuinely invalid text.
    std::str::from_utf8(bytes).map_or_else(|_| String::from_utf8_lossy(bytes), Cow::Borrowed)
}

pub fn next_lossy_line<'a>(
    reader: &mut impl BufRead,
    bytes: &'a mut Vec<u8>,
) -> Result<Option<Cow<'a, str>>, String> {
    if !next_bytes_line(reader, bytes)? {
        return Ok(None);
    }
    Ok(Some(lossy_text(bytes)))
}
