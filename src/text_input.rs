//! Borrow complete physical records from a buffered scientific product.
use std::{borrow::Cow, io::BufRead};

pub struct Records<R> {
    reader: R,
    // Consumption is deferred until the next call, while the returned
    // slice borrows the reader's buffer.
    pending: usize,
    spill: Vec<u8>,
}

impl<R: BufRead> Records<R> {
    pub const fn new(reader: R) -> Self {
        Self {
            reader,
            pending: 0,
            spill: Vec::new(),
        }
    }

    pub fn next_bytes(&mut self) -> Result<Option<&[u8]>, String> {
        self.reader.consume(std::mem::take(&mut self.pending));
        self.spill.clear();
        // Inspect the buffer without copying. A second fill_buf call
        // does not refill an unconsumed buffer.
        let end = loop {
            let buf = match self.reader.fill_buf() {
                Ok(buf) => buf,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.to_string()),
            };
            if buf.is_empty() {
                return Ok(None);
            }
            if let Some(end) = memchr::memchr(b'\n', buf) {
                break Some(end);
            }
            // Only records crossing a buffer boundary need owned storage.
            self.spill.extend_from_slice(buf);
            let len = buf.len();
            self.reader.consume(len);
            break None;
        };
        if let Some(end) = end {
            self.pending = end + 1;
            let buf = self.reader.fill_buf().map_err(|e| e.to_string())?;
            return Ok(Some(strip_newline(&buf[..self.pending])));
        }
        self.reader
            .read_until(b'\n', &mut self.spill)
            .map_err(|e| e.to_string())?;
        Ok(Some(strip_newline(&self.spill)))
    }

    pub fn next_text(&mut self) -> Result<Option<&str>, String> {
        self.next_bytes()?
            .map(|bytes| {
                // The fast path returns a validated borrowed str.
                // On invalid text preserve the standard detailed error.
                smoothutf8::from_utf8(bytes)
                    .map_or_else(|| std::str::from_utf8(bytes).map_err(|e| e.to_string()), Ok)
            })
            .transpose()
    }

    pub fn next_lossy(&mut self) -> Result<Option<Cow<'_, str>>, String> {
        Ok(self.next_bytes()?.map(lossy_text))
    }
}

fn strip_newline(bytes: &[u8]) -> &[u8] {
    bytes
        .strip_suffix(b"\n")
        .map_or(bytes, |line| line.strip_suffix(b"\r").unwrap_or(line))
}

pub fn lossy_text(bytes: &[u8]) -> Cow<'_, str> {
    std::str::from_utf8(bytes).map_or_else(|_| String::from_utf8_lossy(bytes), Cow::Borrowed)
}

#[cfg(test)]
mod tests {
    use super::Records;
    use std::io::{BufReader, Read};

    #[test]
    fn records_preserve_line_endings_across_every_buffer_boundary() -> Result<(), String> {
        let input = "alpha\r\n\nβeta\r\nlong record with spaces\nlast\r";
        let expected = ["alpha", "", "βeta", "long record with spaces", "last\r"];
        for capacity in 1..=input.len() + 1 {
            let mut reader = Records::new(BufReader::with_capacity(capacity, input.as_bytes()));
            for line in expected {
                assert_eq!(reader.next_text()?, Some(line));
            }
            assert_eq!(reader.next_text()?, None);
            assert_eq!(reader.next_text()?, None);
        }
        Ok(())
    }

    #[test]
    fn records_distinguish_invalid_utf8_from_lossy_comments() -> Result<(), String> {
        let input = b"valid\ncomment \xff\r\nend";
        for capacity in [1, 2, 7, 64] {
            let mut reader = Records::new(BufReader::with_capacity(capacity, input.as_slice()));
            assert_eq!(reader.next_text()?, Some("valid"));
            assert!(reader.next_text().is_err());
            let mut reader = Records::new(BufReader::with_capacity(capacity, input.as_slice()));
            assert_eq!(reader.next_lossy()?.as_deref(), Some("valid"));
            assert_eq!(reader.next_lossy()?.as_deref(), Some("comment �"));
            assert_eq!(reader.next_lossy()?.as_deref(), Some("end"));
            assert!(reader.next_lossy()?.is_none());
        }
        Ok(())
    }

    #[test]
    fn records_retry_interruption_but_reject_unfinished_record_after_io_failure()
    -> Result<(), String> {
        struct Source {
            remaining: &'static [u8],
            interrupted: bool,
        }

        impl Read for Source {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                if self.remaining.is_empty() {
                    return Err(std::io::Error::other("source failed"));
                }
                self.remaining.read(buf)
            }
        }

        for capacity in [1, 3, 64] {
            let source = Source {
                remaining: b"first\npartial",
                interrupted: false,
            };
            let mut reader = Records::new(BufReader::with_capacity(capacity, source));
            assert_eq!(reader.next_text()?, Some("first"));
            assert_eq!(reader.next_text(), Err("source failed".into()));
        }
        Ok(())
    }
}
