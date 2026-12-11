# /// script
# requires-python = ">=3.13"
# dependencies = ["hatanaka"]
# ///
"""Stream chronological compressed RINEX documents without temporary files."""
from pathlib import Path
import sys
import hatanaka
for name in sys.argv[1:]:
    data = hatanaka.decompress(Path(name))
    sys.stdout.buffer.write(data)
    if not data.endswith(b"\n"):
        sys.stdout.buffer.write(b"\n")
