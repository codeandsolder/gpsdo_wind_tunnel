#!/usr/bin/env bash
# Stream chronological RINEX or gzip-compressed Compact RINEX documents.
set -euo pipefail
if (( $# == 0 )); then
    echo "usage: decode_rinex.sh FILE..." >&2
    exit 2
fi
for file in "$@"; do
    case "$file" in
        *.crx.gz|*.CRX.gz) gzip -dc -- "$file" | crx2rnx ;;
        *.crx|*.CRX) crx2rnx < "$file" ;;
        *.gz) gzip -dc -- "$file" ;;
        *) cat -- "$file" ;;
    esac | awk '1'
done
