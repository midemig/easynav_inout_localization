#!/usr/bin/env bash
# Waits for an i2Nav-Robot sequence's download (onedrive.py's log) and then prepares it for
# analysis only (sha256, conversion, maps in $I2NAV/maps) and runs gnss_wall.py on it.
#
# usage: process_when_downloaded.sh <seq> <download log>
set -uo pipefail
SEQ=$1
LOG=$2
TOOLS=$(cd "$(dirname "$0")/.." && pwd)
I2NAV=${INOUT_DATA:-/naspool/bagfiles/in_out/hybrid_loc_ws}/i2nav
OUT=$I2NAV/analysis/gnss_wall
mkdir -p "$OUT"
until grep -q -E "^${SEQ}_trajectory.csv: .*(ok|complete)" "$LOG"; do
  if grep -q "FAILED $SEQ" "$LOG"; then echo "$SEQ: download failed"; exit 1; fi
  sleep 60
done
RAW=$I2NAV/raw_direct ANALYSIS_ONLY=1 "$TOOLS/prepare_sequence.sh" "$SEQ" \
  > "$I2NAV/prepare_$SEQ.log" 2>&1 || { echo "$SEQ: prepare failed"; exit 1; }
for r in f9p oem7; do
  PYTHONPATH=$TOOLS python3 -P "$TOOLS/analysis/gnss_wall.py" --seq "$SEQ" --receiver $r \
    --out "$OUT" > "$OUT/${SEQ}_$r.txt" 2>&1
done
echo "$SEQ: done"
