#!/usr/bin/env bash
# Downloads a list of files, one after another. A file that fails is left for later and the
# others go on; the pending ones are retried every hour, for up to 48 h (Google Drive answers
# "quota exceeded" for a while when a public file has been downloaded too often).
#
# usage: download_queue.sh <list file>
#   lines: gdrive <file_id> <out_path>
#          onedrive <share link> <out_dir>
set -u
TOOLS=$(cd "$(dirname "$0")" && pwd)
mapfile -t pending < <(grep -v -E '^\s*(#|$)' "$1")
for round in $(seq 1 48); do
  left=()
  for line in "${pending[@]}"; do
    read -r kind src out <<< "$line"
    mkdir -p "$(dirname "$out")"
    if [ "$kind" = gdrive ]; then
      python3 -P "$TOOLS/gdrive.py" get "$src" "$out" && continue
    else
      mkdir -p "$out"
      python3 -P "$TOOLS/onedrive.py" --share "$src" get - "$out" && continue
    fi
    echo "$(date -u +%FT%TZ) $out: failed in round $round, left for later"
    left+=("$line")
  done
  [ ${#left[@]} -eq 0 ] && { echo QUEUE_DONE; exit 0; }
  pending=("${left[@]}")
  sleep 3600
done
echo "QUEUE_INCOMPLETE: ${pending[*]}"
