#!/usr/bin/env bash
set -euo pipefail

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
for dir in core export ingest pipeline quality tests translate ui; do
  find "./$dir" \( -path '*/.*' -o -path '*/__pycache__' \) -prune -o \
    -type f ! -name '*.pyc' ! -name '*.pyo' \
    -exec head -n -0 {} + > "${TIMESTAMP}_${dir}.txt"
done
