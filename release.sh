#!/usr/bin/env bash
set -euo pipefail

PROJECT_NAME=$(basename "$PWD")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ARCHIVE_PATH="0_full_${TIMESTAMP}_${PROJECT_NAME}.txt"


# Remove __pycache__ directories and stray .pyc/.pyo files
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete


# Concatenate source files into a single text archive, pruning all hidden directories
find . \( -path '*/.*' \
  -o -path '*/__pycache__' \
  -o -path '*/venv' \
  -o -path '*/tests' \
  -o -path '*/node_modules' \
  -o -path './workspaces' \
  -o -path './kb' \
  \) -prune -o -type f \
  ! -path "./$ARCHIVE_PATH" \
  ! -iname '*.zip' \
  ! -iname '*.txt' \
  ! -iname '*.sqlite3' \
  ! -iname '*.sqlite3*' \
  ! -iname '*.lock' \
  ! -iname '*.pyc' \
  ! -iname '*.pyo' \
  -exec head -n -0 {} + > "$ARCHIVE_PATH"

find ./tests -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_tests.txt"
find ./core ./quality ./terminology -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_core.txt"
find ./ingest ./translate ./export -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_phases.txt"
#find ./benchmarks -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_bench.txt"
find ./ui -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_UI.txt"


echo "Cleaned and archived to: $ARCHIVE_PATH"
