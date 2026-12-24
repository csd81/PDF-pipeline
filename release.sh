#!/usr/bin/env bash
set -euo pipefail

PROJECT_NAME=$(basename "$PWD")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ZIP_PATH="${PROJECT_NAME}_${TIMESTAMP}.zip"
ARCHIVE_PATH="${PROJECT_NAME}_${TIMESTAMP}.txt"

# Remove __pycache__ directories and stray .pyc/.pyo files
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete

# Zip the current directory, excluding all hidden directories/files and non-project folders
#zip -r "$ZIP_PATH" . \
#  -x "*/.*" \
#  -x "*/.*/*" \
#  -x "*venv*" \
#  -x "*node_modules*" \
#  -x "*.zip" \
#  -x "*.txt"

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
  ! -iname '*.lock' \
  ! -iname '*.pyc' \
  ! -iname '*.pyo' \
  -exec head -n -0 {} + > "$ARCHIVE_PATH"

echo "Cleaned and archived to: $ZIP_PATH and $ARCHIVE_PATH"
