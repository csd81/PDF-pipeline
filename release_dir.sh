#!/usr/bin/env bash
set -euo pipefail

PROJECT_NAME=$(basename "$PWD")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ARCHIVE_PATH="0_full_${TIMESTAMP}_${PROJECT_NAME}.txt"


# Remove __pycache__ directories and stray .pyc/.pyo files
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete


 

#find ./tests -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_tests.txt"
#find ./benchmarks -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_bench.txt"
find ./core -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_core.txt"
find ./pipeline -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_pipe.txt"
find ./quality  -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_quality.txt"
find ./ingest -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_ingest.txt"
find ./translate -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_translate.txt"
find ./export -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_export.txt"
find ./ui -name '__pycache__' -prune -o -type f -exec head -n -0 {} + > "${TIMESTAMP}_UI.txt" 
 

echo "Cleaned and archived to: $ARCHIVE_PATH"
