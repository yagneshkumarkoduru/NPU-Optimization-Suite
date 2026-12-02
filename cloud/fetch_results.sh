#!/bin/bash
# Copy a finished run's outputs from S3 into results/aws/<run_id>/ (small files only).
set -euo pipefail
proj=$1; run=$2; dst=${3:-results/aws/$run}
mkdir -p "$dst"
aws s3 cp "s3://esfa-shd-runs-969739653654/research/$proj/$run/out/" "$dst/" --recursive --quiet \
  --exclude "*database_*.json" --exclude "*/logs/*" --exclude "pip_freeze.txt"
