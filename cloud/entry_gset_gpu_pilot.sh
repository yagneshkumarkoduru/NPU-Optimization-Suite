#!/bin/bash
# Pilot: one seed of the SB+tabu hybrid and plain dSB on G55-G81 at 30 s (about 17 min of solver time).
set -euo pipefail
export CONFIGS="sbts_final sb_final" SEEDS=0-0 IDS=55-81 TAG=pilot
bash cloud/entry_gset_gpu.sh
