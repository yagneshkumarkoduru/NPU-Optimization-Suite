#!/bin/bash
# Amplitude-guided tabu: GPU self-test (incl. frozen mask), then sbts_final2 vs sbts_final2_amp on the
# synthetic large validation graphs (no G-set), 3 seeds x 30 s.
set -euo pipefail
export CONFIGS="sbts_final2 sbts_final2_amp" SEEDS=0-2 BUDGET=30
bash cloud/entry_tabu_cuda_validate.sh
