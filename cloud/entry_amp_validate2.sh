#!/bin/bash
# Amplitude-guided tabu, round 2 (late-window settledness): two pairs with and without guidance.
set -euo pipefail
export CONFIGS="sbts_final2 sbts_final2_amp sbts_dsb8k_2e5 sbts_dsb8k_2e5_amp" SEEDS=0-2 BUDGET=30
bash cloud/entry_tabu_cuda_validate.sh
