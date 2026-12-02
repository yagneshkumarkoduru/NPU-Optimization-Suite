#!/bin/bash
# G-set ablation of sbts_final2: abl_final2_cold, 5 seeds at 30 s.
set -euo pipefail
export CONFIGS="abl_final2_cold" SEEDS=0-4 IDS=55-81 TAG=ablation30
bash cloud/entry_gset_gpu.sh
