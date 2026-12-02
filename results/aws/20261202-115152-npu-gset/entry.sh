#!/bin/bash
# G-set ablation of sbts_final2: abl_dsb32k_notabu, 5 seeds at 30 s.
set -euo pipefail
export CONFIGS="abl_dsb32k_notabu" SEEDS=0-4 IDS=55-81 TAG=ablation30
bash cloud/entry_gset_gpu.sh
