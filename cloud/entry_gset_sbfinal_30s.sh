#!/bin/bash
# G-set test, ablation: plain long dSB (sb_final, frozen 2026-12-01), 10 seeds at 30 s on G55-G81.
set -euo pipefail
export CONFIGS="sb_final" SEEDS=0-9 IDS=55-81 TAG=test30
bash cloud/entry_gset_gpu.sh
