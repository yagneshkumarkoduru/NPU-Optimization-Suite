#!/bin/bash
# G-set test at 300 s: frozen sbts_final2, G55-G81, seed 2.
set -euo pipefail
export CONFIGS="sbts_final2" SEEDS=2-2 IDS=55-81 TAG=test300 BUDGET=300
bash cloud/entry_gset_gpu.sh
