#!/bin/bash
# G-set test: frozen sbts_final2 (dSB 32k + fused CUDA tabu polish), G55-G81, seeds 5-9 at 30 s.
set -euo pipefail
export CONFIGS="sbts_final2" SEEDS=5-9 IDS=55-81 TAG=test30
bash cloud/entry_gset_gpu.sh
