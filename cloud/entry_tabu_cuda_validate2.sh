#!/bin/bash
# Second large-graph validation: dSB-seeded CUDA tabu variants against plain long dSB (no G-set).
set -euo pipefail
export CONFIGS="sb_dsb_long sbts_cu_dsb4k_64_2e4 sbts_cu_dsb4k_64_2e5 sbts_cu_dsb4k_256_2e5 sbts_cu_dsb1k_256_1e6"
bash cloud/entry_tabu_cuda_validate.sh
