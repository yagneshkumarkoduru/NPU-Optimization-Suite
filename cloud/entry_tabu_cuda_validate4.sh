#!/bin/bash
# Fourth large-graph validation: longer dSB ramps before the short CUDA tabu polish (no G-set).
set -euo pipefail
export CONFIGS="sbts_cu_dsb8k_64_2e4 sbts_cu_dsb16k_64_2e4 sbts_cu_dsb16k_64_5e3 sbts_cu_dsb32k_64_2e4"
bash cloud/entry_tabu_cuda_validate.sh
