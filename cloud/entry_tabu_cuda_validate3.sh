#!/bin/bash
# Third large-graph validation: variants around the dSB-seeded short tabu polish (no G-set).
set -euo pipefail
export CONFIGS="sbts_cu_dsb4k_64_2e4 sbts_cu_dsb4k_64_5e3 sbts_cu_dsb8k_64_2e4 sbts_cu_dsb4k_128_2e4 sbts_cu_dsb4k_64_2e4_cold"
bash cloud/entry_tabu_cuda_validate.sh
