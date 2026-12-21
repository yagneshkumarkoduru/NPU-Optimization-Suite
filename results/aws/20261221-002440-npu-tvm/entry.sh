#!/bin/bash
# Warm-cost-model MetaSchedule on held-out set 3 (8 tasks x 3 seeds x 256 trials) vs analytic v3.
set -euo pipefail
export MS_TRIALS=256 MS_SEEDS=0,1,2 WARM_MAX=400 ROUNDS=10
bash cloud/entry_tvm_warm.sh
