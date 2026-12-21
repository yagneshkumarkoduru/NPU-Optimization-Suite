#!/bin/bash
# Pilot of the warm-cost-model MetaSchedule run: one set-3 task, one seed, 128 trials, small pretraining sample.
set -euo pipefail
export TASKS=vit_qkvo_197x768x768 MS_TRIALS=128 MS_SEEDS=0 WARM_MAX=50 ROUNDS=5
bash cloud/entry_tvm_warm.sh
