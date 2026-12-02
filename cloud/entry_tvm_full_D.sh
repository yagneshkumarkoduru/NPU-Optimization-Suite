#!/bin/bash
# Full batch shard D: MetaSchedule 2000 trials x 3 seeds vs analytic scheduler (k=24+8), 10 interleaved rounds.
set -euo pipefail
export TASKS=r50_c4_3x3_14x256,r50_c5_3x3_7x512,r50_1x1_56x64to256 MS_TRIALS=2000 MS_SEEDS=0,1,2 ROUNDS=10
bash cloud/entry_tvm.sh
