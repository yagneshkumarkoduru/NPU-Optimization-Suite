#!/bin/bash
# Full batch shard C: MetaSchedule 2000 trials x 3 seeds vs analytic scheduler (k=24+8), 10 interleaved rounds.
set -euo pipefail
export TASKS=r50_stem_7x7s2,r50_c2_3x3_56x64,r50_c3_3x3_28x128 MS_TRIALS=2000 MS_SEEDS=0,1,2 ROUNDS=10
bash cloud/entry_tvm.sh
