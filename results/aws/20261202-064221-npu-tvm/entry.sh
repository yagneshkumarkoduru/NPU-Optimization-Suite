#!/bin/bash
# Second held-out set (TASKS_V2) shard C: MetaSchedule 2000 trials x 3 seeds vs analytic scheduler v1 and v2.
set -euo pipefail
export TASKS=r50_s2_3x3_14x512,r50_1x1_56x256to64,bertL_ffn2_128x1024x4096 MS_TRIALS=2000 MS_SEEDS=0,1,2 ROUNDS=10 OURS_VERSIONS=v1,v2
bash cloud/entry_tvm.sh
