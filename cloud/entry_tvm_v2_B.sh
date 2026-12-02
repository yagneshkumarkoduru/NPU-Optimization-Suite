#!/bin/bash
# Second held-out set (TASKS_V2) shard B: MetaSchedule 2000 trials x 3 seeds vs analytic scheduler v1 and v2.
set -euo pipefail
export TASKS=r50_s2_3x3_28x256,r50_1x1_7x2048to512,bertL_ffn1_128x4096x1024 MS_TRIALS=2000 MS_SEEDS=0,1,2 ROUNDS=10 OURS_VERSIONS=v1,v2
bash cloud/entry_tvm.sh
