#!/bin/bash
# Full batch shard B: MetaSchedule 2000 trials x 3 seeds vs analytic scheduler (k=24+8), 10 interleaved rounds.
set -euo pipefail
export TASKS=bert_qkvo_128x768x768,bert_qk_12x128x128x64,bert_pv_12x128x64x128,r50_1x1_14x1024to256 MS_TRIALS=2000 MS_SEEDS=0,1,2 ROUNDS=10
bash cloud/entry_tvm.sh
