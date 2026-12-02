#!/bin/bash
# Full batch shard A: MetaSchedule 2000 trials x 3 seeds vs analytic scheduler (k=24+8), 10 interleaved rounds.
set -euo pipefail
export TASKS=bert_ffn1_128x3072x768,bert_ffn2_128x768x3072,gemm_1024 MS_TRIALS=2000 MS_SEEDS=0,1,2 ROUNDS=10
bash cloud/entry_tvm.sh
