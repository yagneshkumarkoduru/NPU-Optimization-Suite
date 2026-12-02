#!/bin/bash
# Pilot: two tasks, MetaSchedule 128 trials x 1 seed, ours k=24+8, to prove the pipeline and measure trials/s.
set -euo pipefail
export TASKS=bert_qkvo_128x768x768,r50_c3_3x3_28x128 MS_TRIALS=128 MS_SEEDS=0 ROUNDS=5
bash cloud/entry_tvm.sh
