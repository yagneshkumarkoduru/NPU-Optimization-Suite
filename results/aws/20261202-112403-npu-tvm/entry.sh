#!/bin/bash
# Held-out set 3 shard C: MetaSchedule 2000 trials x 3 seeds vs analytic scheduler v1, v2, v3.
set -euo pipefail
export TASKS=vit_ffn2_197x768x3072,r18_s2_3x3_14x256to512,r18_ds_1x1s2_56x64to128 MS_TRIALS=2000 MS_SEEDS=0,1,2 ROUNDS=10 OURS_VERSIONS=v1,v2,v3
bash cloud/entry_tvm.sh
