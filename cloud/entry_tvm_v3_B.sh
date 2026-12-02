#!/bin/bash
# Held-out set 3 shard B: MetaSchedule 2000 trials x 3 seeds vs analytic scheduler v1, v2, v3.
set -euo pipefail
export TASKS=vit_ffn1_197x3072x768,vit_pv_12x197x64x197,r18_s2_3x3_28x128to256 MS_TRIALS=2000 MS_SEEDS=0,1,2 ROUNDS=10 OURS_VERSIONS=v1,v2,v3
bash cloud/entry_tvm.sh
