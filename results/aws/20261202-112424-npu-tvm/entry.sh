#!/bin/bash
# Sets 1 and 2: analytic v2 and v3 against the stored MetaSchedule (2000 x 3) best schedules,
# all re-measured in one process on this instance (no new MetaSchedule tuning).
set -euo pipefail
export TASKS=bert_ffn1_128x3072x768,bert_ffn2_128x768x3072,gemm_1024,bert_qkvo_128x768x768,bert_qk_12x128x128x64,bert_pv_12x128x64x128,r50_1x1_14x1024to256,r50_stem_7x7s2,r50_c2_3x3_56x64,r50_c3_3x3_28x128,r50_c4_3x3_14x256,r50_c5_3x3_7x512,r50_1x1_56x64to256,r50_s2_3x3_56x128,r50_1x1_28x128to512,bertL_proj_128x1024x1024,r50_s2_3x3_28x256,r50_1x1_7x2048to512,bertL_ffn1_128x4096x1024,r50_s2_3x3_14x512,r50_1x1_56x256to64,bertL_ffn2_128x1024x4096
export MS_SEEDS=0,1,2 MS_TRIALS=0 ROUNDS=10 OURS_VERSIONS=v2,v3 MS_DB_FROM=$RUN_DATA/ms
bash cloud/entry_tvm.sh
