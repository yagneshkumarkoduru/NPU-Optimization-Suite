#!/bin/bash
# Pilot: v3 (padding, packing, measured local search) on one set-3 task without MetaSchedule, and on
# bert_qk with the stored MetaSchedule databases re-measured on this instance.
set -euo pipefail
export TASKS=vit_qk_12x197x197x64,bert_qk_12x128x128x64 MS_SEEDS=0,1,2 ROUNDS=5 OURS_VERSIONS=v2,v3 MS_DB_FROM=$RUN_DATA/ms MS_TRIALS=0
bash cloud/entry_tvm.sh
