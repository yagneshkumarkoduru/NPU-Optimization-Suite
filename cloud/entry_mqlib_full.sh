#!/bin/bash
# Full MQLib baseline on G55-G81: BURER2002 and HH at 30 s x 16 seeds, BURER2002 at 300 s x 16 seeds.
set -euo pipefail
export HEUR="BURER2002 HH" SEEDS=0-15 TAG=mqlib_30s BUDGET=
bash cloud/entry_mqlib.sh
cp "$RUN_OUT/summary.json" "$RUN_OUT/summary_30s.json"
# second pass reuses the build; entry_mqlib.sh re-clones into the same folder, so run the runner directly
export MQLIB_NATIVE=1 MQLIB_BIN="$RUN_DATA/MQLib" GSET_DIR_WSL="$RUN_DATA/gset" GSET_OUT_ROOT="$RUN_OUT"
export MQLIB_LABEL="MEASURED (published baseline code, wall clock on AWS CPU, single-threaded runs, one per core)"
python3 baselines/mqlib_gset/run_mqlib.py --heuristics BURER2002 --ids large --seeds 0-15 --workers "$(nproc)" \
  --tag mqlib_300s --budget 300 2>&1 | tee "$RUN_OUT/mqlib_300s.log"
