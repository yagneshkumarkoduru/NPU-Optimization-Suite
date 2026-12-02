#!/bin/bash
# Tuned-TVM head-to-head on an AWS CPU: MetaSchedule (tune_tir) vs the in-house analytic scheduler.
# Parameters: TASKS (comma list or all), MS_TRIALS, MS_SEEDS, OURS_K, OURS_REFINE, ROUNDS.
set -euo pipefail
TASKS=${TASKS:-all}
MS_TRIALS=${MS_TRIALS:-2000}
MS_SEEDS=${MS_SEEDS:-0,1,2}
OURS_K=${OURS_K:-24}
OURS_REFINE=${OURS_REFINE:-8}
ROUNDS=${ROUNDS:-10}
OURS_VERSIONS=${OURS_VERSIONS:-v1}
MS_DB_FROM=${MS_DB_FROM:-}
apt-get update -y >/dev/null && apt-get install -y python3-venv python3-pip git >/dev/null
python3 -m venv /opt/venv
. /opt/venv/bin/activate
pip install -q apache-tvm==0.27.0.post1 "apache-tvm-ffi==0.1.14.post1" numpy xgboost psutil scipy cloudpickle tornado 2>&1 | tail -2
pip freeze > "$RUN_OUT/pip_freeze.txt"
lscpu > "$RUN_OUT/cpu.txt"
TOK=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
export INSTANCE_TYPE=$(curl -s -H "X-aws-ec2-metadata-token: $TOK" http://169.254.169.254/latest/meta-data/instance-type)
export TVM_NUM_THREADS=$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)
export CODE_COMMIT=$(cat COMMIT 2>/dev/null || echo unknown)
start=$(date +%s)
python3 compiler_tvm/run_task.py --tasks "$TASKS" --ms-trials "$MS_TRIALS" --ms-seeds "$MS_SEEDS" \
  --ours-k "$OURS_K" --ours-refine "$OURS_REFINE" --rounds "$ROUNDS" --ours-versions "$OURS_VERSIONS" ${MS_DB_FROM:+--ms-db-from "$MS_DB_FROM"} --out "$RUN_OUT/tvm" 2>&1 | tee "$RUN_OUT/tvm.log"
python3 - <<PY
import json,glob,os
rows=[json.load(open(f)) for f in glob.glob(os.environ['RUN_OUT']+'/tvm/*.json')]
json.dump({"tasks":len(rows),"wall_s":$(date +%s)-$start},open(os.environ['RUN_OUT']+'/summary.json','w'),indent=1)
PY
