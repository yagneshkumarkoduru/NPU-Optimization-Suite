#!/bin/bash
# MetaSchedule with a WARM XGB cost model (pretrained on the finished set-1 and set-2 tuning databases,
# same instance type) vs analytic v3 on held-out set 3. Parameters: TASKS, MS_TRIALS, MS_SEEDS, WARM_MAX, ROUNDS.
set -euo pipefail
TASKS=${TASKS:-vit_qkvo_197x768x768,vit_ffn1_197x3072x768,vit_ffn2_197x768x3072,vit_qk_12x197x197x64,vit_pv_12x197x64x197,r18_s2_3x3_56x64to128,r18_s2_3x3_28x128to256,r18_s2_3x3_14x256to512}
MS_TRIALS=${MS_TRIALS:-512}
MS_SEEDS=${MS_SEEDS:-0,1,2}
WARM_MAX=${WARM_MAX:-400}
ROUNDS=${ROUNDS:-10}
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
# training data: finished MetaSchedule databases of task sets 1 and 2 (never set 3)
DB="$RUN_DATA/msdb"; mkdir -p "$DB"
for r in 20261202-054507 20261202-054529 20261202-054551 20261202-054614 20261202-064126 20261202-064145 20261202-064221; do
  aws s3 cp "s3://esfa-shd-runs-969739653654/research/npu-tvm/$r-npu-tvm/out/tvm/ms/" "$DB/$r/" --recursive --quiet \
    --exclude "*" --include "*database_workload.json" --include "*database_tuning_record.json"
done
find "$DB" -name database_tuning_record.json | wc -l | tee "$RUN_OUT/n_databases.txt"
# guard: no set-3 task may appear in the training data
for t in ${TASKS//,/ }; do if find "$DB" -maxdepth 2 -type d -name "$t" | grep -q .; then echo "set-3 task $t in training data"; exit 3; fi; done
start=$(date +%s)
python3 compiler_tvm/run_task.py --tasks "$TASKS" --ms-trials "$MS_TRIALS" --ms-seeds "$MS_SEEDS" \
  --ours-versions v3 --rounds "$ROUNDS" --ms-warm-from "$DB" --ms-warm-max-per-db "$WARM_MAX" \
  --out "$RUN_OUT/tvm" 2>&1 | tee "$RUN_OUT/tvm.log"
python3 - <<PY
import json,glob,os
rows=[json.load(open(f)) for f in glob.glob(os.environ['RUN_OUT']+'/tvm/*.json') if not f.endswith('.model.json')]
json.dump({"tasks":len(rows),"wall_s":$(date +%s)-$start},open(os.environ['RUN_OUT']+'/summary.json','w'),indent=1)
PY
