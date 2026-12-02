#!/bin/bash
# G-set G55-G81 with the in-house GPU SB family / SB+tabu hybrid at a fixed wall-clock budget.
# Parameters (edit per run, commit, then launch): CONFIGS, SEEDS, IDS, BUDGET (empty = 30 s rule), TAG.
set -euo pipefail
CONFIGS=${CONFIGS:-"sbts_final sb_final"}
SEEDS=${SEEDS:-0-0}
IDS=${IDS:-55-81}
TAG=${TAG:-pilot}
BUDGET=${BUDGET:-}
pip install -q ninja 2>&1 | tail -1 || true
export PATH=/usr/local/cuda/bin:$PATH
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$RUN_OUT/gpu.txt"
lscpu | head -20 > "$RUN_OUT/cpu.txt"
python3 -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" | tee "$RUN_OUT/torch.txt"
bash cloud/fetch_gset.sh "$RUN_DATA/gset"
cp "$RUN_DATA/gset/SHA1SUMS" "$RUN_OUT/"
export GSET_DIR="$RUN_DATA/gset" GSET_OUT_ROOT="$RUN_OUT"
export GSET_LABEL="MEASURED (real public benchmark, wall clock on AWS $(curl -s -H "X-aws-ec2-metadata-token: $(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')" http://169.254.169.254/latest/meta-data/instance-type) GPU)"
start=$(date +%s)
for c in $CONFIGS; do
  python3 benchmarks/gset_benchmark.py --config "$c" --ids "$IDS" --seeds "$SEEDS" --tag "$TAG" ${BUDGET:+--budget $BUDGET} \
    2>&1 | tee -a "$RUN_OUT/gset_${c}.log"
done
python3 - <<PY
import json,os,glob
rows=[json.loads(l) for f in glob.glob(os.environ['RUN_OUT']+'/$TAG/runs_*.jsonl') for l in open(f)]
json.dump({"runs":len(rows),"wall_s":$(date +%s)-$start,"mean_gap_pct":sum(r['gap_pct'] for r in rows)/max(1,len(rows))},
          open(os.environ['RUN_OUT']+'/summary.json','w'),indent=1)
PY
