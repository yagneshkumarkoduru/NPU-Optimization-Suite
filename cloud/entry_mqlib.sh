#!/bin/bash
# MQLib (published code, unmodified) on G-set G55-G81 at the same 30 s budget, one single-threaded run per core.
set -euo pipefail
HEUR=${HEUR:-"BURER2002"}
SEEDS=${SEEDS:-0-15}
TAG=${TAG:-mqlib_pilot}
BUDGET=${BUDGET:-}
apt-get update -y >/dev/null && apt-get install -y build-essential git python3-numpy >/dev/null
lscpu | head -20 > "$RUN_OUT/cpu.txt"
git clone -q https://github.com/MQLib/MQLib "$RUN_DATA/MQLib"
( cd "$RUN_DATA/MQLib" && git checkout -q 585496274af5abb0849d0d47e135496b4688680b && make -j"$(nproc)" >/dev/null 2>&1 )
export MQLIB_COMMIT=$(git -C "$RUN_DATA/MQLib" rev-parse HEAD)
export MQLIB_BUILD="AWS $(curl -s -H "X-aws-ec2-metadata-token: $(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')" http://169.254.169.254/latest/meta-data/instance-type), Ubuntu 24.04, $(g++ --version | head -1), project Makefile"
export MQLIB_LABEL="MEASURED (published baseline code, wall clock on AWS CPU, single-threaded runs, one per core)"
bash cloud/fetch_gset.sh "$RUN_DATA/gset"
cp "$RUN_DATA/gset/SHA1SUMS" "$RUN_OUT/"
export MQLIB_NATIVE=1 MQLIB_BIN="$RUN_DATA/MQLib" GSET_DIR_WSL="$RUN_DATA/gset" GSET_OUT_ROOT="$RUN_OUT"
python3 baselines/mqlib_gset/run_mqlib.py --heuristics $HEUR --ids large --seeds "$SEEDS" --workers "$(nproc)" --tag "$TAG" ${BUDGET:+--budget $BUDGET} \
  2>&1 | tee "$RUN_OUT/mqlib.log"
python3 - <<PY
import json,os
rows=[json.loads(l) for l in open(os.environ['RUN_OUT']+'/$TAG/mqlib_runs.jsonl')]
ok=[r for r in rows if 'best_cut' in r]
json.dump({"runs":len(rows),"ok":len(ok),"errors":len(rows)-len(ok)},open(os.environ['RUN_OUT']+'/summary.json','w'),indent=1)
PY
