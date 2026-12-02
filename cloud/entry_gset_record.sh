#!/bin/bash
# Record attempt on one large G-set instance with the frozen sbts_final2: consecutive 1 h runs with
# different seeds, each written on completion (survives a spot interruption). Not a fair benchmark.
set -euo pipefail
GID=${GID:?}
NRUNS=${NRUNS:-7}
pip install -q ninja 2>&1 | tail -1 || true
export PATH=/usr/local/cuda/bin:$PATH
nvidia-smi --query-gpu=name --format=csv | tee "$RUN_OUT/gpu.txt"
bash cloud/fetch_gset.sh "$RUN_DATA/gset"
export GSET_DIR="$RUN_DATA/gset" GSET_OUT_ROOT="$RUN_OUT"
for s in $(seq 0 $((NRUNS-1))); do
  python3 benchmarks/gset_record_attempt.py --id "$GID" --hours 1 --seed "$s" --config sbts_final2 2>&1 | tee -a "$RUN_OUT/record.log"
done
python3 -c "import json,glob,os;r=[json.load(open(f)) for f in glob.glob(os.environ['RUN_OUT']+'/record_attempts/*.json')];json.dump({'runs':len(r),'best':max(x['best_cut_verified'] for x in r),'bks':r[0]['bks']},open(os.environ['RUN_OUT']+'/summary.json','w'))"
