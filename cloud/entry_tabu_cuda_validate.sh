#!/bin/bash
# Fused CUDA tabu: GPU self-test, then configuration selection on synthetic large graphs (no G-set).
set -euo pipefail
BUDGET=${BUDGET:-30}
SEEDS=${SEEDS:-0-1}
CONFIGS=${CONFIGS:-"sbts_bsb sbts_cu_64_2e5 sbts_cu_256_2e5 sbts_cu_64_1e6 sbts_cu_256_1e6"}
pip install -q ninja 2>&1 | tail -1 || true
nvidia-smi --query-gpu=name,driver_version --format=csv | tee "$RUN_OUT/gpu.txt"
which nvcc || ls /usr/local/cuda/bin/nvcc
export PATH=/usr/local/cuda/bin:$PATH
python3 benchmarks/check_tabu_cuda.py --out "$RUN_OUT/check_tabu_cuda.json" 2>&1 | tee "$RUN_OUT/check_tabu_cuda.log"
python3 benchmarks/sb_validation.py --large --budget "$BUDGET" --seeds "$SEEDS" --configs $CONFIGS \
  --out "$RUN_OUT/validation_large.json" 2>&1 | tee "$RUN_OUT/validation_large.log"
python3 -c "import json,os;d=json.load(open(os.environ['RUN_OUT']+'/validation_large.json'));json.dump({'chosen':d['chosen'],'summary':d['summary']},open(os.environ['RUN_OUT']+'/summary.json','w'),indent=1)"
