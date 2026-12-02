#!/bin/bash
# Ising-for-scheduling link: two-die operator partitioning solved by the SB engine vs CP-SAT optimum.
set -euo pipefail
apt-get update -y >/dev/null && apt-get install -y python3-venv >/dev/null
python3 -m venv /opt/venv && . /opt/venv/bin/activate
pip install -q numpy torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -1
pip install -q ortools networkx 2>&1 | tail -1
pip freeze > "$RUN_OUT/pip_freeze.txt"
python3 ising_link/partition.py --out "$RUN_OUT/partition.json" --device cpu 2>&1 | tee "$RUN_OUT/partition.log"
python3 -c "import json,os;d=json.load(open(os.environ['RUN_OUT']+'/partition.json'));json.dump({'graphs':len(d['graphs'])},open(os.environ['RUN_OUT']+'/summary.json','w'))"
