#!/bin/bash
# Pilot: MQLib BURER2002, 2 seeds per large instance at 30 s, to prove the build and parsing on AWS.
set -euo pipefail
export HEUR=BURER2002 SEEDS=0-1 TAG=mqlib_pilot
bash cloud/entry_mqlib.sh
