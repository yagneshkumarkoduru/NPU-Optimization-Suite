#!/bin/bash
# Ablation of the analytic model: v3 vs v3rand (same template and trial rules, random candidates),
# set 3 (held out) and set 1 tasks, 3 search seeds, no MetaSchedule.
set -euo pipefail
apt-get update -y >/dev/null && apt-get install -y python3-venv python3-pip >/dev/null
python3 -m venv /opt/venv && . /opt/venv/bin/activate
pip install -q apache-tvm==0.27.0.post1 "apache-tvm-ffi==0.1.14.post1" numpy xgboost psutil scipy cloudpickle tornado 2>&1 | tail -1
export TVM_NUM_THREADS=$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)
TOK=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
export INSTANCE_TYPE=$(curl -s -H "X-aws-ec2-metadata-token: $TOK" http://169.254.169.254/latest/meta-data/instance-type)
T=vit_qkvo_197x768x768,vit_ffn1_197x3072x768,vit_ffn2_197x768x3072,vit_qk_12x197x197x64,vit_pv_12x197x64x197,r18_s2_3x3_56x64to128,r18_s2_3x3_28x128to256,r18_s2_3x3_14x256to512,r18_ds_1x1s2_56x64to128,bert_ffn1_128x3072x768,bert_qk_12x128x128x64,r50_c2_3x3_56x64,r50_stem_7x7s2,gemm_1024
for sd in 0 1 2; do
  python3 compiler_tvm/run_task.py --tasks "$T" --ms-seeds none --ms-trials 0 --ours-versions v3,v3rand --seed $sd \
    --rounds 5 --out "$RUN_OUT/ablation_seed$sd" 2>&1 | tee -a "$RUN_OUT/ablation.log"
done
echo '{"done": true}' > "$RUN_OUT/summary.json"
