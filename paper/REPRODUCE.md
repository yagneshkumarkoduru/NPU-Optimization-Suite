# Reproducing the paper

Branch `main`. All numbers in `paper/main.tex` come from committed files; nothing below needs
new compute unless you want to re-run the solver.

## 1. Regenerate every table, figure and number (CPU, seconds)

```
python paper/scripts/analysis.py      # needs numpy + matplotlib
python paper/scripts/tex2md.py        # re-renders paper/PAPER.md from main.tex
python benchmarks/aws_spend.py --out results/ledger/spend_summary
python benchmarks/gset_seed_spread.py --out results/gset_aws/seed_spread
python benchmarks/gset_time_to_target.py --out results/gset_aws/time_to_target
```

Outputs: `paper/generated/numbers.json` (every number quoted in the paper), `paper/generated/tables.md`
(the tables in markdown, transcribed by hand into `main.tex`), `paper/figures/*.pdf|png`.

## 2. Where each table comes from

| Paper item | Key in `numbers.json` | Run records (all under `results/aws/`) |
|---|---|---|
| Table 1, rows "Ours 30 s" | `methods.final2_30` | `20261202-080657-npu-gset/test30/runs_sbts_final2.jsonl` (seeds 0-4), `20261202-080717-npu-gset/test30/...` (seeds 5-9) |
| Table 1, "Ours 300 s" | `methods.final2_300` | `20261202-0807{37,58}-npu-gset`, `20261202-080819-npu-gset` (`test300/`, one seed each) |
| Table 1, dSB 4k | `methods.dsb4k_30` | `20261202-063833-npu-gset/test30/runs_sb_final.jsonl` |
| Table 1, dSB 32k no tabu | `methods.dsb32k_30` | `20261202-115152-npu-gset/ablation30/runs_abl_dsb32k_notabu.jsonl` |
| Table 4, cold restarts | `ablations.cold_30` | `20261202-115251-npu-gset/ablation30/runs_abl_final2_cold.jsonl` |
| Table 1, MQLib BURER2002 / HH | `methods.BURER2002_30`, `HH_30`, `BURER2002_300` | `20261202-054749-npu-mqlib/mqlib_30s/`, `mqlib_300s/` |
| Table 1, BLS / MOH (PUBLISHED) | `methods.BLS_avg_published`, `MOH_avg_published` | `results/gset_published/published_gset_55_81.json` (sources inside) |
| Table 2 (families) | `families` | as above |
| Table 4 (ablations) | `ablations` | as above, paired on (instance, seed) |
| Table 5 (time structure) | `time_structure` | as above (`rounds`, `trajectory`) |
| Table 3 (time to quality) | - | `benchmarks/gset_time_to_target.py` -> `results/gset_aws/time_to_target/`; Cosm values PUBLISHED (arXiv:2605.30355v4, Table 4) |
| Table 6 (per instance, appendix) | `per_instance` | as above |
| Figure 1 | - | as above |
| Figure 2, Appendix B | `validation_ramp`, `validation_combined` | `20261202-054124`, `-054711`, `-055535`, `-063809-npu-gset/validation_large.runs.jsonl` (synthetic graphs) |
| Figure 3 | - | `trajectory` fields of the test runs and MQLib runs |
| Amplitude-guided tabu | `amplitude_guided_tabu` | `20261202-120412-npu-gset`, `20261202-123306-npu-gset` (synthetic graphs) |
| One-hour record attempts | `record_attempts` | `20261202-110041-npu-gset`, `20261202-110105-npu-gset` (spot-interrupted after seed 0) |
| Kernel throughput | - | `20261202-054124`, `-063809`, `-120412-npu-gset/check_tabu_cuda.json` |
| Appendix D, cost | - | `results/ledger/*.json` (launcher ledger, copied from S3), `results/ledger/spend_summary/` |

The pilot mentioned under "Protocol deviation" is `20261202-052339-npu-gset/pilot/`.

## 3. Re-running the solver (needs an NVIDIA GPU; about USD 1-2 per full 30 s test on a T4)

```
# data: the 17 instances from the Stanford copy (SHA1 sums are written next to them)
bash cloud/fetch_gset.sh data/gset

# frozen configuration, 30 s per instance, seeds 0-9
GSET_DIR=data/gset GSET_OUT_ROOT=out python benchmarks/gset_benchmark.py --config sbts_final2 --ids 55-81 --seeds 0-9 --tag test30
# 300 s, seeds 0-2
GSET_DIR=data/gset GSET_OUT_ROOT=out python benchmarks/gset_benchmark.py --config sbts_final2 --ids 55-81 --seeds 0-2 --tag test300 --budget 300
# ablations (seeds 0-4) and the plain dSB reference (seeds 0-9)
python benchmarks/gset_benchmark.py --config abl_dsb32k_notabu --ids 55-81 --seeds 0-4 --tag ablation30
python benchmarks/gset_benchmark.py --config abl_final2_cold   --ids 55-81 --seeds 0-4 --tag ablation30
python benchmarks/gset_benchmark.py --config sb_final          --ids 55-81 --seeds 0-9 --tag test30
# validation (synthetic graphs only), e.g. the fourth round
python benchmarks/sb_validation.py --large --budget 30 --seeds 0-1 --configs sbts_cu_dsb8k_64_2e4 sbts_cu_dsb16k_64_2e4 sbts_cu_dsb16k_64_5e3 sbts_cu_dsb32k_64_2e4
# CUDA tabu self-test
python benchmarks/check_tabu_cuda.py
```

The CUDA tabu kernel is compiled on first use (needs `ninja` and `nvcc` on PATH). The cloud entry scripts
used for each run are kept verbatim in `results/aws/<run-id>/entry.sh` and in `cloud/`.

MQLib baseline: `baselines/mqlib_gset/run_mqlib.py --heuristics BURER2002 HH --ids large --seeds 0-15 --workers 16 --tag mqlib_30s`
after building MQLib (https://github.com/MQLib/MQLib, commit 585496274af5abb0849d0d47e135496b4688680b); see `cloud/entry_mqlib.sh`.

## 4. Software

Solver runs: AWS g4dn.xlarge (Tesla T4, driver 595.112.07), Python 3.13, PyTorch 2.12.1+cu130.
MQLib runs: AWS c7a.4xlarge (AMD EPYC 9R14, 16 vCPU), Ubuntu 24.04, g++ 13.3.0.
Analysis: Python 3.11+ with numpy and matplotlib.
