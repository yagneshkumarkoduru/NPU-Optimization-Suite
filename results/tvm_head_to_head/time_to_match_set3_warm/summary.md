| Task | MS seed | Ours ms (tune s) | MS @64 trials ms | MS final ms | MS matches ours at trials (s) |
|---|---|---|---|---|---|
| r18_s2_3x3_14x256to512 | seed0 | 0.0706 (17) | 0.0704 | 0.0691 | 32 (33) |
| r18_s2_3x3_14x256to512 | seed1 | 0.0706 (17) | 0.0672 | 0.0666 | 32 (30) |
| r18_s2_3x3_14x256to512 | seed2 | 0.0706 (17) | 0.0645 | 0.0644 | 32 (32) |
| r18_s2_3x3_28x128to256 | seed0 | 0.0699 (24) | 0.0686 | 0.0652 | 64 (32) |
| r18_s2_3x3_28x128to256 | seed1 | 0.0699 (24) | 0.0724 | 0.0730 | 32 (31) |
| r18_s2_3x3_28x128to256 | seed2 | 0.0699 (24) | 0.0721 | 0.0672 | 32 (30) |
| r18_s2_3x3_56x64to128 | seed0 | 0.0690 (19) | 0.0652 | 0.0689 | 32 (32) |
| r18_s2_3x3_56x64to128 | seed1 | 0.0690 (19) | 0.0662 | 0.0695 | 32 (31) |
| r18_s2_3x3_56x64to128 | seed2 | 0.0690 (19) | 0.0688 | 0.0666 | 32 (33) |
| vit_ffn1_197x3072x768 | seed0 | 0.5881 (25) | 0.5230 | 0.5227 | 32 (29) |
| vit_ffn1_197x3072x768 | seed1 | 0.5881 (25) | 0.5234 | 0.5195 | 32 (29) |
| vit_ffn1_197x3072x768 | seed2 | 0.5881 (25) | 0.5188 | 0.5217 | 32 (31) |
| vit_ffn2_197x768x3072 | seed0 | 0.5666 (20) | 0.5520 | 0.5304 | 32 (32) |
| vit_ffn2_197x768x3072 | seed1 | 0.5666 (20) | 0.5363 | 0.5905 | 64 (31) |
| vit_ffn2_197x768x3072 | seed2 | 0.5666 (20) | 0.5848 | 0.5887 | 128 (62) |
| vit_pv_12x197x64x197 | seed0 | 0.0557 (23) | 0.0681 | 0.0682 | not within 256 |
| vit_pv_12x197x64x197 | seed1 | 0.0557 (23) | 0.0682 | 0.0682 | not within 256 |
| vit_pv_12x197x64x197 | seed2 | 0.0557 (23) | 0.0682 | 0.0682 | not within 256 |
| vit_qk_12x197x197x64 (dev) | seed0 | 0.0726 (22) | 0.3858 | 0.3500 | not within 256 |
| vit_qk_12x197x197x64 (dev) | seed1 | 0.0726 (22) | 0.5538 | 0.3395 | not within 256 |
| vit_qk_12x197x197x64 (dev) | seed2 | 0.0726 (22) | 0.5542 | 0.3494 | not within 256 |
| vit_qkvo_197x768x768 | seed0 | 0.1411 (30) | 0.1320 | 0.1313 | 32 (30) |
| vit_qkvo_197x768x768 | seed1 | 0.1411 (30) | 0.1342 | 0.1315 | 32 (30) |
| vit_qkvo_197x768x768 | seed2 | 0.1411 (30) | 0.1371 | 0.1323 | 32 (30) |

```
{
 "version": "v3",
 "task_seed_runs": 21,
 "tasks": 7,
 "ms_matched_within_trials_run": 18,
 "ms_not_matched_within_trials_run": 3,
 "median_match_trials": 32.0,
 "median_match_time_s": 31.008000000000003,
 "median_ours_tune_s": 23.291552419000254,
 "geomean_match_time_ratio_over_matched": 1.450305440122628,
 "geomean_ours_speedup_vs_ms_first_batch": 0.9932198146761664,
 "median_ms_first_batch_s": 30.853935274999913
}
```
