| Task | MS seed | Ours ms (tune s) | MS @64 trials ms | MS final ms | MS matches ours at trials (s) |
|---|---|---|---|---|---|
| r18_s2_3x3_56x64to128 | seed0 | 0.0660 (33) | 0.0926 | 0.0688 | not within 2000 |
| r18_s2_3x3_56x64to128 | seed1 | 0.0660 (33) | 0.0724 | 0.0658 | 256 (123) |
| r18_s2_3x3_56x64to128 | seed2 | 0.0660 (33) | 0.0977 | 0.0652 | 512 (244) |
| vit_qk_12x197x197x64 (dev) | seed0 | 0.0717 (21) | 0.4437 | 0.1813 | not within 2000 |
| vit_qk_12x197x197x64 (dev) | seed1 | 0.0717 (21) | 0.4477 | 0.3229 | not within 2000 |
| vit_qk_12x197x197x64 (dev) | seed2 | 0.0717 (21) | 0.3433 | 0.3204 | not within 2000 |
| vit_qkvo_197x768x768 | seed0 | 0.1430 (27) | 0.2140 | 0.1325 | 256 (125) |
| vit_qkvo_197x768x768 | seed1 | 0.1430 (27) | 0.2821 | 0.1330 | 128 (54) |
| vit_qkvo_197x768x768 | seed2 | 0.1430 (27) | 0.1442 | 0.1332 | 128 (53) |
| r18_s2_3x3_28x128to256 | seed0 | 0.0691 (25) | 0.0804 | 0.0679 | 2000 (933) |
| r18_s2_3x3_28x128to256 | seed1 | 0.0691 (25) | 0.0869 | 0.0651 | 256 (115) |
| r18_s2_3x3_28x128to256 | seed2 | 0.0691 (25) | 0.0810 | 0.0653 | 1000 (466) |
| vit_ffn1_197x3072x768 | seed0 | 0.5711 (20) | 0.5972 | 0.5186 | 256 (163) |
| vit_ffn1_197x3072x768 | seed1 | 0.5711 (20) | 1.0918 | 0.5215 | 256 (115) |
| vit_ffn1_197x3072x768 | seed2 | 0.5711 (20) | 0.7550 | 0.5216 | 128 (86) |
| vit_pv_12x197x64x197 | seed0 | 0.0517 (24) | 0.0678 | 0.0665 | not within 2000 |
| vit_pv_12x197x64x197 | seed1 | 0.0517 (24) | 0.0691 | 0.0666 | not within 2000 |
| vit_pv_12x197x64x197 | seed2 | 0.0517 (24) | 0.0687 | 0.0665 | not within 2000 |
| r18_s2_3x3_14x256to512 | seed0 | 0.0762 (15) | 0.1074 | 0.0689 | 256 (119) |
| r18_s2_3x3_14x256to512 | seed1 | 0.0762 (15) | 0.0880 | 0.0691 | 1000 (490) |
| r18_s2_3x3_14x256to512 | seed2 | 0.0762 (15) | 0.0907 | 0.0699 | 256 (151) |
| vit_ffn2_197x768x3072 | seed0 | 0.5819 (23) | 0.7743 | 0.5720 | 256 (124) |
| vit_ffn2_197x768x3072 | seed1 | 0.5819 (23) | 1.1293 | 0.5838 | 256 (111) |
| vit_ffn2_197x768x3072 | seed2 | 0.5819 (23) | 1.4625 | 0.5499 | 512 (225) |

```
{
 "version": "v3",
 "task_seed_runs": 21,
 "tasks": 7,
 "ms_matched_within_trials_run": 17,
 "ms_not_matched_within_trials_run": 4,
 "median_match_trials": 256,
 "median_match_time_s": 124.153,
 "median_ours_tune_s": 24.231128435999835,
 "geomean_match_time_ratio_over_matched": 6.908397302928214,
 "geomean_ours_speedup_vs_ms_first_batch": 1.3831355295284078,
 "median_ms_first_batch_s": 29.87867553900014
}
```
