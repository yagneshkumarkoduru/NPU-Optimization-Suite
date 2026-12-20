| Configuration | Runs | Seeds | Mean gap to BKS (%) | Std over seeds (pp) | Seed range (%) | BKS hits |
|---|---|---|---|---|---|---|
| sbts_final2_30s | 170 | 10 | 0.469 | 0.014 | 0.443-0.490 | 0 |
| sbts_final2_300s | 51 | 3 | 0.377 | 0.005 | 0.372-0.380 | 0 |
| sb_final_dsb_30s | 170 | 10 | 0.656 | 0.008 | 0.642-0.665 | 0 |
| abl_no_tabu_30s | 85 | 5 | 0.485 | 0.009 | 0.470-0.495 | 0 |
| abl_cold_restarts_30s | 85 | 5 | 0.476 | 0.015 | 0.457-0.494 | 0 |

| Ablation (paired with sbts_final2 at 30 s) | Seeds | sbts_final2 gap | Ablation gap | Delta (pp), mean +/- std over seeds | Pairs better / tied / worse |
|---|---|---|---|---|---|
| sb_final_dsb_30s | 0-9 | 0.469 | 0.656 | +0.186 +/- 0.009 | 8 / 1 / 161 |
| abl_no_tabu_30s | 0-4 | 0.469 | 0.485 | +0.015 +/- 0.013 | 12 / 42 / 31 |
| abl_cold_restarts_30s | 0-4 | 0.469 | 0.476 | +0.007 +/- 0.013 | 7 / 56 / 22 |
