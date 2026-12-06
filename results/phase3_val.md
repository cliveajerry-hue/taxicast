# Phase 3: baselines and CNN on validation days

Validation days 2026-11-25 to 2026-11-29. Same samples, cells and scoring as Phase 2. CNN setup w32_tod (picked by validation daytime RMSE with seed 0), trained on train days only. The CNN row is the mean of seeds [0, 1, 2].

| Model | RMSE all hours | RMSE daytime | Top 10 hit rate (day) | MAE all hours | MAE daytime | MAE busy cells (day) |
|---|---|---|---|---|---|---|
| all_zeros | 0.4966 | 0.5644 | 0.000 | 0.1309 | 0.1663 | 1.458 |
| persistence | 0.4820 | 0.5428 | 0.264 | 0.1485 | 0.1857 | 1.001 |
| time_of_day_mean | 0.4240 | 0.4806 | 0.228 | 0.1689 | 0.2117 | 0.961 |
| ridge | 0.3832 | 0.4300 | 0.329 | 0.1552 | 0.1873 | 0.899 |
| cnn (mean of 3 seeds) | 0.3668 | 0.4136 | 0.362 | 0.1460 | 0.1801 | 0.854 |

CNN spread over 3 seeds (mean ± standard deviation): RMSE all hours 0.3668 ± 0.0006, RMSE daytime 0.4136 ± 0.0006, top 10 hit rate (day) 0.362 ± 0.002.

Settings tried with seed 0 (validation daytime RMSE): w16_tod 0.4131, w16_no_tod 0.4152, w32_tod 0.4131.
