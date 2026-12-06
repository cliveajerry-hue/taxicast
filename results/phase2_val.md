# Phase 2: baselines on validation days

Validation days 2026-11-25 to 2026-11-29. Input 30 minutes, forecast 10 minutes ahead. Errors are per cell on the 1412 cells ever active in the train days. Ridge alpha 0.1, picked from [0.1, 1.0, 10.0, 100.0] by daytime RMSE on these days.

| Model | RMSE all hours | RMSE daytime | Top 10 hit rate (day) | MAE all hours | MAE daytime | MAE busy cells (day) |
|---|---|---|---|---|---|---|
| all_zeros | 0.4966 | 0.5644 | 0.000 | 0.1309 | 0.1663 | 1.458 |
| persistence | 0.4820 | 0.5428 | 0.264 | 0.1485 | 0.1857 | 1.001 |
| time_of_day_mean | 0.4240 | 0.4806 | 0.228 | 0.1689 | 0.2117 | 0.961 |
| ridge | 0.3832 | 0.4300 | 0.329 | 0.1552 | 0.1873 | 0.899 |

Samples dropped by the outage rule: train 21 of 5901, val 0 of 1405. Test days are not loaded in Phase 2.
