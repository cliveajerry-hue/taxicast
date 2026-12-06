# Phase 2: baselines on validation days

Validation days 2026-11-25 to 2026-11-29. Input 30 minutes, forecast 10 minutes ahead. MAE is per cell on the 1433 cells ever active in the train days. Hotspots are the top 10 busiest cells.

| Model | MAE all hours | MAE daytime | Hotspot precision (day) | Hotspot recall (day) |
|---|---|---|---|---|
| all_zeros | 0.1413 | 0.1791 | n/a | 0.000 |
| persistence | 0.1577 | 0.1966 | 0.242 | 0.242 |
| time_of_day_mean | 0.1833 | 0.2294 | 0.215 | 0.215 |
| ridge | 0.1655 | 0.1989 | 0.313 | 0.313 |

Samples dropped by the outage rule: train 21 of 5901, val 0 of 1405. Test days are not loaded in Phase 2.
