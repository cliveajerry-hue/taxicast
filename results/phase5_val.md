# Phase 5: frozen setup on val days

## Forecasting

Days 2026-11-25 to 2026-11-29. Baselines fitted on train days only. The CNN row is the mean of the 3 frozen seeds.

| Model | RMSE all hours | RMSE daytime | Top 10 hit rate (day) | MAE all hours | MAE daytime | MAE busy cells (day) |
|---|---|---|---|---|---|---|
| all_zeros | 0.4966 | 0.5644 | 0.000 | 0.1309 | 0.1663 | 1.458 |
| persistence | 0.4820 | 0.5428 | 0.264 | 0.1485 | 0.1857 | 1.001 |
| time_of_day_mean | 0.4240 | 0.4806 | 0.228 | 0.1689 | 0.2117 | 0.961 |
| ridge | 0.3832 | 0.4300 | 0.329 | 0.1552 | 0.1873 | 0.899 |
| cnn (mean of 3 seeds) | 0.3668 | 0.4136 | 0.362 | 0.1460 | 0.1801 | 0.854 |

CNN spread over seeds (mean ± standard deviation): RMSE daytime 0.4136 ± 0.0006 (min 0.4131, max 0.4143), top 10 hit rate (day) 0.362 ± 0.002 (min 0.360, max 0.363).

CNN minus ridge, daytime RMSE: -0.0164 (95% interval -0.0189 to -0.0137). Below 0 means the CNN is better. Paired bootstrap over daytime samples, 1000 resamples, seed 0.

## Routing

Days 2026-11-25 to 2026-11-29. 1571 arrivals routed from runway exit to stand (2099 landings found, 528 dropped). Weight 0.75, largest weight whose oracle routes are at most 5% longer than shortest in total. Congestion met is scored on the real traffic 5 to 10 minutes after the exit bin, with the routed aircraft removed, in aircraft-km. Simulation only, no taxi time claims.

| Planner | Congestion met (mean aircraft-km) | Share of oracle gain | Route changed | Less congestion | More congestion | Mean length (m) | Extra distance |
|---|---|---|---|---|---|---|---|
| shortest | 1.4976 | 0.000 | 0.000 | 0.000 | 0.000 | 2798 | 0.00% |
| persistence | 1.1342 | 0.513 | 0.665 | 0.467 | 0.146 | 2937 | 4.95% |
| ridge | 1.0912 | 0.574 | 0.630 | 0.474 | 0.090 | 2859 | 2.16% |
| cnn | 1.0687 | 0.606 | 0.593 | 0.466 | 0.075 | 2855 | 2.02% |
| cnn_seed0 | 1.0777 | 0.593 | 0.589 | 0.456 | 0.079 | 2853 | 1.94% |
| cnn_seed1 | 1.0752 | 0.596 | 0.604 | 0.468 | 0.080 | 2856 | 2.07% |
| cnn_seed2 | 1.0683 | 0.606 | 0.605 | 0.472 | 0.080 | 2858 | 2.13% |
| oracle | 0.7894 | 1.000 | 0.653 | 0.653 | 0.000 | 2926 | 4.56% |

Weight sweep (share of oracle gain, extra distance):

| Weight | persistence | ridge | cnn | oracle |
|---|---|---|---|---|
| 0.5 | 0.532, 2.6% | 0.629, 1.4% | 0.655, 1.4% | 1.000, 2.4% |
| 0.75 | 0.513, 4.9% | 0.574, 2.2% | 0.606, 2.0% | 1.000, 4.6% |
| 1 | 0.489, 7.5% | 0.539, 3.1% | 0.573, 2.9% | 1.000, 7.0% |
| 2 | 0.471, 14.0% | 0.585, 8.4% | 0.617, 8.0% | 1.000, 12.5% |
| 5 | 0.459, 23.4% | 0.613, 19.1% | 0.674, 18.9% | 1.000, 22.2% |
| 10 | 0.444, 32.5% | 0.644, 27.7% | 0.707, 30.4% | 1.000, 29.5% |
| 20 | 0.413, 40.8% | 0.663, 36.8% | 0.726, 40.7% | 1.000, 37.7% |

Landings dropped: end_not_near_gate 240, end_not_stopped 218, end_too_far_from_taxi_graph 23, exit_not_near_runway 46, no_path 1.

CNN spread over seeds: share of oracle gain 0.599 ± 0.007 (min 0.593, max 0.606), congestion met 1.0737 ± 0.0049 (min 1.0683, max 1.0777) aircraft-km.

CNN minus ridge, share of oracle gain: +0.032 (95% interval +0.015 to +0.049). Above 0 means the CNN is better.

CNN minus ridge, mean congestion met: -0.0225 (95% interval -0.0355 to -0.0106) aircraft-km. Below 0 means the CNN is better. Paired bootstrap over arrivals, 1000 resamples, seed 0.

Samples next to each other in time are correlated, so these intervals are likely too narrow.
