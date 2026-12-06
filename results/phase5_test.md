# Phase 5: frozen setup on test days

## Forecasting

Days 2026-11-30 to 2026-12-04. Baselines fitted on train days only. The CNN row is the mean of the 3 frozen seeds.

| Model | RMSE all hours | RMSE daytime | Top 10 hit rate (day) | MAE all hours | MAE daytime | MAE busy cells (day) |
|---|---|---|---|---|---|---|
| all_zeros | 0.4937 | 0.5626 | 0.000 | 0.1311 | 0.1671 | 1.439 |
| persistence | 0.4788 | 0.5385 | 0.276 | 0.1501 | 0.1873 | 0.979 |
| time_of_day_mean | 0.4055 | 0.4596 | 0.295 | 0.1630 | 0.2041 | 0.917 |
| ridge | 0.3834 | 0.4309 | 0.344 | 0.1580 | 0.1912 | 0.894 |
| cnn (mean of 3 seeds) | 0.3683 | 0.4152 | 0.368 | 0.1478 | 0.1824 | 0.852 |

CNN spread over seeds (mean ± standard deviation): RMSE daytime 0.4152 ± 0.0015 (min 0.4136, max 0.4167), top 10 hit rate (day) 0.368 ± 0.016 (min 0.351, max 0.382).

CNN minus ridge, daytime RMSE: -0.0157 (95% interval -0.0186 to -0.0127). Below 0 means the CNN is better. Paired bootstrap over daytime samples, 1000 resamples, seed 0.

Same, resampling whole clock hours: -0.0157 (95% interval -0.0210 to -0.0106).

## Routing

Days 2026-11-30 to 2026-12-04. 1648 arrivals routed from runway exit to stand (2271 landings found, 623 dropped). Weight 0.75, frozen weight from the validation days, not picked here. Congestion met is scored on the real traffic 5 to 10 minutes after the exit bin, with the routed aircraft removed, in aircraft-km. Simulation only, no taxi time claims.

| Planner | Congestion met (mean aircraft-km) | Share of oracle gain | Route changed | Less congestion | More congestion | Mean length (m) | Extra distance |
|---|---|---|---|---|---|---|---|
| shortest | 1.6701 | 0.000 | 0.000 | 0.000 | 0.000 | 3074 | 0.00% |
| persistence | 1.2366 | 0.515 | 0.794 | 0.576 | 0.158 | 3220 | 4.73% |
| ridge | 1.1736 | 0.590 | 0.818 | 0.630 | 0.107 | 3147 | 2.37% |
| cnn | 1.1227 | 0.650 | 0.805 | 0.647 | 0.072 | 3151 | 2.48% |
| cnn_seed0 | 1.1351 | 0.635 | 0.802 | 0.635 | 0.079 | 3148 | 2.40% |
| cnn_seed1 | 1.1440 | 0.625 | 0.803 | 0.640 | 0.083 | 3150 | 2.45% |
| cnn_seed2 | 1.1228 | 0.650 | 0.808 | 0.650 | 0.073 | 3153 | 2.55% |
| oracle | 0.8281 | 1.000 | 0.780 | 0.780 | 0.000 | 3217 | 4.63% |

Weight sweep (share of oracle gain, extra distance):

| Weight | persistence | ridge | cnn | oracle |
|---|---|---|---|---|
| 0.75 | 0.515, 4.7% | 0.590, 2.4% | 0.650, 2.5% | 1.000, 4.6% |

Landings dropped: end_not_near_gate 309, end_not_stopped 235, end_too_far_from_taxi_graph 11, exit_not_near_runway 65, forecast_window_outside_day_or_outage 1, no_path 2.

CNN spread over seeds: share of oracle gain 0.637 ± 0.013 (min 0.625, max 0.650), congestion met 1.1339 ± 0.0106 (min 1.1228, max 1.1440) aircraft-km.

CNN minus ridge, share of oracle gain: +0.060 (95% interval +0.044 to +0.076). Above 0 means the CNN is better.

CNN minus ridge, mean congestion met: -0.0508 (95% interval -0.0640 to -0.0367) aircraft-km. Below 0 means the CNN is better. Paired bootstrap over arrivals, 1000 resamples, seed 0.

Same two, resampling whole clock hours: share of oracle gain +0.060 (95% interval +0.040 to +0.082), congestion met -0.0508 (95% interval -0.0702 to -0.0323) aircraft-km.

Samples and arrivals close in time are correlated, so the per-sample intervals are likely too narrow. The clock hour intervals move each hour as one block.
