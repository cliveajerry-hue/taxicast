# Phase 4: routing real arrivals on val days

Days 2026-11-25 to 2026-11-29. 1571 arrivals routed from runway exit to stand (2099 landings found, 528 dropped). Weight 0.5, picked by the rule: largest weight whose oracle routes are at most 5% longer than shortest in total. Congestion met is scored on the real traffic 5 to 10 minutes after the exit bin, with the routed aircraft removed, in aircraft-km. Simulation only, no taxi time claims.

| Planner | Congestion met (mean aircraft-km) | Share of oracle gain | Route changed | Less congestion | More congestion | Mean length (m) | Extra distance |
|---|---|---|---|---|---|---|---|
| shortest | 1.4976 | 0.000 | 0.000 | 0.000 | 0.000 | 2798 | 0.00% |
| persistence | 1.1743 | 0.532 | 0.607 | 0.432 | 0.125 | 2871 | 2.61% |
| ridge | 1.1149 | 0.629 | 0.577 | 0.446 | 0.074 | 2838 | 1.41% |
| cnn | 1.0990 | 0.655 | 0.558 | 0.446 | 0.065 | 2838 | 1.41% |
| oracle | 0.8893 | 1.000 | 0.596 | 0.596 | 0.000 | 2864 | 2.36% |

Weight sweep (share of oracle gain, extra distance):

| Weight | persistence | ridge | cnn | oracle |
|---|---|---|---|---|
| 0.5 | 0.532, 2.6% | 0.629, 1.4% | 0.655, 1.4% | 1.000, 2.4% |
| 1 | 0.489, 7.5% | 0.539, 3.1% | 0.573, 2.9% | 1.000, 7.0% |
| 2 | 0.471, 14.0% | 0.585, 8.4% | 0.617, 8.0% | 1.000, 12.5% |
| 5 | 0.459, 23.4% | 0.613, 19.1% | 0.674, 18.9% | 1.000, 22.2% |
| 10 | 0.444, 32.5% | 0.644, 27.7% | 0.707, 30.4% | 1.000, 29.5% |
| 20 | 0.413, 40.8% | 0.663, 36.8% | 0.726, 40.7% | 1.000, 37.7% |

Landings dropped: end_not_near_gate 240, end_not_stopped 218, end_too_far_from_taxi_graph 23, exit_not_near_runway 46, no_path 1.
