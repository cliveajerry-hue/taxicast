# TaxiCast: forecasting ground traffic at Toronto Pearson

[![tests](https://github.com/cliveajerry-hue/taxicast/actions/workflows/tests.yml/badge.svg)](https://github.com/cliveajerry-hue/taxicast/actions/workflows/tests.yml)

TaxiCast forecasts where aircraft will be on the ground at Toronto Pearson (YYZ) 10 minutes from now, and tests whether that forecast helps route landing aircraft around busy taxiways.

## The story

In a team case competition in spring 2026, my team pitched a neural network that predicts ground traffic at Pearson and routes taxiing aircraft around congestion. The idea was good, but we only looked at the training loss. There was no baseline and no test set, so we never proved the model worked.

So I rebuilt it on my own, from scratch, with public flight data. This time every model is measured against simple baselines on 5 days that were locked away until one final run. The setup was frozen before that run and nothing was changed after it.

## Headline results (5 held-out test days, Nov 30 to Dec 4, 2026)

- **Forecasting.** The CNN had the lowest error of every model. Its daytime RMSE was 0.4152 aircraft per cell, against 0.4309 for the best simple baseline (ridge regression) and 0.5385 for "the next map equals the current one". The CNN beat ridge in every resample of the bootstrap.
- **Routing.** 1648 real arrivals were routed from runway exit to stand. A perfect forecast of the real future traffic (the "oracle") cuts the congestion a route runs into from 1.67 to 0.83 aircraft-km. Routes planned with the CNN forecast got 65% of that cut (share 0.650), ridge got 59% (0.590) and persistence got 51% (0.515). CNN routes were 2.48% longer than the shortest path on average.
- **Is the gap real?** CNN minus ridge, resampling whole clock hours: daytime RMSE -0.0157 (95% interval -0.0210 to -0.0106), share of oracle gain +0.060 (95% interval +0.040 to +0.082). Both intervals stay clear of zero.

![Share of the oracle's congestion cut per planner on the test days](results/phase6_oracle_gain.png)

All numbers in this section come from [results/phase5_test.md](results/phase5_test.md) and [results/phase5_test.json](results/phase5_test.json).

This is a simulation. It does not claim any real taxi time saved.

## Data and credits

- **Flights:** [adsb.lol](https://github.com/adsblol/globe_history_2026) historical ADS-B data, one release per day. Only ground points inside the airport are kept. A typical day has 453 aircraft on the ground at YYZ (median over the 31 days, [results/phase1_summary.json](results/phase1_summary.json)).
- **Taxiways, runways and stands:** OpenStreetMap, through the Overpass API.
- **Days:** 31 local days, Nov 4 to Dec 4, 2026. A local day runs from 4 am to 4 am Toronto time. Split by time: 21 train days (Nov 4 to 24), 5 validation days (Nov 25 to 29) and 5 test days (Nov 30 to Dec 4). The code refuses to load a test day unless the final run flag is set.
- Raw data and grids are not in this repo. The scripts download and rebuild them.

Contains data from adsb.lol, available under ODbL 1.0. Map data © OpenStreetMap contributors (ODbL)

The code is under the MIT license ([LICENSE](LICENSE)). The data keeps its ODbL terms. Any dataset derived from it must also be ODbL.

## Method

### 1. From flight traces to traffic maps

Each day is cut into 288 maps, one per 5 minutes. Each map is a 64x64 grid over the active part of the airport. A cell holds the number of different aircraft seen in it during those 5 minutes.

Before gridding, the pipeline drops:
- ground vehicles (tugs, trucks): non-transponder ADS-B, no aircraft type, or type SERV
- takeoff and landing rolls: points faster than 40 knots

![Four grid maps from a busy 20 minutes on a train day, drawn over the OSM taxiways](results/phase2_grid_frames.png)

Feeder outages are handled with one rule for every split. A daytime 5-minute map with no aircraft at all counts as an outage, and every sample that touches one is dropped. On train days this dropped 21 of 5901 samples. No validation sample was dropped ([results/phase2_val.md](results/phase2_val.md)).

### 2. The forecast task

Input: the last 6 maps (30 minutes). Target: the map 10 minutes after the last input. Every model is scored by the same code ([scripts/scoring.py](scripts/scoring.py)) on the same samples. Errors are counted only on the 1412 cells that had an aircraft on some train day.

**Why RMSE is the main metric.** About 91% of the scored cells are empty in any 5-minute map ([results/phase6_facts.json](results/phase6_facts.json)). So a model that always predicts zero looks very good on plain mean absolute error (MAE). On the test days it has the lowest MAE of all models (0.1311), while being useless. RMSE punishes big misses on busy cells, so the all-zeros model comes last on RMSE. The second main metric is the daytime **top 10 hit rate**: of the 10 busiest real cells, how many were in the model's top 10.

### 3. Models

- **All zeros:** the sanity floor.
- **Persistence:** next map = the latest map.
- **Time of day average:** the mean map for that time of day over the train days.
- **Ridge regression:** one shared linear model over all cells. Each cell is predicted from its own value and its 8 neighbours in the 6 input maps. Solved in closed form with NumPy. The penalty (alpha 0.1) was picked on validation days.
- **U-Net CNN (PyTorch):** a small U-Net with 3 levels, width 32. Input is the 6 maps plus the time of day as sine and cosine. Output is the map 10 minutes ahead, clipped at 0. Trained on train days with MSE loss. Validation days were used for early stopping and to pick the setup. Three seeds were trained, and the main CNN result is the mean of the three predictions. The weight files are locked by SHA256 hash ([results/phase3_weights_sha256.json](results/phase3_weights_sha256.json)).

### 4. Routing on the taxiway graph

The taxiway network comes from OpenStreetMap as a graph: 100.99 km of taxiways, taxilanes and the runway parts needed to reach the exits. 99.65% of its length is one connected piece ([results/phase4_graph.json](results/phase4_graph.json)).

For each real landing:
- **Start:** the runway exit, the first point where the aircraft drops below 40 knots near a runway.
- **End:** the stand where it stopped, snapped to the nearest graph node.
- **Edge cost:** length x (1 + 0.75 x forecast traffic in the cells the edge crosses). The weight 0.75 was picked on validation days: the largest weight where oracle routes are at most 5% longer in total.

Five planners route each arrival:
- **Shortest:** plain shortest path, ignores traffic.
- **Persistence, ridge and CNN:** avoid the traffic each model forecast, using only data from before the exit.
- **Oracle:** avoids the real future traffic. This is the best a forecast could do on this measure.

Every route is scored against the real traffic 5 to 10 minutes after the exit, with the routed aircraft itself removed. "Congestion met" is the length of route in each cell times the other aircraft in that cell, summed, in aircraft-km. "Share of oracle gain" is (shortest minus planner) divided by (shortest minus oracle). 0 means no better than the shortest path, 1 means as good as a perfect forecast.

![Example test-day arrival with every planner's route](results/phase5_test_example_route.png)

This example is the test arrival with the largest oracle gain, so it shows the best case, not a typical one. Here the CNN and ridge chose the same route.

## Full test-day results

From [results/phase5_test.md](results/phase5_test.md). Test days Nov 30 to Dec 4, run once with the frozen setup ([results/phase5_frozen.json](results/phase5_frozen.json)).

### Forecasting

Baselines fitted on train days only. The CNN row is the mean of the 3 frozen seeds. 1405 samples over all hours, 960 in daytime (7 am to 11 pm).

| Model | RMSE all hours | RMSE daytime | Top 10 hit rate (day) | MAE all hours | MAE daytime | MAE busy cells (day) |
|---|---|---|---|---|---|---|
| all_zeros | 0.4937 | 0.5626 | 0.000 | 0.1311 | 0.1671 | 1.439 |
| persistence | 0.4788 | 0.5385 | 0.276 | 0.1501 | 0.1873 | 0.979 |
| time_of_day_mean | 0.4055 | 0.4596 | 0.295 | 0.1630 | 0.2041 | 0.917 |
| ridge | 0.3834 | 0.4309 | 0.344 | 0.1580 | 0.1912 | 0.894 |
| cnn (mean of 3 seeds) | 0.3683 | 0.4152 | 0.368 | 0.1478 | 0.1824 | 0.852 |

CNN spread over seeds (mean ± standard deviation): RMSE daytime 0.4152 ± 0.0015 (min 0.4136, max 0.4167), top 10 hit rate (day) 0.368 ± 0.016 (min 0.351, max 0.382). Even the worst seed beats ridge on daytime RMSE.

### Routing

1648 arrivals routed from runway exit to stand (2271 landings found, 623 dropped). Weight 0.75, frozen from the validation days.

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

"Route changed", "Less congestion" and "More congestion" are shares of arrivals, compared with the shortest path. The CNN route met more congestion than the shortest path for 7.2% of arrivals (0.072), against 10.7% (0.107) for ridge.

Landings dropped: end_not_near_gate 309, end_not_stopped 235, exit_not_near_runway 65, end_too_far_from_taxi_graph 11, no_path 2, forecast_window_outside_day_or_outage 1.

### How sure are these gaps?

Paired bootstrap, 1000 resamples, seed 0. The main intervals resample **whole clock hours**, so samples and arrivals close in time move together:

| CNN minus ridge | Value | 95% interval, clock hour blocks | 95% interval, single samples or arrivals |
|---|---|---|---|
| Daytime RMSE (below 0 = CNN better) | -0.0157 | -0.0210 to -0.0106 | -0.0186 to -0.0127 |
| Share of oracle gain (above 0 = CNN better) | +0.060 | +0.040 to +0.082 | +0.044 to +0.076 |
| Congestion met, aircraft-km (below 0 = CNN better) | -0.0508 | -0.0702 to -0.0323 | -0.0640 to -0.0367 |

The single-sample intervals are narrower but likely too narrow, because nearby samples are correlated.

## Validation days (Nov 25 to 29)

These days were used for early stopping and for picking the CNN setup, the ridge penalty and the routing weight, so they are not a clean test. They told the same story before the test days were opened ([results/phase5_val.md](results/phase5_val.md)):

- Daytime RMSE: CNN 0.4136, ridge 0.4300, time of day average 0.4806, persistence 0.5428, all zeros 0.5644.
- Share of oracle gain: CNN 0.606, ridge 0.574, persistence 0.513, from 1571 routed arrivals.
- CNN minus ridge share of oracle gain: +0.032 (95% interval +0.015 to +0.049, per arrival).

The CNN's lead over ridge in routing was larger on the test days (+0.060) than on validation days (+0.032).

## Honest limits

- **Simulation only.** No taxi time saved is claimed. Real taxi routes depend on air traffic control, one-way flows and hold points that this model does not know about.
- **The oracle is "best" on one measure only.** Routes are scored on one 5-minute map (5 to 10 minutes after the exit). The oracle is the best possible on that measure, not the best in real life.
- **The end of each route is snapped.** OSM has no lead-in lines to each gate, so the stand point is snapped to the nearest taxiway node. On the test days the median snap was 84 m (84.1 m, [results/phase5_test.json](results/phase5_test.json)).
- **About 27% of landings are dropped** (623 of 2271 on the test days). Reasons: the aircraft parks at a remote stand with no OSM gate nearby, the trace ends while the aircraft is still moving, or the exit is not near a runway. That last one rises under west flow on runway 24L, when aircraft leave by the high-speed exit D4 still above 40 knots, so the first point under 40 knots is already off the runway. This was checked on validation days and is not a bug, so the rule stayed.
- **Parked aircraft mostly don't show.** Many aircraft stop sending positions at the gate, so the maps mostly show moving traffic.
- **The vehicle filter is not perfect.** It drops every point with no aircraft type. That is about 3% of all ground points (2.6%, or 4.2% of transponder points, train and validation days, [results/phase6_facts.json](results/phase6_facts.json)). Some of those may be real aircraft.
- **Bootstrap intervals assume clock hours are independent.** Hours next to each other are still correlated, so the true uncertainty may be a bit wider.
- **Only 31 days in one season** (November and early December). Winter storms, summer peaks and other runway setups are not covered.
- **Validation days were reused** for early stopping and for picking settings, which is why only the test days count as the result.

### Unexplained cells in the southwest corner

A thin band of active cells sits in the southwest corner of the grid, around longitude -79.665 to -79.64 and latitude 43.665 to 43.672, where OSM has no runway or taxiway. Plotting the points there shows that almost all of them come from just two visits by an Airbus A380 on the same flight number: one on Nov 14 (a train day) and one on Nov 29 (a validation day). 86 aircraft points fall in that box across all train and validation days.

![The two A380 visits that make the southwest band](results/phase6_southwest_band.png)

Both arrival traces look wrong. The Nov 14 landing runs parallel to runway 05/23 but about 1 km south-east of it. The Nov 29 landing is still at 95 knots past the end of runway 23. Both then taxi where OSM has no surface. Their departures later the same day follow the normal runway 23 path. The most likely cause is bad positions in those two arrival traces, not a real taxi route, but this is not proven. The band has almost no traffic, it does not change any result, and nothing was changed because of it ([results/phase6_facts.json](results/phase6_facts.json)).

## How to run it

Windows with Python 3.12. Use the project's virtual environment and run every tool as `python -m`.

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt     # includes CPU PyTorch
```

Pipeline, in order:

```
python -m scripts.download_all      # adsb.lol days, keeps YYZ ground points as data/ground/*.parquet (resumable)
python -m scripts.grids             # 288 x 64 x 64 grid per day in data/grids, results/phase1_summary.json
python -m scripts.grid_plot         # grid sanity plot
python -m scripts.baselines         # baselines on validation days, results/phase2_val.*
python -m scripts.cnn               # trains the U-Net, 3 seeds, results/phase3_*
python -m scripts.taxi_graph        # OSM taxiway graph, results/phase4_graph.*
python -m scripts.routing           # arrival routing on validation days, results/phase4_val.*
python -m scripts.phase5            # frozen setup and checks on validation days, results/phase5_val.*
set TAXICAST_FINAL_RUN=1
python -m scripts.phase5 test       # the one final run on the test days, results/phase5_test.*
python -m scripts.phase6_figures    # README chart and facts, results/phase6_*
```

The download handles one day at a time and deletes each raw day once its YYZ points are saved.

Tests (no data folder needed):

```
python -m pytest
```

GitHub Actions runs the same tests on every push.
