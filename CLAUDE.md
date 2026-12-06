# CLAUDE.md: TaxiCast

This file is a copy of the agreed plan (SPEC.md) with the working rules first. If the plan changes, update both.

## Working rules
- Windows 11 with Smart App Control: always use the .venv Python and run tools as python -m (for example python -m pytest).
- Commits authored by Clive only. No Claude co-author lines.
- No code copied from the team competition repo.
- Never commit raw data or large files. Data folders go in .gitignore.
- Never use test days for tuning. The test run happens once, at the end, with a frozen setup.
- Every number in the README must come from a committed results file.
- Plain, simple language in the README. No em dashes or semicolons.
- Stop and report to the planning chat at the end of Phase 0, and if a result changes the plan.
- End every reply with one status line Abel can't miss.
  - "✅ DONE" only when the whole task is finished, committed and pushed, and nothing is still running. Then say exactly what to send back to the planning chat.
  - "⏳ STILL RUNNING" when a download, training run or other background job is still going. Say what is running and roughly how long it will take. Never write DONE while anything is still running.
  - "⏸️ PAUSED" when waiting for Abel or the planning chat. Say exactly what is needed and what to type to carry on.
- Credit line for plots and the README: "Contains data from adsb.lol, available under ODbL 1.0. Map data © OpenStreetMap contributors (ODbL)". The LICENSE-cc0.txt in the adsb.lol tars is the feeders' waiver to adsb.lol, not the data license. If a derived dataset (for example the YYZ Parquet files) is ever published, it must also be ODbL.

## Plan: Project 2 Spec: TaxiCast, forecasting ground traffic at Toronto Pearson (YYZ)

Status: AGREED by Abel (Dec 5, 2026, planning chat 2).
Built with Claude Code (new session, Opus 5.5). The repo's CLAUDE.md is a copy of this plan with the working rules below. Name "TaxiCast" is a working name, Abel can change it.

## The story (why this project)
In the I4 2026 case competition (Mar to Apr 2026) Clive's team pitched a CNN that predicts Pearson ground traffic and routes taxiing aircraft around congestion. The idea was good, but the model was only judged by its training loss, with no baseline and no test set, so it proved nothing. This project rebuilds it solo, from scratch, and does it properly: real data, simple baselines, a held-out test, and an honest answer to "does the model actually help?"
Interview line: "We pitched this at a case competition, but we never proved the model worked. So I rebuilt it on my own and measured it against simple baselines."
It fills the gap AlertSense and Munchie leave: a model Clive trained himself is the core of the project (ML engineer target).

**Rules:** new code only. Do not copy code from the team repo (UnknownW0rlds/Case-Comp-2026-FAJC). Only public data. Resume credit line: "rebuilt solo from a team case competition idea".

## What it does
1. Downloads public ADS-B flight data, keeps only aircraft on the ground at YYZ, and turns positions into traffic maps (a grid over the airport, one map per 5 minutes).
2. Forecasts the next 10 minutes of ground traffic from the last 30 minutes.
3. Compares a PyTorch CNN against simple baselines on days the model never saw.
4. Builds the taxiway network from OpenStreetMap and routes real arriving aircraft (runway exit to gate) three ways: plain shortest path, path avoiding predicted congestion, and path avoiding the real future congestion (the best case).
5. Measures how much congestion each route runs into, using the real traffic that actually happened.
6. README with results tables, maps and an honest write-up. Optional static demo map on GitHub Pages.

## How it hits the targets
| Part | Shows | Matches |
|---|---|---|
| Data pipeline from raw ADS-B | Data engineering, messy real data | ML engineer, software |
| CNN vs baselines, held-out test | Training and honest model evaluation | ML engineer, Microsoft AI/ML (model evaluation) |
| Graph routing on OSM taxiways | Algorithms (Dijkstra), graphs | Software engineer, SYDE 223 |
| Tests and CI | Engineering habits | All roles |

## Data
- **Main: adsb.lol historical data** (github.com/adsblol/globe_history_2026). Free, open license (ODbL 1.0, must credit it in the README). One release per day. Each day is split tar parts that join into one folder with one gzipped JSON trace file per aircraft. Traces include ground positions.
- **Backup: ADS-B Exchange free sample data** (1st of each month only, samples.adsbexchange.com).
- **Taxiways and gates:** OpenStreetMap via the Overpass API (aeroway=taxiway, runway, gate, parking_position around YYZ). Credit OSM in the README.
- **Disk plan:** process one day at a time (download, keep only YYZ ground points, save a small Parquet file, delete the raw download). Never commit raw data to Git.
- **Target size:** about 30 days. Split by whole days: about 20 train, 5 validation, 5 test. The test days stay locked until the final run.

## Phase 0 gate: is the data good enough? (do this first)
Download 1 or 2 days and check, before building anything else:
- How many aircraft per day show ground positions at YYZ?
- How often do ground positions update, and do they cover the taxiways or only parts of the airport?
- How big is one day's download, and how long does it take?
Plot one day's ground points over the OSM taxiway map.
**If coverage is good:** carry on with the plan below.
**If coverage is patchy:** use a coarser grid (for example airport zones instead of 64x64 cells), or the ADS-B Exchange backup. Report what was found to the planning chat before changing the plan.

## Forecasting setup
- Grid: about 64x64 cells over the airport ground area (exact size set in Phase 0).
- Time step: 5 minutes. Input: last 6 maps (30 minutes). Output: the map 10 minutes ahead (2 steps). Settings can change in Phase 0 if the data calls for it, but must be fixed before any test-day run.
- Value in each cell: number of distinct aircraft on the ground in that cell during the 5 minutes.
**Baselines:**
1. Persistence: "next = current".
2. Time-of-day average from the training days.
3. A simple linear model (ridge regression) on recent cell values.
**Model:** small PyTorch CNN (a few conv layers, possibly a small U-Net). Optional extra: ConvLSTM. Trained on training days, tuned on validation days only.
**Metrics:** mean absolute error per cell, plus hotspot precision and recall (did it find the top 10 busiest cells?). Every model scored the same way on the same days.
**Honesty rules:** test days used once, with a frozen setup. If the CNN doesn't beat the baselines, that's the result and it gets written up (same as the AlertSense LSTM).

## Phase 1 decisions (planning chat, Dec 5 2026)
1. Day boundary is 4 am Toronto time (09:00 UTC). Each local day uses two UTC files. DST ended Nov 1, so the offset is the same for every day.
2. Download UTC days 2026-11-04 to 2026-12-05. That gives 31 local days, Nov 4 to Dec 4. Use prod unless it is much smaller than staging for that day (adsb.lol README). The download is resumable: it skips days already saved, retries network errors and logs each day's stats.
3. Ground vehicles (non-transponder ADS-B, no aircraft type, or type SERV) are filtered out by a tested function. The raw Parquet keeps them.
4. Grid box is the active area: lon -79.667 to -79.596, lat 43.657 to 43.696. 64x64 grid, 5-minute bins. Each cell counts distinct aircraft.
5. Split by time: first 21 local days train (Nov 4 to Nov 24), next 5 validation (Nov 25 to Nov 29), last 5 test (Nov 30 to Dec 4). The split lives in scripts/config.py, which refuses to hand out test days unless TAXICAST_FINAL_RUN=1 (final run only).
6. Grid arrays are saved outside git (data/grids). A small summary file is committed (results/phase1_summary.json).
7. Tests cover the day boundary, vehicle filter, gridding and split.

## Phase 2 decisions (planning chat, Dec 6 2026)
1. Sanity plot first: 3 or 4 grid frames from a busy daytime period on a train day, drawn over the OSM taxiway map, to check that cells line up with taxiways. Image committed to results/.
2. Feeder outages: any 5-minute bin between 7 am and 11 pm local with zero aircraft in the whole grid is an outage. The same rule applies to every split. Every training sample and every scored sample whose input window or target touches an outage bin is dropped. The number dropped per split is reported.
3. Forecast setup: input is the last 6 maps (30 minutes), target is the map 10 minutes ahead (2 bins after the last input). Samples stay inside one local day.
4. One shared scoring module (scripts/scoring.py) used by every model, now and in Phase 3. Metrics: mean absolute error per cell, scored only on cells that are ever active in the training days, plus hotspot precision and recall for the top 10 busiest cells. Two scopes: all hours, and daytime only (7 am to 11 pm local).
5. Baselines: persistence (next = current), time-of-day average from the train days, and one shared ridge regression over all cells using each cell's recent values and its neighbours. An all-zeros model is the sanity floor. The ridge is solved in closed form with NumPy (normal equations summed day by day), so scikit-learn is not needed.
6. Results on validation days committed to results/ as JSON plus a short markdown table. Tests cover the masking rule and the scoring module.

## Phase 3 decisions (planning chat, Dec 6 2026)
Step A: fixes before the CNN
1. Runway rolls: aircraft points with ground speed over 40 knots are dropped before gridding (takeoff and landing rolls, not taxi traffic). Points with no ground speed are kept and their share is reported. All 31 grids are rebuilt from the saved Parquet files and phase1_summary.json is committed again. The sanity plot is redone to check the runways are mostly empty.
2. Metrics in scripts/scoring.py: add RMSE per active cell and MAE on busy cells (true value above 0). The daytime hotspot result is renamed "top 10 hit rate". MAE stays as a secondary column. Main metrics from now on: RMSE (all hours and daytime) and the daytime top 10 hit rate.
3. Hotspot ties: ties among predicted cells are broken in a random order with a fixed seed, not by cell index.
4. Ridge: alpha 0.1, 1, 10 and 100 are tried on validation days only. The best by daytime RMSE is kept.
5. Baselines are rerun and results/phase2_val.json and .md committed again. If the order of the baselines changes in a surprising way, or anything looks off, stop and report before Step B.

Step B: the CNN
1. CPU PyTorch installed in the .venv and pinned in requirements.txt.
2. Small PyTorch CNN (a few conv layers or a small U-Net). Input: the same 6 maps the baselines use. Extra time of day channels (sin and cos) are allowed. Output: the map 10 minutes ahead. Predictions are clipped at 0.
3. Trained on train days only, with MSE loss. Validation days are used only for early stopping and picking settings. Test days are never loaded.
4. The final chosen setup is run with 3 seeds and the mean and spread are reported, so one lucky run does not decide the result.
5. Scored with the same scoring.py as the baselines. One table with all baselines and the CNN goes to results/phase3_val.json and .md.
6. The chosen config and seed are saved in a committed file (results/phase3_config.json) so Phase 5 can rerun it exactly. Model weights stay out of git.
7. Tests: the dataset only uses train days for training, and test days stay locked.
8. If the CNN does not beat ridge, that is the result. It is written up honestly. No extra tuning to force a win.

## Phase 4 decisions (planning chat, Dec 6 2026)
Step A: lock the CNN
1. SHA256 hashes of the 3 chosen CNN weight files in data/models are saved to results/phase3_weights_sha256.json and committed. Phase 5 uses these exact files with no retraining and checks the hashes first.

Step B: taxiway graph
1. A networkx graph is built from the cached OSM data (data/osm/yyz.json): taxiways and taxilanes, plus the runway segments needed to reach the runway exits. Ways are joined at shared OSM nodes. Edge length is in metres.
2. Each edge records which grid cells it passes through.
3. Report how much of the graph is one connected piece. If a lot of it is split into islands, stop and report before Step C.
4. The graph is plotted over the grid as a sanity check and the image is committed.

Step C: arrivals (validation days only)
1. Landing aircraft are found in the saved Parquet ground points (vehicles removed). Runway exit = the first point where a landing aircraft drops below 40 knots near a runway. End = where it stops at a gate or stand. Both are snapped to the nearest graph node.
2. Arrivals that cannot be snapped cleanly are dropped and the count is reported.

Step D: routing and scoring
1. Planners: shortest path, persistence forecast, ridge forecast, CNN forecast (mean of the 3 seeds), and oracle (real future traffic). Each forecast is the one available at the exit time, so inputs end at the last full 5 minute bin before the exit.
2. Edge cost = length x (1 + weight x congestion in that edge's cells). A few weights are tried on validation days, one is picked and frozen.
3. The routed aircraft's own points are removed from the real traffic used for the oracle and for scoring, so its own trail does not count as congestion.
4. Every route is scored against the real traffic (own aircraft removed): congestion met along the route, extra distance vs the shortest path, share of arrivals where the route changes, and the share of the oracle's gain each forecast captures, which is (shortest minus model) divided by (shortest minus oracle).
5. Results go to results/phase4_val.json and .md, plus one example map with all routes for one arrival. Simulation only. No taxi time claims.

Step E: tests
Tests for graph building, edge cost, arrival detection on a fake trace, own aircraft removal, and that test days stay locked.

## Phase 5 decisions (planning chat, Dec 6 2026)
Step A: validation days only. Do not load any test day in this step.
1. Add weight 0.75 to the routing weight sweep. Keep the same rule: the largest weight whose oracle routes are at most 5% longer in total.
2. Route with each CNN seed on its own as extra planners, and report the spread. The mean-of-seeds CNN stays the main CNN row.
3. Paired bootstrap, 1,000 resamples, fixed seed. For routing, resample arrivals and get a 95% interval for CNN minus ridge share of oracle gain and mean congestion met. For forecasting, resample samples and get a 95% interval for CNN minus ridge daytime RMSE.
4. Find out why "exit not near runway" drops jumped on Nov 28 and 29. Report the cause. Change the rule only if it is a bug, not to get more arrivals.
5. Fix the leftover timedelta deprecation warnings.
6. Write every frozen setting to results/phase5_frozen.json: routing weight, snap limits, drop rules, ridge alpha, CNN weight hashes, bootstrap seed, and anything else Step B will use. Commit and push.
7. Then stop with "⏸️ PAUSED". Report the Step A results and say: waiting for the planning chat to check the frozen setup, type "go" to run the test.

Step B: only after Abel types "go" in this same session.
1. Set TAXICAST_FINAL_RUN=1. Check the CNN weight hashes first.
2. Fit the baselines on train days only, exactly as before. Use the frozen settings with no changes.
3. Forecasting table on the test days: all baselines, the CNN mean and its spread over seeds, plus the bootstrap interval.
4. Routing table on the test days: all planners, per-seed CNN spread, plus the bootstrap interval. Save one example route map.
5. Write results/phase5_test.json and .md. Commit with Clive as the only author, no co-author lines, and push.
6. No changes after this run, whatever the numbers are. If the CNN loses, that is the result.
7. End with "✅ DONE" and the full results.

## Phase 6 decisions (planning chat, Dec 6 2026)
Phase 5 results are final. No results file and nothing that would change a result is touched.
1. README.md for a recruiter first and an engineer second. Plain, simple language, no em dashes or semicolons, every number from a committed results file.
   - Top: one-line summary, the story (team case competition idea, rebuilt solo and measured properly), the headline test results in plain words, one figure.
   - Then: data and credits (ODbL credit line for adsb.lol and OpenStreetMap), method (grid, baselines, U-Net CNN, routing on the OSM taxi graph, the oracle), the full test-day tables from results/phase5_test.md, and a short validation section.
   - Explain why RMSE is the main metric (all zeros wins on plain MAE because about 90% of cells are empty).
   - Lead with the hour-block bootstrap intervals and mention the per-sample ones.
   - Honest limits: simulation only, no taxi time claims. Scoring uses one 5-minute map, so the oracle is only "best" on that measure. The last part of each route is snapped to the stand (median 84 m) because OSM has no gate lead-in lines. About 27% of landings are dropped (remote stands, traces that end while moving, high-speed exits under west flow, see the D4 finding). Parked aircraft mostly don't show. The vehicle filter drops about 3% of points that have no aircraft type. Bootstrap intervals assume hours are independent. Only 31 days in one season. Validation days were used for early stopping and picking settings.
   - How to run it (download, grids, baselines, CNN, routing, phase 5) and how to run the tests.
2. Figures: the existing grid sanity plot and the test example route map, plus one bar chart of share of oracle gain per planner on the test days, made from results/phase5_test.json, saved to results/.
3. Southwest band: quick check of the active cells with no OSM taxiway (around lon -79.665 to -79.64, lat 43.665 to 43.672) by plotting the points there. Explained in the README if clear, otherwise listed as unknown. No change to any result.
4. CI: a GitHub Actions workflow that installs requirements (CPU PyTorch) and runs all tests on every push. Tests must not need the data folder. CI badge in the README once it passes.
5. Silence the 3 empty-slice RuntimeWarnings in the scoring test only. scripts/scoring.py is not changed.
6. MIT LICENSE for the code (the data keeps its ODbL credit). Repo description and topics set with gh if it is installed and logged in, otherwise the text is given to paste.
7. Commit with Clive as the only author, no co-author lines, and push. Check that CI passes on GitHub.
8. End with "✅ DONE": the CI result, the README headline numbers and the results file each came from, the southwest band finding, and anything that looked off.

## Routing setup
- Taxiway graph from OSM (networkx). Edge cost = length x (1 + weight x congestion in that edge's cells).
- For real arrivals on the test days: start = runway exit point from the trace, end = gate or stand where the aircraft stopped.
- Three routes: shortest path, predicted-congestion path (uses the model's forecast), oracle path (uses the real future traffic, best possible).
- Score each route against the real traffic that happened: congestion met along the route, and extra distance versus the shortest path.
- This is a simulation. Do not claim real taxi time saved. The "7 minutes extra taxi time" figure from the competition is background research only.

## Tech stack
Python, pandas, NumPy, PyArrow (Parquet), PyTorch, scikit-learn (ridge baseline), networkx, shapely, matplotlib, pytest, GitHub Actions. Optional: folium for the demo map on GitHub Pages.

## Build phases (in order, move on as soon as each is done)
1. **Phase 0:** repo set up, download script, the data gate above. Report to the planning chat.
2. **Phase 1:** pipeline for all ~30 days, grid maps, train/val/test split by day, tests for the pipeline.
3. **Phase 2:** baselines and metrics. Results table on validation days.
4. **Phase 3:** PyTorch CNN, tuned on validation days. Compare to baselines.
5. **Phase 4:** OSM taxiway graph, routing, route scoring (validation days first).
6. **Phase 5:** final frozen run on the test days (once). Results files committed.
7. **Phase 6:** README (problem, data, method, results tables, maps, honest limits, credits), CI with tests, optional demo map. Draft resume bullets from the real committed numbers only. Add the facts to resume-facts.md.

## Must-haves vs nice-to-haves
Must: Phase 0 gate, 3 baselines vs CNN on held-out days, routing comparison with the oracle, results files committed, tests and CI, strong README.
Nice: ConvLSTM, demo map on GitHub Pages, per-hour error breakdown, comparing routes to the path the aircraft really took.

