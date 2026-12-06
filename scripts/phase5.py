"""Phase 5: frozen setup, paired bootstrap, and the one final run on the test days.

Step A (validation days): python -m scripts.phase5
  Forecast table (baselines and the 3 frozen CNN seeds), routing with the weight sweep and each CNN seed as an extra
  planner, paired bootstrap intervals for CNN minus ridge. Writes results/phase5_val.json and .md, the example map,
  and every frozen setting to results/phase5_frozen.json.
Step B (test days, once): TAXICAST_FINAL_RUN=1 python -m scripts.phase5 test
  Checks the CNN weight hashes first, then refuses to run if any setting differs from results/phase5_frozen.json.
  Uses the frozen routing weight with no sweep. Writes results/phase5_test.json and .md and the example map.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from scripts import config, routing
from scripts.baselines import normal_equations, persistence, ridge_model, solve_ridge, table, time_of_day_mean, zeros
from scripts.config import BIN_MIN, DAY_START_UTC_HOUR, GRID_BOX, GRID_N, MAX_TAXI_GS_KT
from scripts.grids import load_grids
from scripts.phase0_report import OSM_CACHE
from scripts.scoring import DAY_BINS, HIST, LEAD, TIE_SEED, TOP_K, active_cells, sample_targets, score
from scripts.taxi_graph import SEG_M

BOOT_SEED, BOOT_N = 0, 1000
FROZEN = Path("results/phase5_frozen.json")
METRICS = ("rmse", "mae", "mae_busy_cells", "top10_hit_rate")


def paired_ci(stat, n, seed=BOOT_SEED, groups=None):
    """stat(idx) on all n items, and its 95% percentile interval over BOOT_N resamples of the n items with replacement.
    Every model is scored on the same resampled items, so the difference is paired. With groups (a block id per item),
    whole blocks are resampled instead: every item of a drawn block comes along."""
    rng = np.random.default_rng(seed)
    if groups is None:
        draw = lambda: rng.integers(0, n, n)
    else:
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        draw = lambda: np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
    boots = np.array([stat(draw()) for _ in range(BOOT_N)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"value": float(stat(np.arange(n))), "ci95": [float(lo), float(hi)],
            "share_of_resamples_above_0": float((boots > 0).mean())}


def hour_blocks(day_ids, tbins):
    """Block id per item: the local day and the local clock hour of its target bin (the day starts at 4 am sharp)."""
    return np.unique(np.column_stack([day_ids, np.asarray(tbins) // (60 // BIN_MIN)]), axis=0, return_inverse=True)[1].ravel()


def spread(values):
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}


def forecast(split):
    """All baselines (fitted on train days only) and the 3 frozen CNN seeds on one split, plus the bootstrap."""
    train, grids = load_grids("train"), load_grids(split)
    active = active_cells(train.values())
    alpha = json.loads(Path("results/phase2_val.json").read_text())["setup"]["ridge_alpha"]
    ridge = ridge_model(solve_ridge(*normal_equations(train, active), alpha))
    tod = time_of_day_mean(train)
    ts_all = [sample_targets(g) for g in grids.values()]
    true = np.concatenate([g[ts] for g, ts in zip(grids.values(), ts_all)])
    tbins = np.concatenate(ts_all)
    models = {"all_zeros": zeros, "persistence": persistence, "time_of_day_mean": lambda g, ts, _: tod[ts], "ridge": ridge}
    preds = {n: np.concatenate([f(g, ts, active) for g, ts in zip(grids.values(), ts_all)]) for n, f in models.items()}
    data, seeds = routing.cnn_predictions(grids, active)
    assert (data.t.numpy() == tbins).all(), "CNN and baselines must be scored on the same samples"

    results = {n: score(p, true, tbins, active) for n, p in preds.items()}
    seed_scores = [score(p, true, tbins, active) for p in seeds]
    cnn = {s: {m: spread([r[s][m] for r in seed_scores]) for m in METRICS} for s in ("all_hours", "daytime")}
    results["cnn (mean of 3 seeds)"] = {s: {m: v["mean"] for m, v in cnn[s].items()} for s in cnn}
    if split == "val":   # must match the committed Phase 3 table exactly
        p3 = json.loads(Path("results/phase3_val.json").read_text())["results"]
        assert all(abs(results[n]["daytime"]["rmse"] - p3[n]["daytime"]["rmse"]) < 1e-9 for n in results)

    day = (tbins >= DAY_BINS.start) & (tbins < DAY_BINS.stop)
    sse = lambda p: ((p[day][:, active].astype(float) - true[day][:, active]) ** 2).sum(axis=1)
    rmse = lambda s, i: np.sqrt(s[i].sum() / (len(i) * active.sum()))
    r_sse, c_sse = sse(preds["ridge"]), [sse(p) for p in seeds]
    diff = lambda i: np.mean([rmse(s, i) for s in c_sse]) - rmse(r_sse, i)
    blocks = hour_blocks(data.day.numpy()[day], tbins[day])
    return {"results": results, "cnn_spread_over_seeds": cnn,
            "cnn_per_seed": {f"seed{s}": r for s, r in zip(json.loads(routing.HASHES.read_text())["seeds"], seed_scores)},
            "bootstrap_cnn_minus_ridge_daytime_rmse": paired_ci(diff, int(day.sum())),
            "bootstrap_hour_blocks_cnn_minus_ridge_daytime_rmse": paired_ci(diff, int(day.sum()), groups=blocks)}


def route(split, weights):
    """Routing table for one split, per-seed CNN spread, and the bootstrap over arrivals at the chosen weight."""
    out, lines, kept = routing.run(split, weights, f"phase5_{split}")
    w = out["setup"]["chosen_weight"]
    c = {p: np.array([a["rec"][w][p]["congestion"] for a in kept]) for p in routing.ROWS}
    share = lambda p, i: (c["shortest"][i].sum() - c[p][i].sum()) / (c["shortest"][i].sum() - c["oracle"][i].sum())
    out["cnn_seed_spread"] = {m: spread([out["results"][p][m] for p in routing.SEED_PLANNERS])
                              for m in ("share_of_oracle_gain", "mean_congestion_aircraft_km", "extra_distance_pct")}
    stats = {"cnn_minus_ridge_share_of_oracle_gain": lambda i: share("cnn", i) - share("ridge", i),
             "cnn_minus_ridge_mean_congestion_aircraft_km": lambda i: c["cnn"][i].mean() - c["ridge"][i].mean()}
    blocks = hour_blocks([a["day"].toordinal() for a in kept], [a["t"] for a in kept])
    out["bootstrap"] = {k: paired_ci(f, len(kept)) for k, f in stats.items()}
    out["bootstrap_hour_blocks"] = {k: paired_ci(f, len(kept), groups=blocks) for k, f in stats.items()}
    return out, lines


def frozen_settings(weight):
    """Every setting the test run uses. The test run rebuilds this from the code and must get the committed file."""
    p2 = json.loads(Path("results/phase2_val.json").read_text())["setup"]
    hashes = json.loads(routing.HASHES.read_text())
    s = {
        "note": "Frozen after Phase 5 step A on validation days. The test run refuses to start if anything differs.",
        "data": {"grid_box_lat_lat_lon_lon": GRID_BOX, "grid_n": GRID_N, "bin_min": BIN_MIN,
                 "day_start_utc_hour": DAY_START_UTC_HOUR, "runway_roll_gs_over_kt": MAX_TAXI_GS_KT,
                 "vehicles": "non-transponder ADS-B, no aircraft type, or type SERV",
                 "split": {k: [str(d) for d in v] for k, v in config.SPLIT.items()}},
        "forecast": {"input_bins": HIST, "lead_bins": LEAD, "daytime_bins": [DAY_BINS.start, DAY_BINS.stop],
                     "top_k": TOP_K, "hotspot_tie_seed": TIE_SEED,
                     "outage_rule": "daytime bin with an empty grid, samples touching one are dropped",
                     "scored_cells": "cells with an aircraft in any train day"},
        "ridge": {"alpha": p2["ridge_alpha"], "features": p2["ridge_features"], "fit_on": "train days"},
        "time_of_day_mean": {"fit_on": "train days, outage bins ignored"},
        "cnn": {"phase3_config": json.loads(Path("results/phase3_config.json").read_text()),
                "weights_sha256": hashes["sha256"], "main_row": "mean of the 3 seeds",
                "routing_map": "mean of the 3 seed predictions"},
        "routing": {"weight": weight, "weights_tried_on_val": routing.WEIGHTS,
                    "weight_rule": f"largest weight whose oracle routes are at most {routing.MAX_EXTRA_PCT}% longer in total",
                    "visit_gap_s": routing.VISIT_GAP_S, "landing_first_point_over_kt": MAX_TAXI_GS_KT,
                    "exit_near_runway_m": routing.NEAR_RUNWAY_M, "end_stopped_kt": routing.STOP_KT,
                    "end_near_gate_m": routing.GATE_M, "end_snap_m": routing.END_SNAP_M, "graph_segment_m": SEG_M,
                    "drop_rules": ["never_slowed", "exit_not_near_runway", "end_not_stopped", "end_not_near_gate",
                                   "end_too_far_from_taxi_graph", "start_and_end_same_node",
                                   "forecast_window_outside_day_or_outage", "no_path"],
                    "planners": routing.ROWS,
                    "osm_cache_sha256": hashlib.sha256(OSM_CACHE.read_bytes()).hexdigest()},
        "bootstrap": {"seed": BOOT_SEED, "resamples": BOOT_N, "interval": "2.5 and 97.5 percentiles, paired",
                      "forecast": "resample daytime samples, CNN (mean of seed RMSEs) minus ridge daytime RMSE",
                      "routing": "resample arrivals, CNN minus ridge share of oracle gain and mean congestion met",
                      "hour_blocks": "second interval for all three: resample whole local clock hours (local day and "
                                     "hour of the target bin) with replacement, all samples or arrivals in a drawn hour "
                                     "move together, same resamples and seed"},
    }
    return json.loads(json.dumps(s))   # same types as the file read back


def markdown(split, fc, rt, rt_lines):
    ci = lambda b, d=4: f"{b['value']:+.{d}f} (95% interval {b['ci95'][0]:+.{d}f} to {b['ci95'][1]:+.{d}f})"
    sp = lambda x, d=4: f"{x['mean']:.{d}f} ± {x['std']:.{d}f} (min {x['min']:.{d}f}, max {x['max']:.{d}f})"
    cs, rs = fc["cnn_spread_over_seeds"], rt["cnn_seed_spread"]
    b = rt["bootstrap"]
    return "\n".join(
        [f"# Phase 5: frozen setup on {split} days", "", "## Forecasting", "",
         f"Days {rt['days'][0]} to {rt['days'][-1]}. Baselines fitted on train days only. "
         "The CNN row is the mean of the 3 frozen seeds.", ""]
        + table(fc["results"])
        + ["", f"CNN spread over seeds (mean ± standard deviation): RMSE daytime {sp(cs['daytime']['rmse'])}, "
           f"top 10 hit rate (day) {sp(cs['daytime']['top10_hit_rate'], 3)}.", "",
           f"CNN minus ridge, daytime RMSE: {ci(fc['bootstrap_cnn_minus_ridge_daytime_rmse'])}. Below 0 means the "
           f"CNN is better. Paired bootstrap over daytime samples, {BOOT_N} resamples, seed {BOOT_SEED}.", "",
           f"Same, resampling whole clock hours: {ci(fc['bootstrap_hour_blocks_cnn_minus_ridge_daytime_rmse'])}.", "",
           "## Routing", ""]
        + rt_lines
        + [f"CNN spread over seeds: share of oracle gain {sp(rs['share_of_oracle_gain'], 3)}, "
           f"congestion met {sp(rs['mean_congestion_aircraft_km'])} aircraft-km.", "",
           f"CNN minus ridge, share of oracle gain: {ci(b['cnn_minus_ridge_share_of_oracle_gain'], 3)}. Above 0 means "
           "the CNN is better.", "",
           f"CNN minus ridge, mean congestion met: {ci(b['cnn_minus_ridge_mean_congestion_aircraft_km'])} aircraft-km. "
           f"Below 0 means the CNN is better. Paired bootstrap over arrivals, {BOOT_N} resamples, seed {BOOT_SEED}.", "",
           "Same two, resampling whole clock hours: share of oracle gain "
           f"{ci(rt['bootstrap_hour_blocks']['cnn_minus_ridge_share_of_oracle_gain'], 3)}, congestion met "
           f"{ci(rt['bootstrap_hour_blocks']['cnn_minus_ridge_mean_congestion_aircraft_km'])} aircraft-km.", "",
           "Samples and arrivals close in time are correlated, so the per-sample intervals are likely too narrow. "
           "The clock hour intervals move each hour as one block.", ""])


def main(split="val"):
    config.days(split)   # the test days stay locked unless TAXICAST_FINAL_RUN=1
    if split == "test":
        routing.check_hashes()   # first, before anything is loaded
        frozen = json.loads(FROZEN.read_text())
        assert frozen_settings(frozen["routing"]["weight"]) == frozen, f"settings differ from {FROZEN}"
        weights = [frozen["routing"]["weight"]]
    else:
        weights = routing.WEIGHTS
    fc = forecast(split)
    rt, rt_lines = route(split, weights)
    if split == "val":
        FROZEN.write_text(json.dumps(frozen_settings(rt["setup"]["chosen_weight"]), indent=2))
    Path(f"results/phase5_{split}.json").write_text(json.dumps({"split": split, "forecast": fc, "routing": rt}, indent=2))
    md = markdown(split, fc, rt, rt_lines)
    Path(f"results/phase5_{split}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main(*sys.argv[1:])
