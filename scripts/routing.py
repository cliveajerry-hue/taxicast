"""Phase 4 steps C and D: route real arrivals on the validation days and score the routes. Test days are never loaded.

Arrivals: a visit (an aircraft's ground points with no gap over 10 minutes) whose first point is faster than
40 knots is a landing. Exit = the first later point under 40 knots, which must be near a runway. End = the last
point of the visit, which must be stopped (5 knots or less) near an OSM gate or stand. Both snap to graph nodes.
Timing: the exit falls in bin b. Every forecast uses inputs b-6 .. b-1 (the last full bin before the exit ends
the input) and targets bin b+1. The oracle and the scoring use the real map of bin b+1 without the aircraft itself.
Planners: shortest path, then edge cost = length x (1 + weight x congestion) with persistence, ridge, CNN (mean of
the 3 frozen seeds), each CNN seed on its own, and oracle maps. Runway edges can only be used from the exit, on the
landing runway, forward.
Usage: python -m scripts.routing   (Phase 5 calls run() from scripts/phase5.py)
Writes results/phase4_val.json, results/phase4_val.md and results/phase4_example_route.png
"""
import hashlib
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch

from scripts import config
from scripts.baselines import normal_equations, ridge_model, solve_ridge
from scripts.cnn import Samples, UNet, predict
from scripts.config import BIN_MIN, GRID_BOX, GRID_N, MAX_TAXI_GS_KT
from scripts.grid_plot import CREDIT
from scripts.grids import day_start, is_runway_roll, is_vehicle, load_grids, local_day_points, to_grid
from scripts.phase0_report import osm, to_m
from scripts.scoring import HIST, LEAD, active_cells, sample_targets, score
from scripts.taxi_graph import build_graph

VISIT_GAP_S = 600
NEAR_RUNWAY_M = 50   # exit point to the nearest runway node
STOP_KT = 5
GATE_M = 75          # end point to the nearest OSM gate or stand
END_SNAP_M = 150     # end point to the nearest taxiway or taxilane node. OSM has no gate lead-in lines, so
                     # Terminal 1 pier stands (D, E, F gates) sit 100 to 160 m from the nearest taxilane
WEIGHTS = [0.5, 0.75, 1, 2, 5, 10, 20]
MAX_EXTRA_PCT = 5    # weight rule: the largest weight whose oracle routes are at most 5% longer in total
FORECASTS = ["persistence", "ridge", "cnn"]
PLANNERS = ["shortest"] + FORECASTS + ["oracle"]
SEED_PLANNERS = ["cnn_seed0", "cnn_seed1", "cnn_seed2"]   # extra rows, each frozen CNN seed on its own
ROWS = PLANNERS[:-1] + SEED_PLANNERS + ["oracle"]
HASHES = Path("results/phase3_weights_sha256.json")


class Net:
    """Directed routing graph. Taxiways and taxilanes go both ways. Runway edges sit in a separate layer, nodes
    ("r", id), joined one way to the taxi layer where they share a node: a route can start on the runway and
    turn off, never turn back on. Edge e has length L[e] and (te, tc, tm) triplets: metres tm of edge te in cell tc."""

    def __init__(self, G):
        self.G, self.D = G, nx.DiGraph()
        L, te, tc, tm, rw_mid, rw_ref = [], [], [], [], [], []
        for u, v, d in G.edges(data=True):
            e = len(L)
            L.append(d["length"])
            te += [e] * len(d["cells"])
            tc += list(d["cells"])
            tm += list(d["cell_m"])
            if d["kind"] == "runway":
                for a, b in ((u, v), (v, u)):
                    dx, dy = G.nodes[b]["x"] - G.nodes[a]["x"], G.nodes[b]["y"] - G.nodes[a]["y"]
                    n = np.hypot(dx, dy)
                    self.D.add_edge(("r", a), ("r", b), e=e, ref=d["ref"], dx=dx / n, dy=dy / n)
                rw_mid.append(((G.nodes[u]["x"] + G.nodes[v]["x"]) / 2, (G.nodes[u]["y"] + G.nodes[v]["y"]) / 2))
                rw_ref.append(d["ref"])
            else:
                self.D.add_edge(u, v, e=e)
                self.D.add_edge(v, u, e=e)
        e0 = len(L)
        L.append(0.0)
        for n in list(self.D):
            if not isinstance(n, tuple) and ("r", n) in self.D:
                self.D.add_edge(("r", n), n, e=e0)
        self.L, self.te, self.tc, self.tm = np.array(L), np.array(te), np.array(tc, int), np.array(tm)
        self.rw_mid, self.rw_ref = np.array(rw_mid), rw_ref
        self.taxi = [n for n in self.D if not isinstance(n, tuple)]
        self.rway = [n for n in self.D if isinstance(n, tuple)]
        xy = lambda ns: np.array([(G.nodes[n[-1] if isinstance(n, tuple) else n]["x"],
                                   G.nodes[n[-1] if isinstance(n, tuple) else n]["y"]) for n in ns])
        self.taxi_xy, self.rway_xy = xy(self.taxi), xy(self.rway)

    def congestion(self, m):
        """Per edge: sum over its cells of metres in the cell x aircraft in the cell (aircraft-metres)."""
        return np.bincount(self.te, self.tm * np.asarray(m, float).ravel()[self.tc], minlength=len(self.L))

    def costs(self, m, weight):
        """length + weight x aircraft-metres, which is length x (1 + weight x length-weighted mean congestion)."""
        return self.L + weight * self.congestion(m)

    def snap(self, a):
        """Add source, target and runway info to an arrival. Returns a drop reason or None."""
        ex, ey = to_m(a["exit_lat"], a["exit_lon"])
        dr = np.hypot(self.rway_xy[:, 0] - ex, self.rway_xy[:, 1] - ey)
        dt = np.hypot(self.taxi_xy[:, 0] - ex, self.taxi_xy[:, 1] - ey)
        # already off the runway if a taxi node is closer than any runway node
        a["source"] = self.taxi[dt.argmin()] if dt.min() < dr.min() else self.rway[dr.argmin()]
        fx, fy = to_m(a["first_lat"], a["first_lon"])
        a["ref"] = self.rw_ref[np.hypot(self.rw_mid[:, 0] - fx, self.rw_mid[:, 1] - fy).argmin()]
        n = np.hypot(ex - fx, ey - fy)
        a["fx"], a["fy"] = ((ex - fx) / n, (ey - fy) / n) if n > 0 else (0.0, 0.0)
        gx, gy = to_m(a["end_lat"], a["end_lon"])
        d_end = np.hypot(self.taxi_xy[:, 0] - gx, self.taxi_xy[:, 1] - gy)
        a["end_snap_m"], a["exit_snap_m"] = float(d_end.min()), float(min(dr.min(), dt.min()))
        if d_end.min() > END_SNAP_M:
            return "end_too_far_from_taxi_graph"
        a["target"] = self.taxi[d_end.argmin()]
        return "start_and_end_same_node" if a["source"] == a["target"] else None

    def route(self, a, cost):
        """Cheapest path (node list) from the arrival's exit to its end under per-edge costs."""
        cost = cost.tolist()

        def w(u, v, d):
            if "ref" in d and (d["ref"] != a["ref"] or d["dx"] * a["fx"] + d["dy"] * a["fy"] <= 0):
                return None   # only the landing runway, only forward
            return cost[d["e"]]
        return nx.dijkstra_path(self.D, a["source"], a["target"], weight=w)

    def edges(self, path):
        return np.array([self.D.edges[u, v]["e"] for u, v in pairwise(path)], int)


def find_arrivals(pts, runway_xy, gate_xy):
    """Landings in one day's ground points (vehicles removed, runway rolls kept). One dict per visit whose first
    point is faster than 40 knots. 'drop' holds the reason a landing cannot be used, or None."""
    pts = pts.sort_values(["icao", "ts"])
    gap = pts.groupby("icao").ts.diff().dt.total_seconds()
    out = []
    for _, v in pts.groupby((gap.isna() | (gap > VISIT_GAP_S)).cumsum().to_numpy()):
        if not v.gs.iloc[0] > MAX_TAXI_GS_KT:
            continue
        first, end = v.iloc[0], v.iloc[-1]
        a = {"icao": first.icao, "first_lat": first.lat, "first_lon": first.lon,
             "end_ts": end.ts, "end_lat": end.lat, "end_lon": end.lon, "drop": None}
        slow = np.flatnonzero((v.gs < MAX_TAXI_GS_KT).to_numpy())
        if not len(slow):
            a["drop"] = "never_slowed"
            out.append(a)
            continue
        ex = v.iloc[slow[0]]
        a.update(exit_ts=ex.ts, exit_lat=ex.lat, exit_lon=ex.lon)
        x, y = to_m(ex.lat, ex.lon)
        gx, gy = to_m(end.lat, end.lon)
        if np.hypot(runway_xy[:, 0] - x, runway_xy[:, 1] - y).min() > NEAR_RUNWAY_M:
            a["drop"] = "exit_not_near_runway"
        elif not end.gs <= STOP_KT:
            a["drop"] = "end_not_stopped"
        elif np.hypot(gate_xy[:, 0] - gx, gate_xy[:, 1] - gy).min() > GATE_M:
            a["drop"] = "end_not_near_gate"
        out.append(a)
    return out


def traffic_without(g, own_pts, day, t):
    """Real map of bin t with one aircraft taken out. Cells count distinct aircraft, so remove 1 where it was."""
    m = g[t].astype(np.int16) - to_grid(own_pts, day)[t]
    assert m.min() >= 0, "own aircraft not in the grid it was taken from"
    return m


def check_hashes():
    """Asserts the 3 frozen CNN weight files match their committed SHA256. Returns the hash file."""
    hashes = json.loads(HASHES.read_text())
    for path, h in hashes["sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == h, f"{path} does not match {HASHES}"
    return hashes


def cnn_predictions(grids, active):
    """(Samples, [prediction per frozen seed]) for every sample of the grids. Checks the weight hashes first."""
    cfg = json.loads(Path("results/phase3_config.json").read_text())
    hashes = check_hashes()
    assert hashes["config"] == cfg["chosen"]
    data, preds = Samples(grids), []
    for path in hashes["sha256"]:
        model = UNet(HIST + 2 * cfg["tod"], cfg["width"])
        model.load_state_dict(torch.load(path))
        preds.append(predict(model, data, cfg["tod"]))
    if list(grids)[0] in config.SPLIT["val"]:   # loaded weights must reproduce the Phase 3 seed 0 score
        p3 = json.loads(Path("results/phase3_val.json").read_text())["seed_runs"][0]["scores"]["daytime"]["rmse"]
        got = score(preds[0], data.g[data.day, data.t].numpy(), data.t.numpy(), active)["daytime"]["rmse"]
        assert abs(got - p3) < 1e-6, (got, p3)
    return data, preds


def cnn_forecasts(grids, active):
    """{planner: {(day, target bin): map}} for the mean of the 3 frozen seeds ("cnn") and each seed on its own."""
    data, preds = cnn_predictions(grids, active)
    keys = list(zip([data.days[d] for d in data.day.tolist()], data.t.tolist()))
    maps = dict(zip(SEED_PLANNERS, preds), cnn=np.mean(preds, axis=0))
    return {p: dict(zip(keys, m * active)) for p, m in maps.items()}


def summarise(recs, planners):
    """Per planner: congestion met (aircraft-km), distance, changes vs shortest, share of the oracle's gain."""
    c = {p: np.array([r[p]["congestion"] for r in recs]) for p in planners}
    length = {p: np.array([r[p]["length"] for r in recs]) for p in planners}
    oracle_gain = c["shortest"].sum() - c["oracle"].sum()
    out = {}
    for p in planners:
        out[p] = {"mean_congestion_aircraft_km": float(c[p].mean()),
                  "mean_length_m": float(length[p].mean()),
                  "mean_extra_m": float((length[p] - length["shortest"]).mean()),
                  "extra_distance_pct": float(100 * (length[p].sum() / length["shortest"].sum() - 1)),
                  "share_route_changed": float(np.mean([r[p]["changed"] for r in recs])),
                  "share_less_congestion": float(np.mean(c[p] < c["shortest"] - 1e-9)),
                  "share_more_congestion": float(np.mean(c[p] > c["shortest"] + 1e-9)),
                  "share_of_oracle_gain": float((c["shortest"].sum() - c[p].sum()) / oracle_gain) if oracle_gain > 0 else None}
    return out


def example_map(a, net, w, path):
    """All planners' routes for one arrival over the real traffic of the scored bin (own aircraft removed)."""
    lat0, lat1, lon0, lon1 = GRID_BOX
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.pcolormesh(np.linspace(lon0, lon1, GRID_N + 1), np.linspace(lat1, lat0, GRID_N + 1),
                  np.ma.masked_equal(a["real"], 0), cmap="Reds", vmin=0, vmax=max(3, int(a["real"].max())), alpha=0.7)
    G = net.G
    for u, v in G.edges():
        ax.plot([G.nodes[u]["lon"], G.nodes[v]["lon"]], [G.nodes[u]["lat"], G.nodes[v]["lat"]], color="0.8", lw=0.6)
    style = {"shortest": ("k", 7), "persistence": ("#9467bd", 5.5), "ridge": ("#ff7f0e", 4),
             "cnn": ("#1f77b4", 2.5), "oracle": ("#2ca02c", 1.2)}
    for p in PLANNERS:
        ns = [n[-1] if isinstance(n, tuple) else n for n in a["paths"][w][p]]
        color, lw = style[p]
        ax.plot([G.nodes[n]["lon"] for n in ns], [G.nodes[n]["lat"] for n in ns], color=color, lw=lw, alpha=0.75,
                label=f"{p}: {a['rec'][w][p]['length']:.0f} m, congestion {a['rec'][w][p]['congestion']:.2f} aircraft-km")
    ax.plot(a["track_lon"], a["track_lat"], "k:", lw=1, label="path the aircraft really took")
    ax.scatter([a["exit_lon"], a["end_lon"]], [a["exit_lat"], a["end_lat"]], c=["#2ca02c", "#d62728"], s=60, zorder=5)
    lons = [G.nodes[n[-1] if isinstance(n, tuple) else n]["lon"] for p in PLANNERS for n in a["paths"][w][p]]
    lats = [G.nodes[n[-1] if isinstance(n, tuple) else n]["lat"] for p in PLANNERS for n in a["paths"][w][p]]
    ax.set_xlim(min(lons) - 0.004, max(lons) + 0.004)
    ax.set_ylim(min(lats) - 0.003, max(lats) + 0.003)
    ax.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)))
    ax.legend(loc="best", fontsize=8)
    t0 = (day_start(a["day"]) + pd.Timedelta(int(a["t"]) * BIN_MIN, unit="min")).tz_convert("America/Toronto")
    ax.set_title(f"{a['day']} arrival exit {a['exit_ts'].tz_convert('America/Toronto'):%H:%M} local (green dot) to stand "
                 f"(red dot), weight {w:g}. Red cells: other aircraft {t0:%H:%M}-"
                 f"{t0 + pd.Timedelta(BIN_MIN, unit='min'):%H:%M}.\nPicked as the arrival with the largest oracle gain. "
                 f"Simulation only.\n{CREDIT}", fontsize=9)
    fig.savefig(path, dpi=110, bbox_inches="tight")


def run(split, weights, name):
    """Route the arrivals of a split with each weight. With one weight it is used as given (the frozen weight), with
    several the weight rule picks one. Writes results/<name>_example_route.png. Returns (out, md lines, kept arrivals)."""
    days = config.days(split)   # refuses the test days unless this is the final run
    G = build_graph(osm())
    net = Net(G)
    gates = [e for e in osm() if e["type"] == "node"]
    gate_xy = np.column_stack(to_m([g["lat"] for g in gates], [g["lon"] for g in gates]))
    train, grids = load_grids("train"), load_grids(split)
    assert list(grids) == days
    active = active_cells(train.values())
    ridge = ridge_model(solve_ridge(*normal_equations(train, active),
                                    json.loads(Path("results/phase2_val.json").read_text())["setup"]["ridge_alpha"]))
    cnn = cnn_forecasts(grids, active)

    drops, kept, landings, drops_by_day = Counter(), [], 0, {}
    for day, g in grids.items():
        before = Counter(drops)
        pts = local_day_points(day)
        pts = pts[~is_vehicle(pts)]
        air = pts[~is_runway_roll(pts)]
        valid = set(sample_targets(g).tolist())
        found = find_arrivals(pts, net.rway_xy, gate_xy)
        landings += len(found)
        day_kept = []
        for a in found:
            reason = a["drop"] or net.snap(a)
            if reason is None:
                b = int((a["exit_ts"] - day_start(day)).total_seconds() // (BIN_MIN * 60))
                a["day"], a["t"] = day, b + LEAD - 1   # inputs b-6 .. b-1, target b+1
                if a["t"] not in valid:
                    reason = "forecast_window_outside_day_or_outage"
            if reason:
                drops[reason] += 1
            else:
                day_kept.append(a)
        ts = np.array(sorted({a["t"] for a in day_kept}), int)
        ridge_maps = dict(zip(ts.tolist(), ridge(g, ts, active))) if len(ts) else {}
        for a in day_kept:
            own = air[air.icao == a["icao"]]
            a["real"] = traffic_without(g, own, day, a["t"])
            maps = {"persistence": g[a["t"] - LEAD] * active, "ridge": ridge_maps[a["t"]],
                    **{p: cnn[p][(day, a["t"])] for p in ["cnn"] + SEED_PLANNERS}, "oracle": a["real"]}
            cong_real = net.congestion(a["real"])
            try:
                short = net.route(a, net.L)
            except nx.NetworkXNoPath:
                drops["no_path"] += 1
                continue
            se = net.edges(short)
            base = {"length": float(net.L[se].sum()), "congestion": float(cong_real[se].sum() / 1000), "changed": False}
            a["rec"], a["paths"] = {}, {}
            for w in weights:
                a["rec"][w], a["paths"][w] = {"shortest": base}, {"shortest": short}
                for p, m in maps.items():
                    path = net.route(a, net.costs(m, w))
                    e = net.edges(path)
                    a["paths"][w][p] = path
                    a["rec"][w][p] = {"length": float(net.L[e].sum()), "congestion": float(cong_real[e].sum() / 1000),
                                      "changed": path != short}
            trk = pts[(pts.icao == a["icao"]) & (pts.ts >= a["exit_ts"]) & (pts.ts <= a["end_ts"])]
            a["track_lat"], a["track_lon"] = trk.lat.to_numpy(), trk.lon.to_numpy()
            kept.append(a)
        drops_by_day[str(day)] = dict(drops - before)
        print(day, "arrivals used so far", len(kept), dict(drops), flush=True)

    sweep = {w: summarise([a["rec"][w] for a in kept], ROWS) for w in weights}
    ok = [w for w in weights if sweep[w]["oracle"]["extra_distance_pct"] <= MAX_EXTRA_PCT]
    chosen = weights[0] if len(weights) == 1 else max(ok) if ok else min(weights)
    res = sweep[chosen]
    ex = max(kept, key=lambda a: a["rec"][chosen]["shortest"]["congestion"] - a["rec"][chosen]["oracle"]["congestion"])
    example_map(ex, net, chosen, f"results/{name}_example_route.png")

    snaps = lambda k: [round(float(v), 1) for v in np.quantile([a[k] for a in kept], [0.5, 0.9, 1.0])]
    out = {
        "split": split, "days": [str(d) for d in days],
        "setup": {
            "arrival": f"visit (gaps under {VISIT_GAP_S // 60} min) whose first point is over {MAX_TAXI_GS_KT} kt",
            "exit": f"first point under {MAX_TAXI_GS_KT} kt, within {NEAR_RUNWAY_M} m of a runway node",
            "end": f"last point of the visit, {STOP_KT} kt or less, within {GATE_M} m of an OSM gate or stand, "
                   f"snapped to a taxi node within {END_SNAP_M} m",
            "timing": "exit in bin b: forecast inputs b-6 .. b-1, target and scored map b+1",
            "scoring_map": "real grid of bin b+1 with the routed aircraft removed",
            "congestion_unit": "aircraft-km: km of route in each cell x other aircraft in that cell, summed",
            "forecast_maps": "persistence (map b-1), ridge, CNN mean of 3 seeds, each CNN seed alone, "
                             "all zero outside cells active in train days",
            "runway_rule": "runway edges only from the exit, on the landing runway, in the direction of travel",
            "weights_tried": weights,
            "weight_rule": f"largest weight whose oracle routes are at most {MAX_EXTRA_PCT}% longer than shortest in total"
                           if len(weights) > 1 else "frozen weight from the validation days, not picked here",
            "chosen_weight": chosen},
        "arrivals": {"landing_visits": landings, "used": len(kept), "dropped": dict(drops), "dropped_per_day": drops_by_day,
                     "used_per_day": {str(d): sum(a["day"] == d for a in kept) for d in days},
                     "exit_snap_m_median_p90_max": snaps("exit_snap_m"), "end_snap_m_median_p90_max": snaps("end_snap_m")},
        "results": res,
        "weight_sweep": {str(w): sweep[w] for w in weights},
        "example": {"day": str(ex["day"]), "icao": ex["icao"], "exit_utc": str(ex["exit_ts"]), "target_bin": int(ex["t"]),
                    "routes": ex["rec"][chosen]},
    }

    f = lambda v, d=3: "n/a" if v is None else f"{v:.{d}f}"
    lines = [f"Days {days[0]} to {days[-1]}. {len(kept)} arrivals routed from runway exit to stand "
             f"({landings} landings found, {sum(drops.values())} dropped). Weight {chosen:g}, "
             f"{out['setup']['weight_rule']}. Congestion met is scored on the real traffic 5 to 10 minutes after the "
             "exit bin, with the routed aircraft removed, in aircraft-km. Simulation only, no taxi time claims.", "",
             "| Planner | Congestion met (mean aircraft-km) | Share of oracle gain | Route changed | Less congestion | "
             "More congestion | Mean length (m) | Extra distance |",
             "|---|---|---|---|---|---|---|---|"]
    for p in ROWS:
        r = res[p]
        lines.append(f"| {p} | {r['mean_congestion_aircraft_km']:.4f} | {f(r['share_of_oracle_gain'])} | "
                     f"{r['share_route_changed']:.3f} | {r['share_less_congestion']:.3f} | {r['share_more_congestion']:.3f} | "
                     f"{r['mean_length_m']:.0f} | {r['extra_distance_pct']:.2f}% |")
    lines += ["", "Weight sweep (share of oracle gain, extra distance):", "",
              "| Weight | " + " | ".join(PLANNERS[1:]) + " |", "|---" * len(PLANNERS) + "|"]
    for w in weights:
        lines.append(f"| {w:g} | " + " | ".join(f"{f(sweep[w][p]['share_of_oracle_gain'])}, "
                                              f"{sweep[w][p]['extra_distance_pct']:.1f}%" for p in PLANNERS[1:]) + " |")
    lines += ["", "Landings dropped: " + ", ".join(f"{k} {v}" for k, v in sorted(drops.items())) + ".", ""]
    return out, lines, kept


def main(split="val"):
    out, lines, _ = run(split, WEIGHTS, "phase4")
    lines = [f"# Phase 4: routing real arrivals on {split} days", ""] + lines
    Path(f"results/phase4_{split}.json").write_text(json.dumps(out, indent=2))
    Path(f"results/phase4_{split}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
