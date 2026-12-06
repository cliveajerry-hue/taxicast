"""Phase 6: README figures and facts. Changes no earlier result.

1. Bar chart of share of oracle gain per planner on the test days, read from results/phase5_test.json.
2. Facts the README quotes that no earlier results file holds (empty cell share, points with no aircraft type),
   and a look at the southwest band (active cells with no OSM taxiway). Train and validation days only.
Usage: python -m scripts.phase6_figures
Writes results/phase6_oracle_gain.png, results/phase6_southwest_band.png, results/phase6_facts.json.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts import config
from scripts.grid_plot import CREDIT
from scripts.grids import in_box, is_runway_roll, is_vehicle, load_grids, local_day_points
from scripts.phase0_report import osm
from scripts.scoring import active_cells

BAND = (43.665, 43.672, -79.665, -79.64)  # lat, lat, lon, lon of the southwest band asked about
PLANNERS = ["persistence", "ridge", "cnn", "oracle"]


def oracle_gain_chart():
    r = json.load(open("results/phase5_test.json"))["routing"]
    share = {p: r["results"][p]["share_of_oracle_gain"] for p in PLANNERS}
    spread = r["cnn_seed_spread"]["share_of_oracle_gain"]
    labels = ["Persistence\n(next = now)", "Ridge\nregression", "U-Net CNN\n(mean of 3 seeds)", "Oracle\n(real future)"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#9db4cc", "#9db4cc", "#2a5d8f", "#c8c8c8"]
    bars = ax.bar(labels, [share[p] for p in PLANNERS], color=colors, width=0.6)
    ax.vlines(2, spread["min"], spread["max"], color="#333", lw=1.5)  # single seeds, not an error bar
    ax.hlines([spread["min"], spread["max"]], 1.93, 2.07, color="#333", lw=1.5)
    for b, p in zip(bars, PLANNERS):
        ax.text(b.get_x() + b.get_width() / 2, share[p] + 0.03, f"{share[p]:.2f}", ha="center", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Share of the oracle's congestion cut")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.set_title(f"Routing on the 5 test days ({r['arrivals']['used']} arrivals). "
                 "Shortest path = 0, oracle = 1.\nCNN bar: whisker shows the lowest and highest single seed.",
                 fontsize=10)
    fig.text(0.01, -0.02, CREDIT, fontsize=7, color="#555")
    fig.savefig("results/phase6_oracle_gain.png", dpi=120, bbox_inches="tight")


def facts():
    days = config.SPLIT["train"] + config.SPLIT["val"]
    train = load_grids("train")
    act = active_cells(list(train.values()))
    zero = {s: float(np.mean([(g[:, act] == 0).mean() for g in load_grids(s).values()])) for s in ("train", "val")}

    n_all = n_icao = n_notype = 0
    band = []
    for d in days:
        df = local_day_points(d)
        icao = df.source == "adsb_icao"
        n_all += len(df)
        n_icao += int(icao.sum())
        n_notype += int((icao & df.type.isna()).sum())
        a = df[~is_vehicle(df) & ~is_runway_roll(df)]
        b = a[a.lat.between(*BAND[:2]) & a.lon.between(*BAND[2:])].assign(day=str(d))
        band.append(b)
    band = pd.concat(band)
    visits = (band.groupby(["day", "icao"])
              .agg(points=("ts", "size"), type=("type", "first"), reg=("reg", "first"), callsign=("callsign", "first"))
              .reset_index().to_dict("records"))

    # traces of the aircraft seen in the band, for the plot
    fig, ax = plt.subplots(figsize=(11, 7))
    els = osm()
    for w in [e for e in els if e["type"] == "way"]:
        rw = w["tags"]["aeroway"] == "runway"
        ax.plot([p["lon"] for p in w["geometry"]], [p["lat"] for p in w["geometry"]],
                color="#888" if rw else "#bbb", lw=2 if rw else 0.6)
    for v, c in zip([v for v in visits if v["points"] > 5], ["#c0392b", "#2a5d8f", "#e67e22"]):
        df = local_day_points(pd.Timestamp(v["day"]).date())
        s = df[df.icao == v["icao"]].sort_values("ts")
        s = s[in_box(s.lat, s.lon)]
        ax.scatter(s.lon, s.lat, s=3, color=c, label=f"{v['day']} {v['type']} {v['callsign']} (whole visit)")
    lat0, lat1, lon0, lon1 = BAND
    ax.add_patch(plt.Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, fill=False, ls="--", color="k"))
    lat0, lat1, lon0, lon1 = config.GRID_BOX
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)))
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Southwest band (dashed box): aircraft points there, train and validation days. "
                 "OSM runways dark grey, taxiways light grey.\n" + CREDIT, fontsize=9)
    fig.savefig("results/phase6_southwest_band.png", dpi=110, bbox_inches="tight")

    out = {
        "days": "train and validation days only, test days not loaded",
        "empty_share_of_scored_cells": {**zero, "note": "share of (5-minute map, scored cell) pairs with no aircraft; "
                                        "scored cells = cells with an aircraft in any train day"},
        "points_with_no_aircraft_type": {
            "share_of_all_ground_points": n_notype / n_all,
            "share_of_transponder_points": n_notype / n_icao,
            "note": "ICAO transponder points with no aircraft type. The vehicle filter drops them.",
        },
        "southwest_band": {
            "box_lat_lat_lon_lon": BAND,
            "aircraft_points": len(band),
            "visits": visits,
            "finding": "Almost all points come from two Airbus A380 arrivals on the same flight (ETD7MF), Nov 14 "
                       "(train) and Nov 29 (validation). The Nov 14 landing runs parallel to runway 05/23 but about 1 km "
                       "south-east of it. The Nov 29 landing is still at 95 kt past the end of runway 23. Both then "
                       "taxi where OSM has no runway or taxiway. Their departures later the same day follow the "
                       "normal runway 23 path. "
                       "Most likely bad positions in those two arrival traces, not a real taxi route. Not proven.",
        },
    }
    json.dump(out, open("results/phase6_facts.json", "w"), indent=2, default=str)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    oracle_gain_chart()
    facts()
