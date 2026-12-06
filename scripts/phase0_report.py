"""Phase 0 data check: plot one day's YYZ ground points over the OSM taxiway map.

Usage: python -m scripts.phase0_report data/ground/2026-12-05.parquet
Writes results/phase0_<date>.png and results/phase0_<date>.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from scripts.download_day import YYZ_BOX

OSM_CACHE = Path("data/osm/yyz.json")
RESULTS = Path("results")
LAT0 = (YYZ_BOX[0] + YYZ_BOX[1]) / 2
M_PER_DEG_LAT = 111_320
M_PER_DEG_LON = 111_320 * np.cos(np.radians(LAT0))


def osm():
    if not OSM_CACHE.exists():
        s, n, w, e = YYZ_BOX[0], YYZ_BOX[1], YYZ_BOX[2], YYZ_BOX[3]
        q = f"""[out:json][timeout:60];
        (way["aeroway"~"^(taxiway|taxilane|runway|apron)$"]({s},{w},{n},{e});
         node["aeroway"~"^(gate|parking_position)$"]({s},{w},{n},{e}););
        out geom;"""
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=120,
                          headers={"User-Agent": "taxicast-research-script"})
        r.raise_for_status()
        OSM_CACHE.parent.mkdir(parents=True, exist_ok=True)
        OSM_CACHE.write_text(r.text)
    return json.loads(OSM_CACHE.read_text())["elements"]


def to_m(lat, lon):
    return (np.asarray(lon) - YYZ_BOX[2]) * M_PER_DEG_LON, (np.asarray(lat) - YYZ_BOX[0]) * M_PER_DEG_LAT


def taxiway_coverage(ways, df, step=20, radius_cell=30):
    """Share of taxiway length (sampled every `step` m) with a ground point within about `radius_cell` m."""
    px, py = to_m(df.lat, df.lon)
    hit = set(zip((px // radius_cell).astype(int), (py // radius_cell).astype(int)))
    samples = []
    for w in ways:
        x, y = to_m([g["lat"] for g in w["geometry"]], [g["lon"] for g in w["geometry"]])
        for i in range(len(x) - 1):
            n = max(1, int(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]) // step))
            t = np.linspace(0, 1, n, endpoint=False)
            samples += list(zip(x[i] + t * (x[i + 1] - x[i]), y[i] + t * (y[i + 1] - y[i])))
    s = np.array(samples)
    cx, cy = (s[:, 0] // radius_cell).astype(int), (s[:, 1] // radius_cell).astype(int)
    # count a sample as covered if any point is in its cell or a neighbour cell
    covered = [any((a + i, b + j) in hit for i in (-1, 0, 1) for j in (-1, 0, 1)) for a, b in zip(cx, cy)]
    return float(np.mean(covered))


def main(path):
    df = pd.read_parquet(path)
    date = Path(path).stem
    els = osm()
    ways = [e for e in els if e["type"] == "way"]
    taxi = [w for w in ways if w["tags"]["aeroway"] in ("taxiway", "taxilane")]

    # Ground vehicles (tugs, trucks) send adsb_icao_nt or type SERV. Keep real aircraft only.
    vehicle = (df.source != "adsb_icao") | df.type.isna() | (df.type == "SERV")
    n_vehicles, n_vehicle_points = df[vehicle].icao.nunique(), int(vehicle.sum())
    df = df[~vehicle].sort_values(["icao", "ts"])
    gap = df.groupby("icao")["ts"].diff().dt.total_seconds()
    in_session = gap[gap < 600]  # gaps over 10 min are separate visits, not update rate
    moving = df.gs.fillna(0) > 3
    stats = {
        "date": date,
        "ground_points": len(df),
        "ground_aircraft": int(df.icao.nunique()),
        "ground_callsigns": int(df.callsign.nunique()),
        "moving_points_share": round(float(moving.mean()), 3),
        "update_gap_s_median": round(float(in_session.median()), 1),
        "update_gap_s_p90": round(float(in_session.quantile(0.9)), 1),
        "update_gap_s_median_moving": round(float(gap[moving & (gap < 600)].median()), 1),
        "gaps_over_30s_share": round(float((in_session > 30).mean()), 3),
        "taxiway_coverage_share": round(taxiway_coverage(taxi, df), 3),
        "aircraft_by_hour_utc": df.groupby(df.ts.dt.hour).icao.nunique().to_dict(),
        "excluded_vehicles": int(n_vehicles),
        "excluded_vehicle_points": n_vehicle_points,
        "top_types": df.drop_duplicates("icao").type.value_counts().head(10).to_dict(),
        "osm_counts": {k: sum(1 for e in els if e.get("tags", {}).get("aeroway") == k)
                       for k in ("taxiway", "taxilane", "runway", "apron", "gate", "parking_position")},
    }

    fig, ax = plt.subplots(figsize=(11, 11))
    style = {"runway": ("#555", 4), "taxiway": ("#999", 1.5), "taxilane": ("#bbb", 0.8), "apron": ("#ddd", 0.8)}
    for w in ways:
        c, lw = style[w["tags"]["aeroway"]]
        ax.plot([g["lon"] for g in w["geometry"]], [g["lat"] for g in w["geometry"]], color=c, lw=lw, zorder=1)
    ax.scatter(df.lon, df.lat, s=0.3, c=np.where(moving, "#d62728", "#1f77b4"), alpha=0.25, zorder=2,
               linewidths=0)
    ax.set_xlim(YYZ_BOX[2], YYZ_BOX[3])
    ax.set_ylim(YYZ_BOX[0], YYZ_BOX[1])
    ax.set_aspect(1 / np.cos(np.radians(LAT0)))
    ax.set_title(f"YYZ ground positions {date} UTC: {stats['ground_aircraft']} aircraft, "
                 f"{len(df):,} points (red moving, blue stopped)\n"
                 "Contains data from adsb.lol, available under ODbL 1.0. Map data © OpenStreetMap contributors (ODbL)", fontsize=10)
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / f"phase0_{date}.png", dpi=130, bbox_inches="tight")
    (RESULTS / f"phase0_{date}.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
