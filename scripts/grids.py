"""Phase 1 pipeline: turn saved UTC ground points into one traffic grid per local day.

Each local day (4 am to 4 am Toronto) joins two UTC files, drops ground vehicles and runway rolls, and becomes an
array of shape (288, 64, 64): one 64x64 map per 5 minutes. Each cell holds the number of distinct
aircraft seen in it during those 5 minutes.
Usage: python -m scripts.grids
Writes data/grids/<day>.npy (outside git) and results/phase1_summary.json.
"""
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import config
from scripts.config import BIN_MIN, DAY_START_UTC_HOUR, GRID_BOX, GRID_N, MAX_TAXI_GS_KT
from scripts.download_day import OUT_DIR as GROUND_DIR

GRID_DIR = Path("data/grids")
SUMMARY = Path("results/phase1_summary.json")
N_BINS = 24 * 60 // BIN_MIN


def is_vehicle(df):
    """Ground vehicles (tugs, trucks) use non-transponder ADS-B, have no aircraft type, or are type SERV."""
    return (df.source != "adsb_icao") | df.type.isna() | (df.type == "SERV")


def is_runway_roll(df):
    """Points faster than taxi speed (takeoff and landing rolls). Points with no ground speed are kept."""
    return df.gs > MAX_TAXI_GS_KT  # NaN compares False


def day_start(day):
    return pd.Timestamp(day, tz="UTC") + pd.Timedelta(DAY_START_UTC_HOUR, unit="h")


def local_day_points(day, ground_dir=GROUND_DIR):
    """All ground points (vehicles included) in the local day. Needs UTC files for the day and the next."""
    files = [Path(ground_dir) / f"{d}.parquet" for d in (day, day + timedelta(days=1))]
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    start = day_start(day)
    df = df[(df.ts >= start) & (df.ts < start + pd.Timedelta(1, unit="D"))]
    return df.drop_duplicates(["icao", "ts"])  # traces near midnight can sit in both UTC files


def in_box(lat, lon):
    lat0, lat1, lon0, lon1 = GRID_BOX
    return (lat >= lat0) & (lat < lat1) & (lon >= lon0) & (lon < lon1)


def cell_rc(lat, lon):
    """Grid row and column of points inside the box. Row 0 is the north edge."""
    lat0, lat1, lon0, lon1 = GRID_BOX
    r = ((lat1 - np.asarray(lat)) / (lat1 - lat0) * GRID_N).astype(int).clip(0, GRID_N - 1)
    c = ((np.asarray(lon) - lon0) / (lon1 - lon0) * GRID_N).astype(int).clip(0, GRID_N - 1)
    return r, c


def to_grid(df, day):
    """Count distinct aircraft per (5-min bin, row, col). Row 0 is the north edge. Points outside the box or day are dropped."""
    start = day_start(day)
    df = df[in_box(df.lat, df.lon) & (df.ts >= start) & (df.ts < start + pd.Timedelta(1, unit="D"))]
    t = ((df.ts - start) // pd.Timedelta(BIN_MIN, unit="min")).to_numpy()
    r, c = cell_rc(df.lat, df.lon)
    cells = pd.DataFrame({"t": t, "r": r, "c": c, "icao": df.icao.to_numpy()}).drop_duplicates()
    g = np.zeros((N_BINS, GRID_N, GRID_N), dtype=np.uint8)
    np.add.at(g, (cells.t, cells.r, cells.c), 1)
    return g


def load_grids(split):
    """{day: grid} for a split. Test days go through the config guard."""
    return {d: np.load(GRID_DIR / f"{d}.npy") for d in config.days(split)}


def longest_empty_run_min(g, first_bin, last_bin):
    """Longest run of 5-min bins with no aircraft anywhere, between two bins, in minutes."""
    best = run = 0
    for empty in g[first_bin:last_bin].sum(axis=(1, 2)) == 0:
        run = run + 1 if empty else 0
        best = max(best, run)
    return best * BIN_MIN


def main():
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    split_of = {d: s for s, ds in config.SPLIT.items() for d in ds}
    rows = []
    for day in config.DAYS:
        try:
            df = local_day_points(day)
        except FileNotFoundError as e:
            rows.append({"day": str(day), "split": split_of[day], "missing": Path(e.filename).name})
            continue
        veh = is_vehicle(df)
        roll = ~veh & is_runway_roll(df)
        air = df[~veh & ~roll]
        g = to_grid(air, day)
        np.save(GRID_DIR / f"{day}.npy", g)
        busy = g.sum(axis=(1, 2))
        by_hour = air.groupby(((air.ts - day_start(day)) // pd.Timedelta(1, unit="h"))).icao.nunique()
        rows.append({
            "day": str(day), "split": split_of[day],
            "aircraft": int(air.icao.nunique()),
            "points": len(air),
            "vehicles_dropped": int(df[veh].icao.nunique()),
            "vehicle_points_dropped": int(veh.sum()),
            "runway_roll_points_dropped": int(roll.sum()),
            "share_points_no_ground_speed": round(float(air.gs.isna().mean()), 4),
            "grid_aircraft_bins_mean": round(float(busy.mean()), 1),
            "fewest_aircraft_in_an_hour_7am_11pm": int(by_hour.reindex(range(3, 19), fill_value=0).min()),
            # 07:00 to 23:00 local is bins 36 to 228
            "longest_empty_min_7am_11pm": longest_empty_run_min(g, 36, 228),
            "longest_empty_min_all_day": longest_empty_run_min(g, 0, N_BINS),
        })
        print(rows[-1], flush=True)

    ok = [r for r in rows if "missing" not in r]
    med_air = float(np.median([r["aircraft"] for r in ok]))
    med_pts = float(np.median([r["points"] for r in ok]))
    for r in ok:
        flags = []
        if r["aircraft"] < 0.7 * med_air or r["points"] < 0.6 * med_pts:
            flags.append("thin")
        if r["longest_empty_min_7am_11pm"] >= 30:
            flags.append("gap")
        r["flags"] = flags
    summary = {
        "grid": {"box_lat_lat_lon_lon": GRID_BOX, "cells": GRID_N, "bin_min": BIN_MIN,
                 "day": f"{DAY_START_UTC_HOUR:02d}:00 UTC to {DAY_START_UTC_HOUR:02d}:00 UTC (4 am Toronto)"},
        "filters": {"vehicles": "non-transponder ADS-B, no aircraft type, or type SERV",
                    "runway_rolls": f"aircraft points with ground speed over {MAX_TAXI_GS_KT} knots, points with no ground speed kept"},
        "flag_rules": {"thin": "aircraft under 70% or points under 60% of the median day",
                       "gap": "30+ minutes with no aircraft in the grid between 7 am and 11 pm local"},
        "median_aircraft": med_air, "median_points": med_pts,
        "days": rows,
    }
    summary["share_points_no_ground_speed_all_days"] = round(
        sum(r["share_points_no_ground_speed"] * r["points"] for r in ok) / sum(r["points"] for r in ok), 4)
    SUMMARY.parent.mkdir(exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "days"}, indent=2))
    print("flagged:", [(r["day"], r.get("flags") or r.get("missing")) for r in rows if r.get("flags") or "missing" in r])


if __name__ == "__main__":
    main()
