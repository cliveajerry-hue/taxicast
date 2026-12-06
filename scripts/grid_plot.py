"""Phase 2 sanity plot: 4 grid frames from the busiest daytime 20 minutes of a train day, over OSM taxiways.

Usage: python -m scripts.grid_plot [YYYY-MM-DD]   (default: first train day)
Writes results/phase2_grid_frames.png
"""
import sys
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts import config
from scripts.config import BIN_MIN, GRID_BOX, GRID_N
from scripts.grids import GRID_DIR, day_start
from scripts.phase0_report import osm
from scripts.scoring import DAY_BINS

CREDIT = "Contains data from adsb.lol, available under ODbL 1.0. Map data © OpenStreetMap contributors (ODbL)"


def main(day):
    assert day in config.SPLIT["train"], "sanity plot uses a train day only"
    g = np.load(GRID_DIR / f"{day}.npy")
    busy = g.sum(axis=(1, 2)).astype(float)
    window = np.convolve(busy, np.ones(4), "valid")  # 4 bins = 20 minutes
    first = DAY_BINS.start + int(np.argmax(window[DAY_BINS.start:DAY_BINS.stop - 3]))
    lat0, lat1, lon0, lon1 = GRID_BOX
    ways = [e for e in osm() if e["type"] == "way" and e["tags"]["aeroway"] in ("runway", "taxiway", "taxilane")]
    lons, lats = np.linspace(lon0, lon1, GRID_N + 1), np.linspace(lat1, lat0, GRID_N + 1)  # row 0 is north

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    vmax = int(g[first:first + 4].max())
    for ax, b in zip(axes.flat, range(first, first + 4)):
        m = np.ma.masked_equal(g[b], 0)
        im = ax.pcolormesh(lons, lats, m, cmap="viridis", vmin=1, vmax=vmax, alpha=0.75, zorder=1)
        for w in ways:
            lw = 2.5 if w["tags"]["aeroway"] == "runway" else 0.7
            ax.plot([p["lon"] for p in w["geometry"]], [p["lat"] for p in w["geometry"]], color="#d62728", lw=lw,
                    alpha=0.6, zorder=2)
        t = (day_start(day) + pd.Timedelta(int(b) * BIN_MIN, unit="min")).tz_convert("America/Toronto")
        ax.set_title(f"{t:%H:%M}-{t + pd.Timedelta(BIN_MIN, unit='min'):%H:%M} local: {int(g[b].sum())} aircraft-cells",
                     fontsize=10)
        ax.set_xlim(lon0, lon1)
        ax.set_ylim(lat0, lat1)
        ax.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)))
    fig.colorbar(im, ax=axes, shrink=0.6, label="distinct aircraft in cell (empty cells blank)")
    fig.suptitle(f"YYZ {GRID_N}x{GRID_N} grid, {day}, busiest daytime 20 minutes, OSM runways and taxiways in red\n"
                 + CREDIT, fontsize=10)
    out = "results/phase2_grid_frames.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(out, "bins", first, "to", first + 3)


if __name__ == "__main__":
    main(date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else config.SPLIT["train"][0])
