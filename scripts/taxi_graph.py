"""Phase 4 step B: the taxiway graph from the cached OSM data, with the grid cells each edge passes through.

Taxiways, taxilanes and runways become one networkx graph, joined at shared OSM nodes. Long OSM segments are
split into pieces of at most 25 m, so a point on a runway can snap to a node close to it.
Each edge knows how many metres of it lie in each grid cell, so congestion along it is a weighted sum.
Usage: python -m scripts.taxi_graph
Writes results/phase4_graph.json (connectivity) and results/phase4_graph.png (sanity plot).
"""
import json
from itertools import count
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from scripts.config import GRID_BOX, GRID_N
from scripts.grid_plot import CREDIT
from scripts.grids import cell_rc, in_box, load_grids
from scripts.phase0_report import osm, to_m
from scripts.scoring import active_cells

KINDS = ("taxiway", "taxilane", "runway")
TAXI = ("taxiway", "taxilane")
SEG_M = 25      # longest edge after splitting
SAMPLE_M = 1    # step used to measure how much of an edge lies in each cell


def edge_cells(lat_a, lon_a, lat_b, lon_b, length):
    """(flat cell indices, metres in each cell) for a straight edge. Parts outside the grid box are left out."""
    k = max(1, int(np.ceil(length / SAMPLE_M)))
    f = (np.arange(k) + 0.5) / k
    lat, lon = lat_a + f * (lat_b - lat_a), lon_a + f * (lon_b - lon_a)
    inside = in_box(lat, lon)
    r, c = cell_rc(lat[inside], lon[inside])
    cells, n = np.unique(r * GRID_N + c, return_counts=True)
    return cells, n * length / k


def build_graph(elements):
    """Undirected graph. Nodes: OSM node ids (negative ids for split points) with lat, lon, x, y in metres.
    Edges: length (m), kind (taxiway, taxilane or runway), ref, cells and cell_m."""
    G = nx.Graph()
    new_id = count(-1, -1)
    for w in elements:
        kind = w.get("tags", {}).get("aeroway")
        if w["type"] != "way" or kind not in KINDS:
            continue
        lat = np.array([p["lat"] for p in w["geometry"]])
        lon = np.array([p["lon"] for p in w["geometry"]])
        for i in range(len(lat) - 1):
            x, y = to_m(lat[i:i + 2], lon[i:i + 2])
            seg = float(np.hypot(x[1] - x[0], y[1] - y[0]))
            n = max(1, int(np.ceil(seg / SEG_M)))
            ids = [w["nodes"][i]] + [next(new_id) for _ in range(n - 1)] + [w["nodes"][i + 1]]
            f = np.linspace(0, 1, n + 1)
            plat, plon = lat[i] + f * (lat[i + 1] - lat[i]), lon[i] + f * (lon[i + 1] - lon[i])
            px, py = to_m(plat, plon)
            for j in range(n + 1):
                G.add_node(ids[j], lat=float(plat[j]), lon=float(plon[j]), x=float(px[j]), y=float(py[j]))
            for j in range(n):
                cells, cell_m = edge_cells(plat[j], plon[j], plat[j + 1], plon[j + 1], seg / n)
                G.add_edge(ids[j], ids[j + 1], length=seg / n, kind=kind, ref=w["tags"].get("ref"),
                           cells=cells, cell_m=cell_m)
    return G


def connectivity(G):
    """Share of nodes and of edge length in the largest connected piece, plus the sizes of the other pieces."""
    total = G.size(weight="length")
    parts = sorted(nx.connected_components(G), key=lambda c: -G.subgraph(c).size(weight="length"))
    lengths = [G.subgraph(c).size(weight="length") for c in parts]
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "length_km": round(total / 1000, 2),
            "pieces": len(parts),
            "largest_share_of_nodes": round(len(parts[0]) / G.number_of_nodes(), 4),
            "largest_share_of_length": round(lengths[0] / total, 4),
            "other_pieces_length_m": [round(v) for v in lengths[1:]]}


def main():
    els = osm()
    G = build_graph(els)
    taxi = G.edge_subgraph([(u, v) for u, v, k in G.edges(data="kind") if k in TAXI])
    stats = {"seg_m": SEG_M, "kinds": KINDS,
             "km_by_kind": {k: round(sum(d["length"] for *_, d in G.edges(data=True) if d["kind"] == k) / 1000, 2)
                            for k in KINDS},
             "all_ways": connectivity(G), "taxiways_and_taxilanes_only": connectivity(nx.Graph(taxi))}
    Path("results/phase4_graph.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    main_part = max(nx.connected_components(G), key=len)
    lat0, lat1, lon0, lon1 = GRID_BOX
    active = active_cells(load_grids("train").values())
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.pcolormesh(np.linspace(lon0, lon1, GRID_N + 1), np.linspace(lat1, lat0, GRID_N + 1),
                  np.ma.masked_equal(active.astype(int), 0), cmap="Greys", vmin=0, vmax=3, zorder=0)
    for v in np.linspace(lon0, lon1, GRID_N + 1):
        ax.axvline(v, color="0.85", lw=0.3, zorder=0)
    for v in np.linspace(lat0, lat1, GRID_N + 1):
        ax.axhline(v, color="0.85", lw=0.3, zorder=0)
    style = {"runway": ("#1f77b4", 2.0), "taxiway": ("#2ca02c", 0.9), "taxilane": ("#ff7f0e", 0.9)}
    for u, v, k in G.edges(data="kind"):
        color, lw = style[k] if u in main_part else ("#d62728", 2.5)
        ax.plot([G.nodes[u]["lon"], G.nodes[v]["lon"]], [G.nodes[u]["lat"], G.nodes[v]["lat"]], color=color, lw=lw)
    gates = [e for e in els if e["type"] == "node"]
    ax.scatter([g["lon"] for g in gates], [g["lat"] for g in gates], s=6, color="k", zorder=3)
    ax.plot([], [], color="#1f77b4", label="runway")
    ax.plot([], [], color="#2ca02c", label="taxiway")
    ax.plot([], [], color="#ff7f0e", label="taxilane")
    ax.plot([], [], color="#d62728", lw=2.5, label="not joined to the main graph")
    ax.scatter([], [], s=6, color="k", label="OSM gate or stand")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_xlim(lon0 - 0.004, lon1 + 0.004)
    ax.set_ylim(lat0 - 0.003, lat1 + 0.003)
    ax.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)))
    c = stats["all_ways"]
    ax.set_title(f"YYZ taxi graph over the {GRID_N}x{GRID_N} grid (grey: cells ever active in train days). "
                 f"Largest piece: {c['largest_share_of_length']:.1%} of {c['length_km']} km\n" + CREDIT, fontsize=9)
    fig.savefig("results/phase4_graph.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
