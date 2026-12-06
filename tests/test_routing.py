from datetime import date

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from scripts.grids import to_grid
from scripts.phase0_report import M_PER_DEG_LAT, M_PER_DEG_LON, to_m
from scripts.routing import Net, find_arrivals, main, traffic_without
from scripts.taxi_graph import build_graph

DAY = date(2026, 11, 25)
LAT, LON = 43.67, -79.63     # inside the grid box


def at(east_m, north_m):
    return LAT + north_m / M_PER_DEG_LAT, LON + east_m / M_PER_DEG_LON


def way(nodes, coords, kind="taxiway", ref=None):
    """A fake OSM way. coords are (east, north) metres from (LAT, LON)."""
    return {"type": "way", "nodes": nodes, "tags": {"aeroway": kind, "ref": ref},
            "geometry": [dict(zip(("lat", "lon"), at(*c))) for c in coords]}


def test_graph_splits_long_segments_and_joins_ways_at_shared_nodes():
    G = build_graph([way([1, 2], [(0, 0), (0, 60)]),
                     way([2, 3], [(0, 60), (10, 60)], kind="taxilane"),
                     way([4, 5], [(500, 0), (500, 10)], kind="apron")])   # not a taxi way: left out
    assert G.number_of_edges() == 4 and {1, 2, 3} <= set(G) and 4 not in G
    assert sorted(round(d, 6) for *_, d in G.edges(data="length")) == [10, 20, 20, 20]
    assert nx.number_connected_components(G) == 1
    for *_, d in G.edges(data=True):   # every metre is in exactly one cell
        assert d["cell_m"].sum() == pytest.approx(d["length"])


def test_edge_cost_is_length_times_one_plus_weight_times_congestion():
    net = Net(build_graph([way([1, 2], [(0, 0), (0, 60)])]))
    m = np.zeros((64, 64))
    assert np.allclose(net.costs(m, 5), net.L)
    m[:] = 2   # 2 aircraft in every cell
    assert np.allclose(net.costs(m, 0.5), net.L * (1 + 0.5 * 2))


def test_route_avoids_congestion_only_when_weighted():
    # direct A-B (200 m) or a detour A-C-D-B (1000 m)
    net = Net(build_graph([way([1, 2], [(0, 0), (0, 200)]),
                           way([1, 3, 4, 2], [(0, 0), (400, 0), (400, 200), (0, 200)])]))
    G = net.G
    direct = {c for u, v, d in G.edges(data=True) if G.nodes[u]["x"] == G.nodes[v]["x"] == G.nodes[1]["x"]
              for c in d["cells"]}
    detour = {c for u, v, d in G.edges(data=True) if not G.nodes[u]["x"] == G.nodes[v]["x"] == G.nodes[1]["x"]
              for c in d["cells"]}
    m = np.zeros(64 * 64)
    m[list(direct - detour)] = 100
    a = {"source": 1, "target": 2, "ref": None, "fx": 0, "fy": 1}
    assert 3 not in net.route(a, net.costs(m, 0))
    assert 3 in net.route(a, net.costs(m, 1))


def test_runway_is_used_only_forward_from_the_exit():
    # runway west-east with a taxiway exit at each end, both lead to stand node 9
    net = Net(build_graph([way([1, 2, 3], [(-100, 0), (0, 0), (300, 0)], kind="runway", ref="06/24"),
                           way([1, 7, 9], [(-100, 0), (-100, 100), (0, 200)]),
                           way([3, 8, 9], [(300, 0), (300, 100), (0, 200)])]))
    a = {"source": ("r", 2), "target": 9, "ref": "06/24", "fx": 1.0, "fy": 0.0}   # rolling east
    path = net.route(a, net.L)
    assert 8 in path and 7 not in path   # the west exit is closer, but behind the aircraft
    a["fx"] = -1.0
    assert 7 in net.route(a, net.L)


def trace(icao, start, rows):
    """rows of (seconds after start, east m, north m, ground speed)."""
    t0 = pd.Timestamp(start, tz="UTC")
    return [(icao, t0 + pd.Timedelta(s, unit="s"), *at(e, n), gs) for s, e, n, gs in rows]


def test_arrival_detection_on_fake_traces():
    rows = (trace("arr", "2026-11-25 15:00", [(0, -600, 0, 120), (5, -400, 0, 90), (10, -250, 0, 55),
                                             (15, -150, 0, 35), (60, 0, 100, 18), (120, 200, 400, 0)])
            + trace("dep", "2026-11-25 15:00", [(0, 200, 400, 0), (60, 0, 100, 15), (120, 0, 0, 140)])
            + trace("far", "2026-11-25 16:00", [(0, -600, 0, 130), (10, -150, 0, 30), (60, 900, 900, 0)])
            + trace("arr", "2026-11-25 18:00", [(0, -600, 0, 100), (30, -200, 0, 60)]))   # new visit, never slows
    pts = pd.DataFrame(rows, columns=["icao", "ts", "lat", "lon", "gs"]).sample(frac=1, random_state=0)
    runway_xy = np.column_stack(to_m(*np.array([at(e, 0) for e in range(-700, 1, 25)]).T))
    gate_xy = np.column_stack(to_m(*np.array([at(220, 420)]).T))
    found = {(a["icao"], a["drop"]): a for a in find_arrivals(pts, runway_xy, gate_xy)}
    assert set(found) == {("arr", None), ("far", "end_not_near_gate"), ("arr", "never_slowed")}
    a = found[("arr", None)]
    assert a["exit_ts"] == pd.Timestamp("2026-11-25 15:00:15", tz="UTC")   # first point under 40 knots
    assert (a["end_lat"], a["end_lon"]) == pytest.approx(at(200, 400))


def test_own_aircraft_is_removed_from_real_traffic():
    p = lambda icao, mins, e, n: (icao, pd.Timestamp("2026-11-25 12:00", tz="UTC") + pd.Timedelta(mins, unit="min"), *at(e, n))
    df = pd.DataFrame([p("own", 0, 0, 0), p("own", 1, 300, 0), p("b", 2, 0, 0), p("c", 3, 0, 0)],
                      columns=["icao", "ts", "lat", "lon"])
    g = to_grid(df, DAY)
    t = int(np.flatnonzero(g.sum(axis=(1, 2)))[0])
    m = traffic_without(g, df[df.icao == "own"], DAY, t)
    assert (m == to_grid(df[df.icao != "own"], DAY)[t]).all() and m.sum() == 2


def test_routing_cannot_load_test_days(monkeypatch):
    monkeypatch.delenv("TAXICAST_FINAL_RUN", raising=False)
    with pytest.raises(PermissionError):
        main("test")
