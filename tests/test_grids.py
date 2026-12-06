from datetime import date

import pandas as pd
import pytest

from scripts import config
from scripts.config import GRID_BOX
from scripts.grids import is_runway_roll, is_vehicle, local_day_points, to_grid

DAY = date(2026, 11, 10)
LAT0, LAT1, LON0, LON1 = GRID_BOX


def pts(rows):
    """rows of (icao, utc time, lat, lon); a normal aircraft otherwise."""
    df = pd.DataFrame(rows, columns=["icao", "ts", "lat", "lon"])
    df["ts"] = pd.to_datetime(df.ts, utc=True)
    df["type"], df["source"] = "A320", "adsb_icao"
    return df


def test_day_boundary_is_09_utc_and_joins_two_files(tmp_path):
    mid = (43.68, -79.63)
    pts([("a", "2026-11-10 08:59:59", *mid),   # 3:59 am local, belongs to Nov 9
         ("b", "2026-11-10 09:00:00", *mid),   # 4:00 am local, first moment of Nov 10
         ("dup", "2026-11-10 23:59:59", *mid)]).to_parquet(tmp_path / "2026-11-10.parquet")
    pts([("dup", "2026-11-10 23:59:59", *mid),  # same point in both UTC files
         ("c", "2026-11-11 08:59:59", *mid),   # last moment of Nov 10 local
         ("d", "2026-11-11 09:00:00", *mid)]).to_parquet(tmp_path / "2026-11-11.parquet")
    df = local_day_points(DAY, tmp_path)
    assert sorted(df.icao) == ["b", "c", "dup"]


def test_vehicle_filter():
    df = pd.DataFrame({"source": ["adsb_icao", "adsb_icao_nt", "adsb_icao", "adsb_icao", "mlat"],
                       "type": ["B38M", "B38M", None, "SERV", "A320"]})
    assert is_vehicle(df).tolist() == [False, True, True, True, True]


def test_runway_roll_filter_keeps_taxi_speed_and_missing_speed():
    df = pd.DataFrame({"gs": [0, 15, 40, 40.5, 140, None]})
    assert is_runway_roll(df).tolist() == [False, False, False, True, True, False]


def test_grid_counts_distinct_aircraft_per_cell_and_bin():
    nw = (LAT1 - 1e-6, LON0 + 1e-6)    # top left cell
    se = (LAT0 + 1e-6, LON1 - 1e-6)    # bottom right cell
    g = to_grid(pts([
        ("a", "2026-11-10 09:00:00", *nw),
        ("a", "2026-11-10 09:04:00", *nw),   # same aircraft, same cell and bin: counts once
        ("b", "2026-11-10 09:01:00", *nw),   # second aircraft: 2
        ("a", "2026-11-10 09:07:00", *se),   # next 5-min bin
        ("x", "2026-11-10 09:00:00", LAT1, LON0),  # on the north edge: outside the half-open box
        ("y", "2026-11-10 09:00:00", 43.60, -79.63),  # outside the box
        ("z", "2026-11-10 08:59:00", *nw),   # before the day starts
    ]), DAY)
    assert g.shape == (288, 64, 64)
    assert g[0, 0, 0] == 2 and g[1, 63, 63] == 1 and g.sum() == 3


def test_split_is_21_5_5_in_time_order():
    s = config.SPLIT
    assert [len(s[k]) for k in ("train", "val", "test")] == [21, 5, 5]
    assert s["train"] + s["val"] + s["test"] == sorted(config.DAYS)
    assert s["train"][-1] < s["val"][0] and s["val"][-1] < s["test"][0]
    assert s["test"][-1] == date(2026, 12, 4)


def test_test_days_are_locked(monkeypatch):
    monkeypatch.delenv("TAXICAST_FINAL_RUN", raising=False)
    with pytest.raises(PermissionError):
        config.days("test")
    assert config.days("val") == config.SPLIT["val"]
    monkeypatch.setenv("TAXICAST_FINAL_RUN", "1")
    assert config.days("test") == config.SPLIT["test"]
