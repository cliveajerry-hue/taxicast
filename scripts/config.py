"""Fixed Phase 1 settings: grid, time bins, local day boundary and the train/val/test split.

The test days are locked. Only the final frozen run (Phase 5) may load them, by setting
the environment variable TAXICAST_FINAL_RUN=1.
"""
import os
from datetime import date, timedelta

# Active ground area at Pearson (lat_min, lat_max, lon_min, lon_max)
GRID_BOX = (43.657, 43.696, -79.667, -79.596)
GRID_N = 64
BIN_MIN = 5
# Faster than this on the ground is a takeoff or landing roll, not taxiing
MAX_TAXI_GS_KT = 40
# A local day runs 4 am to 4 am Toronto time. After DST ended on Nov 1 that is 09:00 UTC every day.
DAY_START_UTC_HOUR = 9

# 31 local days, Nov 4 to Dec 4 2026, in time order
DAYS = [date(2026, 11, 4) + timedelta(days=i) for i in range(31)]
SPLIT = {"train": DAYS[:21], "val": DAYS[21:26], "test": DAYS[26:]}


def days(split):
    """Local days in a split. Refuses the test days unless this is the final run."""
    if split == "test" and os.environ.get("TAXICAST_FINAL_RUN") != "1":
        raise PermissionError("Test days are locked until the final frozen run (set TAXICAST_FINAL_RUN=1).")
    return SPLIT[split]
