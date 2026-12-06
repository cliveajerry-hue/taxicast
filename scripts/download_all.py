"""Download every UTC day the Phase 1 local days need. Safe to stop and restart.

Skips days already saved, retries network errors, and appends each day's stats to
data/download_log.jsonl.
Usage: python -m scripts.download_all
"""
import json
import time
import traceback
from datetime import timedelta

from scripts.config import DAYS
from scripts.download_day import OUT_DIR, download, releases

LOG = OUT_DIR.parent / "download_log.jsonl"
TRIES = 5


def log(rec):
    print(json.dumps(rec), flush=True)
    with LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    # local day D needs UTC days D and D+1
    utc_days = [DAYS[0] + timedelta(days=i) for i in range(len(DAYS) + 1)]
    todo = [d.strftime("%Y.%m.%d") for d in utc_days if not (OUT_DIR / f"{d}.parquet").exists()]
    print(f"{len(todo)} of {len(utc_days)} UTC days to download", flush=True)
    rels = None
    for date in todo:
        for attempt in range(1, TRIES + 1):
            try:
                rels = rels or releases()
                log(download(date, rels))
                break
            except LookupError as e:  # no release: retrying will not help
                log({"date": date, "error": str(e)})
                break
            except Exception as e:
                log({"date": date, "attempt": attempt, "error": repr(e), "trace": traceback.format_exc(limit=2)})
                if attempt < TRIES:
                    time.sleep(60 * 2 ** attempt)  # 2, 4, 8, 16 min: rides out short outages and API limits
    missing = [d for d in utc_days if not (OUT_DIR / f"{d}.parquet").exists()]
    print(f"done, missing UTC days: {[str(d) for d in missing]}", flush=True)


if __name__ == "__main__":
    main()
