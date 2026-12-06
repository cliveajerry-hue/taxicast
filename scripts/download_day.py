"""Stream one day of adsb.lol history and keep only aircraft on the ground at YYZ.

The tar parts are read straight from GitHub and never written to disk.
Usage: python -m scripts.download_day 2026.12.05
Output: data/ground/<date>.parquet
"""
import gzip
import json
import sys
import tarfile
import time
from pathlib import Path

import pandas as pd
import requests

REPO = "adsblol/globe_history_2026"
# Box around Pearson's airfield (lat_min, lat_max, lon_min, lon_max)
YYZ_BOX = (43.645, 43.705, -79.670, -79.580)
OUT_DIR = Path("data/ground")


class ChainedStream:
    """File-like object that reads several HTTP responses back to back."""

    def __init__(self, urls):
        self.urls = list(urls)
        self.resp = None
        self.bytes_read = 0

    def read(self, n=-1):
        while True:
            if self.resp is None:
                if not self.urls:
                    return b""
                self.resp = requests.get(self.urls.pop(0), stream=True, timeout=60)
                self.resp.raise_for_status()
            buf = self.resp.raw.read(n if n and n > 0 else 1 << 20)
            if buf:
                self.bytes_read += len(buf)
                return buf
            self.resp.close()
            self.resp = None


def ground_points(raw_gz):
    """Return YYZ ground points from one gzipped trace file."""
    raw = gzip.decompress(raw_gz)
    # Cheap text check first, so most aircraft skip the JSON parse.
    if b'"ground"' not in raw or not (b",43.6" in raw or b",43.70" in raw):
        return []
    d = json.loads(raw)
    lat0, lat1, lon0, lon1 = YYZ_BOX
    rows, callsign = [], None
    for p in d["trace"]:
        if isinstance(p[8], dict) and p[8].get("flight"):
            callsign = p[8]["flight"].strip()
        if p[3] != "ground" or p[1] is None:
            continue
        if lat0 <= p[1] <= lat1 and lon0 <= p[2] <= lon1:
            rows.append((d["icao"], d.get("r"), d.get("t"), callsign,
                         d["timestamp"] + p[0], p[1], p[2], p[4], p[5], p[9]))
    return rows


def extract(fileobj):
    rows, n_files = [], 0
    with tarfile.open(fileobj=fileobj, mode="r|") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".json") and "trace_full_" in m.name:
                n_files += 1
                rows += ground_points(tar.extractfile(m).read())
    df = pd.DataFrame(rows, columns=["icao", "reg", "type", "callsign", "ts", "lat",
                                     "lon", "gs", "track", "source"])
    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    return df, n_files


def part_urls(date):
    tag = f"v{date}-planes-readsb-prod-0"
    r = requests.get(f"https://api.github.com/repos/{REPO}/releases/tags/{tag}", timeout=30)
    r.raise_for_status()
    return sorted(a["browser_download_url"] for a in r.json()["assets"])


def main(date):
    urls = part_urls(date)
    stream = ChainedStream(urls)
    t0 = time.time()
    df, n_files = extract(stream)
    secs = time.time() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{date.replace('.', '-')}.parquet"
    df.to_parquet(out, index=False)
    print(json.dumps({"date": date, "parts": len(urls), "downloaded_gb": round(stream.bytes_read / 1e9, 2),
                      "minutes": round(secs / 60, 1), "aircraft_files": n_files,
                      "ground_points": len(df), "ground_aircraft": df["icao"].nunique(),
                      "parquet_mb": round(out.stat().st_size / 1e6, 2)}))


if __name__ == "__main__":
    main(sys.argv[1])
