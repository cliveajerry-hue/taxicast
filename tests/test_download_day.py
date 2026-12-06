import gzip
import io
import json
import tarfile

from scripts.download_day import extract


def make_tar(trace):
    buf = io.BytesIO()
    data = gzip.compress(json.dumps(trace, separators=(",", ":")).encode())  # no spaces, like the real files
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo("./traces/aa/trace_full_abc123.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


def test_keeps_only_yyz_ground_points():
    obj = {"flight": "ACA123  "}
    trace = {"icao": "abc123", "r": "C-FABC", "t": "A320", "timestamp": 1000.0, "trace": [
        [0, 43.68, -79.62, 3000, 200, 90, 0, 0, obj, "adsb_icao"],       # airborne at YYZ
        [10, 43.68, -79.62, "ground", 15, 90, 0, 0, None, "adsb_icao"],  # keep
        [20, 43.90, -79.62, "ground", 15, 90, 0, 0, None, "adsb_icao"],  # ground, outside box
    ]}
    df, n = extract(make_tar(trace))
    assert n == 1 and len(df) == 1
    row = df.iloc[0]
    assert row.callsign == "ACA123" and row.ts.timestamp() == 1010.0
