"""Phase 2: score the baselines on the validation days. Test days are never loaded here.

Models: all zeros (sanity floor), persistence, time-of-day average, one shared ridge over all cells.
Usage: python -m scripts.baselines
Writes results/phase2_val.json and results/phase2_val.md
"""
import json
from pathlib import Path

import numpy as np

from scripts.grids import load_grids
from scripts.scoring import DAY_BINS, HIST, LEAD, SPAN, active_cells, inputs, outage_bins, sample_targets, score

RIDGE_ALPHA = 1.0
OFFSETS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]


def zeros(g, ts, _):
    return np.zeros((len(ts),) + g.shape[1:])


def persistence(g, ts, _):
    return g[ts - LEAD].astype(float)


def time_of_day_mean(train):
    """Mean map per bin over the train days, ignoring outage bins."""
    stack = np.stack(list(train.values())).astype(float)
    for i, g in enumerate(train.values()):
        stack[i, outage_bins(g)] = np.nan
    return np.nan_to_num(np.nanmean(stack, axis=0))


def ridge_features(g, ts, active):
    """(n * A, 54): each active cell's own and 8 neighbours' values in the 6 input maps. Off-grid neighbours are 0."""
    x = np.pad(inputs(g, ts).astype(np.float32), ((0, 0), (0, 0), (1, 1), (1, 1)))
    r, c = np.nonzero(active)
    cols = [x[:, k, r + 1 + dr, c + 1 + dc] for k in range(HIST) for dr, dc in OFFSETS]
    return np.stack(cols, axis=-1).reshape(-1, len(cols))


def fit_ridge(train, active):
    """Closed-form ridge with an unpenalised intercept, summing X'X day by day so no day needs all rows at once."""
    d = HIST * len(OFFSETS) + 1
    xtx, xty = np.zeros((d, d)), np.zeros(d)
    for g in train.values():
        ts = sample_targets(g)
        x = np.hstack([ridge_features(g, ts, active), np.ones((len(ts) * active.sum(), 1), np.float32)]).astype(float)
        y = g[ts][:, active].reshape(-1).astype(float)
        xtx += x.T @ x
        xty += x.T @ y
    pen = RIDGE_ALPHA * np.eye(d)
    pen[-1, -1] = 0
    return np.linalg.solve(xtx + pen, xty)


def main():
    train, val = load_grids("train"), load_grids("val")
    active = active_cells(train.values())
    tod = time_of_day_mean(train)
    w = fit_ridge(train, active)

    def ridge(g, ts, act):
        out = np.zeros((len(ts),) + g.shape[1:])
        out[:, act] = (ridge_features(g, ts, act) @ w[:-1] + w[-1]).reshape(len(ts), -1)
        return out.clip(0)  # counts cannot be negative

    models = {"all_zeros": zeros, "persistence": persistence,
              "time_of_day_mean": lambda g, ts, _: tod[ts], "ridge": ridge}

    masking = {}
    for name, grids in (("train", train), ("val", val)):
        kept = sum(len(sample_targets(g)) for g in grids.values())
        masking[name] = {"days": len(grids), "outage_bins": int(sum(outage_bins(g).sum() for g in grids.values())),
                         "samples_possible": len(grids) * (len(next(iter(grids.values()))) - SPAN + 1),
                         "samples_kept": kept}
        masking[name]["samples_dropped"] = masking[name]["samples_possible"] - kept

    ts_all = [sample_targets(g) for g in val.values()]
    true = np.concatenate([g[ts] for g, ts in zip(val.values(), ts_all)])
    tbins = np.concatenate(ts_all)
    results = {name: score(np.concatenate([f(g, ts, active) for g, ts in zip(val.values(), ts_all)]), true, tbins, active)
               for name, f in models.items()}

    out = {
        "split": "val", "days": [str(d) for d in val],
        "setup": {"input_bins": HIST, "lead_bins": LEAD, "bin_min": 5, "top_k": 10,
                  "daytime_bins": [DAY_BINS.start, DAY_BINS.stop], "active_cells": int(active.sum()),
                  "ridge_alpha": RIDGE_ALPHA, "ridge_features": "own cell and 8 neighbours x 6 input maps, plus intercept"},
        "masking": masking,
        "ridge_weights_own_cell_by_input_oldest_first": [round(float(w[k * 9 + 4]), 4) for k in range(HIST)],
        "ridge_intercept": round(float(w[-1]), 5),
        "results": results,
    }
    Path("results/phase2_val.json").write_text(json.dumps(out, indent=2))

    f = lambda v, d=4: "n/a" if v is None else f"{v:.{d}f}"
    lines = ["# Phase 2: baselines on validation days",
             "",
             f"Validation days {out['days'][0]} to {out['days'][-1]}. Input 30 minutes, forecast 10 minutes ahead. "
             f"MAE is per cell on the {int(active.sum())} cells ever active in the train days. "
             "Hotspots are the top 10 busiest cells.",
             "",
             "| Model | MAE all hours | MAE daytime | Hotspot precision (day) | Hotspot recall (day) |",
             "|---|---|---|---|---|"]
    for name, r in results.items():
        a, d = r["all_hours"], r["daytime"]
        lines.append(f"| {name} | {f(a['mae'])} | {f(d['mae'])} | {f(d['hot_precision'], 3)} | {f(d['hot_recall'], 3)} |")
    lines += ["", "Samples dropped by the outage rule: "
              + ", ".join(f"{k} {v['samples_dropped']} of {v['samples_possible']}" for k, v in masking.items())
              + ". Test days are not loaded in Phase 2.", ""]
    Path("results/phase2_val.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
