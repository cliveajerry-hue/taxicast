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

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]  # picked on validation days by daytime RMSE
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


def normal_equations(train, active):
    """X'X and X'y for the ridge (intercept last), summed day by day so no day needs all rows at once."""
    d = HIST * len(OFFSETS) + 1
    xtx, xty = np.zeros((d, d)), np.zeros(d)
    for g in train.values():
        ts = sample_targets(g)
        x = np.hstack([ridge_features(g, ts, active), np.ones((len(ts) * active.sum(), 1), np.float32)]).astype(float)
        y = g[ts][:, active].reshape(-1).astype(float)
        xtx += x.T @ x
        xty += x.T @ y
    return xtx, xty


def solve_ridge(xtx, xty, alpha):
    """Closed-form ridge. The intercept is not penalised."""
    pen = alpha * np.eye(len(xtx))
    pen[-1, -1] = 0
    return np.linalg.solve(xtx + pen, xty)


def ridge_model(w):
    def ridge(g, ts, act):
        out = np.zeros((len(ts),) + g.shape[1:])
        out[:, act] = (ridge_features(g, ts, act) @ w[:-1] + w[-1]).reshape(len(ts), -1)
        return out.clip(0)  # counts cannot be negative
    return ridge


def table(results):
    """Markdown rows: main metrics first (RMSE, daytime top 10 hit rate), MAE as secondary columns."""
    lines = ["| Model | RMSE all hours | RMSE daytime | Top 10 hit rate (day) | MAE all hours | MAE daytime | MAE busy cells (day) |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        a, d = r["all_hours"], r["daytime"]
        lines.append(f"| {name} | {a['rmse']:.4f} | {d['rmse']:.4f} | {d['top10_hit_rate']:.3f} | "
                     f"{a['mae']:.4f} | {d['mae']:.4f} | {d['mae_busy_cells']:.3f} |")
    return lines


def main():
    train, val = load_grids("train"), load_grids("val")
    active = active_cells(train.values())
    tod = time_of_day_mean(train)
    xtx, xty = normal_equations(train, active)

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
    run = lambda f: score(np.concatenate([f(g, ts, active) for g, ts in zip(val.values(), ts_all)]), true, tbins, active)

    sweep = {a: run(ridge_model(solve_ridge(xtx, xty, a))) for a in RIDGE_ALPHAS}
    alpha = min(RIDGE_ALPHAS, key=lambda a: sweep[a]["daytime"]["rmse"])
    w = solve_ridge(xtx, xty, alpha)
    results = {name: run(f) for name, f in {"all_zeros": zeros, "persistence": persistence,
                                            "time_of_day_mean": lambda g, ts, _: tod[ts]}.items()}
    results["ridge"] = sweep[alpha]

    out = {
        "split": "val", "days": [str(d) for d in val],
        "setup": {"input_bins": HIST, "lead_bins": LEAD, "bin_min": 5, "top_k": 10,
                  "daytime_bins": [DAY_BINS.start, DAY_BINS.stop], "active_cells": int(active.sum()),
                  "ridge_alpha": alpha, "ridge_features": "own cell and 8 neighbours x 6 input maps, plus intercept"},
        "masking": masking,
        "ridge_weights_own_cell_by_input_oldest_first": [round(float(w[k * 9 + 4]), 4) for k in range(HIST)],
        "ridge_intercept": round(float(w[-1]), 5),
        "ridge_alpha_sweep_daytime_rmse": {str(a): sweep[a]["daytime"]["rmse"] for a in RIDGE_ALPHAS},
        "results": results,
    }
    Path("results/phase2_val.json").write_text(json.dumps(out, indent=2))

    lines = ["# Phase 2: baselines on validation days", "",
             f"Validation days {out['days'][0]} to {out['days'][-1]}. Input 30 minutes, forecast 10 minutes ahead. "
             f"Errors are per cell on the {int(active.sum())} cells ever active in the train days. "
             f"Ridge alpha {alpha:g}, picked from {RIDGE_ALPHAS} by daytime RMSE on these days.", ""]
    lines += table(results)
    lines += ["", "Samples dropped by the outage rule: "
              + ", ".join(f"{k} {v['samples_dropped']} of {v['samples_possible']}" for k, v in masking.items())
              + ". Test days are not loaded in Phase 2.", ""]
    Path("results/phase2_val.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
