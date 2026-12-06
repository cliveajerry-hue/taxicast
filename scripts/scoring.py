"""Shared forecast setup and scoring. Every model (baselines now, the CNN in Phase 3) is scored here.

Setup: input is the 6 maps t-7 .. t-2 (30 minutes), the target is map t (10 minutes after the last input).
Samples stay inside one local day, so the first target is bin 7.
Outage rule: a bin between 7 am and 11 pm local with no aircraft anywhere in the grid. Samples whose
input window or target touches an outage bin are dropped, for training and scoring alike.
"""
import numpy as np

HIST, LEAD = 6, 2
SPAN = HIST + LEAD          # bins from the first input to the target, target included
DAY_BINS = range(36, 228)   # 7 am to 11 pm local (day starts at 4 am, 12 bins per hour)
TOP_K = 10
TIE_SEED = 0


def outage_bins(g):
    """Bool per bin: daytime bin with an empty grid."""
    empty = g.reshape(len(g), -1).sum(axis=1) == 0
    out = np.zeros(len(g), bool)
    out[DAY_BINS.start:DAY_BINS.stop] = empty[DAY_BINS.start:DAY_BINS.stop]
    return out


def sample_targets(g):
    """Target bins t whose window t-7 .. t has no outage bin."""
    bad = np.convolve(outage_bins(g), np.ones(SPAN), "valid") > 0   # bad[i]: a window starting at i touches an outage
    return np.flatnonzero(~bad) + SPAN - 1


def inputs(g, ts):
    """(n, 6, H, W) input maps for target bins ts, oldest first."""
    return np.stack([g[t - SPAN + 1:t - LEAD + 1] for t in ts])


def active_cells(train_grids):
    """(H, W) bool: cells with at least one aircraft in any train day."""
    return np.any([g.any(axis=0) for g in train_grids], axis=0)


def _scope(pred, true):
    """pred, true: (n, A) values on active cells. Micro-averaged over all samples."""
    err = pred - true
    busy = true > 0
    # true hotspots: the 10 busiest cells, ties at the 10th value all count, empty cells never count
    k = min(TOP_K, true.shape[1])
    kth = -np.sort(-true, axis=1)[:, k - 1:k]
    n_true = np.minimum(TOP_K, busy.sum(axis=1))
    # predicted hotspots: the model's 10 highest cells, only if above 0. Ties broken by a fixed random
    # order (same for every model), so tied cells are not picked by cell index.
    tiebreak = np.random.default_rng(TIE_SEED).random(pred.shape)
    top = np.lexsort((tiebreak, -pred), axis=1)[:, :k]
    p_top, t_top = np.take_along_axis(pred, top, 1), np.take_along_axis(true, top, 1)
    hits = ((p_top > 0) & (t_top > 0) & (t_top >= kth)).sum()
    return {"rmse": float(np.sqrt((err ** 2).mean())),
            "mae": float(np.abs(err).mean()),
            "mae_busy_cells": float(np.abs(err[busy]).mean()),
            "top10_hit_rate": float(hits / n_true.sum()),
            "samples": len(true)}


def score(pred, true, tbins, active):
    """pred, true: (n, H, W). tbins: target bin of each sample. Returns metrics for all hours and daytime."""
    pred, true = pred[:, active].astype(float), true[:, active].astype(float)
    day = (tbins >= DAY_BINS.start) & (tbins < DAY_BINS.stop)
    return {"all_hours": _scope(pred, true), "daytime": _scope(pred[day], true[day])}
