"""Phase 3: a small PyTorch U-Net that forecasts the map 10 minutes ahead. Test days are never loaded here.

Train on train days only (MSE on cells active in the train days), early stop on validation MSE, pick
settings by validation daytime RMSE, then run the chosen setup with 3 seeds. Scored with scripts/scoring.py.
Usage: python -m scripts.cnn
Writes results/phase3_val.json, results/phase3_val.md, results/phase3_config.json. Weights go to data/models/.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.baselines import table
from scripts.grids import load_grids
from scripts.scoring import HIST, LEAD, SPAN, active_cells, sample_targets, score

MODEL_DIR = Path("data/models")
TRAIN = {"lr": 1e-3, "batch": 32, "max_epochs": 40, "patience": 5}
CANDIDATES = {"w16_tod": {"width": 16, "tod": True}, "w16_no_tod": {"width": 16, "tod": False},
              "w32_tod": {"width": 32, "tod": True}}
SEEDS = [0, 1, 2]
OFFSETS = torch.arange(-SPAN + 1, -LEAD + 1)   # the 6 input bins, relative to the target bin


class Samples:
    """Grids of one split as one uint8 tensor, plus the (day, target bin) of every sample kept by the outage rule."""

    def __init__(self, grids):
        self.days = list(grids)
        self.g = torch.from_numpy(np.stack(list(grids.values())))
        pairs = [(i, t) for i, g in enumerate(grids.values()) for t in sample_targets(g)]
        self.day, self.t = (torch.tensor(v) for v in zip(*pairs))

    def __len__(self):
        return len(self.t)

    def batch(self, idx, tod):
        d, t = self.day[idx], self.t[idx]
        x = self.g[d[:, None], t[:, None] + OFFSETS].float()
        if tod:
            ang = (2 * np.pi * t.float() / self.g.shape[1])[:, None, None, None].expand(-1, 1, *x.shape[2:])
            x = torch.cat([x, torch.sin(ang), torch.cos(ang)], 1)
        return x, self.g[d, t].float()


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    """Three levels (64, 32, 16 cells) so the view is wide enough for 10 minutes of taxiing."""

    def __init__(self, cin, w):
        super().__init__()
        self.e1, self.e2, self.e3 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.d2, self.d1 = block(6 * w, 2 * w), block(3 * w, w)
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([F.interpolate(e3, scale_factor=2), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2), e1], 1))
        return self.out(d1)[:, 0]


@torch.no_grad()
def predict(model, data, tod):
    model.eval()
    out = [model(data.batch(i, tod)[0]) for i in torch.arange(len(data)).split(256)]
    return torch.cat(out).clamp(min=0).numpy()   # counts cannot be negative


def train(cfg, seed, train_data, val_data, active):
    """Adam on masked MSE. Keeps the weights of the epoch with the lowest validation MSE."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = UNet(HIST + 2 * cfg["tod"], cfg["width"])
    opt = torch.optim.Adam(model.parameters(), lr=TRAIN["lr"])
    mask = torch.from_numpy(active)
    best, best_epoch, history = float("inf"), 0, []
    for epoch in range(1, TRAIN["max_epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(train_data), generator=gen).split(TRAIN["batch"]):
            x, y = train_data.batch(idx, cfg["tod"])
            loss = ((model(x) - y)[:, mask] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_pred = predict(model, val_data, cfg["tod"])
        val_mse = float(((val_pred - val_data.g[val_data.day, val_data.t].numpy())[:, active] ** 2).mean())
        history.append(round(val_mse, 5))
        if val_mse < best:
            best, best_epoch, state = val_mse, epoch, {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= TRAIN["patience"]:
            break
    model.load_state_dict(state)
    return model, best_epoch, history


def evaluate(name, cfg, seed, train_data, val_data, active):
    t0 = time.time()
    model, epoch, history = train(cfg, seed, train_data, val_data, active)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / f"cnn_{name}_seed{seed}.pt")
    true = val_data.g[val_data.day, val_data.t].numpy()
    r = score(predict(model, val_data, cfg["tod"]), true, val_data.t.numpy(), active)
    run = {"config": name, "seed": seed, "best_epoch": epoch, "val_mse_by_epoch": history,
           "minutes": round((time.time() - t0) / 60, 1), "scores": r}
    print(name, seed, epoch, r["daytime"]["rmse"], r["daytime"]["top10_hit_rate"], run["minutes"], "min", flush=True)
    return run


def main():
    torch.use_deterministic_algorithms(True)
    train_grids, val_grids = load_grids("train"), load_grids("val")
    active = active_cells(train_grids.values())
    train_data, val_data = Samples(train_grids), Samples(val_grids)

    # 1. pick settings with seed 0, by validation daytime RMSE
    picks = {n: evaluate(n, c, SEEDS[0], train_data, val_data, active) for n, c in CANDIDATES.items()}
    chosen = min(picks, key=lambda n: picks[n]["scores"]["daytime"]["rmse"])
    # 2. the chosen setup with all 3 seeds (seed 0 already done)
    runs = [picks[chosen]] + [evaluate(chosen, CANDIDATES[chosen], s, train_data, val_data, active) for s in SEEDS[1:]]

    def stat(scope, metric):
        v = np.array([r["scores"][scope][metric] for r in runs])
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}

    metrics = ("rmse", "mae", "mae_busy_cells", "top10_hit_rate")
    cnn = {scope: {m: stat(scope, m) for m in metrics} for scope in ("all_hours", "daytime")}
    phase2 = json.loads(Path("results/phase2_val.json").read_text())
    assert phase2["setup"]["active_cells"] == int(active.sum()), "phase2_val.json is stale, rerun scripts.baselines"
    results = dict(phase2["results"])
    results[f"cnn (mean of {len(SEEDS)} seeds)"] = {s: {m: v["mean"] for m, v in cnn[s].items()} for s in cnn}

    config = {"model": "U-Net, 3 levels, 2 conv layers per block, ReLU, output clipped at 0",
              "inputs": "6 maps t-7 to t-2, plus sin and cos of time of day if tod",
              "chosen": chosen, **CANDIDATES[chosen], **TRAIN, "seeds": SEEDS,
              "best_epoch_per_seed": {r["seed"]: r["best_epoch"] for r in runs},
              "loss": "MSE on cells active in the train days", "early_stopping": "validation MSE, all hours",
              "selection": "lowest validation daytime RMSE with seed 0",
              "candidates": CANDIDATES, "torch": torch.__version__, "threads": torch.get_num_threads(),
              "weights": f"{MODEL_DIR}/cnn_<config>_seed<seed>.pt (not in git)"}
    Path("results/phase3_config.json").write_text(json.dumps(config, indent=2))
    out = {"split": "val", "days": [str(d) for d in val_data.days], "baselines_from": "results/phase2_val.json",
           "chosen": chosen, "results": results, "cnn_spread_over_seeds": cnn,
           "selection_runs_seed0": {n: {"best_epoch": r["best_epoch"], "daytime": r["scores"]["daytime"],
                                        "all_hours": r["scores"]["all_hours"]} for n, r in picks.items()},
           "seed_runs": runs}
    Path("results/phase3_val.json").write_text(json.dumps(out, indent=2))

    sp = lambda scope, m, d=4: f"{cnn[scope][m]['mean']:.{d}f} ± {cnn[scope][m]['std']:.{d}f}"
    lines = ["# Phase 3: baselines and CNN on validation days", "",
             f"Validation days {out['days'][0]} to {out['days'][-1]}. Same samples, cells and scoring as Phase 2. "
             f"CNN setup {chosen} (picked by validation daytime RMSE with seed 0), trained on train days only. "
             f"The CNN row is the mean of seeds {SEEDS}.", ""]
    lines += table(results)
    lines += ["", f"CNN spread over {len(SEEDS)} seeds (mean ± standard deviation): "
              f"RMSE all hours {sp('all_hours', 'rmse')}, RMSE daytime {sp('daytime', 'rmse')}, "
              f"top 10 hit rate (day) {sp('daytime', 'top10_hit_rate', 3)}.", "",
              "Settings tried with seed 0 (validation daytime RMSE): "
              + ", ".join(f"{n} {r['scores']['daytime']['rmse']:.4f}" for n, r in picks.items()) + ".", ""]
    Path("results/phase3_val.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
