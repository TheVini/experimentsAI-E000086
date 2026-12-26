"""E000086 training entry point: augmentation strength x precision (dense vs absmean-ternary CNN), CIFAR-10.

python -m src.main --stage smoke                       # 2 epochs per cell, one untuned configuration
python -m src.main --stage tune  [--arm A] [--level L] # random search per cell: own draws, mean validation accuracy over 3 tuning seeds
python -m src.main --stage final [--arm A] [--level L] # 10 seeds per cell on the 10k test set
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import Net

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"


def key(arm, level):
    return f"{arm}_{level}"


def sample_trials(arm, level):
    """INDEPENDENT draws: every (precision, level) cell has its own random stream."""
    rng = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(key(arm, level).encode())])
    keys = list(SPACE["space"])
    u = rng.uniform(size=(SPACE["n_trials"], len(keys)))
    out = []
    for i in range(SPACE["n_trials"]):
        cfg = {}
        for j, k in enumerate(keys):
            lo, hi = SPACE["space"][k]
            cfg[k] = float(math.exp(math.log(lo) + u[i, j] * (math.log(hi) - math.log(lo))))
        out.append(cfg)
    return out


def evaluate(model, x, y):
    model.eval()
    correct = 0
    for k in range(0, len(x), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x[k:k + 1000])
        correct += (out.argmax(1) == y[k:k + 1000]).sum().item()
    return 100.0 * correct / len(x)


def train_one(arm, level, cfg, seed, epochs, d, eval_on):
    """eval_on: 'val' (fixed 45k/5k split of the training set) or 'test' (50k train, 10k test)."""
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    xtr, ytr = d["train"]
    if eval_on == "val":
        perm = torch.randperm(50000, generator=torch.Generator().manual_seed(12345)).to(DEV)
        xva, yva = xtr[perm[45000:]], ytr[perm[45000:]]
        xtr, ytr = xtr[perm[:45000]], ytr[perm[:45000]]
    else:
        xva, yva = d["test"]
    model = Net(arm, cfg["head_init_mult"]).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = SPACE["batch_size"]
    steps = epochs * (len(xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    t0 = time.monotonic()
    diverged = False
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=DEV, generator=gen)
        for k in range(len(xtr) // bs):
            idx = perm[k * bs:(k + 1) * bs]
            xb = data.augment(xtr[idx], gen, level).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
        if not math.isfinite(loss.item()):
            diverged = True
            break
    torch.cuda.synchronize()
    train_s = time.monotonic() - t0
    acc = 10.0 if diverged else evaluate(model, xva, yva)          # chance level if diverged
    # train accuracy on 5000 un-augmented training images (generalisation gap), only when not diverged
    tr_acc = 10.0 if diverged else evaluate(model, xtr[:5000], ytr[:5000])
    return {"acc": acc, "train_acc": tr_acc, "train_seconds": train_s, "diverged": diverged, "final_loss": float(loss.item())}


def tune_trial(arm, level, cfg, d):
    rs = [train_one(arm, level, cfg, sd, SPACE["epochs_tune"], d, "val") for sd in SPACE["tune_seeds"]]
    return {"acc": float(np.mean([r["acc"] for r in rs])), "acc_by_seed": [r["acc"] for r in rs], "train_seconds": float(sum(r["train_seconds"] for r in rs)),
            "diverged": any(r["diverged"] for r in rs)}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("acc", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--arm", choices=SPACE["precisions"])
    ap.add_argument("--level", choices=SPACE["levels"])
    a = ap.parse_args()
    arms = [a.arm] if a.arm else SPACE["precisions"]
    levels = [a.level] if a.level else SPACE["levels"]
    (RES / "tune").mkdir(parents=True, exist_ok=True); (RES / "final").mkdir(parents=True, exist_ok=True)
    d = data.load(DEV)
    for level in levels:
        for arm in arms:
            k = key(arm, level)
            if a.stage == "smoke":
                cfg = {"lr": 3e-3, "weight_decay": 1e-3, "head_init_mult": 1.0}
                r = run_logged(f"smoke-{k}", lambda: train_one(arm, level, cfg, 0, 2, d, "val"))
                print(k, r, flush=True)
            elif a.stage == "tune":
                for i, cfg in enumerate(sample_trials(arm, level)):
                    out = RES / "tune" / f"{k}_trial{i:02d}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"tune-{k}-t{i}", lambda: tune_trial(arm, level, cfg, d))
                    out.write_text(json.dumps({"arm": arm, "level": level, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print("tuned", k, flush=True)
            else:
                ts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{k}_trial*.json"))]
                best = max(ts, key=lambda t: t["acc"])
                cfg = best["cfg"]
                (ROOT / "configs" / f"best_{k}.yaml").write_text(yaml.safe_dump({"arm": arm, "level": level, "val_acc": best["acc"],
                    "median_val_acc": float(np.median([t["acc"] for t in ts])), **cfg}), encoding="utf-8")
                for seed in SPACE["final_seeds"]:
                    out = RES / "final" / f"{k}_seed{seed}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"final-{k}-s{seed}", lambda: train_one(arm, level, cfg, seed, SPACE["epochs_final"], d, "test"))
                    out.write_text(json.dumps({"arm": arm, "level": level, "seed": seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print("final", k, flush=True)


if __name__ == "__main__":
    main()
