"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Cells: precision (fp, absmean ternary) x augmentation level (none, std, cutout, strong), 10 seeds each, test accuracy in %. A diverged run is scored 10.0 (chance) and counted.
G_p(L) = mean acc of precision p at level L minus its mean acc at level 'std' (the gain of level L over the standard flip + crop augmentation).
Interaction I_L = G_tern(L) - G_fp(L), for L in {cutout, strong}. Confirmatory (Holm over the 2 contrasts): H0 I_L >= -1.0 pp against H1 I_L < -1.0 pp, i.e. the ternary network gains at least 1 pp less
than the dense one from the stronger augmentation; one-sided Welch-Satterthwaite test of the weighted sum of four independent group means (10 seeds each).
H1 = the interaction is shown for L = strong (the level the queue calls 'strong augmentation'); the cutout contrast is confirmatory too (Holm) but does not decide H1.
Exploratory (uncorrected): the same interaction for L = none (loss of removing the augmentation), 90% / 95% intervals read as equivalence to +-1 pp, train accuracy on 5000 un-augmented training images, diverged runs."""
import json, math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
ARMS, LEVELS = SP["precisions"], SP["levels"]
SHIFT = -1.0


def cell(arm, level, field="acc"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[field] for p in sorted((RES / "final").glob(f"{arm}_{level}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def combo(groups, weights, shift=0.0):
    est = sum(w * g.mean() for g, w in zip(groups, weights))
    v = [w * w * g.var(ddof=1) / len(g) for g, w in zip(groups, weights)]
    se = math.sqrt(sum(v)); df = sum(v) ** 2 / sum(x * x / (len(g) - 1) for x, g in zip(v, groups))
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return {"est": float(est), "ci95": [float(est - t95 * se), float(est + t95 * se)], "ci90": [float(est - t90 * se), float(est + t90 * se)], "df": float(df),
            "p_less": float(stats.t.cdf((est - shift) / se, df))}


def interaction(level):
    return combo([cell("absmean", level), cell("absmean", "std"), cell("fp", level), cell("fp", "std")], [1, -1, -1, 1], SHIFT)


def main():
    out = {"cells": {}, "interaction": {}}
    L = ["Test accuracy (%), mean +- std over 10 seeds; train accuracy (%) on 5000 un-augmented training images; seconds per run", "",
         "| Precision | Level | Test acc. | Train acc. | Train s / run | Diverged | Tuning best val / median val |", "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        for lv in LEVELS:
            t = cell(a, lv); tr = cell(a, lv, "train_acc"); sec = cell(a, lv, "train_seconds"); dv = int(cell(a, lv, "diverged").sum())
            cfg = yaml.safe_load(open(ROOT / "configs" / f"best_{a}_{lv}.yaml", encoding="utf-8"))
            out["cells"][f"{a}_{lv}"] = {"mean": float(t.mean()), "std": float(t.std(ddof=1)), "train_acc": float(tr.mean()), "seconds": float(sec.mean()), "diverged": dv}
            L.append(f"| {a} | {lv} | {t.mean():.2f} +- {t.std(ddof=1):.2f} | {tr.mean():.2f} | {sec.mean():.0f} | {dv} | {cfg['val_acc']:.2f} / {cfg['median_val_acc']:.2f} |")
    L += ["", "Gain of each level over `std` (pp) and the precision interaction", "",
          "| Level L | G_fp(L) [95% CI] | G_tern(L) [95% CI] | Interaction I_L [95% CI] | p (one-sided, H0 I >= -1) | p (Holm) | I_L < -1 pp shown? | 90% CI inside +-1 pp? |", "|---|---|---|---|---|---|---|---|"]
    conf = ["cutout", "strong"]
    res = {lv: interaction(lv) for lv in conf}
    adj = dict(zip(conf, holm(np.array([res[lv]["p_less"] for lv in conf]))))
    for lv in ["none"] + conf:
        r = res.get(lv) or interaction(lv)
        gf = combo([cell("fp", lv), cell("fp", "std")], [1, -1]); gt = combo([cell("absmean", lv), cell("absmean", "std")], [1, -1])
        shown = bool(lv in adj and adj[lv] < 0.05)
        eq = bool(r["ci90"][0] > -1.0 and r["ci90"][1] < 1.0)
        ph = f"{adj[lv]:.4g}" if lv in adj else "(exploratory)"
        out["interaction"][lv] = {"G_fp": gf["est"], "G_tern": gt["est"], "I": r["est"], "ci95": r["ci95"], "ci90": r["ci90"], "p_raw": r["p_less"], "p_holm": float(adj[lv]) if lv in adj else None, "shown": shown, "equiv_1pp": eq}
        L.append(f"| {lv} | {gf['est']:+.2f} [{gf['ci95'][0]:+.2f}, {gf['ci95'][1]:+.2f}] | {gt['est']:+.2f} [{gt['ci95'][0]:+.2f}, {gt['ci95'][1]:+.2f}] | {r['est']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['p_less']:.4g} | {ph} | {'yes' if shown else 'no'} | {'yes' if eq else 'no'} |")
    h1 = bool(out["interaction"]["strong"]["shown"])
    out["h1"] = h1
    L += ["", "H1 (interaction I_strong < -1 pp shown, Holm over 2): " + ("**supported**" if h1 else "**not supported**")]
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
