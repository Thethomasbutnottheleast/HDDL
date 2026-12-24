"""Étape 3 — lit tous les JSON d'une expérience, calcule les écarts appariés au ticket,
classe chaque comparaison, et produit la figure principale.

    python scripts/analyze.py --config configs/cifar_resnet20.yaml [--tag lr0.01 | --tag rewinding]

Sorties : results/<exp>/summary.csv, results/<exp>/comparisons.csv, figures/<exp>_accuracy.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from src.utils import ROOT, exp_dir, load_config  # noqa: E402

LABELS = {
    "dense": "Dense", "ticket": "V1 Ticket", "signs": "V2 Signes",
    "magnitudes": "V3 Magnitudes", "reinit": "V4 Réinit", "permuted": "V5 Masque permuté",
    "weight_rewinding": "Weight rewinding", "lr_rewinding": "LR rewinding",
}
ORDER = ["ticket", "signs", "magnitudes", "reinit", "permuted", "weight_rewinding", "lr_rewinding"]


def load_runs(d):
    runs = []
    for f in sorted(d.glob("*_r*_s*.json")):
        with open(f) as fh:
            r = json.load(fh)
        runs.append({k: r[k] for k in ("variant", "round", "seed", "density",
                                       "test_acc_at_best_val", "best_iter", "lr")})
    return runs


def mean_ci(x, level=0.95):
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), np.nan, np.nan
    h = stats.t.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def classify(lo, hi, margin):
    if np.isnan(lo):
        return "trop peu de seeds"
    if lo >= -margin and hi <= margin:
        return "équivalente"
    if hi < -margin:
        return "moins bonne"
    if lo > margin:
        return "meilleure"
    return "non concluant"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    cfg = load_config(args.config)
    d = exp_dir(cfg, args.tag)
    runs = load_runs(d)
    if not runs:
        sys.exit(f"Aucun résultat dans {d}")
    # expérience taguée : dense et ticket de référence viennent de l'expérience de base s'ils manquent.
    # Le ticket seulement à learning rate égal, sinon l'écart mélangerait deux effets.
    if args.tag:
        present, lrs = {r["variant"] for r in runs}, {r["lr"] for r in runs}
        base = load_runs(exp_dir(cfg))
        if "dense" not in present:
            runs += [r for r in base if r["variant"] == "dense"]
        if "ticket" not in present:
            runs += [r for r in base if r["variant"] == "ticket" and r["lr"] in lrs]
    margin = cfg["equivalence_margin"]
    acc = {(r["variant"], r["round"], r["seed"]): r for r in runs}

    # --- résumé par (variante, tour)
    summary = []
    keys = sorted({(r["variant"], r["round"]) for r in runs}, key=lambda k: (k[1], k[0]))
    for v, rnd in keys:
        rs = [r for r in runs if r["variant"] == v and r["round"] == rnd]
        m, lo, hi = mean_ci([r["test_acc_at_best_val"] * 100 for r in rs])
        summary.append({"variant": v, "round": rnd, "density": np.mean([r["density"] for r in rs]),
                        "n_seeds": len(rs), "acc_mean": m, "acc_lo": lo, "acc_hi": hi,
                        "best_iter_mean": np.mean([r["best_iter"] for r in rs])})
    with open(d / "summary.csv", "w") as f:
        f.write("variant,round,density,n_seeds,acc_mean,acc_ci_lo,acc_ci_hi,best_iter_mean\n")
        for s in summary:
            f.write(f"{s['variant']},{s['round']},{s['density']:.4f},{s['n_seeds']},"
                    f"{s['acc_mean']:.2f},{s['acc_lo']:.2f},{s['acc_hi']:.2f},{s['best_iter_mean']:.0f}\n")

    # --- écarts appariés au ticket (même seed, même tour)
    comps = []
    for v in ORDER[1:]:
        for rnd in sorted({r["round"] for r in runs if r["variant"] == v}):
            seeds = [s for s in {r["seed"] for r in runs}
                     if (v, rnd, s) in acc and ("ticket", rnd, s) in acc]
            diffs = [(acc[(v, rnd, s)]["test_acc_at_best_val"]
                      - acc[("ticket", rnd, s)]["test_acc_at_best_val"]) * 100 for s in seeds]
            if not diffs:
                continue
            m, lo, hi = mean_ci(diffs)
            pval = stats.ttest_1samp(diffs, 0).pvalue if len(diffs) > 1 else np.nan
            comps.append({"variant": v, "round": rnd, "n": len(diffs), "diff": m, "lo": lo,
                          "hi": hi, "p": pval, "verdict": classify(lo, hi, margin)})
    if comps:
        valid = [c for c in comps if not np.isnan(c["p"])]
        for c, a in zip(valid, holm([c["p"] for c in valid])):
            c["p_holm"] = a
    with open(d / "comparisons.csv", "w") as f:
        f.write("variant,round,n_seeds,diff_vs_ticket_pts,ci_lo,ci_hi,p,p_holm,verdict\n")
        for c in comps:
            f.write(f"{c['variant']},{c['round']},{c['n']},{c['diff']:.2f},{c['lo']:.2f},"
                    f"{c['hi']:.2f},{c['p']:.4f},{c.get('p_holm', np.nan):.4f},{c['verdict']}\n")

    print(f"\nÉcart à V1 Ticket (points de précision, IC 95 %, marge ±{margin}) :")
    for c in comps:
        print(f"  {LABELS[c['variant']]:20s} tour {c['round']:2d}  "
              f"{c['diff']:+6.2f}  [{c['lo']:+6.2f}, {c['hi']:+6.2f}]  -> {c['verdict']}")

    # --- figure principale
    fig, ax = plt.subplots(figsize=(7, 4.5))
    dense = [s for s in summary if s["variant"] == "dense"]
    if dense:
        ax.axhline(dense[0]["acc_mean"], color="black", ls="--", lw=1, label="Dense")
        ax.axhspan(dense[0]["acc_mean"] - margin, dense[0]["acc_mean"] + margin,
                   color="grey", alpha=0.12, lw=0)
    for v in ORDER:
        s = sorted([s for s in summary if s["variant"] == v], key=lambda s: -s["density"])
        if not s:
            continue
        x = [t["density"] * 100 for t in s]
        y = np.array([t["acc_mean"] for t in s])
        err = np.array([[t["acc_mean"] - t["acc_lo"], t["acc_hi"] - t["acc_mean"]] for t in s]).T
        err = np.nan_to_num(err)
        ax.errorbar(x, y, yerr=err, marker="o", ms=4, capsize=3, label=LABELS[v],
                    lw=2 if v == "ticket" else 1.2)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Poids conservés (%)")
    ax.set_ylabel("Précision de test au meilleur point de validation (%)")
    title = cfg["name"] + (f" ({args.tag})" if args.tag else "")
    ax.set_title(f"{title} — moyenne et IC 95 % sur les seeds")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = ROOT / "figures" / f"{cfg['name']}{'_' + args.tag if args.tag else ''}_accuracy.png"
    fig.savefig(out, dpi=150)
    print(f"\nFigure : {out}\nTableaux : {d / 'summary.csv'}, {d / 'comparisons.csv'}")


if __name__ == "__main__":
    main()
