"""Graphes du Dense : précision et perte au fil des itérations.   python scripts/plot_dense.py --seed 0"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="ex. lr0.01")
    args = p.parse_args()
    SEED = args.seed
    exp = "cifar_resnet20" + (f"_{args.tag}" if args.tag else "")
    path = ROOT / "results" / exp / f"dense_r00_s{SEED}.json"
    if not path.exists():
        sys.exit(f"Résultat introuvable : {path}. Lancez d'abord scripts/run_dense.py.")
    (ROOT / "figures").mkdir(exist_ok=True)
    r = json.load(open(path))
    cv = r['curve']
    it = [p['iter'] for p in cv]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(it, [100 * p['val_acc'] for p in cv], label='validation')
    ax1.plot(it, [100 * p['test_acc'] for p in cv], label='test')
    ax1.axhline(90.5, color='grey', ls='--', lw=1, label='Frankle & Carbin (90,5 %)')
    ax1.axvline(r['best_iter'], color='red', ls=':', lw=1, label=f"meilleur point ({r['best_iter']})")
    for m in r['config'].get('lr_milestones', []):
        ax1.axvline(m, color='black', ls=':', lw=0.6)
    ax1.set_xlabel('itération'); ax1.set_ylabel('précision (%)'); ax1.set_ylim(40, 100)
    ax1.set_title('Dense ResNet-20 : précision'); ax1.legend()

    ax2.plot(it, [p['train_loss'] for p in cv], label='entraînement (dernier batch)')
    ax2.plot(it, [p['val_loss'] for p in cv], label='validation')
    ax2.set_xlabel('itération'); ax2.set_ylabel('perte'); ax2.set_yscale('log')
    ax2.set_title('Dense ResNet-20 : perte'); ax2.legend()
    plt.tight_layout()
    plt.savefig(ROOT / 'figures' / f'dense_{exp}_s{SEED}.png', dpi=150)

    print(f"Précision de test au meilleur point de validation : {100 * r['test_acc_at_best_val']:.2f} % (itération {r['best_iter']})")
    print(f"Précision de test finale : {100 * r['final_test_acc']:.2f} %")
    print(f"Durée : {r['seconds'] / 60:.1f} min")
    print(f"Figure : figures/dense_{exp}_s{SEED}.png")


if __name__ == "__main__":
    main()
