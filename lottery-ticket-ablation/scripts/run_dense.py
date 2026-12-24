"""Dense seul : entraîne le réseau complet (aucun élagage) à partir de θ0, pour une seed.

Écrit exactement les mêmes fichiers que le tour 0 de run_imp.py (θ0, poids entraînés, résultat
dense_r00), donc run_imp.py réutilisera ce Dense plus tard au lieu de le refaire.
Relançable : si le résultat existe déjà, rien n'est refait.

    python scripts/run_dense.py --config configs/cifar_resnet20.yaml --seed 0
    python scripts/run_dense.py --config configs/cifar_resnet20.yaml --seed 0 --lr 0.01 --tag lr0.01
    python scripts/run_dense.py --config configs/cifar_resnet20.yaml --seed 0 --lr 0.03 --warmup 20000 --tag lr0.03wu
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.data import NUM_CLASSES, load_data  # noqa: E402
from src.models import build_model  # noqa: E402
from src.prune import full_masks  # noqa: E402
from src.train import get_device, set_seed, train  # noqa: E402
from src.utils import load_config, result_path, run_dir, save_result  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, default=None, help="remplace le learning rate de la config")
    p.add_argument("--warmup", type=int, default=None, help="itérations de warmup (remplace la config)")
    p.add_argument("--iterations", type=int, default=None, help="pour un essai court")
    p.add_argument("--tag", default="", help="sous-dossier de résultats, obligatoire si --lr ou --warmup")
    p.add_argument("--fake-data", action="store_true", help="données aléatoires, pour tester le code")
    args = p.parse_args()

    if (args.lr is not None or args.warmup is not None) and not args.tag:
        p.error("--tag est obligatoire avec --lr ou --warmup (pour ne pas écraser le Dense de référence)")

    cfg = load_config(args.config, {"lr": args.lr, "warmup_iters": args.warmup,
                                    "iterations": args.iterations})
    n_classes = NUM_CLASSES[cfg["dataset"]]
    device = get_device()
    print(f"[DENSE] {cfg['name']} seed={args.seed} lr={cfg['lr']} "
          f"warmup={cfg.get('warmup_iters', 0)} iters={cfg['iterations']} device={device}", flush=True)

    rd = run_dir(cfg, args.seed)
    suffix = f"_{args.tag}" if args.tag else ""
    out = result_path(cfg, "dense", 0, args.seed, tag=args.tag)
    trained_path = rd / f"trained_r00{suffix}.pt"
    if out.exists() and trained_path.exists():
        print(f"  déjà fait : {out}", flush=True)
        return

    # θ0 : le même fichier que run_imp.py, tiré une seule fois par seed
    theta0_path = rd / "theta0.pt"
    if theta0_path.exists():
        theta0 = torch.load(theta0_path)
    else:
        set_seed(args.seed)
        theta0 = build_model(cfg["model"], n_classes).state_dict()
        torch.save(theta0, theta0_path)

    data = load_data(cfg["dataset"], cfg["data_dir"], cfg["val_size"], device, fake=args.fake_data)
    model = build_model(cfg["model"], n_classes).to(device)
    model.load_state_dict(theta0)
    masks = full_masks(model)  # tout à 1 : aucun poids retiré
    n_weights = sum(m.numel() for m in masks.values())
    print(f"  {n_weights} poids élagables (conv + linéaire)", flush=True)

    result, model = train(model, masks, data, cfg, data_seed=args.seed)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, trained_path)
    save_result(out, result, {"variant": "dense", "round": 0, "seed": args.seed, "config": cfg})
    print(f"  résultat : {out}", flush=True)


if __name__ == "__main__":
    main()
