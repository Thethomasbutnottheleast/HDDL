"""Étape 1 — IMP pour une seed : sauvegarde θ0, un masque par tour, et les résultats du ticket (V1).

Tour 0 = réseau dense, enregistré sous le même nom que run_dense.py (dense_r00) : s'il existe déjà,
il est réutilisé. Tour r = ticket après r élagages.
Relançable : un tour dont le résultat existe déjà est sauté (utile si Colab coupe).

    python scripts/run_imp.py --config configs/cifar_resnet20.yaml --seed 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.data import NUM_CLASSES, load_data  # noqa: E402
from src.models import build_model  # noqa: E402
from src.prune import full_masks, magnitude_prune  # noqa: E402
from src.train import get_device, set_seed, train  # noqa: E402
from src.utils import load_config, result_path, run_dir, save_result  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--fake-data", action="store_true", help="données aléatoires, pour tester le code")
    args = p.parse_args()

    cfg = load_config(args.config)
    n_classes = NUM_CLASSES[cfg["dataset"]]
    device = get_device()
    print(f"[IMP] {cfg['name']} seed={args.seed} device={device}", flush=True)
    data = load_data(cfg["dataset"], cfg["data_dir"], cfg["val_size"], device, fake=args.fake_data)
    rd = run_dir(cfg, args.seed)

    # θ0 : tiré une seule fois par seed, puis relu
    theta0_path = rd / "theta0.pt"
    if theta0_path.exists():
        theta0 = torch.load(theta0_path)
    else:
        set_seed(args.seed)
        theta0 = build_model(cfg["model"], n_classes).state_dict()
        torch.save(theta0, theta0_path)

    masks = full_masks(build_model(cfg["model"], n_classes))
    for rnd in range(cfg["imp_rounds"] + 1):
        mask_path = rd / f"mask_r{rnd:02d}.pt"
        if rnd > 0:
            if mask_path.exists():
                masks = torch.load(mask_path)
            else:
                # élaguer à partir des poids entraînés du tour précédent
                trained = torch.load(rd / f"trained_r{rnd - 1:02d}.pt")
                prev = build_model(cfg["model"], n_classes)
                prev.load_state_dict(trained)
                masks = magnitude_prune(prev, masks, cfg)
        torch.save(masks, mask_path)

        variant = "dense" if rnd == 0 else "ticket"
        out = result_path(cfg, variant, rnd, args.seed)
        trained_path = rd / f"trained_r{rnd:02d}.pt"
        if out.exists() and trained_path.exists():
            print(f"  tour {rnd:2d} déjà fait, sauté", flush=True)
            continue

        print(f"  tour {rnd:2d}", flush=True)
        model = build_model(cfg["model"], n_classes).to(device)
        model.load_state_dict(theta0)  # retour à θ0
        result, model = train(model, masks, data, cfg, data_seed=args.seed)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, trained_path)
        save_result(out, result, {"variant": variant, "round": rnd, "seed": args.seed,
                                  "config": cfg})


if __name__ == "__main__":
    main()
