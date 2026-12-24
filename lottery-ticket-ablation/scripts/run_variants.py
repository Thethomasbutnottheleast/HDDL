"""Étape 2 — variantes V2 à V5 (et V1 si demandé) aux tours choisis, pour une seed.

Nécessite d'avoir lancé run_imp.py pour la même seed (θ0 et masques sur disque).

    python scripts/run_variants.py --config configs/cifar_resnet20.yaml --seed 0
    # extension learning rate : résultats rangés à part grâce à --tag
    python scripts/run_variants.py --config configs/cifar_resnet20.yaml --seed 0 \
        --lr 0.01 --tag lr0.01 --variants ticket signs reinit
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.data import NUM_CLASSES, load_data  # noqa: E402
from src.models import build_model  # noqa: E402
from src.train import get_device, train  # noqa: E402
from src.utils import load_config, result_path, run_dir, save_result  # noqa: E402
from src.variants import VARIANTS, build_variant  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--variants", nargs="+", default=["signs", "magnitudes", "reinit", "permuted"],
                   choices=VARIANTS)
    p.add_argument("--rounds", nargs="+", type=int, default=None,
                   help="tours IMP à tester (défaut : variant_rounds de la config)")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--tag", default="", help="sous-dossier de résultats, ex. lr0.01")
    p.add_argument("--fake-data", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    n_classes = NUM_CLASSES[cfg["dataset"]]
    rounds = args.rounds or cfg["variant_rounds"]
    device = get_device()
    print(f"[VARIANTS] {cfg['name']} seed={args.seed} rounds={rounds} "
          f"lr={args.lr or cfg['lr']} device={device}", flush=True)
    data = load_data(cfg["dataset"], cfg["data_dir"], cfg["val_size"], device, fake=args.fake_data)
    rd = run_dir(cfg, args.seed)
    theta0 = torch.load(rd / "theta0.pt")

    for rnd in rounds:
        mask_path = rd / f"mask_r{rnd:02d}.pt"
        if not mask_path.exists():
            sys.exit(f"Masque manquant : {mask_path}. Lancez d'abord run_imp.py pour cette seed.")
        masks = torch.load(mask_path)
        for variant in args.variants:
            out = result_path(cfg, variant, rnd, args.seed, args.tag)
            if out.exists():
                print(f"  {variant:10s} tour {rnd:2d} déjà fait, sauté", flush=True)
                continue
            print(f"  {variant:10s} tour {rnd:2d}", flush=True)
            state, vmasks = build_variant(variant, cfg["model"], theta0, masks, args.seed)
            model = build_model(cfg["model"], n_classes).to(device)
            model.load_state_dict(state)
            result, _ = train(model, vmasks, data, cfg, data_seed=args.seed, lr=args.lr)
            save_result(out, result, {"variant": variant, "round": rnd, "seed": args.seed,
                                      "config": cfg, "tag": args.tag})


if __name__ == "__main__":
    main()
