"""Weight rewinding et learning rate rewinding (Renda et al. 2020), pour une seed.

Les deux reprennent les batchs et le learning rate à l'itération k, avec le masque du tour r :
- weight_rewinding : poids du dense à l'itération k (theta_k) ;
- lr_rewinding : poids entraînés du tour r-1 (trained_r(r-1).pt), ceux qui ont servi à construire le masque r.

Nécessite d'avoir lancé run_imp.py pour la même seed.

    python scripts/run_rewinding.py --config configs/cifar_resnet20.yaml --seed 0
    python scripts/analyze.py --config configs/cifar_resnet20.yaml --tag rewinding
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.data import NUM_CLASSES, load_data
from src.models import build_model
from src.prune import full_masks
from src.train import get_device, set_seed, train
from src.utils import (
    load_config,
    result_path,
    run_dir,
    save_result
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rewind-iter", type=int, default=1000)
    parser.add_argument("--rounds", nargs="+", type=int, default=None)
    parser.add_argument("--tag", default="rewinding")
    parser.add_argument("--fake-data", action="store_true")

    args = parser.parse_args()

    cfg = load_config(args.config)
    n_classes = NUM_CLASSES[cfg["dataset"]]

    k = args.rewind_iter
    T = cfg["iterations"]

    if not 0 < k < T:
        sys.exit("rewind-iter doit être entre 1 et iterations - 1.")

    rounds = args.rounds or cfg["variant_rounds"]
    if min(rounds) < 1:
        sys.exit("Les tours doivent être >= 1 (le tour 0 est le dense).")

    device = get_device()

    print(
        f"[REWINDING] seed={args.seed} k={k} T={T}",
        flush=True
    )

    data = load_data(
        cfg["dataset"],
        cfg["data_dir"],
        cfg["val_size"],
        device,
        fake=args.fake_data
    )

    rd = run_dir(cfg, args.seed)

    theta0_path = rd / "theta0.pt"

    if not theta0_path.exists():
        sys.exit("theta0.pt manquant. Lancez d'abord run_imp.py.")

    theta0 = torch.load(theta0_path, map_location="cpu")

    # ------------------------------------------------
    # 1. Construire theta_k : entraînement dense jusqu'à k
    # ------------------------------------------------

    checkpoint_path = rd / f"theta_{k}.pt"

    if checkpoint_path.exists():

        print(f"Checkpoint theta_{k} déjà disponible.")

    else:

        print(f"Entraînement dense jusqu'à l'itération {k}.")

        set_seed(args.seed)

        model = build_model(cfg["model"], n_classes).to(device)
        model.load_state_dict(theta0)

        masks = full_masks(model)

        _, model = train(
            model,
            masks,
            data,
            cfg,
            data_seed=args.seed,
            start_iter=0,
            num_iterations=k
        )

        torch.save(
            {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            checkpoint_path
        )

        print(f"Checkpoint sauvegardé : {checkpoint_path}")

    theta_k = torch.load(
        checkpoint_path,
        map_location="cpu"
    )

    # ------------------------------------------------
    # 2. Weight Rewinding et Learning Rate Rewinding
    # ------------------------------------------------

    for rnd in rounds:

        mask_path = rd / f"mask_r{rnd:02d}.pt"

        if not mask_path.exists():
            sys.exit(
                f"Masque manquant : {mask_path}. "
                "Lancez d'abord run_imp.py."
            )

        masks = torch.load(mask_path, map_location=device)

        for method in ["weight_rewinding", "lr_rewinding"]:

            out = result_path(
                cfg,
                method,
                rnd,
                args.seed,
                args.tag
            )

            if out.exists():
                print(f"{method} tour {rnd} déjà effectué.")
                continue

            print(f"\n[{method}] tour {rnd}", flush=True)

            model = build_model(cfg["model"], n_classes).to(device)

            if method == "weight_rewinding":

                # Reprendre les poids entraînés jusqu'à k
                model.load_state_dict(theta_k)

            else:

                # Garder les poids entraînés du tour précédent
                trained_path = rd / f"trained_r{rnd - 1:02d}.pt"
                if not trained_path.exists():
                    sys.exit(
                        f"Poids manquants : {trained_path}. "
                        "Lancez d'abord run_imp.py."
                    )
                model.load_state_dict(
                    torch.load(trained_path, map_location="cpu")
                )

            # Reprendre les batches et le LR à l'itération k
            result, _ = train(
                model,
                masks,
                data,
                cfg,
                data_seed=args.seed,
                start_iter=k,
                num_iterations=T-k
            )

            save_result(
                out,
                result,
                {
                    "variant": method,
                    "round": rnd,
                    "seed": args.seed,
                    "rewind_iter": k,
                    "config": cfg,
                    "tag": args.tag
                }
            )


if __name__ == "__main__":
    main()
