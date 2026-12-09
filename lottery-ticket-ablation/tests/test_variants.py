"""Vérifie que chaque variante construit bien ce qu'elle annonce.   python tests/test_variants.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.models import build_model  # noqa: E402
from src.prune import full_masks, magnitude_prune  # noqa: E402
from src.variants import build_variant  # noqa: E402

# Comme configs/cifar_resnet20.yaml : 20 % des convolutions par tour, couche de sortie non élaguée.
CFG = {"prune_rate_fc": 0.0, "prune_rate_conv": 0.2, "prune_rate_output": 0.0}


def check(model_name):
    torch.manual_seed(0)
    model = build_model(model_name)
    theta0 = {k: v.clone() for k, v in model.state_dict().items()}
    masks = full_masks(model)
    for _ in range(3):
        masks = magnitude_prune(model, masks, CFG)
    names = list(masks)

    for n in names[:-1]:  # convolutions : 0.8^3 = 51.2 % gardés (à l'arrondi près sur les petites couches)
        assert abs(masks[n].mean().item() - 0.512) < 0.01, (n, masks[n].mean())
    assert masks[names[-1]].mean().item() == 1.0  # sortie : jamais élaguée

    ticket, m1 = build_variant("ticket", model_name, theta0, masks, seed=0)
    signs, _ = build_variant("signs", model_name, theta0, masks, seed=0)
    mags, _ = build_variant("magnitudes", model_name, theta0, masks, seed=0)
    reinit, _ = build_variant("reinit", model_name, theta0, masks, seed=0)
    perm, m5 = build_variant("permuted", model_name, theta0, masks, seed=0)

    for n in names:
        assert torch.equal(ticket[n], theta0[n])
        assert torch.equal(torch.sign(signs[n]), torch.sign(theta0[n]))      # V2 : mêmes signes
        assert not torch.allclose(signs[n].abs(), theta0[n].abs())          #      autres magnitudes
        assert torch.allclose(mags[n].abs(), theta0[n].abs())               # V3 : mêmes magnitudes
        assert (torch.sign(mags[n]) != torch.sign(theta0[n])).float().mean() > 0.4  # signes mélangés
        assert not torch.allclose(reinit[n], theta0[n])                     # V4 : tout neuf
        assert torch.equal(perm[n], theta0[n])                              # V5 : θ0 ...
        assert m5[n].sum() == masks[n].sum()                                #      même densité par couche
        if masks[n].mean() < 1:                                             # (couche élaguée seulement)
            assert not torch.equal(m5[n], masks[n])                         #      autre position
        assert torch.equal(m1[n], masks[n])
    # V2, V3, V4 d'une même seed partagent θ' ; deux seeds différentes donnent des θ' différents
    reinit_b, _ = build_variant("reinit", model_name, theta0, masks, seed=1)
    assert not torch.allclose(reinit[names[0]], reinit_b[names[0]])
    assert torch.allclose(signs[names[0]].abs(), reinit[names[0]].abs())
    print(f"{model_name}: OK")


if __name__ == "__main__":
    check("resnet20")
    print("Tous les tests passent.")
