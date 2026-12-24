"""Construction des variantes V1 à V5 à partir de (masque m, init θ0, seed).

Seuls les POIDS élagables sont modifiés. Les biais viennent de θ0, sauf pour V4
(réinitialisation complète), où tout vient de θ'.

θ' = nouvelle initialisation tirée avec la même loi que θ0 (kaiming normal pour ResNet-20),
avec la graine seed + 10_000 : elle est la même pour V2, V3 et V4 d'une même seed.
"""
import copy

import torch

from .models import build_model

VARIANTS = ["ticket", "signs", "magnitudes", "reinit", "permuted"]
NEW_INIT_OFFSET = 10_000
PERMUTE_OFFSET = 20_000
SIGN_OFFSET = 30_000


def fresh_init(model_name, seed, num_classes=10):
    torch.manual_seed(seed + NEW_INIT_OFFSET)
    return build_model(model_name, num_classes).state_dict()


def build_variant(variant, model_name, theta0, masks, seed):
    """Renvoie (state_dict de départ, masques) pour la variante demandée."""
    theta_new = fresh_init(model_name, seed, num_classes=theta0["out.weight"].shape[0])
    state = copy.deepcopy(theta0)
    masks = {k: v.clone() for k, v in masks.items()}

    if variant == "ticket":  # V1 : m ⊙ θ0
        pass
    elif variant == "signs":  # V2 : signes de θ0, magnitudes de θ'
        for n in masks:
            state[n] = torch.sign(theta0[n]) * theta_new[n].abs()
    elif variant == "magnitudes":  # V3 : |θ0|, signes aléatoires
        g = torch.Generator().manual_seed(seed + SIGN_OFFSET)
        for n in masks:
            rand_sign = torch.randint(0, 2, theta0[n].shape, generator=g).float() * 2 - 1
            state[n] = theta0[n].abs() * rand_sign
    elif variant == "reinit":  # V4 : θ' partout
        state = copy.deepcopy(theta_new)
    elif variant == "permuted":  # V5 : masque permuté au hasard dans chaque couche, θ0
        g = torch.Generator().manual_seed(seed + PERMUTE_OFFSET)
        for n, m in masks.items():
            flat = m.flatten()
            masks[n] = flat[torch.randperm(flat.numel(), generator=g)].view_as(m)
    else:
        raise ValueError(f"variante inconnue : {variant}")
    return state, masks
