"""Élagage par magnitude, couche par couche (IMP de Frankle & Carbin)."""
import torch

from .models import output_layer_name, prunable_names


def full_masks(model):
    params = dict(model.named_parameters())
    return {n: torch.ones_like(params[n], device="cpu") for n in prunable_names(model)}


def rate_for(name, model, cfg):
    if name == output_layer_name(model):
        return cfg["prune_rate_output"]
    return cfg["prune_rate_conv"] if params_is_conv(model, name) else cfg["prune_rate_fc"]


def params_is_conv(model, name):
    return dict(model.named_parameters())[name].dim() == 4


@torch.no_grad()
def magnitude_prune(model, masks, cfg):
    """Retire, dans chaque couche, `rate` des poids ENCORE présents ayant la plus petite |valeur|."""
    params = dict(model.named_parameters())
    new = {}
    for name, m in masks.items():
        w = params[name].detach().abs().cpu()
        alive = m.bool()
        n_alive = int(alive.sum())
        n_prune = int(round(rate_for(name, model, cfg) * n_alive))
        if n_prune == 0:
            new[name] = m.clone()
            continue
        scores = torch.where(alive, w, torch.full_like(w, float("inf")))
        idx = torch.topk(scores.flatten(), n_prune, largest=False).indices
        flat = m.clone().flatten()
        flat[idx] = 0
        new[name] = flat.view_as(m)
    return new
