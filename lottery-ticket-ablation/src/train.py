"""Entraînement d'un réseau masqué, avec arrêt au meilleur point de validation."""
import time

import torch
import torch.nn.functional as F

from .data import batch_iterator


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def apply_masks(model, masks):
    params = dict(model.named_parameters())
    for name, m in masks.items():
        params[name].mul_(m)


@torch.no_grad()
def evaluate(model, x, y, batch_size=2000):
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, len(x), batch_size):
        out = model(x[i : i + batch_size])
        loss += F.cross_entropy(out, y[i : i + batch_size], reduction="sum").item()
        correct += (out.argmax(1) == y[i : i + batch_size]).sum().item()
    model.train()
    return correct / len(x), loss / len(x)


def lr_factor(cfg):
    """Multiplicateur du learning rate à l'itération `it` (compte à partir de 0).

    - warmup_iters : montée linéaire de 0 au learning rate choisi (Frankle & Carbin, ResNet à 0,03) ;
    - lr_milestones : le learning rate est multiplié par lr_gamma à chacune de ces itérations
      (ResNet-20 : divisé par 10 à 20 000 puis à 25 000).
    Sans ces clés dans la config, le learning rate reste constant.
    """
    warmup = cfg.get("warmup_iters", 0)
    milestones = cfg.get("lr_milestones", [])
    gamma = cfg.get("lr_gamma", 0.1)

    def f(it):
        factor = gamma ** sum(it >= m for m in milestones)
        if warmup and it < warmup:
            factor *= (it + 1) / warmup
        return factor

    return f


def density(masks):
    kept = sum(m.sum().item() for m in masks.values())
    total = sum(m.numel() for m in masks.values())
    return kept / total


def train(model, masks, data, cfg, data_seed, lr=None, log=True):
    """Entraîne `model` (déjà initialisé) en gardant à zéro les poids hors masque.

    data_seed fixe l'ordre des batchs. Renvoie un dict de résultats et le modèle entraîné.
    """
    lr = lr if lr is not None else cfg["lr"]
    masks = {k: v.to(next(model.parameters()).device) for k, v in masks.items()}
    apply_masks(model, masks)

    wd = cfg.get("weight_decay", 0.0)
    if cfg["optimizer"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(cfg))

    x_tr, y_tr = data["train"]
    batches = batch_iterator(x_tr, y_tr, cfg["batch_size"], data_seed,
                             augment=cfg.get("augment", False))
    params = dict(model.named_parameters())

    curve = []
    best = {"val_acc": -1.0}
    t0 = time.time()
    model.train()
    for it in range(1, cfg["iterations"] + 1):
        xb, yb = next(batches)
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for name, m in masks.items():  # pas de gradient sur les poids élagués
            params[name].grad.mul_(m)
        opt.step()
        sched.step()
        apply_masks(model, masks)  # Adam peut déplacer un poids nul : on le remet à zéro

        if it % cfg["eval_every"] == 0 or it == cfg["iterations"]:
            val_acc, val_loss = evaluate(model, *data["val"])
            test_acc, test_loss = evaluate(model, *data["test"])
            curve.append(
                {"iter": it, "train_loss": loss.item(), "val_acc": val_acc,
                 "val_loss": val_loss, "test_acc": test_acc}
            )
            if val_acc > best["val_acc"]:
                best = {"val_acc": val_acc, "test_acc": test_acc, "iter": it}

    result = {
        "best_val_acc": best["val_acc"],
        "test_acc_at_best_val": best["test_acc"],
        "best_iter": best["iter"],
        "final_test_acc": curve[-1]["test_acc"],
        "density": density(masks),
        "lr": lr,
        "seconds": round(time.time() - t0, 1),
        "curve": curve,
    }
    if log:
        print(f"    test@best-val={best['test_acc']:.4f}  iter={best['iter']}  "
              f"density={result['density']:.4f}  ({result['seconds']}s)", flush=True)
    return result, model
