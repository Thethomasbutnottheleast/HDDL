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


'''def train(model, masks, data, cfg, data_seed, lr=None, log=True):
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
    return result, model'''

def train(model,masks,data,cfg,data_seed,lr=None,log=True,start_iter=0,num_iterations=None,): #nouvelle version
    """Entraîne un modèle masqué. #nouvelle version

    start_iter : itération globale de départ. #nouvelle version
    num_iterations : nombre d'itérations à effectuer. #nouvelle version

    Par défaut, le comportement classique est conservé : #nouvelle version
    entraînement de 0 à cfg["iterations"].#nouvelle version
    """

    lr = lr if lr is not None else cfg["lr"]#nouvelle version

    if num_iterations is None:#nouvelle version
        num_iterations = cfg["iterations"]#nouvelle version

    if num_iterations <= 0:#nouvelle version
        raise ValueError("num_iterations doit être positif.")#nouvelle version

    if start_iter < 0:#nouvelle version
        raise ValueError("start_iter doit être positif ou nul.")#nouvelle version

    masks = {#nouvelle version
        k: v.to(next(model.parameters()).device)#nouvelle version
        for k, v in masks.items()#nouvelle version
        }#nouvelle version

    apply_masks(model, masks)#nouvelle version

    wd = cfg.get("weight_decay", 0.0)#nouvelle version

    if cfg["optimizer"] == "adam":#nouvelle version
        opt = torch.optim.Adam(#nouvelle version
            model.parameters(), lr=lr, weight_decay=wd#nouvelle version
        )#nouvelle version
    else:#nouvelle version
        opt = torch.optim.SGD(model.parameters(),lr=lr,momentum=0.9,weight_decay=wd)#nouvelle version

    # Calendrier basé sur l'itération globale #nouvelle version
    schedule = lr_factor(cfg)#nouvelle version

    x_tr, y_tr = data["train"]#nouvelle version

    batches = batch_iterator(x_tr,y_tr,cfg["batch_size"],data_seed,augment=cfg.get("augment", False),start_iter=start_iter)#nouvelle version

    params = dict(model.named_parameters())#nouvelle version

    curve = []#nouvelle version
    best = {"val_acc": -1.0}#nouvelle version

    t0 = time.time()#nouvelle version
    model.train()#nouvelle version

    for local_it in range(num_iterations):#nouvelle version

        global_it = start_iter + local_it#nouvelle version

        # Même LR que pendant l'entraînement dense initial#nouvelle version
        current_lr = lr * schedule(global_it)#nouvelle version

        for param_group in opt.param_groups:#nouvelle version
            param_group["lr"] = current_lr#nouvelle version

        xb, yb = next(batches)#nouvelle version

        loss = F.cross_entropy(model(xb), yb)#nouvelle version

        opt.zero_grad(set_to_none=True)#nouvelle version
        loss.backward()#nouvelle version

        # Aucun gradient sur les poids élagués#nouvelle version
        for name, m in masks.items():#nouvelle version
            if params[name].grad is not None:#nouvelle version
                params[name].grad.mul_(m)#nouvelle version

        opt.step()#nouvelle version

        # Empêcher le déplacement des poids élagués#nouvelle version
        apply_masks(model, masks)#nouvelle version

        # Évaluation selon l'itération globale#nouvelle version
        current_iter = global_it + 1#nouvelle version
        final_iter = start_iter + num_iterations#nouvelle version

        if (current_iter % cfg["eval_every"] == 0 or current_iter == final_iter):#nouvelle version

            val_acc, val_loss = evaluate(model, *data["val"])#nouvelle version

            test_acc, test_loss = evaluate(model, *data["test"])#nouvelle version

            curve.append({"iter": current_iter,#nouvelle version
                "train_loss": loss.item(),#nouvelle version
                "val_acc": val_acc,#nouvelle version
                "val_loss": val_loss,#nouvelle version
                "test_acc": test_acc})#nouvelle version

            if val_acc > best["val_acc"]:#nouvelle version
                best = {"val_acc": val_acc,#nouvelle version
                    "test_acc": test_acc,#nouvelle version
                    "iter": current_iter}#nouvelle version

    result = {"best_val_acc": best["val_acc"],#nouvelle version
        "test_acc_at_best_val": best["test_acc"],#nouvelle version
        "best_iter": best["iter"],#nouvelle version
        "final_test_acc": curve[-1]["test_acc"],#nouvelle version
        "density": density(masks),#nouvelle version
        "lr": lr,#nouvelle version
        "start_iter": start_iter,#nouvelle version
        "num_iterations": num_iterations,#nouvelle version
        "seconds": round(time.time() - t0, 1),#nouvelle version
        "curve": curve}#nouvelle version

    if log:#nouvelle version
        print(f"    test@best-val={best['test_acc']:.4f} "#nouvelle version
            f"iter={best['iter']} "#nouvelle version
            f"density={result['density']:.4f} "#nouvelle version
            f"({result['seconds']}s)",#nouvelle version
            flush=True)#nouvelle version

    return result, model#nouvelle version
