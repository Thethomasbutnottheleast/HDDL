"""Chargement des données, séparation train/validation fixe, itérateur de batchs sur GPU.

Tout le jeu de données est chargé une fois en mémoire (sur le GPU si disponible) :
c'est beaucoup plus rapide qu'un DataLoader pour d'aussi petites images.
"""
import torch

MEAN_STD = {"cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))}
SHAPES = {"cifar10": (3, 32, 32)}


def _to_tensors(ds, dataset):
    x = torch.tensor(ds.data).float().div(255).permute(0, 3, 1, 2)
    y = torch.tensor(ds.targets)
    mean, std = MEAN_STD[dataset]
    mean = torch.tensor(mean).view(1, -1, 1, 1)
    std = torch.tensor(std).view(1, -1, 1, 1)
    return (x - mean) / std, y


def _fake(dataset, n):
    g = torch.Generator().manual_seed(123)
    x = torch.randn(n, *SHAPES[dataset], generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    # un signal simple pour que l'apprentissage soit possible
    x[torch.arange(n), 0, y, y] += 3.0
    return x, y


def load_data(dataset, data_dir, val_size, device, fake=False):
    """Renvoie dict train/val/test de tensors (x, y). La séparation validation est fixe (seed 0)."""
    if fake:
        x_tr, y_tr = _fake(dataset, 6000)
        x_te, y_te = _fake(dataset, 1000)
    else:
        import torchvision

        cls = {"cifar10": torchvision.datasets.CIFAR10}[dataset]
        x_tr, y_tr = _to_tensors(cls(data_dir, train=True, download=True), dataset)
        x_te, y_te = _to_tensors(cls(data_dir, train=False, download=True), dataset)

    perm = torch.randperm(len(x_tr), generator=torch.Generator().manual_seed(0))
    val_idx, tr_idx = perm[:val_size], perm[val_size:]
    splits = {
        "train": (x_tr[tr_idx], y_tr[tr_idx]),
        "val": (x_tr[val_idx], y_tr[val_idx]),
        "test": (x_te, y_te),
    }
    return {k: (x.to(device), y.to(device)) for k, (x, y) in splits.items()}


def augment_batch(xb, g, pad=4):
    """Augmentation CIFAR standard (Frankle & Carbin, ResNet) : recadrage aléatoire après un
    padding de 4 pixels, et miroir horizontal une fois sur deux. Faite sur le GPU, batch entier."""
    b, c, h, w = xb.shape
    dev = xb.device
    xp = torch.nn.functional.pad(xb, (pad, pad, pad, pad))
    di = torch.randint(0, 2 * pad + 1, (b,), generator=g).to(dev)
    dj = torch.randint(0, 2 * pad + 1, (b,), generator=g).to(dev)
    flip = (torch.rand(b, generator=g) < 0.5).to(dev)
    ar_h = torch.arange(h, device=dev)
    ar_w = torch.arange(w, device=dev)
    rows = (di[:, None] + ar_h)[:, None, :, None]                      # (b, 1, h, 1)
    cols = dj[:, None] + ar_w                                          # (b, w)
    cols = torch.where(flip[:, None], cols.flip(1), cols)[:, None, None, :]  # (b, 1, 1, w)
    bi = torch.arange(b, device=dev)[:, None, None, None]
    ci = torch.arange(c, device=dev)[None, :, None, None]
    return xp[bi, ci, rows, cols]


'''def batch_iterator(x, y, batch_size, seed, augment=False):
    """Itérateur infini ; l'ordre des données (et l'augmentation) dépend uniquement de `seed`."""
    g = torch.Generator().manual_seed(seed)
    n = len(x)
    while True:
        perm = torch.randperm(n, generator=g).to(x.device)
        for i in range(0, n - batch_size + 1, batch_size):
            idx = perm[i : i + batch_size]
            xb = x[idx]
            if augment:
                xb = augment_batch(xb, g)
            yield xb, y[idx]''' #ancienne version (avant rewinding)


def batch_iterator(x, y, batch_size, seed, augment=False, start_iter=0): #nouvelle version
    """Itérateur infini reproductible, avec reprise à une itération donnée."""#nouvelle version
    g = torch.Generator().manual_seed(seed)#nouvelle version
    n = len(x)#nouvelle version

    # Reconstituer exactement la séquence précédente#nouvelle version
    skipped = 0#nouvelle version

    while True:#nouvelle version
        perm = torch.randperm(n, generator=g).to(x.device)#nouvelle version

        for i in range(0, n - batch_size + 1, batch_size):#nouvelle version
            idx = perm[i : i + batch_size]#nouvelle version
            xb = x[idx]#nouvelle version

            if augment:#nouvelle version
                xb = augment_batch(xb, g)#nouvelle version

            if skipped < start_iter:#nouvelle version
                skipped += 1#nouvelle version
                continue#nouvelle version

            yield xb, y[idx]#nouvelle version

