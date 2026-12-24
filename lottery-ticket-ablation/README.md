# Que transmet un lottery ticket ?

Projet HDDL, sujet OPT5 : *Can a pruned network, reset to its initial weights, train as well as the full one?*

**Sous-question :** dans un ticket (masque + poids initiaux θ0), qu'est-ce qui compte vraiment :
le masque, les signes des poids initiaux, ou leurs valeurs exactes ?

## Hypothèses

| | Hypothèse | Réfutée si |
|---|---|---|
| H1 | À 21 % et 8,6 % de poids gardés, le ticket égale le dense (±1 pt) et bat une réinitialisation de plus de 1 pt | ticket ≈ réinit (résultat de Liu et al.) |
| H2 | Garder seulement les signes de θ0 donne une précision équivalente au ticket (IC 95 % dans ±1 pt) | l'IC sort de ±1 pt en défaveur de V2 |
| H3 | Permuter le masque dans chaque couche fait perdre plus de 1 pt | masque permuté ≈ ticket |

## Variantes comparées (même masque m, même seed, même budget)

| Variante | Masque | Poids de départ |
|---|---|---|
| Dense | aucun | θ0 |
| V1 `ticket` | m | θ0 |
| V2 `signs` | m | sign(θ0) · \|θ'\| |
| V3 `magnitudes` | m | \|θ0\| · signes aléatoires |
| V4 `reinit` | m | θ' |
| V5 `permuted` | m permuté dans chaque couche | θ0 |

θ' = nouvelle init de même loi que θ0 (graine `seed + 10000`), la même pour V2, V3 et V4 d'une seed donnée.
Seuls les poids élagables changent ; les biais viennent de θ0, sauf pour V4 (réinit complète).

## Modèle et réglages

Un seul modèle : **ResNet-20 sur CIFAR-10**, dans le cadre de Frankle & Carbin (section 4, annexe I ;
ils l'appellent « ResNet-18 »). Tout est dans `configs/cifar_resnet20.yaml` :

- ResNet-20 : 1 conv, 3 étages de 3 blocs résiduels (16, 32, 64 filtres), average pooling, sortie 10 classes,
  ≈ 271 000 poids, batch norm (jamais élaguée) ;
- CIFAR-10 : 45 000 images d'entraînement, 5 000 de validation, 10 000 de test,
  augmentation par recadrage aléatoire (padding 4) et miroir horizontal ;
- SGD momentum 0,9, weight decay 1e-4, batch 128, 30 000 itérations,
  learning rate 0,1 divisé par 10 à 20 000 puis à 25 000 itérations.

Il faut un GPU (Colab T4).

## Lancer

```bash
pip install -r requirements.txt
python tests/test_variants.py                                   # vérifie les variantes (quelques secondes)
bash run_all.sh configs/smoke_test.yaml "" --fake-data         # vérifie que tout s'enchaîne (< 1 min)
```

**Dense** (réseau complet, sans élagage) :

```bash
python scripts/run_dense.py --config configs/cifar_resnet20.yaml --seed 0                     # lr 0,1 (article : 90,5 %)
python scripts/run_dense.py --config configs/cifar_resnet20.yaml --seed 0 --lr 0.01 --tag lr0.01
python scripts/run_dense.py --config configs/cifar_resnet20.yaml --seed 0 --lr 0.03 --warmup 20000 --tag lr0.03wu
```

Le Dense à 0,1 écrit les mêmes fichiers que le tour 0 de `run_imp.py` : l'IMP le réutilisera.

**Plus tard, IMP et variantes :**

```bash
python scripts/run_imp.py      --config configs/cifar_resnet20.yaml --seed 0   # θ0, masques, V1 et Dense
python scripts/run_variants.py --config configs/cifar_resnet20.yaml --seed 0   # V2 à V5
python scripts/analyze.py      --config configs/cifar_resnet20.yaml            # tableaux + figure
```

**Weight rewinding et learning rate rewinding** (après l'IMP) :

```bash
python scripts/run_rewinding.py --config configs/cifar_resnet20.yaml --seed 0
python scripts/analyze.py       --config configs/cifar_resnet20.yaml --tag rewinding
```

**CIFAR-100** : mêmes commandes avec `configs/cifar100_resnet20.yaml` (les données se téléchargent toutes seules).

Attention : `src/prune.py` élague couche par couche, alors que Frankle & Carbin élaguent ResNet en global.

Les scripts sont **relançables** : un run dont le résultat existe est sauté. Si Colab coupe, relancez la même commande.
Pour ne rien perdre, montez Google Drive et créez des liens symboliques `runs/` et `results/` vers un dossier du Drive
(voir `colab.ipynb`).

## Organisation

```
configs/     un fichier YAML par expérience (modèle, lr, itérations, taux d'élagage, seeds)
src/         models.py, data.py, train.py, prune.py, variants.py, utils.py
scripts/     run_dense.py, run_imp.py (étape 1), run_variants.py (étape 2), run_rewinding.py, analyze.py (étape 3)
tests/       test_variants.py
results/     un JSON par run : <variante>_r<tour>_s<seed>.json (+ summary.csv, comparisons.csv)
figures/     produites uniquement par analyze.py
runs/        θ0, masques, poids entraînés (.pt, environ 1 Mo chacun)
```

Chaque JSON contient la config complète, le commit Git, la précision au meilleur point de validation,
l'itération de ce point, la densité réelle et la courbe d'apprentissage complète.

## Définitions

- **Sparsité** : part des poids gardés. 20 % des poids de convolution restants retirés par tour, couche de sortie
  non élaguée. Tours comparés : 3, 7, 11, 15 → 51 %, 21 %, 8,6 %, 3,5 % des poids de convolution.
- **« Entraîner aussi bien »** : précision de test au meilleur point de validation à 1 point ou moins.
- **Validation** : 5 000 images retirées du jeu d'entraînement (séparation fixe), seulement pour choisir le point d'arrêt.
- **Lecture des écarts** (`comparisons.csv`) : écart apparié à V1 sur les seeds, IC 95 % (t de Student) :
  dans [−1, +1] → équivalente ; sous −1 → moins bonne ; à cheval → non concluant. p-valeurs corrigées par Holm.

## Références

- Frankle & Carbin, *The Lottery Ticket Hypothesis*, ICLR 2019 — https://arxiv.org/abs/1803.03635
- Liu et al., *Rethinking the Value of Network Pruning*, ICLR 2019 — https://arxiv.org/abs/1810.05270
- Zhou et al., *Deconstructing Lottery Tickets*, NeurIPS 2019 — https://arxiv.org/abs/1905.01067
