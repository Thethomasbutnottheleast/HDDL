#!/usr/bin/env bash
# Relance toute une expérience : IMP + variantes pour chaque seed, puis l'analyse.
#   bash run_all.sh configs/cifar_resnet20.yaml
#   bash run_all.sh configs/cifar_resnet20.yaml "0 1"      # seulement les seeds 0 et 1
#   bash run_all.sh configs/smoke_test.yaml "" --fake-data   # test du code sans téléchargement
set -euo pipefail
CONFIG=${1:?usage: bash run_all.sh <config> [seeds] [--fake-data]}
SEEDS=${2:-$(python -c "import yaml,sys; print(' '.join(map(str, yaml.safe_load(open('$CONFIG'))['seeds'])))")}
EXTRA=${3:-}

for s in $SEEDS; do
  python scripts/run_imp.py --config "$CONFIG" --seed "$s" $EXTRA
  python scripts/run_variants.py --config "$CONFIG" --seed "$s" $EXTRA
done
python scripts/analyze.py --config "$CONFIG"
