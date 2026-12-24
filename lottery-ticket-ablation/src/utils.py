"""Configs, chemins et sauvegardes. Un fichier JSON par run : results/<exp>/<variante>_r<tour>_s<seed>.json"""
import json
import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return cfg


def exp_dir(cfg, tag=""):
    name = cfg["name"] + (f"_{tag}" if tag else "")
    return ROOT / "results" / name


def run_dir(cfg, seed):
    """θ0, masques et poids entraînés (fichiers .pt)."""
    d = ROOT / "runs" / cfg["name"] / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def result_path(cfg, variant, rnd, seed, tag=""):
    d = exp_dir(cfg, tag)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{variant}_r{rnd:02d}_s{seed}.json"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def save_result(path, result, meta):
    out = {**meta, **result, "git_commit": git_commit()}
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, path)
