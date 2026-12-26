"""Shared plumbing for the re-run experiment scripts (exp_*.py, exp2b_*, exp3/4/56).

Every script: `args = exp_common.parse("<name>", kind="none")`, then
  - args.seed      drives hash split (via the dataset it loads), SMOTE-at-runtime, HEFS, model init
  - args.data_dir  dataset dir (default data/processed/fusion_<kind>_s<seed>)
  - args.out       results/v2/metrics/<name>_s<seed>.json  (results/v2_smoke with --smoke)
  - args.fig_dir   results/v2/figures
Metrics themselves come from metrics_common (no ad-hoc F1 code in the scripts).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import load_config, set_seed, save_json  # noqa: E402
from metrics_common import classification_metrics, f1_eval  # noqa: E402

SMOKE_PER_CLASS = 400  # --smoke: keep at most this many TRAIN rows per class (rare classes kept whole)


def parse(name: str, kind: str = "none", extra=None) -> argparse.Namespace:
    """kind in {none, smart, full, baseline}: picks the default dataset dir template."""
    p = argparse.ArgumentParser(description=name)
    p.add_argument("--seed", type=int, default=42)
    default = "data/processed/baseline_s{seed}" if kind == "baseline" else f"data/processed/fusion_{kind}_s{{seed}}"
    p.add_argument("--data-dir", default=default,
                   help="dataset dir; {seed} is substituted. Default: %(default)s")
    p.add_argument("--results-root", default=None, help="default results/v2 (results/v2_smoke with --smoke)")
    p.add_argument("--smoke", action="store_true", help="tiny subsample + minimal grids (wiring check only)")
    if extra:
        extra(p)
    a = p.parse_args()
    root = Path(a.results_root) if a.results_root else ROOT / ("results/v2_smoke" if a.smoke else "results/v2")
    a.results_root = root if root.is_absolute() else ROOT / root
    a.data_dir = resolve(a.data_dir, a.seed)
    a.out = a.results_root / "metrics" / f"{name}_s{a.seed}.json"
    a.fig_dir = a.results_root / "figures"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.fig_dir.mkdir(parents=True, exist_ok=True)
    return a


def resolve(template: str, seed: int) -> Path:
    d = Path(str(template).format(seed=seed))
    return d if d.is_absolute() else ROOT / d


def seeded_cfg(seed: int, config: str = "config.yaml") -> dict:
    """config.yaml with cfg['seed'] = seed, so HEFSSelector / any cfg['seed'] reader varies with the run."""
    cfg = load_config(str(ROOT / config))
    cfg["seed"] = seed
    set_seed(seed)
    return cfg


def load_dir(d, smoke: bool = False, seed: int = 42) -> dict:
    """Load a preprocessed split dir. Keys: X_/y_ train|val|test, class_names, feat_names, meta."""
    d = Path(d)
    if not d.exists():
        raise FileNotFoundError(f"{d} missing - build it with preprocess_fusion.py / preprocessing.py (see rerun_queue.py)")
    s = {f"{a}_{b}": np.load(d / f"{a}_{b}.npy") for a in "Xy" for b in ("train", "val", "test")}
    meta = json.loads((d / "metadata.json").read_text())
    s.update(class_names=meta["class_names"], feat_names=meta.get("feature_names", []), meta=meta)
    if smoke:
        rng = np.random.RandomState(seed)
        keep = np.concatenate([
            rng.permutation(np.where(s["y_train"] == c)[0])[:SMOKE_PER_CLASS] for c in np.unique(s["y_train"])
        ])
        keep.sort()
        s["X_train"], s["y_train"] = s["X_train"][keep], s["y_train"][keep]
    return s


def metrics(y_true, y_pred, class_names, strict: bool = True) -> dict:
    """metrics_common.classification_metrics plus the flat darknexus/gafgyt/mirai/benign_f1 keys the
    old scripts wrote. strict=True raises if an F1-EVAL class is absent from the test set (a broken
    split must not silently yield a number); strict=False returns f1_eval=None instead."""
    m = classification_metrics(y_true, y_pred, class_names)
    if strict:
        f1_eval(m["per_class_f1"])
    pc = m["per_class_f1"]
    for c in ("DarkNexus", "Gafgyt", "Mirai", "Benign"):
        m[f"{c.lower()}_f1"] = pc.get(c)
    return m


def r4(x):
    return None if x is None else round(float(x), 4)


def save(args, obj) -> Path:
    save_json(obj, str(args.out))
    print(f"[exp_common] saved -> {args.out}")
    return args.out
