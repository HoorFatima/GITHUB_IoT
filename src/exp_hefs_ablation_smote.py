"""
Exp 4c: HEFS-full vs alternative feature selection methods WITH SMOTE
========================================================================

Addresses Professor Review Issue #1:
"Why should HEFS be adopted if No-Selection > HEFS and MI-only > HEFS?"

The original HEFS ablation (exp_hefs_ablation.py) ran on fusion_no_smote —
an unfair context for HEFS, which was designed for the SMOTE-enabled pipeline.
This script repeats the ablation on the CORRECT context: SMOTE-balanced fusion.

Usage:
  venv312/Scripts/python src/exp_hefs_ablation_smote.py --seed 42   # reads data/processed/fusion_smart_s<seed>

Outputs:
  results/v2/metrics/hefs_ablation_smote_s<seed>.json
  results/v2/figures/fig14b_hefs_ablation_smote_{f1eval,darknexus,gafgyt}_s<seed>.{pdf,png}
"""
import json, sys, numpy as np, gc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import exp_common as ec
from features import score_gini, score_permutation, score_mutual_information, hefs_score
from models.classical import get_model, train_classical
from utils import set_seed, get_logger, save_json

log = get_logger("hefs_ablation_smote")
ARGS = ec.parse("hefs_ablation_smote", kind="smart")
SEED = ARGS.seed
FIG  = ARGS.fig_dir

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.titlesize": 12, "savefig.dpi": 300, "savefig.bbox": "tight"})

# ── Load SMOTE fusion data ─────────────────────────────────────────
D    = ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)
cn   = D["class_names"]
X_tr, y_tr, X_te, y_te = D["X_train"], D["y_train"], D["X_test"], D["y_test"]

log.info(f"Loaded SMOTE fusion data: X_tr={X_tr.shape}, X_te={X_te.shape}")
log.info(f"Classes: {cn}")
log.info(f"Train class dist: {dict(zip(*np.unique(y_tr, return_counts=True)))}")
log.info(f"Test  class dist: {dict(zip(*np.unique(y_te, return_counts=True)))}")

cfg_fs = ec.seeded_cfg(SEED)["feature_selection"]
K = 20

# ── Pre-compute feature scores on SMOTE-balanced training data ─────
set_seed(SEED)
log.info("Scoring Gini ...")
gini, et = score_gini(X_tr, y_tr, cfg_fs["n_estimators"], SEED)
log.info("Scoring Permutation ...")
perm = score_permutation(X_tr, y_tr, et, cfg_fs["n_repeats_perm"], SEED)
del et; gc.collect()
log.info("Scoring MI ...")
mi       = score_mutual_information(X_tr, y_tr, SEED)
combined = hefs_score(gini, perm, mi, cfg_fs["w1"], cfg_fs["w2"], cfg_fs["w3"])

def top_k(arr, k=K):
    return np.argsort(arr)[::-1][:k].tolist()

configs = {
    "HEFS-full":    top_k(combined),
    "Gini-only":    top_k(gini),
    "Perm-only":    top_k(perm),
    "MI-only":      top_k(mi),
    "No-selection": list(range(X_tr.shape[1])),
}

# ── Run experiments ────────────────────────────────────────────────
results = {}
for cfg_name, idx in configs.items():
    log.info(f"\n=== {cfg_name} ({len(idx)} features) ===")
    row = {}
    for model_key, label in [("xgboost", "XGBoost"), ("rf", "RF")]:
        m = get_model(model_key, seed=SEED)
        train_classical(m, X_tr[:, idx], y_tr)
        mm = ec.metrics(y_te, m.predict(X_te[:, idx]), cn)
        row[model_key] = {k: mm[k] for k in ("f1_eval", "f1_macro", "darknexus_f1", "gafgyt_f1",
                                             "per_class_f1", "support")}
        log.info(f"  {label}: F1-EVAL={mm['f1_eval']}  F1-macro={mm['f1_macro']:.4f}  "
                 f"DarkNexus={mm['darknexus_f1']}  Gafgyt={mm['gafgyt_f1']}")
    results[cfg_name] = row

# ── Summary table ──────────────────────────────────────────────────
print("\n" + "="*80)
print("  HEFS ABLATION (SMOTE CONTEXT) — fair comparison for all FS methods")
print("="*80)
print(f"  {'Config':<20} {'XGB F1-EVAL':>13} {'RF F1-EVAL':>12} "
      f"{'XGB DarkNexus':>15} {'RF DarkNexus':>13}")
print("  " + "─"*74)
for cfg_name, row in results.items():
    marker = "  ← HEFS" if cfg_name == "HEFS-full" else ""
    print(f"  {cfg_name:<20} {str(row['xgboost']['f1_eval']):>13} "
          f"{str(row['rf']['f1_eval']):>12} "
          f"{str(row['xgboost']['darknexus_f1']):>15} "
          f"{str(row['rf']['darknexus_f1']):>13}{marker}")
print("="*80)
print("  Context: SMOTE-enabled fusion data (correct evaluation context for HEFS)")
print("  Cf. exp_hefs_ablation.py: no-SMOTE context showed No-selection > HEFS,")
print("  which was misleading — majority class dominance inflated no-FS results.")

# ── Save ───────────────────────────────────────────────────────────
ec.save(ARGS, results)

# ── Figures ────────────────────────────────────────────────────────
cfg_names = list(results.keys())
x = np.arange(len(cfg_names))
w = 0.35

for metric, metric_label in [
    ("f1_eval",      "F1-EVAL (Benign, DarkNexus, Gafgyt, Mirai)"),
    ("darknexus_f1", "DarkNexus-F1"),
    ("gafgyt_f1",    "Gafgyt-F1"),
]:
    vals_xgb = [results[c]["xgboost"].get(metric) or 0 for c in cfg_names]
    vals_rf  = [results[c]["rf"].get(metric) or 0      for c in cfg_names]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    b1 = ax.bar(x - w/2, vals_xgb, w, label="XGBoost", color="#1565C0", alpha=0.85)
    b2 = ax.bar(x + w/2, vals_rf,  w, label="RF",       color="#2E7D32", alpha=0.85)

    for b, v in zip(b1, vals_xgb):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.3f}",
                ha="center", fontsize=8)
    for b, v in zip(b2, vals_rf):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.3f}",
                ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(cfg_names, rotation=15, ha="right")
    ax.set_ylabel(metric_label)
    ax.set_title(
        f"Feature Selection Comparison — {metric_label}\n"
        f"(Fusion + SMOTE, K=20, seed={SEED})  — Correct HEFS evaluation context"
    )
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, min(1.05, max(vals_xgb + vals_rf) + 0.15))
    ax.axvspan(-0.5, 0.5, alpha=0.08, color="gold")

    plt.tight_layout()
    suffix = {"f1_eval": "f1eval", "darknexus_f1": "darknexus", "gafgyt_f1": "gafgyt"}[metric]
    for ext in ("pdf", "png"):
        plt.savefig(FIG / f"fig14b_hefs_ablation_smote_{suffix}_s{SEED}.{ext}")
        log.info(f"  Saved fig14b_hefs_ablation_smote_{suffix}_s{SEED}.{ext}")
    plt.close()

log.info("\nHEFS ablation (SMOTE context) complete.")
