"""
Exp 4b: HEFS-full vs alternative feature selection methods
Runs XGBoost + RF under 5 FS configs and plots F1-EVAL comparison.
Justifies HEFS as a novel contribution vs Gini-only (professor's method).
"""
import json, sys, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import exp_common as ec
from features import score_gini, score_permutation, score_mutual_information, hefs_score
from models.classical import get_model, train_classical
from utils import set_seed, get_logger

log = get_logger("hefs_ablation")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.titlesize": 12, "savefig.dpi": 300, "savefig.bbox": "tight"})

ARGS = ec.parse("hefs_ablation", kind="none")
SEED = ARGS.seed
FIG  = ARGS.fig_dir

# ── Load data ──────────────────────────────────────────────────────
D    = ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)
cn   = D["class_names"]
X_tr, y_tr, X_te, y_te = D["X_train"], D["y_train"], D["X_test"], D["y_test"]

cfg_fs = ec.seeded_cfg(SEED)["feature_selection"]
K = 20

# ── Pre-compute feature scores ─────────────────────────────────────
set_seed(SEED)
log.info("Scoring Gini ...")
gini, et = score_gini(X_tr, y_tr, cfg_fs["n_estimators"], SEED)
log.info("Scoring Permutation ...")
perm = score_permutation(X_tr, y_tr, et, cfg_fs["n_repeats_perm"], SEED)
del et
import gc; gc.collect()
log.info("Scoring MI ...")
mi = score_mutual_information(X_tr, y_tr, SEED)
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
        f1_eval, f1_dn, f1_gf = mm["f1_eval"], mm["darknexus_f1"], mm["gafgyt_f1"]
        # Key stored as model_key ('xgboost', 'rf') for consistency
        row[model_key] = {"f1_eval": f1_eval, "f1_dn": f1_dn, "f1_gf": f1_gf,
                          "f1_macro": mm["f1_macro"], "per_class_f1": mm["per_class_f1"]}
        log.info(f"  {label}: F1-EVAL={f1_eval}  DarkNexus={f1_dn}  Gafgyt={f1_gf}")
    results[cfg_name] = row

# ── Save ───────────────────────────────────────────────────────────
ec.save(ARGS, results)

# ── Plot ───────────────────────────────────────────────────────────
cfg_names = list(results.keys())
x = np.arange(len(cfg_names))
w = 0.35

for metric, metric_label in [("f1_eval", "F1-EVAL (macro, 4-class)"),
                              ("f1_dn",   "DarkNexus F1"),
                              ("f1_gf",   "Gafgyt F1")]:
    vals_xgb = [results[c]["xgboost"][metric] or 0 for c in cfg_names]
    vals_rf  = [results[c]["rf"][metric] or 0 for c in cfg_names]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - w/2, vals_xgb, w, label="XGBoost", color="#1565C0", alpha=0.85)
    b2 = ax.bar(x + w/2, vals_rf,  w, label="RF",       color="#2E7D32", alpha=0.85)

    for b, v in zip(b1, vals_xgb):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    for b, v in zip(b2, vals_rf):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(cfg_names, rotation=15, ha="right")
    ax.set_ylabel(metric_label)
    ax.set_title(f"Feature Selection Comparison — {metric_label}\n(Fusion No-SMOTE, K=20, seed={SEED})")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, min(1.0, max(vals_xgb + vals_rf) + 0.15))

    # Highlight HEFS-full bar pair
    ax.axvspan(-0.5, 0.5, alpha=0.08, color="gold", label="HEFS-full region")

    plt.tight_layout()
    suffix = {"f1_eval": "f1eval", "f1_dn": "darknexus", "f1_gf": "gafgyt"}[metric]
    for ext in ("pdf", "png"):
        plt.savefig(FIG / f"fig14_hefs_ablation_{suffix}_s{SEED}.{ext}")
        log.info(f"Saved fig14_hefs_ablation_{suffix}_s{SEED}.{ext}")
    plt.close()

log.info("\nHEFS ablation complete.")
