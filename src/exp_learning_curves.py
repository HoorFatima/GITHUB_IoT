"""Block H — Learning Curves: train vs test F1-EVAL across data fractions"""
import json, sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from features import score_gini, score_permutation, score_mutual_information, hefs_score
from models.classical import get_model, train_classical
from utils import set_seed, get_logger
import gc
import exp_common as ec

log = get_logger("learning_curves")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
ARGS = ec.parse("learning_curves", kind="none")
SEED = ARGS.seed
FIG  = ARGS.fig_dir

cfg_fs = ec.seeded_cfg(SEED)["feature_selection"]
D      = ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)
fn_all, cn = D["feat_names"], D["class_names"]
X_tr, y_tr, X_te, y_te = D["X_train"], D["y_train"], D["X_test"], D["y_test"]

set_seed(SEED)
log.info("Computing HEFS-20 scores ...")
gini, et = score_gini(X_tr, y_tr, cfg_fs["n_estimators"], SEED)
perm     = score_permutation(X_tr, y_tr, et, cfg_fs["n_repeats_perm"], SEED)
del et; gc.collect()
mi       = score_mutual_information(X_tr, y_tr, SEED)
combined = hefs_score(gini, perm, mi, cfg_fs["w1"], cfg_fs["w2"], cfg_fs["w3"])
idx20    = np.argsort(combined)[::-1][:20].tolist()

FRACTIONS = [0.5, 1.0] if ARGS.smoke else [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
curves = {}
for model_key, label in ([("xgboost", "XGBoost")] if ARGS.smoke else
                         [("xgboost", "XGBoost"), ("rf", "RF"), ("lgbm", "LightGBM")]):
    log.info(f"Learning curve: {label}")
    train_f1s, test_f1s = [], []
    n = len(X_tr)
    for frac in FRACTIONS:
        k = max(50, int(n * frac))
        np.random.seed(SEED)
        idx = np.random.choice(n, k, replace=False)
        Xs, ys = X_tr[idx][:, idx20], y_tr[idx]
        m = get_model(model_key, seed=SEED)
        train_classical(m, Xs, ys)
        # train subsets at small fractions may lack a rare class: strict=False -> None, plotted as NaN
        tr_f1 = ec.metrics(ys, m.predict(Xs), cn, strict=False)["f1_eval"]
        te_f1 = ec.metrics(y_te, m.predict(X_te[:, idx20]), cn)["f1_eval"]
        train_f1s.append(tr_f1); test_f1s.append(te_f1)
        log.info(f"  {label} frac={frac:.1f}: train={tr_f1}  test={te_f1:.3f}")
    curves[label] = {"train": train_f1s, "test": test_f1s}

# Plot
COLORS = {"XGBoost": "#1565C0", "RF": "#2E7D32", "LightGBM": "#C62828"}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
for ax, (label, data) in zip(axes, curves.items()):
    ns = [int(len(X_tr) * f) for f in FRACTIONS]
    ax.plot(ns, [np.nan if v is None else v for v in data["train"]], "o-",  color=COLORS[label], label="Train F1-EVAL", linewidth=2)
    ax.plot(ns, data["test"],  "s--", color=COLORS[label], alpha=0.6, label="Test F1-EVAL", linewidth=2)
    ax.set_xlabel("Training samples"); ax.set_title(label)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.05)
axes[0].set_ylabel("F1-EVAL (macro, 4-class)")
fig.suptitle("Learning Curves — Train vs Test F1-EVAL\n(Fusion No-SMOTE, HEFS-20, seed={SEED})", fontsize=12)
plt.tight_layout()
for ext in ("pdf", "png"):
    plt.savefig(FIG / f"fig_learning_curves_s{SEED}.{ext}")
    log.info(f"Saved fig_learning_curves_s{SEED}.{ext}")
plt.close()

ec.save(ARGS, {"fractions": FRACTIONS, "seed": SEED,
               "n_train_total": int(len(X_tr)),
               "curves": {k: {"train": v["train"], "test": v["test"]} for k, v in curves.items()}})
log.info("Done — fig_learning_curves.pdf/png saved.")
