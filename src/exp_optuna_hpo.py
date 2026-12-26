"""
Block G — Optuna Bayesian HPO
Top-2 classical models (XGBoost, RF) on fusion_no_smote, HEFS-20 features.
50 trials each. Objective: F1-EVAL on validation set.
"""
import json, sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import score_gini, score_permutation, score_mutual_information, hefs_score
from utils import set_seed, get_logger
import exp_common as ec
from models.classical import get_model
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import gc, optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

log = get_logger("optuna_hpo")
ARGS = ec.parse("hpo_results", kind="none")
SEED = ARGS.seed
FIG  = ARGS.fig_dir
HPO  = ARGS.results_root / "hpo"; HPO.mkdir(parents=True, exist_ok=True)

cfg_fs = ec.seeded_cfg(SEED)["feature_selection"]
D      = ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)
cn     = D["class_names"]
X_tr, y_tr, X_val, y_val, X_te, y_te = (D[k] for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))


def f1e(y, pred):
    """F1-EVAL via metrics_common (raises if an evaluable class is missing from y)."""
    return ec.metrics(y, pred, cn)["f1_eval"]


set_seed(SEED)
log.info("Computing HEFS-20 ...")
gini, et = score_gini(X_tr, y_tr, cfg_fs["n_estimators"], SEED)
perm     = score_permutation(X_tr, y_tr, et, cfg_fs["n_repeats_perm"], SEED)
del et; gc.collect()
mi       = score_mutual_information(X_tr, y_tr, SEED)
combined = hefs_score(gini, perm, mi, cfg_fs["w1"], cfg_fs["w2"], cfg_fs["w3"])
idx20    = np.argsort(combined)[::-1][:20].tolist()

Xtr20  = X_tr[:,  idx20]; Xval20 = X_val[:, idx20]; Xte20  = X_te[:,  idx20]
N_TRIALS = 2 if ARGS.smoke else 50
results_hpo = {}

# ── XGBoost study ─────────────────────────────────────────────────
def xgb_objective(trial):
    params = dict(
        n_estimators    = trial.suggest_int("n_estimators", 100, 800),
        max_depth       = trial.suggest_int("max_depth", 3, 10),
        learning_rate   = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        subsample       = trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree= trial.suggest_float("colsample_bytree", 0.6, 1.0),
        min_child_weight= trial.suggest_int("min_child_weight", 1, 10),
        eval_metric="mlogloss", random_state=SEED, n_jobs=8, verbosity=0
    )
    m = XGBClassifier(**params)
    m.fit(Xtr20, y_tr, eval_set=[(Xval20, y_val)], verbose=False)
    return f1e(y_val, m.predict(Xval20))

log.info(f"XGBoost HPO — {N_TRIALS} trials ...")
study_xgb = optuna.create_study(direction="maximize", study_name="xgboost_hpo",
                                  sampler=optuna.samplers.TPESampler(seed=SEED))
study_xgb.optimize(xgb_objective, n_trials=N_TRIALS, n_jobs=1, show_progress_bar=False)
best_xgb = study_xgb.best_params
log.info(f"  XGBoost best: val_f1={study_xgb.best_value:.4f}  params={best_xgb}")

# Retrain with best params and evaluate on test
m_xgb = XGBClassifier(**best_xgb, eval_metric="mlogloss", random_state=SEED, n_jobs=8, verbosity=0)
m_xgb.fit(Xtr20, y_tr)
xgb_test_f1 = f1e(y_te, m_xgb.predict(Xte20))
log.info(f"  XGBoost HPO test F1-EVAL: {xgb_test_f1:.4f}")
results_hpo["xgboost"] = {"best_params": best_xgb, "val_f1": study_xgb.best_value, "test_f1_eval": xgb_test_f1}
json.dump(best_xgb, open(HPO/f"hpo_xgboost_best_params_s{SEED}.json","w"), indent=2)

# ── RF study ──────────────────────────────────────────────────────
def rf_objective(trial):
    params = dict(
        n_estimators   = trial.suggest_int("n_estimators", 100, 600),
        max_depth      = trial.suggest_categorical("max_depth", [None, 10, 20, 30]),
        min_samples_split = trial.suggest_int("min_samples_split", 2, 20),
        max_features   = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
        class_weight   = trial.suggest_categorical("class_weight", ["balanced", None]),
        random_state=SEED, n_jobs=8
    )
    m = RandomForestClassifier(**params)
    m.fit(Xtr20, y_tr)
    return f1e(y_val, m.predict(Xval20))

log.info(f"RF HPO — {N_TRIALS} trials ...")
study_rf = optuna.create_study(direction="maximize", study_name="rf_hpo",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
study_rf.optimize(rf_objective, n_trials=N_TRIALS, n_jobs=1, show_progress_bar=False)
best_rf = study_rf.best_params
log.info(f"  RF best: val_f1={study_rf.best_value:.4f}  params={best_rf}")

m_rf = RandomForestClassifier(**best_rf, random_state=SEED, n_jobs=8)
m_rf.fit(Xtr20, y_tr)
rf_test_f1 = f1e(y_te, m_rf.predict(Xte20))
log.info(f"  RF HPO test F1-EVAL: {rf_test_f1:.4f}")
results_hpo["rf"] = {"best_params": best_rf, "val_f1": study_rf.best_value, "test_f1_eval": rf_test_f1}
json.dump(best_rf, open(HPO/f"hpo_rf_best_params_s{SEED}.json","w"), indent=2)

# Default-hyperparameter baseline: computed HERE on the identical HEFS-20 data + test split
# (no hardcoded or cross-experiment numbers).
log.info("Default-parameter baselines (same data) ...")
set_seed(SEED)
m_def = get_model("xgboost", seed=SEED); m_def.fit(Xtr20, y_tr)
xgb_def_f1 = f1e(y_te, m_def.predict(Xte20)); del m_def
m_def = get_model("rf", seed=SEED); m_def.fit(Xtr20, y_tr)
rf_def_f1 = f1e(y_te, m_def.predict(Xte20)); del m_def
results_hpo["seed"] = SEED

results_hpo["comparison"] = {
    "xgboost_default": xgb_def_f1, "xgboost_hpo": xgb_test_f1, "xgboost_delta": xgb_test_f1 - xgb_def_f1,
    "rf_default": rf_def_f1,       "rf_hpo": rf_test_f1,       "rf_delta": rf_test_f1 - rf_def_f1,
}
ec.save(ARGS, results_hpo)
log.info(f"\nHPO Summary:")
log.info(f"  XGBoost: default={xgb_def_f1:.4f}  HPO={xgb_test_f1:.4f}  Δ={xgb_test_f1-xgb_def_f1:+.4f}")
log.info(f"  RF:      default={rf_def_f1:.4f}  HPO={rf_test_f1:.4f}  Δ={rf_test_f1-rf_def_f1:+.4f}")

# ── HPO comparison bar chart ───────────────────────────────────────
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"savefig.dpi":300,"savefig.bbox":"tight"})

fig, ax = plt.subplots(figsize=(7,4.5))
models_hpo = ["XGBoost","RF"]
defaults = [xgb_def_f1, rf_def_f1]
hpos     = [xgb_test_f1, rf_test_f1]
x = np.arange(2); w=0.35
b1 = ax.bar(x-w/2, defaults, w, label="Default Params", color="#607D8B", alpha=0.85)
b2 = ax.bar(x+w/2, hpos,     w, label=f"Optuna HPO ({N_TRIALS} trials)", color="#1565C0", alpha=0.85)
for b,v in zip(b1,defaults): ax.text(b.get_x()+b.get_width()/2, v+0.005, f"{v:.3f}", ha="center")
for b,v in zip(b2,hpos):     ax.text(b.get_x()+b.get_width()/2, v+0.005, f"{v:.3f}", ha="center")
ax.set_xticks(x); ax.set_xticklabels(models_hpo)
ax.set_ylabel("F1-EVAL (macro, 4-class)")
ax.set_title("Exp 7 — Bayesian HPO vs Default Hyperparameters\n(Fusion No-SMOTE, HEFS-20)")
ax.legend(); ax.grid(True,axis="y",alpha=0.3); ax.set_ylim(0,1.0)
plt.tight_layout()
for ext in ("pdf","png"):
    plt.savefig(FIG/f"fig_hpo_comparison_s{SEED}.{ext}")
    log.info(f"Saved fig_hpo_comparison_s{SEED}.{ext}")
plt.close()

log.info("\nOptuna HPO complete.")
