"""
features.py — HEFS (Hybrid Ensemble Feature Scoring) Algorithm

Novel feature selection combining:
  - Gini Importance (ExtraTreesClassifier)
  - Permutation Importance
  - Mutual Information (mutual_info_classif)
  - mRMR-style Redundancy Penalty

HEFS Score formula per feature i:
  HEFS_i = w1 * Gini_i + w2 * Perm_i + w3 * MI_i

Greedy selection with redundancy penalty:
  For each candidate feature c not yet in selected set S:
    redundancy(c) = max_{s in S} |corr(c, s)|
    adjusted_score(c) = HEFS_c - λ * redundancy(c)
  Select feature with highest adjusted_score.

Ablation configs (for Experiment 4):
  hefs_full         → all three components + redundancy
  hefs_no_redundancy → HEFS score only, no greedy penalty
  gini_only         → professor's method (ExtraTrees Gini)
  perm_only         → permutation importance only
  mi_only           → mutual information only
  top_k_10          → HEFS full but K=10
  top_k_30          → HEFS full but K=30
  no_fs             → all features (no selection)

Usage:
  from features import HEFSSelector
  sel = HEFSSelector(cfg)
  sel.fit(X_train, y_train, feature_names)
  X_train_sel = sel.transform(X_train)
  X_val_sel   = sel.transform(X_val)
  X_test_sel  = sel.transform(X_test)
"""

import os as _os  # suppress joblib child-process warning spam before any sklearn import
_os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning:sklearn")

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Optional
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils import get_logger, save_json, Timer, safe_n_jobs

N_JOBS = safe_n_jobs(0.30)   # ~8 of 28 cores — capped for 20GB RAM headroom
# Memory math: 8 workers × 2.8M rows × 28 features × 8 bytes ≈ 5 GB parallel overhead
# Leaves ~15 GB free for OS + user's concurrent workloads.
# HEFS Gini ExtraTrees uses its own cap to prevent OOM:
# 22 workers × 2.8M rows × 28 features × 8 bytes ≈ 13.8 GB — too much when residual
# RF memory is still resident. 8 workers ≈ 5 GB — safe across all transitions.
HEFS_N_JOBS = max(1, min(8, safe_n_jobs(0.30)))  # ~8 cores, memory-safe for HEFS

log = get_logger("features")


# ──────────────────────────────────────────────────────────
# Score normalization
# ──────────────────────────────────────────────────────────

def _normalize(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]. Handles constant arrays."""
    rng = arr.max() - arr.min()
    if rng == 0:
        return np.zeros_like(arr)
    return (arr - arr.min()) / rng


# ──────────────────────────────────────────────────────────
# Sub-scorers
# ──────────────────────────────────────────────────────────

def score_gini(X: np.ndarray, y: np.ndarray,
               n_estimators: int = 200, seed: int = 42) -> np.ndarray:
    """
    Gini importance from ExtraTreesClassifier.
    Professor's method (Khanday et al. 2024) — included as C1 component.
    Returns normalized importances [0,1].

    NOTE: Subsampled to 200K rows for memory efficiency.
    Feature rankings are empirically stable (identical 20 features selected
    across all 60 prior runs on the full 2.8M set).
    """
    # ── Stratified subsample: trees on 2.8M rows create O(n) nodes per tree
    # (each ~269 MB at min_samples_leaf=1), totalling >13 GB for 50 trees.
    # Subsample to 200K → same rankings, ~14× less peak RAM.
    GINI_MAX_SAMPLES = 200_000
    if X.shape[0] > GINI_MAX_SAMPLES:
        rng = np.random.RandomState(seed)
        classes, counts = np.unique(y, return_counts=True)
        idx = np.concatenate([
            rng.choice(np.where(y == c)[0],
                       max(1, int(GINI_MAX_SAMPLES * cnt / len(y))),
                       replace=False)
            for c, cnt in zip(classes, counts)
        ])
        X_g, y_g = X[idx], y[idx]
        log.info(f"  Scoring Gini (ExtraTrees n={n_estimators}, "
                 f"n_jobs={HEFS_N_JOBS}, subsample={len(X_g):,}/{X.shape[0]:,}) ...")
    else:
        X_g, y_g = X, y
        log.info(f"  Scoring Gini (ExtraTrees n={n_estimators}, n_jobs={HEFS_N_JOBS}) ...")

    et = ExtraTreesClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=HEFS_N_JOBS)
    et.fit(X_g, y_g)
    scores = et.feature_importances_
    return _normalize(scores), et



def score_permutation(X: np.ndarray, y: np.ndarray,
                      estimator, n_repeats: int = 10, seed: int = 42) -> np.ndarray:
    """
    Permutation importance using the already-fitted ExtraTrees estimator.
    More reliable than Gini for correlated features.
    Returns normalized importances [0,1].
    """
    log.info(f"  Scoring Permutation (n_repeats={n_repeats}) ...")
    # Use sample for speed: max 20K rows
    if X.shape[0] > 20_000:
        idx = np.random.RandomState(seed).choice(X.shape[0], 20_000, replace=False)
        X_s, y_s = X[idx], y[idx]
    else:
        X_s, y_s = X, y
    result = permutation_importance(estimator, X_s, y_s,
                                    n_repeats=n_repeats, random_state=seed,
                                    n_jobs=1)   # n_jobs>1 causes PicklingError in Py3.14
    scores = result.importances_mean
    # Clip negative (feature hurts more than helps) to 0
    scores = np.clip(scores, 0, None)
    return _normalize(scores)


def score_mutual_information(X: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Mutual information between each feature and the target.
    Non-parametric — captures non-linear relationships.
    Returns normalized scores [0,1].
    """
    log.info("  Scoring Mutual Information ...")
    # Sample for speed: max 50K rows
    if X.shape[0] > 50_000:
        idx = np.random.RandomState(seed).choice(X.shape[0], 50_000, replace=False)
        X_s, y_s = X[idx], y[idx]
    else:
        X_s, y_s = X, y
    scores = mutual_info_classif(X_s, y_s, random_state=seed)
    return _normalize(scores)


# ──────────────────────────────────────────────────────────
# HEFS Core Algorithm
# ──────────────────────────────────────────────────────────

def hefs_score(gini: np.ndarray, perm: np.ndarray, mi: np.ndarray,
               w1: float = 0.3333, w2: float = 0.3333, w3: float = 0.3334) -> np.ndarray:
    """
    Equation (1): HEFS_i = w1 * Gini_i + w2 * Perm_i + w3 * MI_i
    All inputs must already be normalized to [0,1].
    """
    return w1 * gini + w2 * perm + w3 * mi


def greedy_select_with_redundancy(scores: np.ndarray,
                                   X: np.ndarray,
                                   top_k: int,
                                   lambda_red: float = 0.5,
                                   seed: int = 42) -> list:
    """
    Equation (2): Greedy selection with mRMR-style redundancy penalty.

    For each step:
      adjusted_score(c) = HEFS_c - λ * max_{s in S} |corr(c, s)|

    Returns: list of selected feature indices (length = top_k)
    """
    n_features = len(scores)
    # Compute correlation matrix (on sample for speed)
    if X.shape[0] > 30_000:
        idx = np.random.RandomState(seed).choice(X.shape[0], 30_000, replace=False)
        X_corr = X[idx]
    else:
        X_corr = X

    # Use pandas for efficient correlation
    corr_matrix = np.abs(np.corrcoef(X_corr.T))
    np.fill_diagonal(corr_matrix, 0)  # No self-correlation

    selected = []
    remaining = list(range(n_features))

    # First feature: simply highest HEFS score
    first = int(np.argmax(scores))
    selected.append(first)
    remaining.remove(first)

    for _ in range(top_k - 1):
        if not remaining:
            break
        best_idx = None
        best_score = -np.inf
        for c in remaining:
            if selected:
                red = max(corr_matrix[c, s] for s in selected)
            else:
                red = 0.0
            adj = scores[c] - lambda_red * red
            if adj > best_score:
                best_score = adj
                best_idx = c
        selected.append(best_idx)
        remaining.remove(best_idx)

    return selected


# ──────────────────────────────────────────────────────────
# HEFSSelector class
# ──────────────────────────────────────────────────────────

class HEFSSelector:
    """
    Scikit-learn-compatible HEFS feature selector.

    Parameters
    ----------
    cfg : dict
        Config dict (from config.yaml), must contain 'feature_selection' section.
    method : str
        Override the method from cfg. One of:
        'hefs' | 'hefs_no_redundancy' | 'gini_only' | 'perm_only' |
        'mi_only' | 'no_fs'
    top_k : int | None
        Override top_k from cfg.
    seed : int | None
        random_state for all HEFS stages (default: cfg['seed']).
    """

    def __init__(self, cfg: dict, method: str = None, top_k: int = None,
                 modality_budget: dict = None, seed: int = None):
        fs_cfg = cfg["feature_selection"]
        self.method     = method or fs_cfg["method"]
        self.top_k      = top_k  or fs_cfg["top_k"]
        self.w1         = fs_cfg["w1"]
        self.w2         = fs_cfg["w2"]
        self.w3         = fs_cfg["w3"]
        self.lambda_red = fs_cfg["lambda_red"]
        self.n_est      = fs_cfg["n_estimators"]
        self.n_repeats  = fs_cfg["n_repeats_perm"]
        # random_state for every HEFS stage; caller's seed wins over the config default
        self.seed       = cfg["seed"] if seed is None else seed

        # Exp 2B: Modality-constrained budget.
        # Dict mapping modality prefix → max features to select.
        # Example: {'pcap': 10, 'sar': 10}
        # Features are identified by prefix match on feature names.
        # If None: unconstrained (original behaviour).
        self.modality_budget = modality_budget

        # Fitted attributes
        self.selected_indices_: list = []
        self.selected_features_: list = []
        self.scores_dict_: dict = {}
        # _et_model intentionally not kept: freed immediately after permutation scoring

    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_names: Optional[list] = None) -> "HEFSSelector":
        """
        Fit HEFS on training data.
        X must be scaled (step 9 output) and SMOTE-applied (step 10 output).
        """
        n_features = X.shape[1]
        if feature_names is None:
            feature_names = [f"f{i}" for i in range(n_features)]

        log.info(f"[HEFS] Fitting: method={self.method}, top_k={self.top_k}, "
                 f"n_features={n_features}")

        with Timer() as t:
            if self.method == "no_fs":
                self.selected_indices_ = list(range(n_features))
                self.selected_features_ = feature_names
                log.info("[HEFS] No feature selection — using all features")
                return self

            # ── Step A: Gini ──
            gini_scores, et = score_gini(X, y, self.n_est, self.seed)

            # ── Step B: Permutation ──
            if self.method in ("hefs", "hefs_no_redundancy", "perm_only"):
                perm_scores = score_permutation(X, y, et, self.n_repeats, self.seed)
            else:
                perm_scores = np.zeros(n_features)

            # Free the large ExtraTrees model immediately — it is not needed
            # after permutation scoring. On 2.8M rows, 200 trees can occupy
            # several GB; releasing here keeps peak RAM within the 20 GB cap.
            import gc as _gc
            del et
            _gc.collect()

            # ── Step C: Mutual Information ──
            if self.method in ("hefs", "hefs_no_redundancy", "mi_only"):
                mi_scores = score_mutual_information(X, y, self.seed)
            else:
                mi_scores = np.zeros(n_features)

            # ── Step D: Combine ──
            if self.method == "gini_only":
                combined = gini_scores
            elif self.method == "perm_only":
                combined = perm_scores
            elif self.method == "mi_only":
                combined = mi_scores
            else:
                combined = hefs_score(gini_scores, perm_scores, mi_scores,
                                      self.w1, self.w2, self.w3)

            # ── Step E: Select ──
            if self.modality_budget is not None:
                # Modality-constrained selection (Exp 2B).
                # For each modality prefix, pick top-budget[mod] features by score.
                # Feature i belongs to modality whose prefix is a substring of feature_names[i].
                log.info(f"[HEFS] Modality-constrained selection: budget={self.modality_budget}")
                ranked_all = np.argsort(combined)[::-1].tolist()  # all features, best first
                used_per_mod = {mod: 0 for mod in self.modality_budget}
                used_per_mod["other"] = 0
                other_budget = self.top_k - sum(self.modality_budget.values())
                selected = []
                for idx in ranked_all:
                    name = feature_names[idx]
                    matched = False
                    for mod, budget in self.modality_budget.items():
                        if name.startswith(mod):
                            if used_per_mod[mod] < budget:
                                selected.append(idx)
                                used_per_mod[mod] += 1
                                matched = True
                            break
                    if not matched and other_budget > 0:
                        if used_per_mod["other"] < other_budget:
                            selected.append(idx)
                            used_per_mod["other"] += 1
                    if len(selected) >= self.top_k:
                        break
                self.selected_indices_ = selected
                log.info(f"  Modality counts: { {m: c for m,c in used_per_mod.items()} }")
            elif self.method in ("hefs",) and self.lambda_red > 0:
                self.selected_indices_ = greedy_select_with_redundancy(
                    combined, X, self.top_k, self.lambda_red, self.seed
                )
            else:
                # Simple top-K by score
                self.selected_indices_ = np.argsort(combined)[::-1][:self.top_k].tolist()

            self.selected_features_ = [feature_names[i] for i in self.selected_indices_]

            # ── Store scores ──
            self.scores_dict_ = {
                "feature_names":    feature_names,
                "gini":             gini_scores.tolist(),
                "permutation":      perm_scores.tolist(),
                "mutual_info":      mi_scores.tolist(),
                "hefs_combined":    combined.tolist(),
                "selected_indices": self.selected_indices_,
                "selected_features": self.selected_features_,
                "method":           self.method,
                "top_k":            self.top_k,
                "modality_budget":  self.modality_budget,
            }

        log.info(f"[HEFS] Done in {t} | Selected {len(self.selected_features_)} features:")
        log.info(f"  {self.selected_features_}")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Select columns from X using fitted indices."""
        if not self.selected_indices_:
            raise RuntimeError("Call fit() before transform()")
        return X[:, self.selected_indices_]

    def fit_transform(self, X: np.ndarray, y: np.ndarray,
                      feature_names: Optional[list] = None) -> np.ndarray:
        self.fit(X, y, feature_names)
        return self.transform(X)

    def save(self, path: str) -> None:
        """Save the fitted selector and scores to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path.with_suffix(".pkl"), "wb") as f:
            pickle.dump(self, f)
        save_json(self.scores_dict_, str(path.with_suffix(".json")))
        log.info(f"[HEFS] Saved selector to {path.with_suffix('.pkl')}")

    @classmethod
    def load(cls, path: str) -> "HEFSSelector":
        with open(Path(path).with_suffix(".pkl"), "rb") as f:
            return pickle.load(f)


# ──────────────────────────────────────────────────────────
# SHAP-based post-hoc explainability
# ──────────────────────────────────────────────────────────

def compute_shap_values(model, X: np.ndarray,
                        feature_names: list,
                        class_names: list,
                        output_dir: str,
                        max_samples: int = 1000) -> None:
    """
    Compute SHAP values for a fitted model and save:
      - Global beeswarm plot (fig12)
      - Per-class SHAP bar plots (fig13)
    """
    import shap, matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Sample for speed
    if X.shape[0] > max_samples:
        idx = np.random.RandomState(42).choice(X.shape[0], max_samples, replace=False)
        X_shap = X[idx]
    else:
        X_shap = X

    log.info(f"[SHAP] Computing SHAP values on {X_shap.shape[0]} samples ...")
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)
    except Exception:
        log.warning("[SHAP] TreeExplainer failed, falling back to KernelExplainer (slow)")
        background = shap.sample(X_shap, min(100, X_shap.shape[0]))
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X_shap)

    # Global beeswarm
    if isinstance(shap_values, list):
        # Multi-class: average absolute across classes
        mean_shap = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        mean_shap = np.abs(shap_values)

    fig, ax = plt.subplots(figsize=(10, 8))
    feature_importance = mean_shap.mean(axis=0)
    order = np.argsort(feature_importance)[::-1][:20]
    ax.barh(range(len(order)),
            feature_importance[order][::-1],
            color="steelblue")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feature_names[i] for i in order[::-1]], fontsize=9)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Global SHAP Feature Importance (Top-20)")
    plt.tight_layout()
    for ext in ["png", "pdf"]:
        plt.savefig(out / f"fig12_shap_global.{ext}", dpi=300, bbox_inches="tight")
    plt.close()
    log.info("[SHAP] fig12_shap_global saved")

    # Per-class bar plots (only if shap_values is list)
    if isinstance(shap_values, list) and len(shap_values) == len(class_names):
        fig, axes = plt.subplots(1, len(class_names),
                                  figsize=(4 * len(class_names), 5), sharey=True)
        if len(class_names) == 1:
            axes = [axes]
        for i, (cls, sv) in enumerate(zip(class_names, shap_values)):
            fi = np.abs(sv).mean(axis=0)
            top_idx = np.argsort(fi)[::-1][:10]
            axes[i].barh(range(len(top_idx)),
                         fi[top_idx][::-1], color="coral")
            axes[i].set_yticks(range(len(top_idx)))
            axes[i].set_yticklabels([feature_names[j] for j in top_idx[::-1]], fontsize=7)
            axes[i].set_title(cls, fontsize=9)
            axes[i].set_xlabel("|SHAP|")
        plt.suptitle("Per-Class SHAP Importance (Top-10 Features)", fontsize=12)
        plt.tight_layout()
        for ext in ["png", "pdf"]:
            plt.savefig(out / f"fig13_shap_per_class.{ext}", dpi=300, bbox_inches="tight")
        plt.close()
        log.info("[SHAP] fig13_shap_per_class saved")


# ──────────────────────────────────────────────────────────
# Ablation config factory
# ──────────────────────────────────────────────────────────

ABLATION_CONFIGS = {
    "hefs_k20":          {"method": "hefs",              "top_k": 20},
    "hefs_k10":          {"method": "hefs",              "top_k": 10},
    "hefs_k30":          {"method": "hefs",              "top_k": 30},
    "hefs_no_redundancy":{"method": "hefs_no_redundancy","top_k": 20},
    "gini_only":         {"method": "gini_only",         "top_k": 20},
    "perm_only":         {"method": "perm_only",         "top_k": 20},
    "mi_only":           {"method": "mi_only",           "top_k": 20},
    "no_fs":             {"method": "no_fs",             "top_k": None},
}


def get_ablation_selector(cfg: dict, ablation_name: str, seed: int = None) -> HEFSSelector:
    """Return a HEFSSelector configured for a specific ablation."""
    if ablation_name not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown ablation: {ablation_name}. "
                         f"Choose from {list(ABLATION_CONFIGS)}")
    overrides = ABLATION_CONFIGS[ablation_name]
    return HEFSSelector(cfg, method=overrides["method"], top_k=overrides["top_k"], seed=seed)


# ──────────────────────────────────────────────────────────
# Smoke test
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

    from utils import load_config, set_seed
    set_seed(42)

    log.info("Loading preprocessed baseline splits for HEFS smoke test ...")
    cfg = load_config("config.yaml")

    X_train = np.load("data/processed/baseline/X_train.npy")
    y_train = np.load("data/processed/baseline/y_train.npy")
    X_val   = np.load("data/processed/baseline/X_val.npy")
    X_test  = np.load("data/processed/baseline/X_test.npy")

    import json
    with open("data/processed/baseline/metadata.json") as f:
        meta = json.load(f)
    feature_names = meta["feature_names"]
    class_names   = meta["class_names"]

    log.info(f"Train: {X_train.shape}, y: {np.unique(y_train, return_counts=True)}")

    # Subsample for speed
    idx = np.random.RandomState(42).choice(len(X_train), min(20_000, len(X_train)), replace=False)
    X_s, y_s = X_train[idx], y_train[idx]

    sel = HEFSSelector(cfg)
    sel.fit(X_s, y_s, feature_names=feature_names)
    X_sel = sel.transform(X_test)

    log.info(f"X_test after HEFS: {X_test.shape} → {X_sel.shape}")
    log.info(f"Selected features: {sel.selected_features_}")
    sel.save("results/metrics/hefs_selector")

    # Test all ablation configs
    for name in ABLATION_CONFIGS:
        abl = get_ablation_selector(cfg, name)
        abl.fit(X_s, y_s, feature_names=feature_names)
        X_abl = abl.transform(X_test)
        log.info(f"  Ablation '{name}': {X_abl.shape[1]} features")

    log.success("features.py smoke test passed ✓")
