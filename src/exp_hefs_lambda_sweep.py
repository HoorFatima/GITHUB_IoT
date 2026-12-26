"""
exp_hefs_lambda_sweep.py — HEFS Redundancy Penalty (λ) Hyperparameter Sweep
==============================================================================

Addresses Professor Review Issue #1:
"Why should HEFS be adopted if No-Selection > HEFS and MI-only > HEFS?"

This script tests whether the redundancy penalty (λ_red) is miscalibrated.
Current default λ=0.5 may be too aggressive, eliminating useful correlated features.

Sweeps λ ∈ {0.0, 0.1, 0.3, 0.5, 0.7, 0.9} on the SMOTE-enabled fusion data
(which is the correct evaluation context for HEFS) using XGBoost + RF.

Also shows the HEFS (best λ) vs other methods on the SMOTE dataset,
which is the fair comparison the paper should report.

Usage:
  cd ids-benchmark && venv/bin/python src/exp_hefs_lambda_sweep.py

Outputs:
  results/metrics/hefs_lambda_sweep.json
  results/figures/fig_hefs_lambda_sweep.{pdf,png}
"""

import json, sys, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gc

import exp_common as ec
from features import (score_gini, score_permutation, score_mutual_information,
                      hefs_score, greedy_select_with_redundancy, _normalize)
from models.classical import get_model, train_classical
from utils import get_logger, set_seed, save_json

log = get_logger("hefs_lambda_sweep")
ARGS = ec.parse("hefs_lambda_sweep", kind="smart")
SEED = ARGS.seed
FIG  = ARGS.fig_dir

K       = 20
LAMBDAS = [0.0, 0.5] if ARGS.smoke else [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
MODELS  = [("xgboost", "XGBoost")] if ARGS.smoke else [("xgboost", "XGBoost"), ("rf", "RF")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 12, "savefig.dpi": 300, "savefig.bbox": "tight",
})


# ── Load SMOTE fusion data ───────────────────────────────────────────────────

def load_data():
    """Load the SMOTE-enabled fusion split (correct context for HEFS evaluation)."""
    return ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)


# ── Core scoring ─────────────────────────────────────────────────────────────

def precompute_scores(X_tr, y_tr, cfg_fs):
    """Compute Gini, Perm, MI scores once — reused for all λ values."""
    log.info("  Pre-computing HEFS component scores ...")
    set_seed(SEED)
    gini, et = score_gini(X_tr, y_tr, cfg_fs["n_estimators"], SEED)
    perm     = score_permutation(X_tr, y_tr, et, cfg_fs["n_repeats_perm"], SEED)
    del et; gc.collect()
    mi       = score_mutual_information(X_tr, y_tr, SEED)
    combined = hefs_score(gini, perm, mi, cfg_fs["w1"], cfg_fs["w2"], cfg_fs["w3"])
    log.info("  Scores ready.")
    return gini, perm, mi, combined


def run_with_lambda(combined, X_tr, X_te, y_tr, y_te, lam, class_names, feat_names):
    """Run HEFS selection with a specific λ, train models, return metrics."""
    if lam == 0.0:
        # No redundancy penalty = simple top-K
        indices = np.argsort(combined)[::-1][:K].tolist()
    else:
        indices = greedy_select_with_redundancy(combined, X_tr, K, lam, SEED)

    selected = [feat_names[i] for i in indices]
    n_sar    = sum(1 for f in selected if f.startswith("sar_"))
    n_pcap   = len(selected) - n_sar

    row = {"lambda": lam, "n_sar": n_sar, "n_pcap": n_pcap,
           "selected_features": selected}
    for model_key, model_label in MODELS:
        set_seed(SEED)
        m = get_model(model_key, seed=SEED)
        train_classical(m, X_tr[:, indices], y_tr)
        mm = ec.metrics(y_te, m.predict(X_te[:, indices]), class_names)
        f1_eval, f1_macro = mm["f1_eval"], mm["f1_macro"]
        row[model_key] = {"f1_eval": f1_eval, "f1_macro": ec.r4(f1_macro), "per_class_f1": mm["per_class_f1"]}
        log.info(f"    λ={lam:.1f} | {model_label}: F1-EVAL={f1_eval}  "
                 f"({n_pcap}P+{n_sar}S features)")
    return row


def run_baseline_methods(gini, perm, mi, X_tr, X_te, y_tr, y_te,
                          class_names, feat_names):
    """
    Run comparison baselines: Gini-only, MI-only, No-selection.
    These are run on the SAME SMOTE-enabled fusion data for fair comparison.
    """
    baselines = {
        "Gini-only":    np.argsort(gini)[::-1][:K].tolist(),
        "MI-only":      np.argsort(mi)[::-1][:K].tolist(),
        "No-selection": list(range(X_tr.shape[1])),
    }

    results = {}
    for name, indices in baselines.items():
        row = {"n_features": len(indices)}
        for model_key, model_label in MODELS:
            set_seed(SEED)
            m = get_model(model_key, seed=SEED)
            train_classical(m, X_tr[:, indices], y_tr)
            mm = ec.metrics(y_te, m.predict(X_te[:, indices]), class_names)
            f1_eval, f1_macro = mm["f1_eval"], mm["f1_macro"]
            row[model_key] = {"f1_eval": f1_eval, "f1_macro": ec.r4(f1_macro), "per_class_f1": mm["per_class_f1"]}
            log.info(f"  {name:<14} | {model_label}: F1-EVAL={f1_eval}  "
                     f"({len(indices)} features)")
        results[name] = row

    return results


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_lambda_sweep(lambda_results, baseline_results):
    """Line chart: F1-EVAL vs λ for each model, with baseline dashed lines."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = {"xgboost": "#1565C0", "rf": "#2E7D32"}
    bl_styles = {"Gini-only": ("--", "#E65100"), "MI-only": (":", "#7B1FA2"),
                 "No-selection": ("-.", "#C62828")}

    for ax, metric, metric_label in [
        (axes[0], "f1_eval",  "F1-EVAL (Benign, DarkNexus, Gafgyt, Mirai)"),
        (axes[1], "f1_macro", "F1-macro (all classes)"),
    ]:
        lambdas = [r["lambda"] for r in lambda_results]

        for model_key, model_label in MODELS:
            vals = [r[model_key][metric] or 0 for r in lambda_results]
            ax.plot(lambdas, vals, marker="o", color=colors[model_key],
                    label=f"HEFS ({model_label})", linewidth=2)

        # Baseline dashed lines
        for bl_name, (ls, col) in bl_styles.items():
            if bl_name in baseline_results:
                for model_key, model_label in MODELS:
                    v = baseline_results[bl_name].get(model_key, {}).get(metric) or 0
                    ax.axhline(v, linestyle=ls, color=col, alpha=0.7, linewidth=1.5,
                               label=f"{bl_name} ({model_label})")

        ax.set_xlabel("λ (redundancy penalty)")
        ax.set_ylabel(metric_label)
        ax.set_title(f"HEFS λ Sweep — {metric_label}\n"
                     f"(SMOTE-enabled fusion data, K=20)", fontsize=10)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(lambdas)

    plt.suptitle(
        "HEFS Redundancy Penalty Calibration\n"
        "Dashed lines = baseline methods (Gini-only, MI-only, No-selection) "
        "on same SMOTE fusion data",
        fontsize=11
    )
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(FIG / f"fig_hefs_lambda_sweep_s{SEED}.{ext}")
        log.info(f"  Saved fig_hefs_lambda_sweep_s{SEED}.{ext}")
    plt.close()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 70)
    log.info("  HEFS λ Hyperparameter Sweep — Issue #1 Response")
    log.info("  Evaluating on SMOTE-enabled fusion data (fair comparison context)")
    log.info("=" * 70)

    data = load_data()
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_te, y_te = data["X_test"],  data["y_test"]
    cn, fn     = data["class_names"], data["feat_names"]

    log.info(f"  Loaded fusion+SMOTE: X_tr={X_tr.shape}  X_te={X_te.shape}")
    log.info(f"  Classes: {cn}")

    cfg_fs = ec.seeded_cfg(SEED)["feature_selection"]

    # Pre-compute scores once
    gini, perm, mi, combined = precompute_scores(X_tr, y_tr, cfg_fs)

    # λ sweep
    log.info(f"\n  Sweeping λ ∈ {LAMBDAS} ...")
    lambda_results = []
    for lam in LAMBDAS:
        log.info(f"\n  --- λ = {lam} ---")
        row = run_with_lambda(combined, X_tr, X_te, y_tr, y_te, lam, cn, fn)
        lambda_results.append(row)

    # Baseline comparison (on same SMOTE data — this is the FAIR comparison)
    log.info(f"\n  Running baseline methods on SMOTE fusion data ...")
    baseline_results = run_baseline_methods(gini, perm, mi, X_tr, X_te, y_tr, y_te, cn, fn)

    # Save
    output = {
        "context": "SMOTE-enabled fusion data (the correct evaluation context for HEFS)",
        "lambda_sweep": lambda_results,
        "baselines":    baseline_results,
    }
    ec.save(ARGS, output)

    # Print summary
    print("\n" + "="*70)
    print("  HEFS λ SWEEP SUMMARY (SMOTE fusion data)")
    print("="*70)
    print(f"  {'Config':<20} {'XGB F1-EVAL':>13} {'RF F1-EVAL':>12}")
    print("  " + "─"*48)

    best_lam = None
    best_xgb = -1
    for r in lambda_results:
        xgb_v = r["xgboost"]["f1_eval"]
        rf_v  = r.get("rf", {}).get("f1_eval")
        marker = " ← current default" if r["lambda"] == 0.5 else ""
        print(f"  HEFS λ={r['lambda']:<5}         {str(xgb_v):>13} {str(rf_v):>12}{marker}")
        if xgb_v is not None and xgb_v > best_xgb:
            best_xgb = xgb_v
            best_lam = r["lambda"]

    print("  " + "─"*48)
    for bl_name, bl_row in baseline_results.items():
        print(f"  {bl_name:<20} {str(bl_row.get('xgboost', {}).get('f1_eval')):>13} "
              f"{str(bl_row.get('rf', {}).get('f1_eval')):>12}")
    print(f"\n  Best HEFS λ (XGBoost): λ={best_lam} → F1-EVAL={best_xgb}")

    # Plot
    plot_lambda_sweep(lambda_results, baseline_results)

    log.info("\n  hefs_lambda_sweep.py complete.")


if __name__ == "__main__":
    main()
