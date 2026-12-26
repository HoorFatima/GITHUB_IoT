"""
exp_controlled_ablation.py — Controlled One-Variable-at-a-Time Ablations
==========================================================================

Addresses Professor Review Issue #2:
"When you compare PCAP-only with PCAP+SAR fusion, several things change
simultaneously. A stronger approach would be to evaluate one change at a time."

Three controlled experiments, all sharing the SAME:
  - Hash-group train/test split (fusion_no_smote)
  - Class set: 5 evaluable classes (Benign, DarkNexus, Gafgyt, Generic, Mirai)
  - Models: XGBoost + RF + LightGBM
  - Evaluation metric: F1-EVAL(4) over {Benign, DarkNexus, Gafgyt, Mirai}
  - One seed per invocation (--seed); datasets are the per-seed fusion_none_s{seed} / baseline_s{seed}

Experiment A: SAR Contribution
  A1 — PCAP-only features,   no SMOTE, no FS
  A2 — PCAP+SAR features,    no SMOTE, no FS
  → Pure effect of adding SAR data

Experiment B: SMOTE Contribution
  B1 — PCAP+SAR features,    no SMOTE, no FS
  B2 — PCAP+SAR features,    SMOTE ON, no FS
  → Pure effect of SMOTE balancing

Experiment C: HEFS Contribution
  C1 — PCAP+SAR (134 features), SMOTE ON, no FS
  C2 — PCAP+SAR (20 HEFS feat), SMOTE ON, HEFS
  → Pure effect of HEFS feature selection

NOTE: B1 == A2 (same data), so it is computed once and reused.

Usage:
  venv312/Scripts/python src/exp_controlled_ablation.py --seed 42

Outputs:
  results/v2/metrics/controlled_ablation_s<seed>.json
  results/v2/figures/fig_controlled_ablation_s<seed>.{pdf,png}
"""

import json, sys, time, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from utils import get_logger, load_config, set_seed, save_json, Timer
from features import (score_gini, score_permutation, score_mutual_information,
                      hefs_score, greedy_select_with_redundancy)
from models.classical import get_model, train_classical
from preprocessing import apply_smote
import exp_common as ec
from metrics_common import EVAL_CLASSES

log = get_logger("controlled_ablation")
ARGS = ec.parse("controlled_ablation", kind="none",
                extra=lambda p: p.add_argument("--baseline-dir", default="data/processed/baseline_s{seed}"))
SEED = ARGS.seed
cfg  = ec.seeded_cfg(SEED)
FIG  = ARGS.fig_dir

# F1-EVAL(4) = metrics_common.EVAL_CLASSES: Benign, DarkNexus, Gafgyt, Mirai
MODELS       = ["xgboost"] if ARGS.smoke else ["xgboost", "rf", "lgbm"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 12, "savefig.dpi": 300, "savefig.bbox": "tight",
})


# ── Data loaders ────────────────────────────────────────────────────────────

def load_fusion_no_smote():
    """Load the fusion (PCAP+SAR) no-SMOTE split — canonical controlled baseline."""
    return ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)


def load_baseline_no_smote():
    """Load the PCAP-only baseline split (same hash-group split logic, PCAP features only)."""
    d = ec.resolve(ARGS.baseline_dir, SEED)
    return ec.load_dir(d, ARGS.smoke, SEED)


# ── Evaluation helper ───────────────────────────────────────────────────────

def evaluate(model, X_te, y_te, class_names):
    """F1-EVAL(4), F1-macro (over present classes) and aligned per-class F1 via metrics_common."""
    m = ec.metrics(y_te, model.predict(X_te), class_names)
    return {k: m[k] for k in ("f1_eval", "f1_macro", "per_class_f1", "support",
                              "darknexus_f1", "gafgyt_f1", "mirai_f1", "benign_f1")}


def train_and_eval(X_tr, y_tr, X_va, y_va, X_te, y_te, class_names,
                   model_name, label):
    """Train one model, evaluate, return result dict."""
    set_seed(SEED)
    m = get_model(model_name, seed=SEED)
    with Timer() as t:
        train_classical(m, X_tr, y_tr, X_va, y_va)
    metrics = evaluate(m, X_te, y_te, class_names)
    metrics["train_time_s"] = round(t.elapsed, 2)
    metrics["n_features"]   = X_tr.shape[1]
    log.info(
        f"  [{label}/{model_name}] F1-EVAL={metrics['f1_eval']}  "
        f"DarkNexus={metrics['darknexus_f1']}  Gafgyt={metrics['gafgyt_f1']}  "
        f"({t.elapsed:.1f}s)"
    )
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# Experiment A — SAR Contribution
# Fixed: no SMOTE, no feature selection, same test set
# Variable: PCAP-only vs PCAP+SAR
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment_A():
    log.info("\n" + "="*70)
    log.info("  Experiment A: SAR Contribution (PCAP-only vs PCAP+SAR)")
    log.info("  Fixed: no-SMOTE, no FS, same evaluation metric")
    log.info("="*70)

    results = {"experiment": "A_sar_contribution", "conditions": {}}

    # A1: PCAP only
    log.info("\n  [A1] PCAP-only, no SMOTE, no FS")
    try:
        pcap_data = load_baseline_no_smote()
    except FileNotFoundError as e:
        log.error(str(e))
        log.warning("  Skipping A1 — baseline PCAP split not found.")
        pcap_data = None

    # A2: PCAP+SAR (no SMOTE, no FS)
    log.info("\n  [A2] PCAP+SAR (fusion), no SMOTE, no FS")
    fus_data = load_fusion_no_smote()
    cn       = fus_data["class_names"]

    a1_results, a2_results = {}, {}

    for model_name in MODELS:
        # A2: fusion, all features (no FS)
        m2 = train_and_eval(
            fus_data["X_train"], fus_data["y_train"],
            fus_data["X_val"],   fus_data["y_val"],
            fus_data["X_test"],  fus_data["y_test"],
            cn, model_name, "A2_fusion_no_smote_no_fs"
        )
        a2_results[model_name] = m2

        # A1: PCAP only (if available)
        if pcap_data is not None:
            pcap_cn = pcap_data["class_names"]
            m1 = train_and_eval(
                pcap_data["X_train"], pcap_data["y_train"],
                pcap_data["X_val"],   pcap_data["y_val"],
                pcap_data["X_test"],  pcap_data["y_test"],
                pcap_cn, model_name, "A1_pcap_only_no_smote_no_fs",
            )
            a1_results[model_name] = m1

    results["conditions"]["A1_PCAP_only"]   = a1_results
    results["conditions"]["A2_PCAP_SAR"]    = a2_results

    # Compute delta
    if a1_results and a2_results:
        log.info("\n  SAR Lift (A2 − A1):")
        for m in MODELS:
            if m in a1_results and m in a2_results:
                a2e, a1e = a2_results[m]["f1_eval"], a1_results[m]["f1_eval"]
                if a2e is not None and a1e is not None:
                    log.info(f"    {m}: Δ F1-EVAL = {a2e - a1e:+.4f}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Experiment B — SMOTE Contribution
# Fixed: PCAP+SAR features, no FS, same test set
# Variable: SMOTE OFF vs SMOTE ON
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment_B():
    log.info("\n" + "="*70)
    log.info("  Experiment B: SMOTE Contribution (no SMOTE vs SMOTE ON)")
    log.info("  Fixed: PCAP+SAR, no FS, same evaluation metric")
    log.info("="*70)

    fus_no  = load_fusion_no_smote()
    cn      = fus_no["class_names"]

    results = {"experiment": "B_smote_contribution", "conditions": {}}

    # B1: no SMOTE (same as A2, reuse if already computed — but run separately for clarity)
    log.info("\n  [B1] PCAP+SAR, no SMOTE, no FS")
    b1_results = {}
    for model_name in MODELS:
        m = train_and_eval(
            fus_no["X_train"], fus_no["y_train"],
            fus_no["X_val"],   fus_no["y_val"],
            fus_no["X_test"],  fus_no["y_test"],
            cn, model_name, "B1_fusion_no_smote_no_fs"
        )
        b1_results[model_name] = m

    # B2: with SMOTE (apply on top of loaded no-smote arrays at runtime)
    log.info("\n  [B2] PCAP+SAR, SMOTE ON, no FS")
    b2_results = {}
    X_tr_smote, y_tr_smote = apply_smote(
        fus_no["X_train"], fus_no["y_train"],
        k_neighbors=cfg["preprocessing"]["smote_k_neighbors"],
        k_neighbors_sparse=cfg["preprocessing"]["smote_k_neighbors_sparse"],
        seed=SEED
    )
    log.info(f"  After SMOTE: {len(y_tr_smote):,} train rows (from {len(fus_no['y_train']):,})")

    for model_name in MODELS:
        m = train_and_eval(
            X_tr_smote,        y_tr_smote,
            fus_no["X_val"],   fus_no["y_val"],
            fus_no["X_test"],  fus_no["y_test"],
            cn, model_name, "B2_fusion_smote_no_fs"
        )
        b2_results[model_name] = m

    results["conditions"]["B1_no_SMOTE"] = b1_results
    results["conditions"]["B2_SMOTE_ON"] = b2_results

    log.info("\n  SMOTE Lift (B2 − B1):")
    for m in MODELS:
        if m in b1_results and m in b2_results:
            b2e, b1e = b2_results[m]["f1_eval"], b1_results[m]["f1_eval"]
            if b2e is not None and b1e is not None:
                log.info(f"    {m}: Δ F1-EVAL = {b2e - b1e:+.4f}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Experiment C — HEFS Contribution
# Fixed: PCAP+SAR, SMOTE ON, same test set
# Variable: no FS (134 features) vs HEFS top-20
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment_C():
    log.info("\n" + "="*70)
    log.info("  Experiment C: HEFS Contribution (no FS vs HEFS top-20)")
    log.info("  Fixed: PCAP+SAR, SMOTE ON, same evaluation metric")
    log.info("="*70)

    fus_no = load_fusion_no_smote()
    cn     = fus_no["class_names"]
    fn     = fus_no["feat_names"]

    results = {"experiment": "C_hefs_contribution", "conditions": {}}

    # Apply SMOTE once
    X_tr_smote, y_tr_smote = apply_smote(
        fus_no["X_train"], fus_no["y_train"],
        k_neighbors=cfg["preprocessing"]["smote_k_neighbors"],
        k_neighbors_sparse=cfg["preprocessing"]["smote_k_neighbors_sparse"],
        seed=SEED
    )

    # C1: SMOTE ON, no FS (all features)
    log.info("\n  [C1] PCAP+SAR, SMOTE ON, no FS (all features)")
    c1_results = {}
    for model_name in MODELS:
        m = train_and_eval(
            X_tr_smote,        y_tr_smote,
            fus_no["X_val"],   fus_no["y_val"],
            fus_no["X_test"],  fus_no["y_test"],
            cn, model_name, "C1_smote_no_fs"
        )
        c1_results[model_name] = m

    # Fit HEFS on SMOTE training data
    log.info("\n  [HEFS] Fitting feature scores on SMOTE training data ...")
    fs_cfg = cfg["feature_selection"]
    set_seed(SEED)
    gini, et = score_gini(X_tr_smote, y_tr_smote, fs_cfg["n_estimators"], SEED)
    perm     = score_permutation(X_tr_smote, y_tr_smote, et, fs_cfg["n_repeats_perm"], SEED)
    del et; import gc; gc.collect()
    mi       = score_mutual_information(X_tr_smote, y_tr_smote, SEED)
    combined = hefs_score(gini, perm, mi, fs_cfg["w1"], fs_cfg["w2"], fs_cfg["w3"])
    hefs_idx = greedy_select_with_redundancy(combined, X_tr_smote, fs_cfg["top_k"],
                                              fs_cfg["lambda_red"], SEED)
    hefs_feats = [fn[i] for i in hefs_idx]
    n_sar_sel  = sum(1 for f in hefs_feats if f.startswith("sar_"))
    n_pcap_sel = len(hefs_feats) - n_sar_sel
    log.info(f"  HEFS selected {len(hefs_idx)} features: "
             f"{n_pcap_sel} PCAP + {n_sar_sel} SAR")
    log.info(f"  Features: {hefs_feats}")

    # C2: SMOTE ON, HEFS top-20
    log.info("\n  [C2] PCAP+SAR, SMOTE ON, HEFS top-20")
    c2_results = {}
    for model_name in MODELS:
        m = train_and_eval(
            X_tr_smote[:, hefs_idx],     y_tr_smote,
            fus_no["X_val"][:, hefs_idx], fus_no["y_val"],
            fus_no["X_test"][:, hefs_idx],fus_no["y_test"],
            cn, model_name, "C2_smote_hefs20"
        )
        m["hefs_features"] = hefs_feats
        m["n_sar_sel"]     = n_sar_sel
        m["n_pcap_sel"]    = n_pcap_sel
        c2_results[model_name] = m

    results["conditions"]["C1_no_FS"]  = c1_results
    results["conditions"]["C2_HEFS20"] = c2_results

    log.info("\n  HEFS Lift (C2 − C1):")
    for m in MODELS:
        if m in c1_results and m in c2_results:
            f1_c1 = c1_results[m]["f1_eval"]
            f1_c2 = c2_results[m]["f1_eval"]
            log.info(f"    {m}: F1-EVAL {f1_c1} ({c1_results[m]['n_features']} feat) → "
                     f"{f1_c2} ({c2_results[m]['n_features']} feat)")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════

def plot_controlled_ablation(all_results):
    """
    Grouped bar chart: one panel per experiment (A, B, C).
    X-axis: models; bars: condition 1 vs condition 2; Y-axis: F1-EVAL.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=False)

    exp_specs = [
        ("A_sar_contribution",  "A1_PCAP_only", "A2_PCAP_SAR",
         "PCAP only", "PCAP+SAR",
         "Experiment A: SAR Contribution\n(no SMOTE, no FS)"),
        ("B_smote_contribution","B1_no_SMOTE",  "B2_SMOTE_ON",
         "No SMOTE", "SMOTE ON",
         "Experiment B: SMOTE Contribution\n(PCAP+SAR, no FS)"),
        ("C_hefs_contribution",  "C1_no_FS",    "C2_HEFS20",
         "All features (134)", "HEFS top-20",
         "Experiment C: HEFS Contribution\n(PCAP+SAR, SMOTE ON)"),
    ]

    for ax, (exp_key, cond1_key, cond2_key, label1, label2, title) in \
            zip(axes, exp_specs):

        exp_data = next((r for r in all_results if r["experiment"] == exp_key), None)
        if exp_data is None:
            ax.set_title(f"{title}\n(no data)")
            continue

        cond1 = exp_data["conditions"].get(cond1_key, {})
        cond2 = exp_data["conditions"].get(cond2_key, {})

        models = [m for m in MODELS if m in cond1 or m in cond2]
        x      = np.arange(len(models))
        w      = 0.35
        labels = {"xgboost": "XGBoost", "rf": "RF", "lgbm": "LightGBM"}

        v1 = [cond1.get(m, {}).get("f1_eval") or 0 for m in models]
        v2 = [cond2.get(m, {}).get("f1_eval") or 0 for m in models]

        b1 = ax.bar(x - w/2, v1, w, label=label1, color="#1565C0", alpha=0.82)
        b2 = ax.bar(x + w/2, v2, w, label=label2, color="#E65100", alpha=0.82)

        for b, v in zip(b1, v1):
            if v > 0:
                ax.text(b.get_x() + b.get_width()/2, v + 0.008,
                        f"{v:.3f}", ha="center", fontsize=8)
        for b, v in zip(b2, v2):
            if v > 0:
                ax.text(b.get_x() + b.get_width()/2, v + 0.008,
                        f"{v:.3f}", ha="center", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels([labels.get(m, m) for m in models])
        ax.set_ylabel("F1-EVAL (Benign, DarkNexus, Gafgyt, Mirai)")
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        ymax = max(v1 + v2) if (v1 + v2) else 1.0
        ax.set_ylim(0, min(1.05, ymax + 0.15))

    plt.suptitle(
        "Controlled Ablations — One Variable Changed at a Time\n"
        "Each panel isolates a single experimental factor (same split, same classes, same metric)",
        fontsize=12, y=1.02
    )
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(FIG / f"fig_controlled_ablation_s{SEED}.{ext}")
        log.info(f"  Saved fig_controlled_ablation_s{SEED}.{ext}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Summary table printer
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(all_results):
    print("\n" + "="*90)
    print("  CONTROLLED ABLATION SUMMARY")
    print("="*90)

    cond_labels = {
        "A_sar_contribution":   [("A1_PCAP_only", "PCAP-only"),
                                  ("A2_PCAP_SAR",  "PCAP+SAR")],
        "B_smote_contribution": [("B1_no_SMOTE",   "No SMOTE"),
                                  ("B2_SMOTE_ON",   "SMOTE ON")],
        "C_hefs_contribution":  [("C1_no_FS",      "All 134 feat"),
                                  ("C2_HEFS20",     "HEFS top-20")],
    }

    exp_names = {
        "A_sar_contribution":   "A — SAR Contribution",
        "B_smote_contribution": "B — SMOTE Contribution",
        "C_hefs_contribution":  "C — HEFS Contribution",
    }

    model_labels = {"xgboost": "XGBoost", "rf": "RF", "lgbm": "LightGBM"}

    for exp_r in all_results:
        ek = exp_r["experiment"]
        print(f"\n  {exp_names.get(ek, ek)}")
        print(f"  {'Condition':<18} {'Model':<10} {'F1-EVAL':>9} "
              f"{'DarkNexus':>11} {'Gafgyt':>8} {'n_feat':>7}")
        print("  " + "─" * 68)
        for cond_key, cond_lbl in cond_labels.get(ek, []):
            cond = exp_r["conditions"].get(cond_key, {})
            for m in MODELS:
                row = cond.get(m, {})
                print(f"  {cond_lbl:<18} {model_labels.get(m,m):<10} "
                      f"{str(row.get('f1_eval')):>9} "
                      f"{str(row.get('darknexus_f1')):>11} "
                      f"{str(row.get('gafgyt_f1')):>8} "
                      f"{row.get('n_features',0):>7}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 70)
    log.info("  Controlled One-Variable-at-a-Time Ablation Experiments")
    log.info("  Issue #2 response — each panel changes exactly one factor")
    log.info("=" * 70)

    all_results = []

    # Run A
    res_a = run_experiment_A()
    all_results.append(res_a)
    time.sleep(2)

    # Run B
    res_b = run_experiment_B()
    all_results.append(res_b)
    time.sleep(2)

    # Run C
    res_c = run_experiment_C()
    all_results.append(res_c)

    # Save
    out_path = ec.save(ARGS, all_results)

    # Print summary
    print_summary(all_results)

    # Plot
    plot_controlled_ablation(all_results)

    log.info("\n  DONE — controlled_ablation.py complete.")


if __name__ == "__main__":
    main()
