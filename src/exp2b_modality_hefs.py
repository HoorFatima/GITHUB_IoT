"""
exp2b_modality_hefs.py — Exp 2B: Modality-Constrained HEFS

Tests 4 modality budget configurations for the top-3 models:
  Config D: 20 SAR only       (unconstrained default)
  Config A: 10 PCAP + 10 SAR  (equal split)
  Config B:  5 PCAP + 15 SAR  (SAR-heavy)
  Config C: 15 PCAP +  5 SAR  (PCAP-heavy)
  Config E: 20 PCAP only

OPTIMISED: HEFS scores (Gini/Perm/MI) computed ONCE per experiment,
then different modality budgets applied to the same scores. This reduces
HEFS runtime from 15 runs × 2.5 min = 37 min → 1 run × 2.5 min = 2.5 min.

Usage:
  cd ids-benchmark && venv/bin/python src/exp2b_modality_hefs.py
"""

import sys, json, time, numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import get_logger, load_config, set_seed, save_json, Timer
from features import HEFSSelector, score_gini, score_permutation, score_mutual_information, hefs_score, greedy_select_with_redundancy
from models.classical import get_model as get_classical_model, train_classical
import exp_common as ec
from sklearn.metrics import classification_report

log = get_logger("exp2b")
ARGS = ec.parse("exp2b_modality_hefs", kind="smart")
SEED = ARGS.seed
cfg = ec.seeded_cfg(SEED)

CONFIGS = {
    "D_sar20":  None,                   # Unconstrained (SAR dominates)
    "A_eq10":   {"sar_": 10, "": 10},   # 10 SAR + 10 PCAP
    "B_sar15":  {"sar_": 15, "": 5},    # 15 SAR + 5 PCAP
    "C_pcap15": {"sar_": 5,  "": 15},   # 5 SAR + 15 PCAP
    "E_pcap20": {"sar_": 0,  "": 20},   # All PCAP
}
MODELS = ["xgboost"] if ARGS.smoke else ["xgboost", "rf", "lgbm"]
if ARGS.smoke:
    CONFIGS = dict(list(CONFIGS.items())[:2])


def apply_budget(combined_scores, feature_names, budget, top_k=20):
    """Apply modality budget to pre-computed HEFS combined scores."""
    if budget is None:
        # Unconstrained top-K
        return np.argsort(combined_scores)[::-1][:top_k].tolist()

    ranked = np.argsort(combined_scores)[::-1].tolist()
    used   = {mod: 0 for mod in budget}
    other_budget = top_k - sum(budget.values())
    used_other   = 0
    selected     = []

    for idx in ranked:
        name = feature_names[idx]
        matched = False
        for mod, quota in budget.items():
            if name.startswith(mod):
                if used[mod] < quota:
                    selected.append(idx)
                    used[mod] += 1
                    matched = True
                break
        if not matched and other_budget > 0:
            if used_other < other_budget:
                selected.append(idx)
                used_other += 1
        if len(selected) >= top_k:
            break

    return selected


def main():
    log.info("=" * 70)
    log.info("  Exp 2B: Modality-Constrained HEFS (Optimised — 1 HEFS fit)")
    log.info("=" * 70)

    # ── Load splits ──────────────────────────────────────
    D = ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)
    class_names, feat_names = D["class_names"], D["feat_names"]
    X_train, X_val, X_test = D["X_train"], D["X_val"], D["X_test"]
    y_train, y_val, y_test = D["y_train"], D["y_val"], D["y_test"]

    present    = sorted(np.unique(y_test))
    test_names = [class_names[i] for i in present]

    # ── Compute HEFS scores ONCE ─────────────────────────
    log.info("\n  Computing HEFS scores (Gini + Perm + MI) — ONCE for all configs ...")
    fs_cfg = cfg["feature_selection"]

    with Timer() as t:
        gini_scores, et = score_gini(X_train, y_train, fs_cfg["n_estimators"], SEED)
        perm_scores     = score_permutation(X_train, y_train, et, fs_cfg["n_repeats_perm"], SEED)
        del et
        import gc; gc.collect()
        mi_scores       = score_mutual_information(X_train, y_train, SEED)
        combined        = hefs_score(gini_scores, perm_scores, mi_scores,
                                     fs_cfg["w1"], fs_cfg["w2"], fs_cfg["w3"])

    log.info(f"  HEFS scores computed in {t.elapsed:.1f}s")

    # Save scores for analysis
    scores_out = ARGS.results_root / "metrics" / f"exp2b_hefs_scores_s{SEED}.json"
    save_json({
        "feature_names": feat_names,
        "gini": gini_scores.tolist(),
        "permutation": perm_scores.tolist(),
        "mutual_info": mi_scores.tolist(),
        "combined": combined.tolist(),
    }, str(scores_out))

    # ── Run all (config, model) combinations ─────────────
    all_results = []

    for config_name, budget in CONFIGS.items():
        log.info(f"\n  Config: {config_name} | Budget: {budget}")

        # Apply budget to select features
        selected_indices = apply_budget(combined, feat_names, budget, top_k=20)
        selected_features = [feat_names[i] for i in selected_indices]
        n_sar  = sum(1 for f in selected_features if f.startswith("sar_"))
        n_pcap = len(selected_features) - n_sar

        log.info(f"  Selected: {n_pcap} PCAP + {n_sar} SAR")
        log.info(f"  Features: {selected_features}")

        # Slice data
        X_tr = X_train[:, selected_indices]
        X_va = X_val[:,   selected_indices]
        X_te = X_test[:,  selected_indices]

        for model_name in MODELS:
            log.info(f"\n  [{config_name}] {model_name}")
            set_seed(SEED)
            model = get_classical_model(model_name, seed=SEED)
            with Timer() as mt:
                train_classical(model, X_tr, y_train, X_va, y_val)
            log.info(f"  Train: {mt.elapsed:.1f}s")

            y_pred   = model.predict(X_te)
            mm = ec.metrics(y_test, y_pred, class_names)
            f1_macro, acc, pcf_dict, f1_eval = mm["f1_macro"], mm["accuracy"], mm["per_class_f1"], mm["f1_eval"]

            dn_recall = pcf_dict.get("DarkNexus", 0.0)
            gafgyt_r  = pcf_dict.get("Gafgyt", 0.0)

            log.info(f"  → F1-macro={f1_macro:.4f}  F1-EVAL={f1_eval:.4f}  "
                     f"DarkNexus-F1={dn_recall:.4f}  Gafgyt-F1={gafgyt_r:.4f}")

            all_results.append({
                "config":           config_name,
                "budget":           str(budget),
                "model":            model_name,
                "n_pcap_sel":       n_pcap,
                "n_sar_sel":        n_sar,
                "selected_features": selected_features,
                "f1_macro":         round(f1_macro, 4),
                "f1_eval":          round(f1_eval,  4),
                "accuracy":         round(acc,       4),
                "per_class_f1":     pcf_dict,
                "darknexus_f1":     dn_recall,
                "gafgyt_f1":        gafgyt_r,
                "train_time_s":     round(mt.elapsed, 2),
            })

            del model
            time.sleep(3)

    # ── Save results ──────────────────────────────────────
    out_path = ec.save(ARGS, all_results)

    # ── Summary table ─────────────────────────────────────
    print(f"\n{'='*110}")
    print(f"  EXP 2B RESULTS — Modality-Constrained HEFS (seed={SEED})")
    print(f"{'='*110}")
    print(f"  {'Config':<12} {'Model':<10} {'PCAP':>5} {'SAR':>5} "
          f"{'F1-macro':>10} {'F1-EVAL':>10} {'DarkNexus-F1':>14} {'Gafgyt-F1':>10} {'Acc':>8}")
    print("  " + "─" * 90)

    for r in sorted(all_results, key=lambda x: (-x["f1_eval"], x["config"])):
        print(f"  {r['config']:<12} {r['model']:<10} {r['n_pcap_sel']:>5} {r['n_sar_sel']:>5} "
              f"{r['f1_macro']:>10.4f} {r['f1_eval']:>10.4f} {r['darknexus_f1']:>14.4f} "
              f"{r['gafgyt_f1']:>10.4f} {r['accuracy']:>8.4f}")

    # ── DarkNexus improvement analysis ─────────────────────
    print(f"\n  DARKNEXUS RECALL ANALYSIS:")
    print(f"  {'Config':<12} " + "  ".join(f"{m:>10}" for m in MODELS))
    for cfg_name in CONFIGS:
        row = f"  {cfg_name:<12} "
        for m in MODELS:
            r = next((x for x in all_results if x["config"]==cfg_name and x["model"]==m), None)
            row += f"  {r['darknexus_f1']:>10.4f}" if r else f"  {'N/A':>10}"
        print(row)

    print(f"\n  KEY Q: Any PCAP config improves DarkNexus recall beyond 0.30?")
    best_dn = max(all_results, key=lambda x: x["darknexus_f1"])
    print(f"  Best: Config={best_dn['config']}, Model={best_dn['model']}, "
          f"DarkNexus-F1={best_dn['darknexus_f1']:.4f}")

    print(f"\n  DONE → {out_path}")


if __name__ == "__main__":
    main()
