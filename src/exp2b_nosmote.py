"""
exp2b_nosmote.py — Exp 2B × No-SMOTE: The Paper's Headline Configuration

Runs modality-constrained HEFS on the no-SMOTE splits.
This is the *honest* number — no synthetic data artefacts.

Configs: D_sar20, B_sar15, A_eq10 (the three most informative from Exp 2B)
Models:  XGBoost, RF, LightGBM
"""

import sys, json, time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import get_logger, load_config, set_seed, save_json, Timer
from features import (score_gini, score_permutation, score_mutual_information,
                      hefs_score)
from models.classical import get_model as get_classical_model, train_classical
import exp_common as ec
from sklearn.metrics import classification_report

log = get_logger("exp2b_ns")
ARGS = ec.parse("exp2b_nosmote", kind="none")
SEED = ARGS.seed
cfg = ec.seeded_cfg(SEED)

CONFIGS = {
    "D_sar20":  None,
    "B_sar15":  {"sar_": 15, "": 5},
    "A_eq10":   {"sar_": 10, "": 10},
    "E_pcap20": {"sar_": 0,  "": 20},
}
MODELS = ["xgboost"] if ARGS.smoke else ["xgboost", "rf", "lgbm"]
if ARGS.smoke:
    CONFIGS = dict(list(CONFIGS.items())[:2])


def apply_budget(combined, feat_names, budget, top_k=20):
    if budget is None:
        return np.argsort(combined)[::-1][:top_k].tolist()
    ranked = np.argsort(combined)[::-1].tolist()
    used   = {mod: 0 for mod in budget}
    other_budget = top_k - sum(budget.values())
    used_other = 0
    selected = []
    for idx in ranked:
        name = feat_names[idx]
        matched = False
        for mod, quota in budget.items():
            if name.startswith(mod):
                if used[mod] < quota:
                    selected.append(idx); used[mod] += 1; matched = True
                break
        if not matched and used_other < other_budget:
            selected.append(idx); used_other += 1
        if len(selected) >= top_k: break
    return selected


def main():
    log.info("=" * 70)
    log.info("  Exp 2B × No-SMOTE  (The Paper's Honest Headline)")
    log.info("=" * 70)

    D = ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)
    class_names, feat_names = D["class_names"], D["feat_names"]
    X_train, X_val, X_test = D["X_train"], D["X_val"], D["X_test"]
    y_train, y_val, y_test = D["y_train"], D["y_val"], D["y_test"]

    present    = sorted(np.unique(y_test))
    test_names = [class_names[i] for i in present]

    log.info(f"  Train: {len(y_train):,}  Val: {len(y_val):,}  Test: {len(y_test):,}")

    # HEFS scores — compute ONCE
    log.info("\n  Computing HEFS scores (no-SMOTE train) ...")
    fs_cfg = cfg["feature_selection"]
    with Timer() as t:
        gini_scores, et = score_gini(X_train, y_train, fs_cfg["n_estimators"], SEED)
        perm_scores     = score_permutation(X_train, y_train, et, fs_cfg["n_repeats_perm"], SEED)
        del et
        import gc; gc.collect()
        mi_scores       = score_mutual_information(X_train, y_train, SEED)
        combined        = hefs_score(gini_scores, perm_scores, mi_scores,
                                     fs_cfg["w1"], fs_cfg["w2"], fs_cfg["w3"])
    log.info(f"  HEFS scores done in {t.elapsed:.1f}s")

    all_results = []

    for cfg_name, budget in CONFIGS.items():
        log.info(f"\n  Config: {cfg_name} | Budget: {budget}")
        indices  = apply_budget(combined, feat_names, budget)
        sel_feat = [feat_names[i] for i in indices]
        n_sar  = sum(1 for f in sel_feat if f.startswith("sar_"))
        n_pcap = len(sel_feat) - n_sar
        log.info(f"  Selected: {n_pcap} PCAP + {n_sar} SAR → {sel_feat}")

        X_tr = X_train[:, indices]
        X_va = X_val[:,   indices]
        X_te = X_test[:,  indices]

        for model_name in MODELS:
            log.info(f"\n  [{cfg_name}] {model_name}")
            set_seed(SEED)
            model = get_classical_model(model_name, seed=SEED)
            with Timer() as mt:
                train_classical(model, X_tr, y_train, X_va, y_val)

            y_pred   = model.predict(X_te)
            mm = ec.metrics(y_test, y_pred, class_names)
            f1_macro, acc, pcf_dict, f1_eval = mm["f1_macro"], mm["accuracy"], mm["per_class_f1"], mm["f1_eval"]

            log.info(f"  → F1-macro={f1_macro:.4f}  F1-EVAL={f1_eval:.4f}  "
                     f"DarkNexus={pcf_dict.get('DarkNexus',0):.4f}  "
                     f"Gafgyt={pcf_dict.get('Gafgyt',0):.4f}")

            # Full classification report for headline configs
            if cfg_name in ("B_sar15", "D_sar20") and model_name in ("rf", "xgboost"):
                print(f"\n  ── {cfg_name} / {model_name} ──")
                print(classification_report(y_test, y_pred, target_names=test_names,
                      labels=present, zero_division=0))

            all_results.append({
                "experiment":    "exp2b_nosmote",
                "config":        cfg_name,
                "budget":        str(budget),
                "model":         model_name,
                "n_pcap_sel":    n_pcap,
                "n_sar_sel":     n_sar,
                "selected_features": sel_feat,
                "f1_macro":      round(f1_macro, 4),
                "f1_eval":       round(f1_eval,  4),
                "accuracy":      round(acc,       4),
                "per_class_f1":  pcf_dict,
                "darknexus_f1":  pcf_dict.get("DarkNexus", 0),
                "gafgyt_f1":     pcf_dict.get("Gafgyt",    0),
                "train_time_s":  round(mt.elapsed, 2),
            })
            del model
            time.sleep(3)

    out_path = ec.save(ARGS, all_results)

    print(f"\n{'='*100}")
    print(f"  EXP 2B × NO-SMOTE RESULTS (seed={SEED}) — THE HONEST NUMBERS")
    print(f"{'='*100}")
    print(f"  {'Config':<12} {'Model':<10} {'PCAP':>5} {'SAR':>5} "
          f"{'F1-macro':>10} {'F1-EVAL':>10} {'DarkNexus':>11} {'Gafgyt':>8}")
    print("  " + "─" * 75)
    for r in sorted(all_results, key=lambda x: -x["f1_eval"]):
        print(f"  {r['config']:<12} {r['model']:<10} {r['n_pcap_sel']:>5} {r['n_sar_sel']:>5} "
              f"{r['f1_macro']:>10.4f} {r['f1_eval']:>10.4f} "
              f"{r['darknexus_f1']:>11.4f} {r['gafgyt_f1']:>8.4f}")

    best = max(all_results, key=lambda x: x["f1_eval"])
    best_dn = max(all_results, key=lambda x: x["darknexus_f1"])
    print(f"\n  ★ Best F1-EVAL:    {best['config']} / {best['model']} = {best['f1_eval']:.4f}")
    print(f"  ★ Best DarkNexus:  {best_dn['config']} / {best_dn['model']} = {best_dn['darknexus_f1']:.4f}")
    print(f"\n  DONE → {out_path}")


if __name__ == "__main__":
    main()
