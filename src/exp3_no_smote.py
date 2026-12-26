"""
exp3_no_smote.py — Exp 3: No-SMOTE Ablation

Trains the top models on the fusion split WITHOUT SMOTE (HEFS-20 on the raw train rows).
Purpose: quantify SMOTE's contribution — does it help or hurt?

Re-run version: the no-SMOTE dataset is built beforehand by
  preprocess_fusion.py --seed S --smote none --out-dir data/processed/fusion_none_s{S}
(the old version swapped data/processed/fusion in place to build it; that hack is gone).

Usage:
  venv312/Scripts/python src/exp3_no_smote.py --seed 42
Output: results/v2/metrics/exp3_no_smote_s<seed>.json
"""

import sys, json, time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import exp_common as ec
from utils import get_logger, set_seed, Timer
from features import HEFSSelector
from models.classical import get_model as get_classical_model, train_classical
from sklearn.metrics import classification_report

log = get_logger("exp3")
ARGS = ec.parse("exp3_no_smote", kind="none")
SEED = ARGS.seed
cfg = ec.seeded_cfg(SEED)
MODELS = ["xgboost"] if ARGS.smoke else ["xgboost", "rf", "lgbm", "dt", "extratrees"]


def run_all_models(splits):
    feat_names  = splits["feat_names"]
    class_names = splits["class_names"]
    y_test      = splits["y_test"]
    present     = sorted(np.unique(y_test))
    test_names  = [class_names[i] for i in present]

    log.info(f"\n  Train distribution (no SMOTE):")
    u, c = np.unique(splits["y_train"], return_counts=True)
    for i, cnt in zip(u, c):
        log.info(f"    {class_names[i]}: {cnt:,}")
    log.info(f"    Total: {len(splits['y_train']):,}")

    # HEFS once
    log.info("\n  Running HEFS ...")
    sel = HEFSSelector(cfg, method="hefs", top_k=20, seed=SEED)
    sel.fit(splits["X_train"], splits["y_train"], feature_names=feat_names)
    X_tr = sel.transform(splits["X_train"])
    X_va = sel.transform(splits["X_val"])
    X_te = sel.transform(splits["X_test"])
    n_sar  = sum(1 for f in sel.selected_features_ if f.startswith("sar_"))
    n_pcap = len(sel.selected_features_) - n_sar
    log.info(f"  Selected: {n_pcap} PCAP + {n_sar} SAR")

    all_results = []
    for model_name in MODELS:
        log.info(f"\n  === {model_name} ===")
        set_seed(SEED)
        model = get_classical_model(model_name, seed=SEED)
        with Timer() as t:
            train_classical(model, X_tr, splits["y_train"], X_va, splits["y_val"])
        log.info(f"  Train: {t.elapsed:.1f}s")

        y_pred = model.predict(X_te)
        mm = ec.metrics(y_test, y_pred, class_names)
        f1_macro, acc, pcf_dict, f1_eval = mm["f1_macro"], mm["accuracy"], mm["per_class_f1"], mm["f1_eval"]

        print(f"\n  {model_name}: F1-macro={f1_macro:.4f}  F1-EVAL={f1_eval:.4f}  Acc={acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=test_names,
              labels=present, zero_division=0))

        all_results.append({
            "experiment":    "fusion_no_smote",
            "model":         model_name,
            "seed":          SEED,
            "f1_macro":      round(f1_macro, 4),
            "f1_eval":       round(f1_eval, 4),
            "accuracy":      round(acc, 4),
            "per_class_f1":  pcf_dict,
            "support":       mm["support"],
            "darknexus_f1":  mm["darknexus_f1"],
            "gafgyt_f1":     mm["gafgyt_f1"],
            "n_pcap_sel":    n_pcap,
            "n_sar_sel":     n_sar,
            "selected_features": sel.selected_features_,
            "train_time_s":  round(t.elapsed, 2),
        })
        del model
        time.sleep(0 if ARGS.smoke else 5)

    return all_results


def main():
    log.info("=" * 70)
    log.info("  Exp 3: No-SMOTE Ablation (Fusion)")
    log.info("=" * 70)

    splits  = ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)
    results = run_all_models(splits)
    out_path = ec.save(ARGS, results)

    # Comparison with the headline (SMOTE) train.py run, if present: fusion_smart checkpoints
    ckpt_base = ARGS.results_root / "checkpoints" / "fusion_smart"
    print(f"\n{'='*80}")
    print(f"  EXP 3 NO-SMOTE vs HEADLINE FUSION (Smart SMOTE, train.py)")
    print(f"{'='*80}")
    print(f"  {'Model':<14} {'NoSMOTE F1':>12} {'NoSMOTE EVAL':>14} {'SMOTE F1 (train.py)':>20}")
    print("  " + "─" * 63)
    for r in results:
        hits = sorted((ckpt_base / r["model"]).glob(f"seed_{SEED}_run*.json"))
        orig_f1 = f"{json.load(open(hits[0]))['f1_macro']:.4f}" if hits else "N/A"
        print(f"  {r['model']:<14} {r['f1_macro']:>12.4f} {r['f1_eval']:>14.4f} {orig_f1:>20}")
    print(f"\n  DONE → {out_path}")


if __name__ == "__main__":
    main()
