"""
exp4_no_hefs.py — Exp 4: No Feature Selection Ablation

Trains top-3 models with ALL 134 fusion features (no HEFS).
Tests: does HEFS help or hurt? If removing HEFS improves DarkNexus recall,
it means HEFS was discarding useful PCAP features.

Also runs with all 28 PCAP + all 106 SAR (no selection, no dropping).

Usage:
  cd ids-benchmark && venv/bin/python src/exp4_no_hefs.py
"""

import sys, json, time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import get_logger, load_config, set_seed, save_json, Timer
from features import HEFSSelector
from models.classical import get_model as get_classical_model, train_classical
import exp_common as ec

log = get_logger("exp4")
ARGS = ec.parse("exp4_no_hefs", kind="smart")
SEED = ARGS.seed
cfg = ec.seeded_cfg(SEED)
MODELS = ["xgboost"] if ARGS.smoke else ["xgboost", "rf", "lgbm"]


def load_splits():
    return ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)


def run_subset(splits, indices, subset_name, model_name):
    """Train one model on a feature subset."""
    class_names = splits["class_names"]
    y_test = splits["y_test"]

    X_tr = splits["X_train"][:, indices]
    X_va = splits["X_val"][:,   indices]
    X_te = splits["X_test"][:,  indices]

    set_seed(SEED)
    model = get_classical_model(model_name, seed=SEED)
    with Timer() as t:
        train_classical(model, X_tr, splits["y_train"], X_va, splits["y_val"])
    log.info(f"  Train: {t.elapsed:.1f}s")

    mm = ec.metrics(y_test, model.predict(X_te), class_names)
    f1_macro, acc, pcf_dict, f1_eval = mm["f1_macro"], mm["accuracy"], mm["per_class_f1"], mm["f1_eval"]

    log.info(f"  {subset_name}/{model_name}: F1-macro={f1_macro:.4f}  F1-EVAL={f1_eval:.4f}  "
             f"DarkNexus-F1={pcf_dict.get('DarkNexus',0):.4f}  Gafgyt-F1={pcf_dict.get('Gafgyt',0):.4f}")

    del model
    return {
        "experiment": "exp4_no_hefs",
        "subset":     subset_name,
        "model":      model_name,
        "n_features": len(indices),
        "f1_macro":   round(f1_macro, 4),
        "f1_eval":    round(f1_eval,  4),
        "accuracy":   round(acc, 4),
        "per_class_f1": pcf_dict,
        "darknexus_f1": pcf_dict.get("DarkNexus", 0.0),
        "gafgyt_f1":    pcf_dict.get("Gafgyt",    0.0),
        "train_time_s": round(t.elapsed, 2),
    }


def main():
    log.info("=" * 70)
    log.info("  Exp 4: No-HEFS Ablation (All Features)")
    log.info("=" * 70)

    splits = load_splits()
    feat_names = splits["feat_names"]
    n_feats    = splits["X_train"].shape[1]

    log.info(f"  Total features: {n_feats}")
    log.info(f"  Feature names sample: {feat_names[:5]} ... {feat_names[-5:]}")

    # Identify PCAP vs SAR indices
    pcap_indices = [i for i, f in enumerate(feat_names) if not f.startswith("sar_")]
    sar_indices  = [i for i, f in enumerate(feat_names) if f.startswith("sar_")]
    all_indices  = list(range(n_feats))

    log.info(f"  PCAP features: {len(pcap_indices)} | SAR features: {len(sar_indices)}")

    subsets = {
        "all_134":   all_indices,    # All features (no HEFS)
        "pcap_28":   pcap_indices,   # PCAP-only
        "sar_106":   sar_indices,    # SAR-only
    }

    all_results = []

    for subset_name, indices in subsets.items():
        log.info(f"\n  Subset: {subset_name} ({len(indices)} features)")
        for model_name in MODELS:
            log.info(f"\n  [{subset_name}] {model_name}")
            try:
                res = run_subset(splits, indices, subset_name, model_name)
                all_results.append(res)
            except Exception as e:
                log.error(f"  FAILED: {e}")
                import traceback; traceback.print_exc()
            time.sleep(5)

    # Save
    out_path = ec.save(ARGS, all_results)

    # Summary
    print(f"\n{'='*100}")
    print(f"  EXP 4 RESULTS — No-HEFS Ablation (seed={SEED})")
    print(f"{'='*100}")
    print(f"  {'Subset':<12} {'Model':<10} {'N':>5} {'F1-macro':>10} {'F1-EVAL':>10} "
          f"{'DarkNexus':>10} {'Gafgyt':>8} {'Acc':>8}")
    print("  " + "─" * 80)
    for r in sorted(all_results, key=lambda x: (-x["f1_eval"], x["subset"])):
        print(f"  {r['subset']:<12} {r['model']:<10} {r['n_features']:>5} "
              f"{r['f1_macro']:>10.4f} {r['f1_eval']:>10.4f} "
              f"{r['darknexus_f1']:>10.4f} {r['gafgyt_f1']:>8.4f} {r['accuracy']:>8.4f}")

    # Load HEFS comparison
    hefs_hits = sorted((ARGS.results_root / "checkpoints" / "fusion_smart" / "xgboost").glob(f"seed_{SEED}_run*.json"))
    if hefs_hits:
        hefs = json.load(open(hefs_hits[0]))
        print(f"\n  HEFS-20 XGBoost (Exp 2):  F1-macro={hefs['f1_macro']:.4f}  "
              f"DarkNexus-F1={hefs.get('per_class_f1',{}).get('DarkNexus',0):.4f}")

    print(f"\n  DONE → {out_path}")


if __name__ == "__main__":
    main()
