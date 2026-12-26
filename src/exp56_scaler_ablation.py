"""
exp56_scaler_ablation.py — Exp 5 & 6: Scaler Ablation

Tests 3 scaling strategies with HEFS top-20 features on XGBoost, RF, LightGBM:
  Exp 5: MinMaxScaler (replaces current StandardScaler)
  Exp 6: No scaling (raw features)

Compare against original (StandardScaler = Exp 2 baseline).

Usage:
  cd ids-benchmark && venv/bin/python src/exp56_scaler_ablation.py
"""

import sys, json, time, pickle
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import get_logger, load_config, set_seed, save_json, Timer
from features import HEFSSelector
from models.classical import get_model as get_classical_model, train_classical
import exp_common as ec

log = get_logger("exp56")
ARGS = ec.parse("exp56_scaler_ablation", kind="smart")
SEED = ARGS.seed
cfg = ec.seeded_cfg(SEED)
MODELS = ["xgboost"] if ARGS.smoke else ["xgboost", "rf", "lgbm"]


def load_raw_splits():
    """Load pre-scaling data by going back to pre-SMOTE fusion data.
    
    We can't get unscaled data easily from the existing saved splits.
    Approach: load the scaler from the fusion dir and inverse_transform to get
    unscaled X, then re-apply MinMax or skip scaling.
    """
    d = ARGS.data_dir
    D = ec.load_dir(d, ARGS.smoke, SEED)
    meta = D["meta"]

    X_train_scaled, X_val_scaled, X_test_scaled = D["X_train"], D["X_val"], D["X_test"]
    y_train, y_val, y_test = D["y_train"], D["y_val"], D["y_test"]

    # Load the original StandardScaler
    scaler_path = d / "scaler.pkl"
    if not scaler_path.exists():
        log.error(f"No scaler found at {scaler_path}")
        return None

    with open(scaler_path, "rb") as f:
        std_scaler = pickle.load(f)

    # Inverse transform to get raw (unscaled) values
    # Note: inverse_transform on SMOTE'd train (2.8M rows) may be slow
    log.info("  Inverse-transforming StandardScaler to get raw features ...")
    log.info("  (Fitting MinMax on raw train, then re-scaling test/val with same scaler)")

    with Timer() as t:
        X_train_raw = std_scaler.inverse_transform(X_train_scaled)
        X_val_raw   = std_scaler.inverse_transform(X_val_scaled)
        X_test_raw  = std_scaler.inverse_transform(X_test_scaled)
    log.info(f"  Inverse transform done in {t.elapsed:.1f}s")

    return {
        "X_train_std":  X_train_scaled,
        "X_train_raw":  X_train_raw,
        "X_val_std":    X_val_scaled,
        "X_val_raw":    X_val_raw,
        "X_test_std":   X_test_scaled,
        "X_test_raw":   X_test_raw,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "meta":    meta,
        "std_scaler": std_scaler,
    }


def apply_scaler(X_train_raw, X_val_raw, X_test_raw, scaler_name):
    """Apply a scaler to raw data."""
    if scaler_name == "standard":
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_train_raw)
        X_va = sc.transform(X_val_raw)
        X_te = sc.transform(X_test_raw)
    elif scaler_name == "minmax":
        sc = MinMaxScaler()
        X_tr = sc.fit_transform(X_train_raw)
        X_va = sc.transform(X_val_raw)
        X_te = sc.transform(X_test_raw)
    elif scaler_name == "none":
        X_tr, X_va, X_te = X_train_raw, X_val_raw, X_test_raw
    else:
        raise ValueError(f"Unknown scaler: {scaler_name}")
    return X_tr, X_va, X_te


def run_scaler_exp(splits, scaler_name):
    """Run all models for one scaler strategy."""
    meta        = splits["meta"]
    class_names = meta["class_names"]
    feat_names  = meta.get("feature_names", [])
    y_train, y_val, y_test = splits["y_train"], splits["y_val"], splits["y_test"]

    results = []

    # Scale
    log.info(f"\n  === Scaler: {scaler_name} ===")
    X_tr_all, X_va_all, X_te_all = apply_scaler(
        splits["X_train_raw"], splits["X_val_raw"], splits["X_test_raw"], scaler_name
    )

    # HEFS (run once)
    log.info("  Fitting HEFS ...")
    sel = HEFSSelector(cfg, method="hefs", top_k=20, seed=SEED)
    sel.fit(X_tr_all, y_train, feature_names=feat_names)
    X_tr = sel.transform(X_tr_all)
    X_va = sel.transform(X_va_all)
    X_te = sel.transform(X_te_all)

    n_sar  = sum(1 for f in sel.selected_features_ if f.startswith("sar_"))
    n_pcap = len(sel.selected_features_) - n_sar
    log.info(f"  Selected: {n_pcap} PCAP + {n_sar} SAR")

    for model_name in MODELS:
        log.info(f"\n  [{scaler_name}] {model_name}")
        set_seed(SEED)
        model = get_classical_model(model_name, seed=SEED)
        with Timer() as t:
            train_classical(model, X_tr, y_train, X_va, y_val)

        mm = ec.metrics(y_test, model.predict(X_te), class_names)
        f1_macro, acc, pcf_dict, f1_eval = mm["f1_macro"], mm["accuracy"], mm["per_class_f1"], mm["f1_eval"]

        log.info(f"  → F1-macro={f1_macro:.4f}  F1-EVAL={f1_eval:.4f}  "
                 f"DarkNexus={pcf_dict.get('DarkNexus',0):.4f}  Gafgyt={pcf_dict.get('Gafgyt',0):.4f}")

        results.append({
            "experiment": f"exp_scaler_{scaler_name}",
            "scaler":     scaler_name,
            "model":      model_name,
            "n_pcap_sel": n_pcap,
            "n_sar_sel":  n_sar,
            "selected":   sel.selected_features_,
            "f1_macro":   round(f1_macro, 4),
            "f1_eval":    round(f1_eval,  4),
            "accuracy":   round(acc,       4),
            "per_class_f1": pcf_dict,
            "darknexus_f1": pcf_dict.get("DarkNexus", 0),
            "gafgyt_f1":    pcf_dict.get("Gafgyt",    0),
            "train_time_s": round(t.elapsed, 2),
        })
        del model
        time.sleep(3)

    return results


def main():
    log.info("=" * 70)
    log.info("  Exp 5 & 6: Scaler Ablation (MinMax + No Scaling)")
    log.info("=" * 70)

    splits = load_raw_splits()
    if splits is None:
        return

    all_results = []

    # Only run MinMax and None (Standard is already Exp 2)
    for scaler_name in (["minmax"] if ARGS.smoke else ["minmax", "none"]):
        try:
            results = run_scaler_exp(splits, scaler_name)
            all_results.extend(results)
        except Exception as e:
            log.error(f"  FAILED for {scaler_name}: {e}")
            import traceback; traceback.print_exc()
        time.sleep(5)

    # Save
    out_path = ec.save(ARGS, all_results)

    # Summary
    print(f"\n{'='*100}")
    print(f"  EXP 5 & 6: SCALER ABLATION RESULTS (seed={SEED})")
    print(f"{'='*100}")
    print(f"  {'Scaler':<12} {'Model':<10} {'F1-macro':>10} {'F1-EVAL':>10} "
          f"{'DarkNexus':>10} {'Gafgyt':>8} {'Acc':>8}")
    print("  " + "─" * 72)

    # Add Exp 2 (standard) for comparison
    print(f"  {'standard':<12} {'(Exp 2)':<10} {'0.7983':>10} {'0.6693':>10} "
          f"{'0.4580':>10} {'0.5529':>8} {'0.9673':>8}  [XGBoost baseline]")

    for r in sorted(all_results, key=lambda x: (-x["f1_eval"], x["scaler"])):
        print(f"  {r['scaler']:<12} {r['model']:<10} {r['f1_macro']:>10.4f} "
              f"{r['f1_eval']:>10.4f} {r['darknexus_f1']:>10.4f} "
              f"{r['gafgyt_f1']:>8.4f} {r['accuracy']:>8.4f}")

    print(f"\n  DONE → {out_path}")


if __name__ == "__main__":
    main()
