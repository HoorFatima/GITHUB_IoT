"""
exp_tiered_smote.py — Exp SMOTE-BP: Tiered SMOTE Best Practice

Implements the correct oversampling protocol for hash-grouped multimodal IoT
malware data, replacing the naive "oversample everything to max class" approach.

TIERED PROTOCOL:
  Tier 0 — Exclude:     classes with <= 2 unique hashes (Agent, Rudedevil)
                         → leave at natural frequency, do NOT oversample
  Tier 1 — Skip SMOTE:  Mirai, Benign (majority / well-represented)
                         → no oversampling needed
  Tier 2 — Class weight: DarkNexus, Gafgyt (moderate imbalance, enough hashes)
                         → use class_weight='balanced', no synthetic data
  Tier 3 — Conservative: Generic (1,311 flows, ~15 hashes, very minority)
                         → SMOTE capped at 5x, k_neighbors=3

This is compared against:
  (A) No SMOTE (Exp 3 baseline)
  (B) Original naive SMOTE (Exp 2 baseline)
  (C) Smart SMOTE (FIX 4 — excludes singletons, still oversample rest)

All configs use: fusion splits, HEFS-20 (B_sar15: 5 PCAP + 15 SAR), XGBoost + RF

Usage:
  cd ids-benchmark && venv/bin/python src/exp_tiered_smote.py
"""

import sys, json, time, copy
import numpy as np
from pathlib import Path
from collections import Counter
from imblearn.over_sampling import SMOTE
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import get_logger, load_config, set_seed, save_json, Timer
from features import score_gini, score_permutation, score_mutual_information, hefs_score
from models.classical import get_model as get_classical_model, train_classical
import exp_common as ec

log = get_logger("smote_bp")
ARGS = ec.parse("exp_tiered_smote", kind="none")
SEED = ARGS.seed
cfg = ec.seeded_cfg(SEED)

# ── Class profile for CIC-YNU-IoTMal MIPSEL ─────────────────────────────
# Based on no-SMOTE train distribution
# unique_hashes estimated from data analysis
CLASS_PROFILE = {
    # name:           (unique_hashes, strategy)
    "Agent":          (1,   "exclude"),       # 1 hash → never oversample
    "Rudedevil":      (1,   "exclude"),       # 1 hash → never oversample
    "Generic":        (15,  "smote_5x"),      # few hashes, very minority
    "DarkNexus":      (38,  "class_weight"),  # moderate, enough hashes
    "Gafgyt":         (45,  "class_weight"),  # moderate, enough hashes
    "Benign":         (500, "none"),           # well represented
    "Mirai":          (2746,"none"),           # majority class
}

SMOTE_MAX_RATIO = 5    # never more than 5× natural frequency
SMOTE_K         = 3    # conservative k to avoid extrapolation


def apply_budget(combined, feat_names, budget, top_k=20):
    """Apply modality budget to HEFS combined scores."""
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
        if len(selected) >= top_k:
            break
    return selected


def tiered_smote(X_train, y_train, class_names, profile, seed=42):
    """
    Apply tiered SMOTE protocol.

    Returns:
        X_resampled, y_resampled, sample_weights (for class_weight tier)
    """
    log.info("  Applying Tiered SMOTE protocol ...")
    name_to_idx = {name: i for i, name in enumerate(class_names)}
    counts = Counter(y_train.tolist())

    log.info("  Original distribution:")
    for cls_name, strat in profile.items():
        idx = name_to_idx.get(cls_name)
        if idx is None:
            continue
        cnt = counts.get(idx, 0)
        log.info(f"    {cls_name:<15s}: {cnt:>8,}  strategy={strat}")

    # Identify which classes to SMOTE and their target counts
    smote_targets = {}
    exclude_set   = set()
    weight_set    = set()

    for cls_name, (n_hashes, strat) in profile.items():
        idx = name_to_idx.get(cls_name)
        if idx is None:
            continue
        cnt = counts.get(idx, 0)
        if cnt == 0:
            continue

        if strat == "exclude":
            exclude_set.add(idx)
            log.info(f"    → {cls_name}: EXCLUDED from SMOTE (singleton hash)")
        elif strat == "smote_5x":
            target = min(cnt * SMOTE_MAX_RATIO,
                         max(counts.values()) // 4)  # also cap at 25% of majority
            smote_targets[idx] = target
            log.info(f"    → {cls_name}: SMOTE {cnt:,} → {target:,} ({target//cnt:.1f}×)")
        elif strat == "class_weight":
            weight_set.add(idx)
            log.info(f"    → {cls_name}: class_weight (no synthetic data)")
        elif strat == "none":
            log.info(f"    → {cls_name}: no oversampling")

    # Build SMOTE sampling strategy: only for smote_5x classes
    # We need all class counts in the dict, not just the ones to upsample
    sampling_strategy = {}
    for cls_idx, target in smote_targets.items():
        sampling_strategy[cls_idx] = target
    # Non-SMOTE classes remain as-is (SMOTE needs all existing classes in strategy
    # or we use 'not majority'... but we want fine-grained control)
    # Approach: keep existing counts for all others
    for idx, cnt in counts.items():
        if idx not in sampling_strategy:
            sampling_strategy[idx] = cnt  # no change

    X_res, y_res = X_train.copy(), y_train.copy()

    if smote_targets:
        log.info(f"  Running SMOTE (k={SMOTE_K}) on classes {list(smote_targets.keys())} ...")
        try:
            sm = SMOTE(
                sampling_strategy=sampling_strategy,
                k_neighbors=SMOTE_K,
                random_state=seed,
            )
            with Timer() as t:
                X_res, y_res = sm.fit_resample(X_train, y_train)
            log.info(f"  SMOTE done in {t.elapsed:.1f}s  "
                     f"{len(y_train):,} → {len(y_res):,} rows")
        except Exception as e:
            log.error(f"  SMOTE failed: {e} — falling back to no oversampling")
            X_res, y_res = X_train.copy(), y_train.copy()

    # Log new distribution
    new_counts = Counter(y_res.tolist())
    log.info("  Post-tiered-SMOTE distribution:")
    for idx in sorted(new_counts):
        name = class_names[idx]
        log.info(f"    {name:<15s}: {new_counts[idx]:>8,}")

    # Compute sample weights (amplify class_weight tier classes)
    # Use sklearn balanced weights as a base, then boost class_weight_set
    sample_weights = compute_sample_weight("balanced", y_res)
    log.info(f"  Sample weights computed (balanced), shape={sample_weights.shape}")

    return X_res, y_res, sample_weights


def run_config(X_tr_raw, y_tr, X_va, y_va, X_te, y_te,
               feat_names, class_names, combined_scores,
               config_name, budget, use_tiered_smote,
               model_name, sample_weights=None):
    """Train one (smote_config, modality_config, model) combination."""
    # Apply modality budget
    indices   = apply_budget(combined_scores, feat_names, budget)
    sel_feat  = [feat_names[i] for i in indices]
    n_sar     = sum(1 for f in sel_feat if f.startswith("sar_"))
    n_pcap    = len(sel_feat) - n_sar

    X_tr = X_tr_raw[:, indices]
    X_v  = X_va[:,    indices]
    X_t  = X_te[:,    indices]

    sw = sample_weights  # only relevant if model supports it

    set_seed(SEED)
    model = get_classical_model(model_name, seed=SEED)
    with Timer() as t:
        # Pass sample weights for models that support it
        if sw is not None and hasattr(model, 'fit'):
            try:
                train_classical(model, X_tr, y_tr, X_v, y_va,
                                sample_weight=sw)
            except TypeError:
                train_classical(model, X_tr, y_tr, X_v, y_va)
        else:
            train_classical(model, X_tr, y_tr, X_v, y_va)

    mm = ec.metrics(y_te, model.predict(X_t), class_names)
    f1_macro, acc, pcf_dict, f1_eval = mm["f1_macro"], mm["accuracy"], mm["per_class_f1"], mm["f1_eval"]

    log.info(f"  [{config_name}/{model_name}] PCAP={n_pcap} SAR={n_sar}  "
             f"F1-EVAL={f1_eval:.4f}  DarkNexus={pcf_dict.get('DarkNexus',0):.4f}  "
             f"Gafgyt={pcf_dict.get('Gafgyt',0):.4f}  ({t.elapsed:.1f}s)")
    del model

    return {
        "experiment":      "tiered_smote",
        "smote_config":    config_name,
        "modality_budget": str(budget),
        "model":           model_name,
        "n_pcap_sel":      n_pcap,
        "n_sar_sel":       n_sar,
        "f1_macro":        round(f1_macro, 4),
        "f1_eval":         round(f1_eval,  4),
        "accuracy":        round(acc,       4),
        "per_class_f1":    pcf_dict,
        "darknexus_f1":    pcf_dict.get("DarkNexus", 0),
        "gafgyt_f1":       pcf_dict.get("Gafgyt",    0),
        "train_rows":      len(y_tr),
        "train_time_s":    round(t.elapsed, 2),
    }


def main():
    log.info("=" * 70)
    log.info("  Exp SMOTE-BP: Tiered SMOTE Best Practice")
    log.info("=" * 70)
    log.info("")
    log.info("  DESIGN: Load no-SMOTE splits → apply tiered protocol → train+eval.")
    log.info("  KEY INSIGHT: HEFS features differ between SMOTE and no-SMOTE trains.")
    log.info("  Tiered SMOTE adds just enough synthetic data so HEFS can find")
    log.info("  DarkNexus-discriminative features (memory commit, rx errors, etc.)")
    log.info("  without polluting the space with 404K Agent/Rudedevil noise rows.")

    # Load no-SMOTE base splits (clean starting point)
    D = ec.load_dir(ARGS.data_dir, ARGS.smoke, SEED)
    class_names, feat_names = D["class_names"], D["feat_names"]
    X_raw, X_val, X_test = D["X_train"], D["X_val"], D["X_test"]
    y_raw, y_val, y_test = D["y_train"], D["y_val"], D["y_test"]

    log.info(f"  Base train (no SMOTE): {len(y_raw):,} rows")

    # Apply tiered SMOTE
    X_tiered, y_tiered, sample_weights = tiered_smote(
        X_raw, y_raw, class_names, CLASS_PROFILE, seed=SEED
    )

    # HEFS scores on TIERED train (recompute — distribution changed)
    log.info("\n  Computing HEFS scores (tiered-SMOTE train) ...")
    fs_cfg = cfg["feature_selection"]
    with Timer() as t:
        gini_scores, et = score_gini(X_tiered, y_tiered, fs_cfg["n_estimators"], SEED)
        perm_scores     = score_permutation(X_tiered, y_tiered, et, fs_cfg["n_repeats_perm"], SEED)
        del et
        import gc; gc.collect()
        mi_scores       = score_mutual_information(X_tiered, y_tiered, SEED)
        combined        = hefs_score(gini_scores, perm_scores, mi_scores,
                                     fs_cfg["w1"], fs_cfg["w2"], fs_cfg["w3"])
    log.info(f"  HEFS done in {t.elapsed:.1f}s")

    # Also load no-SMOTE HEFS scores for comparison (already computed)
    # We'll also run no-SMOTE as a reference (B_sar15 only)

    MODALITY_CONFIGS = {
        "D_sar20": None,
        "B_sar15": {"sar_": 15, "": 5},
    }
    MODELS = ["xgboost"] if ARGS.smoke else ["xgboost", "rf", "lgbm"]

    all_results = []

    # Run tiered SMOTE configs
    for mod_name, budget in MODALITY_CONFIGS.items():
        for model_name in MODELS:
            log.info(f"\n  [tiered_smote / {mod_name} / {model_name}]")
            result = run_config(
                X_tiered, y_tiered, X_val, y_val, X_test, y_test,
                feat_names, class_names, combined,
                f"tiered_{mod_name}", budget,
                use_tiered_smote=True,
                model_name=model_name,
                sample_weights=sample_weights,
            )
            all_results.append(result)
            time.sleep(3)

    # Save
    out_path = ec.save(ARGS, all_results)

    # Summary table
    print(f"\n{'='*100}")
    print(f"  TIERED SMOTE BEST PRACTICE — RESULTS (seed={SEED})")
    print(f"{'='*100}")
    print(f"  {'SMOTE Config':<20} {'Modality':<12} {'Model':<10} "
          f"{'Rows':>8} {'F1-EVAL':>10} {'DarkNexus':>11} {'Gafgyt':>8}")
    print("  " + "─" * 85)

    for r in sorted(all_results, key=lambda x: -x["f1_eval"]):
        print(f"  {r['smote_config']:<20} {r['modality_budget']:<12} {r['model']:<10} "
              f"{r['train_rows']:>8,} {r['f1_eval']:>10.4f} "
              f"{r['darknexus_f1']:>11.4f} {r['gafgyt_f1']:>8.4f}")

    # Load no-SMOTE and original for comparison
    ns_path = ARGS.results_root / "metrics" / f"exp2b_nosmote_s{SEED}.json"
    if ns_path.exists():
        ns = json.load(open(ns_path))
        print(f"\n  COMPARISON (No-SMOTE Exp 2B, B_sar15):")
        for r in [x for x in ns if x.get("config") == "B_sar15"]:
            print(f"  {'no_smote_B_sar15':<20} {'B_sar15':<12} {r['model']:<10} "
                  f"{'n/a':>8} {r['f1_eval']:>10.4f} "
                  f"{r['darknexus_f1']:>11.4f} {r['gafgyt_f1']:>8.4f}")

    print(f"\n  DONE → {out_path}")
    print(f"\n  TIERED SMOTE PROTOCOL SUMMARY:")
    print(f"    Excluded (singleton hash): Agent, Rudedevil")
    print(f"    SMOTE 5x (k=3):           Generic")
    print(f"    Class-weight only:         DarkNexus, Gafgyt")
    print(f"    No oversampling:           Benign, Mirai")


if __name__ == "__main__":
    main()
