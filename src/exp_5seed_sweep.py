"""
exp_5seed_sweep.py — 5-Seed Statistical Validation

Runs the 3 best configurations across 5 random seeds to:
  1. Estimate variance / confidence intervals
  2. Confirm results aren't seed-lucky
  3. Generate data for Friedman + Nemenyi tests

Best configs (based on full ablation analysis):
  Config A: No-SMOTE + HEFS-20 (standard) + XGBoost   — Best honest F1-EVAL (0.77)
  Config B: No-SMOTE + HEFS-20 (standard) + LGBM      — Best DarkNexus+Gafgyt combo
  Config C: Full-SMOTE + B_sar15 (5P+15S) + RF        — Best DarkNexus (0.64)
  Config D: Tiered-SMOTE + B_sar15 + LGBM             — Best practice SMOTE

Each config × 5 seeds = 20 runs total
Output: results/metrics/exp_5seed_sweep.json + LaTeX table

Usage:
  cd ids-benchmark && venv/bin/python src/exp_5seed_sweep.py [--config A,B,C,D]
"""

import sys, json, time, argparse
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import get_logger, load_config, set_seed, save_json, Timer
from features import score_gini, score_permutation, score_mutual_information, hefs_score
from models.classical import get_model, train_classical
import exp_common as ec
from imblearn.over_sampling import SMOTE

log = get_logger("sweep5")

# One invocation = one seed S, on that seed's OWN datasets (hash split + SMOTE both depend on S):
#   no_smote/tiered -> data/processed/fusion_none_s{S}, smote -> fusion_smart_s{S}.
# The old version looped 5 seeds over ONE fixed split, so seed variance excluded split variance.
def _extra(p):
    p.add_argument("--configs", default="A,B,C,D", help="Comma-separated config letters (default A,B,C,D)")
    p.add_argument("--smart-dir", default="data/processed/fusion_smart_s{seed}")
    p.add_argument("--none-dir", default="data/processed/fusion_none_s{seed}")


ARGS = ec.parse("exp_5seed_sweep", kind="none", extra=_extra)
cfg = ec.seeded_cfg(ARGS.seed)


# B_sar15 budget
B_SAR15 = {"sar_": 15, "": 5}

CONFIGS = {
    "A_nosmote_xgb":  {"data": "no_smote", "budget": None,    "model": "xgboost"},
    "B_nosmote_lgbm": {"data": "no_smote", "budget": None,    "model": "lgbm"},
    "C_smote_rf":     {"data": "smote",    "budget": B_SAR15, "model": "rf"},
    "D_tiered_lgbm":  {"data": "tiered",   "budget": B_SAR15, "model": "lgbm"},
}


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
        if len(selected) >= top_k:
            break
    return selected


def load_data(data_type):
    """Load the appropriate splits."""
    tmpl = ARGS.smart_dir if data_type == "smote" else ARGS.none_dir   # tiered: applied at runtime on none
    return ec.load_dir(ec.resolve(tmpl, ARGS.seed), ARGS.smoke, ARGS.seed)


def apply_tiered_smote(X_train, y_train, class_names, seed):
    """Apply the tiered SMOTE protocol (Generic 5× only)."""
    name_to_idx = {name: i for i, name in enumerate(class_names)}
    from collections import Counter
    from sklearn.utils.class_weight import compute_sample_weight

    counts = Counter(y_train.tolist())
    generic_idx = name_to_idx.get("Generic")

    if generic_idx is None or counts.get(generic_idx, 0) < 6:
        log.info("  Tiered: Generic not applicable, using no-SMOTE base")
        sw = compute_sample_weight("balanced", y_train)
        return X_train, y_train, sw

    target_generic = min(counts[generic_idx] * 5,
                         max(counts.values()) // 4)

    sampling_strategy = {idx: cnt for idx, cnt in counts.items()}
    sampling_strategy[generic_idx] = target_generic

    try:
        sm = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=3, random_state=seed)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        log.info(f"  Tiered SMOTE: Generic {counts[generic_idx]:,} → {target_generic:,}  "
                 f"total {len(y_train):,} → {len(y_res):,}")
    except Exception as e:
        log.error(f"  Tiered SMOTE failed: {e} — using no-SMOTE")
        X_res, y_res = X_train, y_train

    sw = compute_sample_weight("balanced", y_res)
    return X_res, y_res, sw


def run_one(cfg_name, cfg_spec, seed):
    """Run one (config, seed) combination. Returns metrics dict."""
    data = load_data(cfg_spec["data"])
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"],   data["y_val"]
    X_te, y_te = data["X_test"],  data["y_test"]
    cn, fn     = data["class_names"], data["feat_names"]

    sample_weight = None

    # Apply tiered SMOTE if needed (uses seed for reproducibility)
    if cfg_spec["data"] == "tiered":
        X_tr, y_tr, sample_weight = apply_tiered_smote(X_tr, y_tr, cn, seed)

    # Compute HEFS scores for this seed's training data
    fs_cfg = cfg["feature_selection"]
    set_seed(seed)
    gini_scores, et = score_gini(X_tr, y_tr, fs_cfg["n_estimators"], seed)
    perm_scores     = score_permutation(X_tr, y_tr, et, fs_cfg["n_repeats_perm"], seed)
    del et
    import gc; gc.collect()
    mi_scores       = score_mutual_information(X_tr, y_tr, seed)
    combined        = hefs_score(gini_scores, perm_scores, mi_scores,
                                  fs_cfg["w1"], fs_cfg["w2"], fs_cfg["w3"])

    # Select features
    indices  = apply_budget(combined, fn, cfg_spec["budget"])
    sel_feat = [fn[i] for i in indices]
    n_sar    = sum(1 for f in sel_feat if f.startswith("sar_"))
    n_pcap   = len(sel_feat) - n_sar

    X_tr_s = X_tr[:, indices]
    X_va_s = X_va[:, indices]
    X_te_s = X_te[:, indices]

    # Train
    set_seed(seed)
    model = get_model(cfg_spec["model"], seed=seed)
    with Timer() as t:
        train_classical(model, X_tr_s, y_tr, X_va_s, y_va,
                        sample_weight=sample_weight)

    # Evaluate
    mm = ec.metrics(y_te, model.predict(X_te_s), cn)
    f1_macro, acc, pcf_dict, f1_eval = mm["f1_macro"], mm["accuracy"], mm["per_class_f1"], mm["f1_eval"]

    log.info(f"  [{cfg_name}/seed={seed}]  "
             f"F1-EVAL={f1_eval:.4f}  DarkNexus={pcf_dict.get('DarkNexus',0):.4f}  "
             f"Gafgyt={pcf_dict.get('Gafgyt',0):.4f}  ({t.elapsed:.1f}s)")

    del model
    return {
        "config":       cfg_name,
        "data_type":    cfg_spec["data"],
        "model":        cfg_spec["model"],
        "seed":         seed,
        "n_pcap_sel":   n_pcap,
        "n_sar_sel":    n_sar,
        "selected_features": sel_feat,
        "f1_macro":     round(f1_macro, 4),
        "f1_eval":      round(f1_eval,  4),
        "accuracy":     round(acc,       4),
        "per_class_f1": pcf_dict,
        "darknexus_f1": pcf_dict.get("DarkNexus", 0),
        "gafgyt_f1":    pcf_dict.get("Gafgyt",    0),
        "train_rows":   len(y_tr),
        "train_time_s": round(t.elapsed, 2),
    }


def print_summary(results):
    """Print mean ± std table across seeds."""
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in results:
        grouped[r["config"]].append(r)

    print(f"\n{'='*90}")
    print(f"  5-SEED SWEEP SUMMARY")
    print(f"{'='*90}")
    print(f"  {'Config':<22} {'Model':<10} {'Data':<10} "
          f"{'F1-EVAL':>12} {'DarkNexus':>12} {'Gafgyt':>10}")
    print("  " + "─" * 80)

    for cfg_name in CONFIGS:
        rows = grouped.get(cfg_name, [])
        if not rows:
            continue
        evals  = [r["f1_eval"]      for r in rows]
        dns    = [r["darknexus_f1"] for r in rows]
        gafgts = [r["gafgyt_f1"]    for r in rows]

        model     = rows[0]["model"]
        data_type = rows[0]["data_type"]
        print(f"  {cfg_name:<22} {model:<10} {data_type:<10} "
              f"{np.mean(evals):>7.4f}±{np.std(evals):.4f} "
              f"{np.mean(dns):>7.4f}±{np.std(dns):.4f} "
              f"{np.mean(gafgts):>6.4f}±{np.std(gafgts):.4f}")

    # Best overall
    all_evals = {c: np.mean([r["f1_eval"] for r in grouped[c]]) for c in grouped}
    all_dns   = {c: np.mean([r["darknexus_f1"] for r in grouped[c]]) for c in grouped}
    print(f"\n  ★ Best mean F1-EVAL:    {max(all_evals, key=all_evals.get)} = {max(all_evals.values()):.4f}")
    print(f"  ★ Best mean DarkNexus:  {max(all_dns,   key=all_dns.get)}   = {max(all_dns.values()):.4f}")


def main():
    args = ARGS

    # Config letters support config letters directly
    letter_map = {"A": "A_nosmote_xgb", "B": "B_nosmote_lgbm",
                  "C": "C_smote_rf",    "D": "D_tiered_lgbm"}
    active_configs = {}
    for letter in args.configs.split(","):
        key = letter_map.get(letter.strip())
        if key and key in CONFIGS:
            active_configs[key] = CONFIGS[key]
        elif letter.strip() in CONFIGS:
            active_configs[letter.strip()] = CONFIGS[letter.strip()]

    if args.smoke:
        active_configs = dict(list(active_configs.items())[:2])
    seeds = [args.seed]
    total = len(active_configs) * len(seeds)

    log.info("=" * 70)
    log.info(f"  Seed sweep: {len(active_configs)} configs, seed {args.seed} = {total} runs")
    log.info("=" * 70)

    # Load existing results to support resuming
    out_path = args.out
    existing = []
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
            log.info(f"  Resuming: {len(existing)} existing results found")
        except Exception:
            pass

    done_set = {(r["config"], r["seed"]) for r in existing}
    all_results = list(existing)

    run_num = 0
    for cfg_name, cfg_spec in active_configs.items():
        for seed in seeds:
            if (cfg_name, seed) in done_set:
                log.info(f"  Skipping {cfg_name}/seed={seed} (already done)")
                continue
            run_num += 1
            log.info(f"\n  Run {run_num}/{total}: {cfg_name} seed={seed}")
            result = run_one(cfg_name, cfg_spec, seed)
            all_results.append(result)

            # Save incrementally
            save_json(all_results, str(out_path))
            time.sleep(5)

    print_summary(all_results)
    log.info(f"\n  DONE → Saved {len(all_results)} results to {out_path}")


if __name__ == "__main__":
    main()
