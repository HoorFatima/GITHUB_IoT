"""
train.py — Training Orchestrator for CIC-YNU-IoTMal 2026 Benchmark.

CLI usage:
  # Fast sanity check (~2-3 min): subsamples 50K rows, 2 DL epochs
  python src/train.py --smoke

  # Full overkill baseline — all 12 models × 5 seeds
  python src/train.py --experiment baseline --model all --n_runs 5

  # Single model, all seeds
  python src/train.py --experiment baseline --model rf --n_runs 5

  # Single model, single seed
  python src/train.py --experiment baseline --model cnn1d --run_id 0 --seed 42

Hardware:
  - CPU: 22 / 28 cores (80% cap via safe_n_jobs)
  - GPU: all PyTorch DL models + XGBoost (device='cuda')
  - sklearn classical models: CPU only (no GPU path in sklearn)

Standing Rules:
  - Sequential model execution — no parallel model runs
  - 10s RAM-flush sleep between runs
  - No self-monitoring — user triggers each step
"""

import sys
import os
import time
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

# ── Path setup ──────────────────────────────────────────
ROOT = Path(__file__).parent.parent   # ids-benchmark/
sys.path.insert(0, str(ROOT / "src"))

warnings.filterwarnings("ignore", message=".*n_jobs.*has no effect.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*resource_tracker.*leaked semaphore.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*resource_tracker.*leaked semlock.*", category=UserWarning)

from utils import get_logger, load_config, set_seed, save_json, Timer, make_dirs, safe_n_jobs
from features import HEFSSelector
from models.classical import (get_model as get_classical_model,
                               train_classical, evaluate_classical, CLASSICAL_NAMES)
from models.deep import (get_model as get_deep_model, get_loaders,
                          train_model as train_deep, evaluate_deep, DEVICE)

log = get_logger("train")

# ──────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────

DEEP_NAMES      = ["mlp", "cnn1d", "bilstm", "cnn_lstm", "autoencoder"]
ALL_MODEL_NAMES = CLASSICAL_NAMES + DEEP_NAMES
SEEDS           = [42, 43, 44, 45, 46]
TRAIN_CAP_PER_CLASS = None   # set from --train-cap-per-class

# ──────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────

def resolve_data_dir(experiment: str, seed: int = None, template: str = None) -> Path:
    """data dir for (experiment, seed): template.format(seed=seed) if given, else data/processed/<experiment>."""
    if template:
        d = Path(template.format(seed=seed, experiment=experiment))
        return d if d.is_absolute() else ROOT / d
    return ROOT / "data" / "processed" / experiment


def load_splits(experiment: str, base: Path = ROOT, data_dir: Path = None) -> dict:
    """Load preprocessed numpy splits + metadata for a given experiment."""
    d = Path(data_dir) if data_dir else base / "data" / "processed" / experiment
    if not d.exists():
        raise FileNotFoundError(
            f"No preprocessed data for experiment '{experiment}' at {d}\n"
            f"Run: python src/preprocessing.py --experiment {experiment}"
        )
    splits = {}
    for name in ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]:
        splits[name] = np.load(str(d / f"{name}.npy"))

    meta_path = d / "metadata.json"
    splits["meta"] = json.load(open(meta_path)) if meta_path.exists() else {}

    if TRAIN_CAP_PER_CLASS:   # --train-cap-per-class (queue --smoke): rare classes kept whole
        rng = np.random.RandomState(0)
        keep = np.sort(np.concatenate([
            rng.permutation(np.where(splits["y_train"] == c)[0])[:TRAIN_CAP_PER_CLASS]
            for c in np.unique(splits["y_train"])]))
        splits["X_train"], splits["y_train"] = splits["X_train"][keep], splits["y_train"][keep]

    log.info(f"Loaded splits: train={splits['X_train'].shape} "
             f"val={splits['X_val'].shape} test={splits['X_test'].shape}")
    return splits


def subsample_splits(splits: dict, n: int, seed: int = 42) -> dict:
    """Cap training data to n rows (smoke test helper)."""
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(splits["X_train"]), min(n, len(splits["X_train"])), replace=False)
    s = dict(splits)
    s["X_train"] = splits["X_train"][idx]
    s["y_train"] = splits["y_train"][idx]
    log.info(f"  [smoke] Subsampled train: {splits['X_train'].shape} → {s['X_train'].shape}")
    return s


# ──────────────────────────────────────────────────────────
# Feature selection
# ──────────────────────────────────────────────────────────

def apply_hefs(X_train, y_train, X_val, X_test,
               feature_names: list, cfg: dict, seed: int = None) -> tuple:
    """
    Fit HEFS on training data, transform val + test.
    HEFSSelector reads w1/w2/w3/lambda_red from cfg['feature_selection'].
    Returns (X_train_fs, X_val_fs, X_test_fs, selected_features).
    """
    fs_cfg = cfg.get("feature_selection", {})
    method = fs_cfg.get("method", "hefs")
    top_k  = fs_cfg.get("top_k", 20)

    log.info(f"  Fitting HEFS (method={method}, top_k={top_k}, "
             f"n_train={X_train.shape[0]:,}) ...")

    selector = HEFSSelector(cfg, method=method, top_k=top_k, seed=seed)
    selector.fit(X_train, y_train, feature_names=feature_names)
    selected = selector.selected_features_

    X_tr_fs = selector.transform(X_train)
    X_va_fs = selector.transform(X_val)
    X_te_fs = selector.transform(X_test)

    log.info(f"  HEFS selected {len(selected)} features: {selected}")
    return X_tr_fs, X_va_fs, X_te_fs, selected


# ──────────────────────────────────────────────────────────
# Single-model single-seed experiment
# ──────────────────────────────────────────────────────────

def run_experiment(cfg: dict, experiment: str, model_name: str,
                   seed: int = 42, run_id: int = 0,
                   save_model: bool = True,
                   preloaded_splits: dict = None,
                   data_dir: Path = None,
                   results_root: Path = None) -> dict:
    """
    Full pipeline for one model × one seed.

    preloaded_splits: pass already-loaded splits to avoid re-loading from disk
                      on every seed (saves I/O in multi_run).
    Returns metrics dict.
    """
    results_root = Path(results_root) if results_root else ROOT / "results"
    set_seed(seed)
    log.info(f"\n{'='*60}")
    log.info(f"  Experiment : {experiment}")
    log.info(f"  Model      : {model_name}")
    log.info(f"  Seed       : {seed}  (run {run_id})")
    log.info(f"{'='*60}")

    # ── 1. Load data ────────────────────────────────────
    splits      = preloaded_splits if preloaded_splits is not None else load_splits(experiment, data_dir=data_dir)
    X_train     = splits["X_train"]
    X_val       = splits["X_val"]
    X_test      = splits["X_test"]
    y_train     = splits["y_train"]
    y_val       = splits["y_val"]
    y_test      = splits["y_test"]
    meta        = splits.get("meta", {})
    class_names = meta.get("class_names", [str(i) for i in np.unique(y_test)])
    feat_names  = meta.get("feature_names", [f"f{i}" for i in range(X_train.shape[1])])
    n_classes   = len(class_names)

    # ── 2. Feature selection ─────────────────────────────
    X_tr_fs, X_va_fs, X_te_fs, selected_feats = apply_hefs(
        X_train, y_train, X_val, X_test, feat_names, cfg, seed=seed
    )

    # ── 3. Train ─────────────────────────────────────────
    out_dir = results_root / "models" / experiment / f"{model_name}_run{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if model_name in DEEP_NAMES:
        # ── Deep Learning (GPU) ──────────────────────────
        dl_cfg    = cfg.get("training", {})
        input_dim = X_tr_fs.shape[1]
        model     = get_deep_model(model_name, input_dim, n_classes)

        train_loader, val_loader = get_loaders(
            X_tr_fs, y_train, X_va_fs, y_val,
            batch_size=dl_cfg.get("dl_batch_size", 256),
        )
        model_path = str(out_dir / "best_model.pth") if save_model else None

        with Timer() as t:
            history = train_deep(
                model, train_loader, val_loader,
                epochs   = dl_cfg.get("dl_epochs", 50),
                lr       = dl_cfg.get("dl_lr", 1e-3),
                patience = dl_cfg.get("early_stopping_patience", 7),
                device   = DEVICE,
                save_path= model_path,
            )
        train_time = t.elapsed
        save_json(history, str(out_dir / "history.json"))
        metrics = evaluate_deep(model, X_te_fs, y_test, class_names, device=DEVICE)

    else:
        # ── Classical ML (CPU / XGBoost on GPU) ─────────
        model = get_classical_model(model_name, seed=seed)
        train_info = train_classical(model, X_tr_fs, y_train, X_va_fs, y_val)
        train_time = train_info["train_time_s"]

        if save_model:
            import pickle
            with open(out_dir / "model.pkl", "wb") as f:
                pickle.dump(model, f)

        metrics = evaluate_classical(model, X_tr_fs, y_train, X_te_fs, y_test, class_names)

    # ── 4. Attach metadata ───────────────────────────────
    metrics.update({
        "experiment":       experiment,
        "model":            model_name,
        "seed":             seed,
        "run_id":           run_id,
        "train_time_s":     round(train_time, 4),
        "n_train":          int(X_tr_fs.shape[0]),
        "n_test":           int(X_te_fs.shape[0]),
        "n_features_in":    int(X_train.shape[1]),
        "n_features_sel":   int(X_tr_fs.shape[1]),
        "selected_features": selected_feats,
        "device":           str(DEVICE),
    })

    # ── 5. Save metrics (_y_pred is an array: kept in memory for multi_run, never in JSON) ──
    save_json({k: v for k, v in metrics.items() if k != "_y_pred"}, str(out_dir / "metrics.json"))

    log.info(
        f"  [{model_name}] Acc={metrics['accuracy']:.4f} | "
        f"F1-macro={metrics['f1_macro']:.4f} | "
        f"F1-weighted={metrics['f1_weighted']:.4f} | "
        f"AUC={metrics.get('roc_auc_macro') or 'N/A'} | "
        f"Train={train_time:.1f}s"
    )
    metrics["_y_true"] = np.asarray(y_test)
    metrics["_class_names"] = list(class_names)
    return metrics


# ──────────────────────────────────────────────────────────
# Multi-seed aggregation
# ──────────────────────────────────────────────────────────

def _clean(m: dict) -> dict:
    """JSON-safe copy of a metrics dict: drop the in-memory arrays (_y_pred, _y_true, _class_names)."""
    return {k: v for k, v in m.items() if not k.startswith("_")}


def multi_run(cfg: dict, experiment: str, model_name: str,
              n_runs: int = 5, ram_flush_sleep: int = 10,
              preloaded_splits: dict = None,
              data_dir_template: str = None,
              results_root: Path = None,
              save_model: bool = True) -> dict:
    """
    Run one model across n_runs seeds, aggregate mean ± std.
    Seed S loads its own dataset when data_dir_template is given (e.g. data/processed/fusion_smart_s{seed}),
    otherwise one shared dataset (data/processed/<experiment>) is loaded once.
    Seed-level checkpointing: each completed seed is saved immediately (JSON + preds_seed_<S>.npz);
    on crash+resume, already-done seeds are loaded from disk and skipped.
    """
    import json
    results_root = Path(results_root) if results_root else ROOT / "results"
    seeds = SEEDS[:n_runs]
    all_m = []

    # ── Checkpoint directory (per experiment + model) ────
    ckpt_dir  = results_root / "checkpoints" / experiment / model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Load any already-completed seeds from disk ───────
    for run_id, seed in enumerate(seeds):
        ckpt_file = ckpt_dir / f"seed_{seed}_run{run_id}.json"
        if ckpt_file.exists():
            try:
                with open(ckpt_file) as f:
                    saved = json.load(f)
                all_m.append(saved)
                log.info(f"  ↩  Resumed seed={seed} run_id={run_id} from checkpoint "
                         f"(F1-macro={saved.get('f1_macro', 'N/A'):.4f})")
            except Exception as e:
                log.warning(f"  Checkpoint load failed for seed={seed}: {e} — will re-run")

    # ── Determine which seeds still need running ──────────
    completed_seeds = {m["seed"] for m in all_m if "seed" in m}
    remaining = [(rid, s) for rid, s in enumerate(seeds) if s not in completed_seeds]

    if not remaining:
        log.info(f"  ✓  All {n_runs} seeds already checkpointed — skipping re-run.")
    else:
        shared = preloaded_splits
        if shared is None and not data_dir_template:
            shared = load_splits(experiment)   # one dataset for all seeds

        for i, (run_id, seed) in enumerate(remaining):
            log.info(f"\n[{run_id+1}/{n_runs}] seed={seed}")
            try:
                data_dir = resolve_data_dir(experiment, seed, data_dir_template) if data_dir_template else None
                splits = shared if shared is not None else load_splits(experiment, data_dir=data_dir)
                m = run_experiment(cfg, experiment, model_name,
                                   seed=seed, run_id=run_id, save_model=save_model,
                                   preloaded_splits=splits, results_root=results_root)
                # predictions first, JSON last: JSON existing == seed complete
                np.savez_compressed(ckpt_dir / f"preds_seed_{seed}.npz",
                                    y_true=m["_y_true"], y_pred=m["_y_pred"],
                                    class_names=np.array(m["_class_names"]))
                m = _clean(m)
                m["data_dir"] = str(data_dir) if data_dir else None
                ckpt_file = ckpt_dir / f"seed_{seed}_run{run_id}.json"
                with open(ckpt_file, "w") as f:
                    json.dump(m, f, indent=2, default=str)
                all_m.append(m)
                log.info(f"  💾 Checkpointed seed={seed} → {ckpt_file.name}")
                del splits

            except Exception as e:
                log.error(f"  Run {run_id} (seed={seed}) failed: {e}")
                import traceback; traceback.print_exc()

            if i < len(remaining) - 1:
                log.info(f"  ⏸  Sleeping {ram_flush_sleep}s to flush RAM ...")
                time.sleep(ram_flush_sleep)

    if not all_m:
        log.error(f"[{model_name}] All runs failed!")
        return {"error": "all runs failed"}

    # ── Aggregate ──────────────────────────────────────
    scalar_keys = [
        "accuracy", "f1_macro", "f1_eval", "f1_weighted",
        "precision_macro", "precision_weighted",
        "recall_macro", "recall_weighted",
        "roc_auc_macro", "fpr_macro",
        "inference_time_s", "train_time_s",
    ]
    agg = {"experiment": experiment, "model": model_name, "n_runs": len(all_m),
           "seeds": sorted(m["seed"] for m in all_m)}
    for k in scalar_keys:
        vals = [m[k] for m in all_m if m.get(k) is not None]
        if vals:
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 6)
            agg[f"{k}_std"]  = round(float(np.std(vals)),  6)

    # ── Save CSV (per-run rows) ───────────────────────────
    rows = []
    for m in all_m:
        row = {k: m.get(k) for k in scalar_keys + ["seed", "run_id"]}
        row["experiment"] = experiment
        row["model"]      = model_name
        rows.append(row)

    csv_dir  = results_root / "metrics"
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / f"{experiment}_{model_name}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    log.info(f"  Saved CSV → {csv_path}")

    agg_path = csv_dir / f"{experiment}_{model_name}_agg.json"
    save_json(agg, str(agg_path))

    log.success(
        f"  [{model_name}] {len(all_m)}-run summary: "
        f"F1-macro = {agg.get('f1_macro_mean', 0):.4f} "
        f"± {agg.get('f1_macro_std', 0):.4f}"
        + (f" | F1-EVAL = {agg['f1_eval_mean']:.4f} ± {agg['f1_eval_std']:.4f}" if "f1_eval_mean" in agg else "")
    )
    return agg


# ──────────────────────────────────────────────────────────
# Run-all convenience
# ──────────────────────────────────────────────────────────

def run_all_models(cfg: dict, experiment: str, n_runs: int = 5,
                   skip: list = None, resume: bool = False,
                   models: list = None, data_dir_template: str = None,
                   results_root: Path = None, save_model: bool = True) -> dict:
    """
    Run every model sequentially with RAM flush between each.
    Loads data ONCE and passes to all models to save disk I/O.
    With resume=True: auto-skips models whose final CSV already exists
    and resumes partial models from their seed-level checkpoints.
    """
    skip    = skip or []
    results_root = Path(results_root) if results_root else ROOT / "results"
    models  = [m for m in (models or ALL_MODEL_NAMES) if m not in skip]
    all_agg = {}
    csv_dir = results_root / "metrics"

    if resume:
        # Auto-detect fully-completed models (CSV + agg JSON both exist)
        auto_skip = []
        for model_name in models:
            csv_path = csv_dir / f"{experiment}_{model_name}.csv"
            agg_path = csv_dir / f"{experiment}_{model_name}_agg.json"
            if csv_path.exists() and agg_path.exists():
                auto_skip.append(model_name)
                import json
                with open(agg_path) as f:
                    all_agg[model_name] = json.load(f)
                log.info(f"  ↩  [{model_name}] already complete — loaded from {agg_path.name}")
        models = [m for m in models if m not in auto_skip]
        if auto_skip:
            log.info(f"  Auto-skipped {len(auto_skip)} completed models: {auto_skip}")

    log.info(f"\nRunning {len(models)} models × {n_runs} seeds "
             f"= {len(models)*n_runs} total training jobs")
    log.info(f"Models  : {models}")
    log.info(f"CPU jobs: {safe_n_jobs(0.80)} / {os.cpu_count()} cores (~80%)")
    log.info(f"DL GPU  : {DEVICE}")

    # Load splits once for all models (per-seed templates are loaded inside multi_run)
    splits = None if data_dir_template else load_splits(experiment)

    for i, model_name in enumerate(models):
        log.info(f"\n{'='*60}")
        log.info(f"  [{i+1}/{len(models)}] Model: {model_name}")
        log.info(f"{'='*60}")

        try:
            agg = multi_run(cfg, experiment, model_name,
                            n_runs=n_runs, preloaded_splits=splits,
                            data_dir_template=data_dir_template,
                            results_root=results_root, save_model=save_model)
            all_agg[model_name] = agg
        except Exception as e:
            log.error(f"  [{model_name}] FAILED: {e}")
            import traceback; traceback.print_exc()
            all_agg[model_name] = {"error": str(e)}

        if i < len(models) - 1:
            log.info("  ⏸  Sleeping 30s to flush RAM between models ...")
            time.sleep(30)

    # ── Master summary table ──────────────────────────────
    summary_rows = []
    for model_name, agg in all_agg.items():
        if "error" not in agg:
            summary_rows.append({
                "model":            model_name,
                "accuracy":         agg.get("accuracy_mean"),
                "f1_macro":         agg.get("f1_macro_mean"),
                "f1_macro_std":     agg.get("f1_macro_std"),
                "f1_eval":          agg.get("f1_eval_mean"),
                "f1_eval_std":      agg.get("f1_eval_std"),
                "f1_weighted":      agg.get("f1_weighted_mean"),
                "roc_auc":          agg.get("roc_auc_macro_mean"),
                "fpr_macro":        agg.get("fpr_macro_mean"),
                "train_time_s":     agg.get("train_time_s_mean"),
                "inference_time_s": agg.get("inference_time_s_mean"),
            })

    if summary_rows:
        df = pd.DataFrame(summary_rows).sort_values("f1_macro", ascending=False)
        summary_csv = csv_dir / f"{experiment}_all_results.csv"
        df.to_csv(summary_csv, index=False)
        log.success(f"\nAll-model summary → {summary_csv}")
        log.info("\n" + df.to_string(index=False))

    save_json(all_agg, str(csv_dir / f"{experiment}_all_agg.json"))
    return all_agg


# ──────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="CIC-YNU-IoTMal 2026 — Training Orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fast smoke test (~2-3 min, 50K rows, 2 DL epochs)
  python src/train.py --smoke

  # Full overkill baseline — all 12 models x 5 seeds
  python src/train.py --experiment baseline --model all --n_runs 5

  # Single model, all 5 seeds
  python src/train.py --experiment baseline --model rf

  # Single model, single seed
  python src/train.py --experiment baseline --model cnn1d --run_id 0 --seed 42
        """
    )
    p.add_argument("--experiment", type=str, default="baseline")
    p.add_argument("--model",      type=str, default="all",
                   help=f"Model or 'all'. Choices: {ALL_MODEL_NAMES}")
    p.add_argument("--config",     type=str, default=str(ROOT / "config.yaml"))
    p.add_argument("--run_id",     type=int, default=None,
                   help="Single run ID (skips multi_run loop)")
    p.add_argument("--n_runs",     type=int, default=5)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--skip",       type=str, nargs="*", default=[],
                   help="Models to skip, e.g. --skip svm gbm")
    p.add_argument("--resume",     action="store_true",
                   help="Auto-skip completed models (CSV exists) and resume "
                        "partial models from seed-level checkpoints")
    p.add_argument("--models",     type=str, default=None,
                   help="Comma-separated model list (overrides --model), e.g. rf,xgboost,mlp")
    p.add_argument("--data-dir-template", type=str, default=None,
                   help="Per-seed dataset dir, e.g. data/processed/fusion_smart_s{seed}. "
                        "Seed S trains on its own dataset. Default: data/processed/<experiment>")
    p.add_argument("--results-root", type=str, default=str(ROOT / "results" / "v2"),
                   help="All outputs (checkpoints, metrics, models) go here. Default results/v2")
    p.add_argument("--train-cap-per-class", type=int, default=None,
                   help="subsample train to <=N rows per class (smoke runs only)")
    p.add_argument("--no-save-model", action="store_true",
                   help="Do not pickle fitted classical models / save DL weights")
    p.add_argument("--smoke",      action="store_true",
                   help="Fast sanity check: RF+CNN1D, 50K rows, 2 DL epochs")
    return p.parse_args()


def main():
    global TRAIN_CAP_PER_CLASS
    args = parse_args()
    TRAIN_CAP_PER_CLASS = args.train_cap_per_class
    os.chdir(ROOT)
    cfg = load_config(args.config)

    if args.smoke:
        # ── Fast smoke test ──────────────────────────────
        SMOKE_N = 50_000
        cfg["training"] = {
            "dl_epochs": 2, "dl_lr": 1e-3,
            "early_stopping_patience": 3, "dl_batch_size": 128,
        }
        log.info(f"\n{'='*60}")
        log.info(f"  SMOKE TEST — 50K rows, 2 DL epochs")
        log.info(f"  CPU: {safe_n_jobs(0.80)}/{os.cpu_count()} cores | GPU: {DEVICE}")
        log.info(f"{'='*60}")

        splits = load_splits(args.experiment)
        splits = subsample_splits(splits, n=SMOKE_N)

        for model_name in ["rf", "cnn1d"]:
            log.info(f"\n── Smoke: {model_name} ──")
            try:
                m = run_experiment(cfg, args.experiment, model_name,
                                   seed=42, run_id=0, save_model=False, results_root=Path(args.results_root),
                                   preloaded_splits=splits)
                log.info(
                    f"[{model_name}] ✓ F1-macro={m['f1_macro']:.4f} | "
                    f"Acc={m['accuracy']:.4f} | Train={m['train_time_s']:.1f}s"
                )
            except Exception as e:
                log.error(f"[{model_name}] ✗ FAILED: {e}")
                import traceback; traceback.print_exc()
                sys.exit(1)

            if model_name != "cnn1d":
                log.info("  ⏸  10s RAM flush ...")
                time.sleep(10)

        log.success("\ntrain.py --smoke PASSED ✓  — Ready for full overkill run.")
        log.info("  Next: python src/train.py --experiment baseline --model all --n_runs 5")
        return

    # ── Full run ─────────────────────────────────────────
    rr = Path(args.results_root)
    kw = dict(data_dir_template=args.data_dir_template, results_root=rr,
              save_model=not args.no_save_model)
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        bad = [m for m in models if m not in ALL_MODEL_NAMES]
        if bad:
            sys.exit(f"unknown models {bad}; choose from {ALL_MODEL_NAMES}")
        run_all_models(cfg, args.experiment, n_runs=args.n_runs, skip=args.skip,
                       resume=args.resume, models=models, **kw)
    elif args.model == "all":
        run_all_models(cfg, args.experiment, n_runs=args.n_runs,
                       skip=args.skip, resume=args.resume, **kw)
    elif args.run_id is not None:
        splits = load_splits(args.experiment,
                             data_dir=resolve_data_dir(args.experiment, args.seed, args.data_dir_template))
        run_experiment(cfg, args.experiment, args.model,
                       seed=args.seed, run_id=args.run_id, save_model=kw["save_model"],
                       preloaded_splits=splits, results_root=rr)
    else:
        multi_run(cfg, args.experiment, args.model, n_runs=args.n_runs, **kw)


if __name__ == "__main__":
    main()
