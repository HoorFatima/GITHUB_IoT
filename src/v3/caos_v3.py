"""
v3 CAOS-IDS experiments: 10 seeds, architecture-leakage filter refit per run without evaluation data.

Frozen pipeline (src/caos): the 44 architecture-identifying features were chosen ONCE from hash-level means of
all four architectures, i.e. including the hashes later used as validation/test and the architecture held out
in cross-architecture runs. Here, for every run (experiment x seed x held-out family), the same eta-squared
score and the same threshold (0.85, data/caos/schema.json) are recomputed on the hash-level means of every hash
of the 4-architecture corpus EXCEPT that run's validation, test and unknown hashes, then applied to the raw
421-feature data. Architectures outside the experiment take part (they are never evaluated in that run); a
held-out test architecture does not. Everything else (split, scaler fit on train, model, metrics) is the
frozen src/caos code.

    python src/v3/caos_v3.py --all            (or --exp E3_unseen_x86 | --baselines E3_unseen_x86)
Results: results/caos_v3/ (same layout as results/caos/).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
from caos import checkpoint as ckpt  # noqa: E402
from caos import run_experiments as rx  # noqa: E402
from caos.schema import ARCHS, filter_schema_by_leakage  # noqa: E402

OUT = Path(os.environ.get("CAOS_V3_OUT", "results/caos_v3"))   # env override only for smoke tests
THRESHOLD = 0.85                     # as in data/caos/schema.json (arch_leakage_filter.threshold)
RAW_SCHEMA = json.loads(Path("data/caos_raw/schema_raw.json").read_text())
HL_DIR = Path("data/caos_raw/hash_level")   # one row per hash: mean of its flows (raw 421 features)
META = ["Hash", "MalwareFamily", "Arch"]

ckpt.CHECKPOINT_ROOT, ckpt.RESULTS_ROOT, ckpt.PREDICTIONS_ROOT = OUT / "checkpoints", OUT, OUT / "predictions"
rx.RESULTS_DIR = OUT

_HL = None


def hash_level() -> pd.DataFrame:
    global _HL
    if _HL is None:
        fr = []
        for a in ARCHS:
            d = pd.read_parquet(HL_DIR / f"hash_level_{a}.parquet")
            d["Arch"] = a
            fr.append(d)
        _HL = pd.concat(fr, ignore_index=True)
    return _HL


def leakage_scores(hl: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Same eta-squared score as caos.schema.compute_arch_leakage_scores, on a given hash-level table."""
    g = hl.groupby("Arch")[cols]
    n = g.size()
    between = ((g.mean() - hl[cols].mean()) ** 2).multiply(n, axis=0).sum() / n.sum()
    within = g.var(ddof=0).fillna(0.0).multiply(n, axis=0).sum() / n.sum()
    s = between / (between + within + 1e-12)
    return pd.DataFrame({"feature": cols, "leakage_score": s.values})


def eval_hashes(split: dict) -> set:
    return set(split["val_hashes"]) | set(split["test_hashes"]) | set(split.get("unknown_hashes", ()))


def train_only_filter(df: pd.DataFrame, split: dict):
    """-> (df restricted to kept columns in raw order, filtered schema, audit dict)."""
    cols = RAW_SCHEMA["pcap_features"] + RAW_SCHEMA["sar_passthrough_features"] + RAW_SCHEMA["sar_indexed_expanded_features"]
    hl = hash_level()
    ev = eval_hashes(split)
    fit = hl[~hl["Hash"].isin(ev)]
    assert not (set(fit["Hash"]) & ev), "evaluation hash in leakage-filter fit data"
    sch = filter_schema_by_leakage(RAW_SCHEMA, leakage_scores(fit, cols), threshold=THRESHOLD)
    keep = set(sch["pcap_features"]) | set(sch["sar_passthrough_features"]) | set(sch["sar_indexed_expanded_features"])
    feat = [c for c in df.columns[len(META):] if c in keep]
    assert feat[:len(sch["pcap_features"])] == sch["pcap_features"], "PCAP columns must come first"
    audit = {"leak_filter_fit_hashes": int(fit["Hash"].nunique()), "leak_filter_eval_hashes_excluded": len(ev),
             "leak_filter_n_removed": len(cols) - len(feat), "n_features": len(feat),
             "leak_filter_removed": sorted(set(cols) - set(feat))}
    return df[META + feat], sch, audit


_orig_train = rx.train_one_run
_orig_classical = rx._train_eval_classical_unit


def train_one_run(df, schema, split, known_classes, cfg, seed, pred_path=None):
    d, sch, audit = train_only_filter(df, split)
    res, model = _orig_train(d, sch, split, known_classes, cfg, seed, pred_path=pred_path)
    res["leakage_filter_v3"] = audit
    return res, model


def train_eval_classical_unit(df, feature_cols, exp_cfg, cfg, seed, model_name, held_out_family=None, pred_path=None):
    kw = rx._resolve_split_kwargs(cfg, exp_cfg)
    if held_out_family is not None:
        kw["held_out_family"] = held_out_family
    split = rx.build_split(df, exp_cfg["split_mode"], seed=seed, **kw)   # deterministic: same split as inside
    d, _, audit = train_only_filter(df, split)
    res = _orig_classical(d, d.columns[len(META):].tolist(), exp_cfg, cfg, seed, model_name,
                          held_out_family=held_out_family, pred_path=pred_path)
    res["leakage_filter_v3"] = audit
    return res


def run_E7_efficiency(cfg, exp_cfg, exp_id, force=False):
    """Frozen E7, but dummy latency inputs take the FILTERED widths (raw widths crash: 382 vs 338 SAR cols)."""
    import time
    import torch
    if not force and (cached := ckpt.load_unit(exp_id, "main")) is not None:
        return cached
    df = rx.load_fused(Path(cfg["data"]["fused_dir"]), exp_cfg["archs_needed"])
    seed = cfg["seeds_multi"][0]
    split = rx.build_split(df, exp_cfg["split_mode"], seed=seed, **rx._resolve_split_kwargs(cfg, exp_cfg))
    d, sch, audit = train_only_filter(df, split)
    _, model = _orig_train(d, sch, split, sorted(df["MalwareFamily"].unique().tolist()), rx._base_train_cfg(cfg), seed)
    model.eval()
    tmp = OUT / f"{exp_id}_tmp_model.pt"
    torch.save(model.state_dict(), tmp)
    size = tmp.stat().st_size
    tmp.unlink()
    n_pcap, n, dev = len(sch["pcap_features"]), 2000, rx.DEVICE
    x_pcap = torch.randn(n, n_pcap, device=dev)
    x_sar = torch.randn(n, d.shape[1] - len(META) - n_pcap, device=dev)
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(3):
            model(x_pcap[:64], x_sar[:64])
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x_pcap, x_sar)
        if cuda:
            torch.cuda.synchronize()
        el = time.perf_counter() - t0
    res = {"exp_id": exp_id, "device": str(dev), "n_parameters": int(sum(p.numel() for p in model.parameters())),
           "model_size_bytes": int(size), "model_size_mb": round(size / 1e6, 3), "inference_n_samples": n,
           "inference_total_s": el, "inference_latency_ms_per_sample": el / n * 1000,
           "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 1e6 if cuda else None,
           "leakage_filter_v3": audit}
    ckpt.save_unit(exp_id, "main", res)
    return res


rx.train_one_run = train_one_run
rx._train_eval_classical_unit = train_eval_classical_unit
rx.DISPATCH["caos_efficiency"] = run_E7_efficiency

if __name__ == "__main__":
    if "--config" not in sys.argv:
        sys.argv += ["--config", "config_caos_v3.yaml"]
    OUT.mkdir(parents=True, exist_ok=True)
    rx.main()
