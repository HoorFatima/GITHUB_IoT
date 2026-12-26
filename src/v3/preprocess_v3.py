"""
v3 leakage-free data builder (PCAP+SAR fusion, PCAP-only).

Difference from v2 (src/preprocess_fusion.py, src/preprocessing.py, kept frozen):
v2 fitted the zero-variance filter, correlation filter and median imputation on ALL rows
before the hash split, so test hashes influenced which columns survived. v3 runs the SAME
steps on the same row type (PCAP: flow rows; SAR: raw SAR rows, before the per-hash mean),
but split first and fitted on TRAIN hashes only:

  raw -> hash set (PCAP ∩ SAR) -> HASH-GROUP SPLIT
      -> PCAP cleaner fit on train flows; SAR cleaner fit on train-hash SAR rows
      -> SAR rows imputed with train medians -> per-hash mean -> join
      -> scaler + SMOTE fit on train only.

Output dir has the v2 layout (X_*.npy, y_*.npy, metadata.json, split_meta.json), so
train.py and the v2 experiment scripts read it unchanged, plus:
  hash_train_pre.npy / hash_val.npy / hash_test.npy   hash per row (train = pre-SMOTE rows)
  y_train_pre.npy                                     train labels before SMOTE
  hash_meta.csv                                       per hash: label, capture start/end, SAR rows
  leakage_audit.json                                  hash disjointness + cross-split duplicates

Usage:
  python src/v3/preprocess_v3.py --seed 42 --modality fusion --smote smart --out-dir data/v3/fusion_smart_s42
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
from utils import get_logger, load_config, save_json, set_seed  # noqa: E402
from preprocessing import (hash_group_split, scale_features, apply_smote, save_splits,  # noqa: E402
                           write_split_meta, smote_exclusions, assert_hash_disjoint)
from sklearn.preprocessing import LabelEncoder  # noqa: E402

log = get_logger("preprocess_v3")
META = ["timestamp", "interval", "Hash", "Arch", "MalwareFamily"]


# ── loading (no fitting) ─────────────────────────────────────────────

def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[c for c in META if c in df.columns]).select_dtypes(include=[np.number])
    return X.replace([np.inf, -np.inf], np.nan)


def load_sar(sar_path: str, drop_labels: list) -> tuple:
    """Raw SAR rows (numeric, prefixed sar_, + Hash) and per-hash metadata."""
    sar = pd.read_parquet(sar_path)
    sar = sar[~sar["MalwareFamily"].isin(drop_labels)].reset_index(drop=True)
    X = _numeric(sar).add_prefix("sar_")
    X["Hash"] = sar["Hash"].values
    ts = pd.to_datetime(sar["timestamp"], errors="coerce")
    meta = pd.DataFrame({"Hash": sar["Hash"].values, "label": sar["MalwareFamily"].values, "ts": ts.values})
    hmeta = meta.groupby("Hash").agg(label=("label", "first"), capture_start=("ts", "min"),
                                     capture_end=("ts", "max"), sar_rows=("ts", "size")).reset_index()
    return X, hmeta


def load_pcap(pcap_path: str, drop_labels: list) -> pd.DataFrame:
    pcap = pd.read_parquet(pcap_path)
    pcap = pcap[~pcap["MalwareFamily"].isin(drop_labels)].reset_index(drop=True)
    X = _numeric(pcap)
    X["Hash"] = pcap["Hash"].values
    X["_label"] = pcap["MalwareFamily"].values
    return X


def load_tables(cfg: dict) -> tuple:
    dl = cfg["data"]["drop_labels"]
    return (load_pcap(cfg["data"]["pcap_path"], dl), *load_sar(cfg["data"]["sar_path"], dl))


# ── train-only fitted cleaning (v2 rules: zero variance, |r| > thr drop lower-variance, median) ──

def fit_cleaner(Xtr: pd.DataFrame, corr_threshold: float = 0.95, sample: int = 50_000, seed: int = 42) -> dict:
    med = Xtr.median()
    filled = Xtr.fillna(med).fillna(0.0)
    var = filled.var()
    zv = var.index[~(var > 0)].tolist()
    cols = [c for c in Xtr.columns if c not in set(zv)]
    s = filled[cols].sample(min(sample, len(filled)), random_state=seed)
    upper = s.corr().abs()
    upper = upper.where(np.triu(np.ones(upper.shape), k=1).astype(bool))
    drop = set()
    for col in upper.columns:
        for partner in upper.index[upper[col] > corr_threshold]:
            if col in drop or partner in drop:
                continue
            drop.add(col if var[col] <= var[partner] else partner)
    keep = [c for c in cols if c not in drop]
    return {"keep": keep, "medians": med[keep].fillna(0.0), "removed_zv": zv, "removed_corr": sorted(drop)}


def apply_cleaner(X: pd.DataFrame, cl: dict) -> pd.DataFrame:
    return X[cl["keep"]].fillna(cl["medians"])


def cross_split_duplicates(Xtr: np.ndarray, Xte: np.ndarray) -> int:
    """Test rows whose full feature vector also occurs in train (64-bit row hash)."""
    h = lambda X: pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
    return int(np.isin(h(Xte), h(Xtr)).sum())


# ── pipeline ────────────────────────────────────────────────────────

def build(cfg: dict, seed: int, modality: str = "fusion", tables: tuple = None) -> dict:
    """Unscaled, un-oversampled, leakage-free splits in memory (used by the CLI and v3 experiments).
    tables = load_tables(cfg) output, to skip re-reading parquet across seeds."""
    pcap, sar, hmeta = tables or load_tables(cfg)
    thr = cfg["preprocessing"]["correlation_threshold"]
    if modality == "fusion":
        pcap = pcap[pcap["Hash"].isin(set(sar["Hash"]))]
    elif modality != "pcap":                       # pcap = v2 baseline definition: all PCAP rows
        raise ValueError(modality)
    pcap = pcap.reset_index(drop=True)

    le = LabelEncoder().fit(pcap["_label"])
    y = le.transform(pcap["_label"])
    hashes = pcap["Hash"].to_numpy()
    split = hash_group_split(hashes, y, cfg["data"]["test_size"], cfg["data"]["val_size"], seed)
    masks = {k: np.isin(hashes, split[f"h_{k}"]) for k in ("train", "val", "test")}

    pfeat = [c for c in pcap.columns if c not in ("Hash", "_label")]
    clp = fit_cleaner(pcap.loc[masks["train"], pfeat], thr, seed=seed)
    X = apply_cleaner(pcap[pfeat], clp)
    cleaners = {"pcap": clp}
    if modality == "fusion":
        sfeat = [c for c in sar.columns if c != "Hash"]
        cls = fit_cleaner(sar.loc[sar["Hash"].isin(set(split["h_train"])), sfeat], thr, seed=seed)
        s = apply_cleaner(sar[sfeat], cls)
        s["Hash"] = sar["Hash"].values
        agg = s.groupby("Hash").mean()
        X = pd.concat([X, agg.loc[hashes].reset_index(drop=True)], axis=1)
        cleaners["sar"] = cls

    feat = X.columns.tolist()
    Xn = X.to_numpy(dtype=np.float64)
    out = {"class_names": le.classes_.tolist(), "feature_names": feat, "cleaners": cleaners,
           "split": split, "label_encoder": le, "hash_meta": hmeta}
    for k, m in masks.items():
        out[f"X_{k}"], out[f"y_{k}"], out[f"hash_{k}"] = Xn[m], y[m], hashes[m]
    return out


def finish(d: dict, cfg: dict, seed: int, smote: str, scaler: str = None) -> dict:
    """Scale (train-fit) + SMOTE (train only). Returns a copy; unscaled X_*_raw and y_train_pre kept."""
    d = dict(d)
    for k in ("train", "val", "test"):
        d[f"X_{k}_raw"] = d[f"X_{k}"]
    d["X_train"], d["X_val"], d["X_test"], d["scaler"] = scale_features(
        d["X_train"], d["X_val"], d["X_test"], method=scaler or cfg["preprocessing"]["scaler"])
    d["y_train_pre"] = d["y_train"]
    exclude = smote_exclusions(smote, d["split"]["singleton_classes"])
    if exclude is not None:
        pp = cfg["preprocessing"]
        d["X_train"], d["y_train"] = apply_smote(d["X_train"], d["y_train"], k_neighbors=pp["smote_k_neighbors"],
                                                 k_neighbors_sparse=pp["smote_k_neighbors_sparse"],
                                                 seed=seed, exclude_classes=exclude)
    return d


def save(d: dict, out_dir: str, seed: int, smote: str, modality: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assert_hash_disjoint(d["split"]["h_train"], d["split"]["h_val"], d["split"]["h_test"])
    audit = {
        "fit_on": "train hashes only (zero-variance, correlation, medians, scaler, SMOTE)",
        "hash_disjoint": True,
        "dup_test_rows_in_train": cross_split_duplicates(d["X_train_raw"], d["X_test_raw"]),
        "dup_val_rows_in_train": cross_split_duplicates(d["X_train_raw"], d["X_val_raw"]),
        "n_test_rows": int(len(d["y_test"])), "n_val_rows": int(len(d["y_val"])),
    }
    cl = d["cleaners"]
    save_splits(str(out), d["X_train"], d["X_val"], d["X_test"], d["y_train"], d["y_val"], d["y_test"],
                d["scaler"], d["label_encoder"], feature_names=d["feature_names"],
                removed_zv=sum((c["removed_zv"] for c in cl.values()), []),
                removed_corr=sum((c["removed_corr"] for c in cl.values()), []), class_names=d["class_names"])
    np.save(out / "hash_train_pre.npy", d["hash_train"].astype(str))
    np.save(out / "hash_val.npy", d["hash_val"].astype(str))
    np.save(out / "hash_test.npy", d["hash_test"].astype(str))
    np.save(out / "y_train_pre.npy", d["y_train_pre"])
    d["hash_meta"].to_csv(out / "hash_meta.csv", index=False)
    save_json(audit, str(out / "leakage_audit.json"))
    write_split_meta(str(out), seed=seed, smote=smote, split=d["split"], class_names=d["class_names"],
                     y_rows={"train_pre_smote": d["y_train_pre"], "val": d["y_val"], "test": d["y_test"],
                             "train_post_smote": d["y_train"]},
                     extra={"pipeline": f"v3_{modality}", "leakage_audit": audit})
    log.info(f"saved {out}  audit={audit}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--modality", choices=["fusion", "pcap"], default="fusion")
    ap.add_argument("--smote", choices=["none", "full", "smart"], default="smart")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(a.seed)
    d = finish(build(cfg, a.seed, a.modality), cfg, a.seed, a.smote)
    save(d, a.out_dir, a.seed, a.smote, a.modality)


if __name__ == "__main__":
    main()
