"""
preprocess_fusion.py — Multi-Modal Fusion Preprocessing (Exp 2)

Strategy:
  1. Load PCAP (network flows) + SAR (system activity) for MIPSEL
  2. Clean both independently (drop Unknown, zero-variance, correlated)
  3. Aggregate SAR by Hash → one row per malware experiment run
  4. Join each PCAP flow to its Hash's SAR aggregate → fused feature vector
  5. Run Steps 7–12 of standard pipeline (encode, split, scale, SMOTE, save)

Output:
  data/processed/fusion/
    X_train.npy, X_val.npy, X_test.npy
    y_train.npy, y_val.npy, y_test.npy
    scaler.pkl, label_encoder.pkl, metadata.json

Usage:
  python src/preprocess_fusion.py --config config.yaml
"""

import argparse
import pickle
import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils import get_logger, load_config, save_json, set_seed, Timer
from preprocessing import (
    drop_unknown, remove_zero_variance, remove_correlated_features,
    impute_missing, encode_labels, hash_group_split, scale_features,
    apply_smote, save_splits, write_split_meta, smote_exclusions
)

log = get_logger("preprocess_fusion")


# ──────────────────────────────────────────────────────────
# SAR-specific helpers
# ──────────────────────────────────────────────────────────

SAR_DROP_COLS = ["timestamp", "interval", "Hash", "Arch", "MalwareFamily"]


def load_and_clean_sar(sar_path: str, drop_labels: list,
                       corr_threshold: float = 0.95) -> pd.DataFrame:
    """
    Load SAR, drop Unknown, remove metadata cols, clean features.
    Returns DataFrame indexed by Hash with clean SAR features.
    """
    log.info(f"[SAR] Loading: {sar_path}")
    sar = pd.read_parquet(sar_path)
    log.info(f"  Raw shape: {sar.shape}")

    # Drop Unknown labels
    before = len(sar)
    sar = sar[~sar["MalwareFamily"].isin(drop_labels)].copy()
    log.info(f"  After drop Unknown: {len(sar)} rows (removed {before - len(sar)})")

    # Keep Hash for join + MalwareFamily for sanity
    hash_col  = sar["Hash"].copy()
    label_col = sar["MalwareFamily"].copy()

    # Drop metadata columns (keep only numeric features)
    cols_to_drop = [c for c in SAR_DROP_COLS if c in sar.columns]
    sar_feats = sar.drop(columns=cols_to_drop).select_dtypes(include=[np.number])
    log.info(f"  SAR numeric features: {sar_feats.shape[1]}")

    # Step 4: remove zero-variance
    sar_feats, removed_zv = remove_zero_variance(sar_feats)
    log.info(f"  After zero-variance removal: {sar_feats.shape[1]} features")

    # Step 5: remove correlated (sample for speed)
    sar_feats, removed_corr = remove_correlated_features(sar_feats, corr_threshold)
    log.info(f"  After correlation filter: {sar_feats.shape[1]} features")

    # Step 6: impute
    sar_feats = impute_missing(sar_feats)

    # Re-attach Hash + label for groupby
    sar_feats["Hash"]          = hash_col.values
    sar_feats["MalwareFamily"] = label_col.values

    log.info(f"  SAR clean: {sar_feats.shape}")
    return sar_feats, removed_zv, removed_corr


def aggregate_sar_by_hash(sar_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate SAR features by Hash using mean.
    Result: one row per unique Hash with mean SAR features.
    """
    feature_cols = [c for c in sar_clean.columns
                    if c not in ("Hash", "MalwareFamily")]
    log.info(f"[SAR] Aggregating {len(feature_cols)} features by Hash "
             f"({sar_clean['Hash'].nunique()} unique hashes) ...")

    # Group by hash → mean of all SAR features
    sar_agg = (sar_clean
               .groupby("Hash")[feature_cols]
               .mean()
               .reset_index())

    # Add prefix to avoid column name collisions with PCAP features
    rename = {c: f"sar_{c}" for c in feature_cols}
    sar_agg = sar_agg.rename(columns=rename)

    log.info(f"  SAR aggregate shape: {sar_agg.shape}")
    return sar_agg


# ──────────────────────────────────────────────────────────
# PCAP loading helper
# ──────────────────────────────────────────────────────────

PCAP_DROP_COLS = ["Hash", "Arch", "MalwareFamily"]


def load_and_clean_pcap(pcap_path: str, drop_labels: list,
                        label_col: str = "MalwareFamily") -> tuple:
    """
    Load PCAP, drop Unknown, keep Hash for join.
    Returns (X_df with Hash, y_series, removed_zv, removed_corr).
    """
    log.info(f"[PCAP] Loading: {pcap_path}")
    pcap = pd.read_parquet(pcap_path)
    log.info(f"  Raw shape: {pcap.shape}")

    # Drop Unknown
    before = len(pcap)
    pcap = pcap[~pcap[label_col].isin(drop_labels)].copy()
    log.info(f"  After drop Unknown: {len(pcap)} rows (removed {before - len(pcap)})")

    # Save Hash + label before dropping
    hash_col  = pcap["Hash"].copy().reset_index(drop=True)
    y         = pcap[label_col].copy().reset_index(drop=True)

    # Drop non-feature cols
    drop = [c for c in PCAP_DROP_COLS if c in pcap.columns]
    X_pcap = pcap.drop(columns=drop).select_dtypes(include=[np.number]).reset_index(drop=True)
    log.info(f"  PCAP numeric features: {X_pcap.shape[1]}")

    # Step 4 & 5: zero-variance + correlation
    X_pcap, removed_zv   = remove_zero_variance(X_pcap)
    X_pcap, removed_corr = remove_correlated_features(X_pcap)
    X_pcap = impute_missing(X_pcap)
    log.info(f"  PCAP clean features: {X_pcap.shape[1]}")

    return X_pcap, y, hash_col, removed_zv, removed_corr


# ──────────────────────────────────────────────────────────
# Fusion pipeline
# ──────────────────────────────────────────────────────────

def run_fusion_pipeline(cfg: dict, seed: int = None, smote: str = None,
                        out_dir: str = None) -> str:
    """seed drives the hash split + SMOTE. smote in {none, full, smart}; default follows
    cfg (smote true -> smart if smote_exclude_singletons else full; false -> none)."""
    seed = cfg["seed"] if seed is None else seed
    if smote is None:
        pp = cfg["preprocessing"]
        smote = ("smart" if pp.get("smote_exclude_singletons", True) else "full") if pp["smote"] else "none"
    set_seed(seed)
    output_dir = out_dir or "data/processed/fusion"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    pcap_path = cfg["data"]["pcap_path"]
    sar_path  = cfg["data"]["sar_path"]
    drop_labels = cfg["data"]["drop_labels"]
    corr_thr    = cfg["preprocessing"]["correlation_threshold"]

    with Timer() as t:
        # ── 1. Process SAR ────────────────────────────────
        log.info("=" * 55)
        log.info("STEP A: Clean & Aggregate SAR")
        log.info("=" * 55)
        sar_clean, sar_removed_zv, sar_removed_corr = load_and_clean_sar(
            sar_path, drop_labels, corr_thr
        )
        sar_agg = aggregate_sar_by_hash(sar_clean)
        sar_feature_cols = [c for c in sar_agg.columns if c != "Hash"]
        log.info(f"  SAR features after aggregation: {len(sar_feature_cols)}")

        # ── 2. Process PCAP ───────────────────────────────
        log.info("=" * 55)
        log.info("STEP B: Clean PCAP")
        log.info("=" * 55)
        X_pcap, y, hash_col, pcap_removed_zv, pcap_removed_corr = load_and_clean_pcap(
            pcap_path, drop_labels
        )
        pcap_feature_names = X_pcap.columns.tolist()

        # ── 3. Join PCAP flows with SAR hash aggregates ───
        log.info("=" * 55)
        log.info("STEP C: Hash-based Fusion Join")
        log.info("=" * 55)
        X_pcap_df = X_pcap.copy()
        X_pcap_df["Hash"] = hash_col.values
        X_pcap_df["_label"] = y.values

        before_join = len(X_pcap_df)
        fused = X_pcap_df.merge(sar_agg, on="Hash", how="inner")
        after_join = len(fused)
        dropped = before_join - after_join
        log.info(f"  PCAP rows before join: {before_join:,}")
        log.info(f"  PCAP rows after join:  {after_join:,} (dropped {dropped:,} with no SAR match)")
        log.info(f"  Total features: {len(pcap_feature_names)} PCAP + "
                 f"{len(sar_feature_cols)} SAR = "
                 f"{len(pcap_feature_names) + len(sar_feature_cols)}")

        y_fused = fused["_label"].values
        fused_feature_names = pcap_feature_names + sar_feature_cols
        X_fused = fused[fused_feature_names].values

        # ── 4. Standard pipeline Steps 7–10 ──────────────
        log.info("=" * 55)
        log.info("STEP D: Encode → HASH-GROUP Split → Scale → SMOTE")
        log.info("=" * 55)

        # Step 7: encode labels
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import train_test_split as skl_split
        le = LabelEncoder()
        fused["_y_enc"] = le.fit_transform(fused["_label"])
        class_names = le.classes_.tolist()
        log.info(f"  Classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")

        # Step 8: HASH-LEVEL GROUP SPLIT (prevents leakage) — shared with preprocessing.py.
        # Rare classes (<=2 hashes) cannot be stratified -> forced into train only.
        split = hash_group_split(fused["Hash"].values, fused["_y_enc"].values,
                                 cfg["data"]["test_size"], cfg["data"]["val_size"], seed)
        h_train, h_val, h_test = split["h_train"], split["h_val"], split["h_test"]
        singleton_classes = split["singleton_classes"]

        train_mask = fused["Hash"].isin(set(h_train))
        val_mask   = fused["Hash"].isin(set(h_val))
        test_mask  = fused["Hash"].isin(set(h_test))

        X_train = fused.loc[train_mask, fused_feature_names].values
        y_train = fused.loc[train_mask, "_y_enc"].values
        X_val   = fused.loc[val_mask,   fused_feature_names].values
        y_val   = fused.loc[val_mask,   "_y_enc"].values
        X_test  = fused.loc[test_mask,  fused_feature_names].values
        y_test  = fused.loc[test_mask,  "_y_enc"].values
        y_train_pre = y_train

        log.info(f"  Row counts — train: {len(X_train):,} | val: {len(X_val):,} | test: {len(X_test):,}")
        for split_name, y_split in [("train", y_train), ("val", y_val), ("test", y_test)]:
            u, c = np.unique(y_split, return_counts=True)
            log.info(f"  {split_name} classes: { {int(uu): int(cc) for uu, cc in zip(u, c)} }")

        # Step 9: scale (fit on train rows only)
        X_train, X_val, X_test, scaler = scale_features(
            X_train, X_val, X_test,
            method=cfg["preprocessing"]["scaler"]
        )

        # Step 10: SMOTE on train rows only.
        #   none  = no oversampling; full = every class;
        #   smart = "FIX 4": skip singleton-hash classes (Agent, Rudedevil) that would
        #           otherwise be inflated from a few hundred to ~400K synthetic rows.
        exclude = smote_exclusions(smote, singleton_classes)
        if exclude is not None:
            if exclude:
                log.info(f"  [FIX 4] Excluding singleton classes from SMOTE: "
                         f"{[class_names[c] for c in sorted(exclude)]}")
            X_train, y_train = apply_smote(
                X_train, y_train,
                k_neighbors=cfg["preprocessing"]["smote_k_neighbors"],
                k_neighbors_sparse=cfg["preprocessing"]["smote_k_neighbors_sparse"],
                seed=seed,
                exclude_classes=exclude,
            )

        # ── 5. Save ───────────────────────────────────────
        save_splits(
            output_dir, X_train, X_val, X_test,
            y_train, y_val, y_test,
            scaler, le,
            feature_names=fused_feature_names,
            removed_zv=pcap_removed_zv + [f"sar_{c}" for c in sar_removed_zv],
            removed_corr=pcap_removed_corr + [f"sar_{c}" for c in sar_removed_corr],
            class_names=class_names
        )

        # Save extra fusion metadata
        save_json({
            "pcap_features": len(pcap_feature_names),
            "sar_features":  len(sar_feature_cols),
            "total_features": len(fused_feature_names),
            "split_strategy": "hash_group_split",
            "pcap_rows_before_join": int(before_join),
            "pcap_rows_after_join":  int(after_join),
            "hashes_total":  int(sar_agg["Hash"].nunique()),
            "hashes_train":  int(len(h_train)),
            "hashes_val":    int(len(h_val)),
            "hashes_test":   int(len(h_test)),
            "seed": seed, "smote": smote,
            "sar_removed_zero_variance": sar_removed_zv,
            "sar_removed_correlated":    sar_removed_corr,
        }, f"{output_dir}/fusion_metadata.json")

    write_split_meta(output_dir, seed=seed, smote=smote, split=split, class_names=class_names,
                     y_rows={"train_pre_smote": y_train_pre, "val": y_val, "test": y_test,
                             "train_post_smote": y_train},
                     extra={"pipeline": "fusion", "pcap_rows_after_join": int(after_join)})

    n_fused_features = len(fused_feature_names)
    log.success(f"Fusion pipeline complete in {t} → {output_dir}")
    log.success(f"  Fused feature space: {len(pcap_feature_names)} PCAP + "
                f"{len(sar_feature_cols)} SAR = {n_fused_features} total")
    log.success(f"  Split: HASH-GROUP (no leakage) — "
                f"train: {len(h_train)} hashes | val: {len(h_val)} | test: {len(h_test)}")
    log.success(f"  Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fusion Preprocessing (Exp 2)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="default: config seed")
    parser.add_argument("--smote", choices=["none", "full", "smart"], default=None)
    parser.add_argument("--out-dir", default=None, help="default: data/processed/fusion")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_fusion_pipeline(cfg, seed=args.seed, smote=args.smote, out_dir=args.out_dir)
