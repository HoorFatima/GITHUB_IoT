"""
Exp 6: Cross-Architecture Generalisation
Train on MIPSEL (No-SMOTE fusion) → evaluate on MIPS and X86.

Strategy (avoids re-running full preprocessing):
1. Load raw MIPS/X86 parquet files
2. Apply same cleaning (drop Unknown, variance filter, correlation filter)
3. Hash-join PCAP+SAR (same as MIPSEL pipeline)
4. Encode labels with MIPSEL LabelEncoder (shared)
5. Scale with MIPSEL StandardScaler (shared)
6. Align feature columns to MIPSEL HEFS-20 selection by name (zero-fill missing)
7. Run MIPSEL-trained models on target test set → compute F1-EVAL
"""
import json, sys, numpy as np, pandas as pd, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

import exp_common as ec
from metrics_common import classification_metrics, EVAL_CLASSES
from features import score_gini, score_permutation, score_mutual_information, hefs_score
from models.classical import get_model, train_classical
from utils import set_seed, get_logger
from sklearn.feature_selection import VarianceThreshold

log = get_logger("cross_arch")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

ARGS = ec.parse("cross_arch", kind="none")
SEED = ARGS.seed
FIG  = ARGS.fig_dir
cfg    = ec.seeded_cfg(SEED)
cfg_fs = cfg["feature_selection"]


def eval_target(y_true, y_pred):
    """Per-class F1 + F1-EVAL via metrics_common. Target archs may lack an EVAL class entirely
    (then f1_eval is None, never a silent 0); f1_eval_present_classes averages only those present."""
    m = classification_metrics(y_true, y_pred, cn)
    pc = m["per_class_f1"]
    present = [c for c in EVAL_CLASSES if c in pc]
    return {"f1_eval": ec.r4(m["f1_eval"]),
            "f1_eval_present_classes": ec.r4(np.mean([pc[c] for c in present])) if present else None,
            "eval_classes_present": present, "f1_macro": ec.r4(m["f1_macro"]),
            "per_class_f1": pc, "support": m["support"]}

# ── Load MIPSEL source data + artifacts ───────────────────────────
log.info("Loading MIPSEL source ...")
d_ns  = ARGS.data_dir
D     = ec.load_dir(d_ns, ARGS.smoke, SEED)
fn_all = D["feat_names"]
cn     = D["class_names"]
X_tr, y_tr, X_te, y_te = D["X_train"], D["y_train"], D["X_test"], D["y_test"]

# Load shared scaler + label encoder
scaler_path = d_ns / "scaler.pkl"
le_path     = d_ns / "label_encoder.pkl"
scaler = pickle.load(open(scaler_path, "rb")) if scaler_path.exists() else None
le     = pickle.load(open(le_path, "rb"))     if le_path.exists()     else None


# ── HEFS on MIPSEL ────────────────────────────────────────────────
set_seed(SEED)
log.info("HEFS feature selection ...")
gini, et = score_gini(X_tr, y_tr, cfg_fs["n_estimators"], SEED)
perm = score_permutation(X_tr, y_tr, et, cfg_fs["n_repeats_perm"], SEED)
del et; import gc; gc.collect()
mi = score_mutual_information(X_tr, y_tr, SEED)
combined = hefs_score(gini, perm, mi, cfg_fs["w1"], cfg_fs["w2"], cfg_fs["w3"])
idx20  = np.argsort(combined)[::-1][:20].tolist()
fn20   = [fn_all[i] for i in idx20]
log.info(f"HEFS-20 features: {fn20}")

# ── Train models on MIPSEL ────────────────────────────────────────
log.info("Training on MIPSEL ...")
models_cfg = {
    "XGBoost":   get_model("xgboost",       seed=SEED),
    "RF":        get_model("rf",       seed=SEED),
    "LightGBM":  get_model("lgbm",     seed=SEED),
}
if ARGS.smoke:
    models_cfg = {"XGBoost": models_cfg["XGBoost"]}
for name, m in models_cfg.items():
    train_classical(m, X_tr[:, idx20], y_tr)

# MIPSEL same-arch baseline
log.info("\n=== MIPSEL → MIPSEL (same-arch baseline) ===")
results = {}
for name, m in models_cfg.items():
    r = eval_target(y_te, m.predict(X_te[:, idx20]))
    log.info(f"  {name}: F1-EVAL={r['f1_eval']}")
    results.setdefault("MIPSEL→MIPSEL", {})[name] = r


# ── Load & process target arch ────────────────────────────────────
def process_target_arch(arch_name: str) -> tuple:
    """
    Loads and fusion-joins PCAP+SAR for a target architecture.
    Returns (X_aligned, y_encoded, n_missing_features).
    """
    pcap_path = ROOT / "data" / "raw" / f"{arch_name}_pcap.parquet"
    sar_path  = ROOT / "data" / "raw" / f"{arch_name}_sar.parquet"

    if not pcap_path.exists():
        log.warning(f"  {pcap_path} not found — skipping")
        return None, None, None

    log.info(f"  Loading {arch_name} PCAP ({pcap_path.stat().st_size//1_000_000}MB) ...")
    pcap = pd.read_parquet(pcap_path)
    log.info(f"  Loading {arch_name} SAR ...")
    sar  = pd.read_parquet(sar_path)

    DROP_LABELS = ["Unknown"]
    LABEL_COL   = "MalwareFamily"

    # Drop Unknown
    pcap = pcap[~pcap[LABEL_COL].isin(DROP_LABELS)].reset_index(drop=True)
    sar  = sar[~sar[LABEL_COL].isin(DROP_LABELS)].reset_index(drop=True)
    log.info(f"  After drop Unknown: PCAP={len(pcap):,}  SAR={len(sar):,}")

    # Keep Hash + numeric features
    non_feat_pcap = {"Hash", "Arch", LABEL_COL}
    non_feat_sar  = {"Hash", "Arch", LABEL_COL}
    pcap_feats = [c for c in pcap.select_dtypes(include=[np.number]).columns if c not in non_feat_pcap]
    sar_feats  = [c for c in sar.select_dtypes(include=[np.number]).columns  if c not in non_feat_sar]

    # Variance filter (zero-variance removal)
    vt = VarianceThreshold(threshold=0.0)
    vt.fit(sar[sar_feats].fillna(0))
    sar_feats = [sar_feats[i] for i in range(len(sar_feats)) if vt.get_support()[i]]

    # Aggregate SAR by hash (mean)
    sar_prefix = {c: f"sar_{c}" for c in sar_feats}
    sar_agg = sar.groupby("Hash")[sar_feats].mean().reset_index()
    sar_agg = sar_agg.rename(columns=sar_prefix)
    sar_feat_cols = list(sar_prefix.values())

    # Hash-join
    pcap["_label"] = pcap[LABEL_COL].values
    pcap_feats_prefixed = {c: f"pcap_{c}" for c in pcap_feats}
    # NOTE: MIPSEL features are NOT prefixed — match fn_all naming
    # fn_all has "sar_*" and bare PCAP names — match accordingly
    fused = pcap.merge(sar_agg, on="Hash", how="inner")
    log.info(f"  Fused rows: {len(fused):,}")

    # Build feature matrix using same column names as MIPSEL
    all_cols  = pcap_feats + sar_feat_cols
    X_raw     = fused[all_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values.astype(np.float64)
    fn_target = pcap_feats + sar_feat_cols   # PCAP bare + sar_* prefixed

    # Encode labels with MIPSEL encoder (handles new/unseen classes gracefully)
    labels = fused["_label"].values
    if le is not None:
        known = set(le.classes_)
        labels_filtered = np.array([l for l in labels if l in known])
        mask = np.array([l in known for l in labels])
        X_raw = X_raw[mask]
        y_enc = le.transform(labels_filtered)
    else:
        from sklearn.preprocessing import LabelEncoder
        le2 = LabelEncoder()
        y_enc = le2.fit_transform(labels)

    # Scale with MIPSEL scaler (need to align columns first for scaler)
    # Scaler was fit on fn_all (all MIPSEL fusion features)
    # We need to align X_raw columns to fn_all, then scale, then pick idx20
    target_col_map = {name: i for i, name in enumerate(fn_target)}
    X_aligned_all  = np.zeros((len(X_raw), len(fn_all)), dtype=np.float64)
    n_missing = 0
    for j, feat in enumerate(fn_all):
        if feat in target_col_map:
            X_aligned_all[:, j] = X_raw[:, target_col_map[feat]]
        else:
            n_missing += 1
    log.info(f"  Missing features (zero-filled): {n_missing}/{len(fn_all)}")

    # Apply scaler (use float64 to avoid float32 overflow when std is near-zero)
    if scaler is not None:
        X_scaled = scaler.transform(X_aligned_all)
    else:
        X_scaled = X_aligned_all

    # Sanitise: clip extreme values that arise from distribution shift
    # (MIPS/X86 may have network counters orders of magnitude larger than MIPSEL)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    X_scaled = np.clip(X_scaled, -50.0, 50.0)   # ±50σ is already extreme

    # Pick HEFS-20 columns
    X_final = X_scaled[:, idx20].astype(np.float32)
    return X_final, y_enc, n_missing


for target_arch in (("mips",) if ARGS.smoke else ("mips", "x86")):
    log.info(f"\n=== MIPSEL → {target_arch.upper()} ===")
    X_tgt, y_tgt, n_miss = process_target_arch(target_arch)
    if X_tgt is None:
        continue

    key = f"MIPSEL→{target_arch.upper()}"

    for name, m in models_cfg.items():
        try:
            r = eval_target(y_tgt, m.predict(X_tgt))
            r["n_missing_feats_zero_filled"] = int(n_miss)
            results.setdefault(key, {})[name] = r
            log.info(f"  {name}: F1-EVAL={r['f1_eval']}  present-only={r['f1_eval_present_classes']}  (missing_feats={n_miss})")
        except Exception as e:
            log.error(f"  {name} failed: {e}")
            results.setdefault(key, {})[name] = None

# ── Save + plot ───────────────────────────────────────────────────
ec.save(ARGS, results)

if results:
    arch_pairs  = list(results.keys())
    model_names = list(models_cfg.keys())
    data = [[(results.get(ap, {}).get(mn) or {}).get("f1_eval") for mn in model_names] for ap in arch_pairs]
    df   = pd.DataFrame(data, index=arch_pairs, columns=model_names).astype(float)

    fig, ax = plt.subplots(figsize=(7, max(3, len(arch_pairs) * 1.4 + 1)))
    sns.heatmap(df, annot=True, fmt=".3f", cmap="RdYlGn",
                vmin=0.0, vmax=1.0, ax=ax, linewidths=0.5,
                annot_kws={"size": 12, "weight": "bold"})
    ax.set_title("Cross-Architecture Generalisation — F1-EVAL\n"
                 "(Trained on MIPSEL | HEFS-20, No-SMOTE)", fontsize=12)
    ax.set_xlabel("Model"); ax.set_ylabel("Train → Test")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(FIG / f"fig15_cross_arch_s{SEED}.{ext}")
        log.info(f"Saved fig15_cross_arch_s{SEED}.{ext}")
    plt.close()

log.info("\nCross-architecture experiment complete.")
