"""
make_v2.py -- regenerate every results table and figure of the paper from results/v2.

    venv312\\Scripts\\python.exe src/figures/make_v2.py

Writes (all under results/v2/paper/):
    tables/<name>.tex + .csv   booktabs tabular body only (\\input-able), mean +/- std over seeds, n stated
    figures/<paper file name>.pdf + .png
    numbers.json               flat dict of every scalar the text may cite (+ "flags")

No result value is typed in this file. F1-EVAL = macro-F1 over Benign, DarkNexus, Gafgyt, Mirai
(src/metrics_common.py); stored f1_eval is used, recomputed from per_class_f1 only if missing.
Std is the population std (ddof=0), the same as the stored *_agg.json files.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_common import f1_eval as _f1_eval, EVAL_CLASSES  # noqa: E402
from _common import MODEL_LABELS  # noqa: E402  (shared model display names)

V2 = ROOT / "results" / "v2"
MET, CHK = V2 / "metrics", V2 / "checkpoints"
OUT = V2 / "paper"
TAB, FIG = OUT / "tables", OUT / "figures"

# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, YELLOW, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#888888")
CYC = [BLUE, ORANGE, GREEN, VERM, PURPLE, SKY]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "figure.dpi": 150,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.alpha": 0.3, "grid.linestyle": "--",
})
W2, W1 = 7.16, 3.5  # inches: \textwidth and \columnwidth

N: dict = {}        # numbers.json content
FLAGS: dict = {}
TABLES: dict = {}   # name -> list of rows (for the test)
DEEP = {"bilstm", "cnn_lstm", "cnn1d", "mlp", "autoencoder"}
ORDER3 = [("xgboost", "XGBoost"), ("rf", "RF"), ("lgbm", "LightGBM")]


# ----------------------------------------------------------------------------- stats / io
class S:
    """mean/std/n over seeds (population std, like the stored agg files)."""
    def __init__(self, vals, signed=False):
        v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
        self.v, self.n, self.signed = v, len(v), signed
        self.m = float(v.mean()) if self.n else float("nan")
        self.sd = float(v.std()) if self.n else float("nan")

    @staticmethod
    def delta(a, b):  # b - a, paired per seed
        return S([y - x for x, y in zip(a.v, b.v)] if a.n == b.n else [], signed=True)


def agg_S(a, key):
    s = S([]); s.m, s.sd, s.n = a[f"{key}_mean"], a[f"{key}_std"], a["n_runs"]
    s.v = np.array([]); return s


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def seed_files(exp):
    """{seed: parsed json} for metrics/<exp>_s<seed>.json"""
    out = {}
    for p in sorted(MET.glob(f"{exp}_s[0-9]*.json")):
        out[int(p.stem.rsplit("_s", 1)[1])] = jload(p)
    return out


def rec(records, **kw):
    return next(r for r in records if all(r.get(k) == v for k, v in kw.items()))


def r_f1eval(r):
    """stored f1_eval, else recompute from per_class_f1 (metrics_common), else None."""
    if r.get("f1_eval") is not None:
        return float(r["f1_eval"])
    try:
        return _f1_eval(r["per_class_f1"])
    except (ValueError, KeyError):
        return None


def agg_models(exp):
    out = {}
    for p in sorted(MET.glob(f"{exp}_*_agg.json")):
        d = jload(p)
        if "model" in d:
            out[d["model"]] = d
    return out


def runs(exp, model):
    return [jload(p) for p in sorted((CHK / exp / model).glob("seed_*_run*.json"))]


def put(key, val):
    if isinstance(val, (float, np.floating)):
        val = float(val)
        if not math.isfinite(val):
            return
    N[key] = val


def put_s(prefix, s):
    if s.n:
        put(f"{prefix}_mean", s.m); put(f"{prefix}_std", s.sd); put(f"{prefix}_n", s.n)


# ----------------------------------------------------------------------------- table writer
def esc(s):
    return (str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("→", r"$\rightarrow$").replace("Δ", r"$\Delta$"))


def write_table(name, header, rows, comments=(), bold=(), colspec=None):
    """rows: lists of str|S ; the string 'MID' inserts a \\midrule. bold: column idx whose best S is bolded."""
    TAB.mkdir(parents=True, exist_ok=True)
    data_rows = [r for r in rows if r != "MID"]
    nmax = max([c.n for r in data_rows for c in r if isinstance(c, S)] or [0])
    best = {}
    for j in bold:
        ms = [(r[j].m, i) for i, r in enumerate(data_rows) if isinstance(r[j], S) and r[j].n]
        if ms:
            best[j] = max(ms)[1]

    def tex(c, b):
        if not isinstance(c, S):
            return esc(c)
        if not c.n:
            return "--"
        s = f"{c.m:+.3f}" if c.signed else f"{c.m:.3f}"
        s += f" \\pm {c.sd:.3f}"
        s = f"\\mathbf{{{s}}}" if b else s
        return f"${s}$" + (f"$^{{(n={c.n})}}$" if c.n != nmax else "")

    lines = [f"% {c}" for c in comments]
    lines.append(f"% mean +/- std (population, ddof=0) over seeds; n={nmax} unless marked (n=k) in the cell. Generated by make_v2.py")
    lines.append(f"\\begin{{tabular}}{{{colspec or 'l' + 'c' * (len(header) - 1)}}}")
    lines += ["\\toprule", " & ".join(f"\\textbf{{{esc(h)}}}" for h in header) + r" \\", "\\midrule"]
    di = 0
    for r in rows:
        if r == "MID":
            lines.append("\\midrule"); continue
        lines.append(" & ".join(tex(c, best.get(j) == di) for j, c in enumerate(r)) + r" \\")
        di += 1
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open(TAB / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        isS = [any(isinstance(r[j], S) for r in data_rows) for j in range(len(header))]
        w.writerow(sum(([f"{h} mean", f"{h} std", f"{h} n"] if isS[j] else [h] for j, h in enumerate(header)), []))
        for r in data_rows:
            out = []
            for j, c in enumerate(r):
                if isS[j]:
                    out += [f"{c.m:.3f}", f"{c.sd:.3f}", c.n] if isinstance(c, S) and c.n else ["", "", 0]
                else:
                    out.append(c)
            w.writerow(out)
    TABLES[name] = data_rows


# ----------------------------------------------------------------------------- tables
def t_perf(exp, name, title):
    A = agg_models(exp)
    rows = [[MODEL_LABELS.get(m, m), agg_S(a, "f1_macro"), agg_S(a, "f1_eval"), agg_S(a, "roc_auc_macro"),
             agg_S(a, "accuracy")] for m, a in A.items()]
    rows.sort(key=lambda r: -r[2].m)
    write_table(name, ["Model", "F1-macro", "F1-EVAL", "AUC", "Acc"], rows, bold=[1, 2, 3, 4])
    best = max(A.items(), key=lambda kv: kv[1]["f1_eval_mean"])
    k = "fusion" if exp == "fusion_smart" else "baseline"
    N[f"best_{k}_model"] = MODEL_LABELS.get(best[0], best[0])
    put_s(f"best_{k}_f1eval", agg_S(best[1], "f1_eval"))
    for m, a in A.items():
        for key in ("f1_eval", "f1_macro", "roc_auc_macro", "accuracy"):
            put_s(f"{k}_{m}_{key}", agg_S(a, key))
    # consistency: stored agg vs the per-seed run files
    worst = 0.0
    for m, a in A.items():
        rs = runs(exp, m)
        worst = max(worst, abs(np.mean([r_f1eval(r) for r in rs]) - a["f1_eval_mean"]))
    put(f"{k}_agg_vs_runs_max_abs_diff_f1eval", worst)
    # per-class F1 (per-seed run files)
    classes = ["Benign", "DarkNexus", "Gafgyt", "Mirai", "Generic"]
    prow = []
    for m in A:
        rs = runs(exp, m)
        cells = [S([r["per_class_f1"].get(c) for r in rs]) for c in classes]
        for c, s in zip(classes, cells):
            put_s(f"perclass_f1_{k}_{m}_{c}", s)
        prow.append([MODEL_LABELS.get(m, m)] + cells + [agg_S(A[m], "f1_eval")])
    prow.sort(key=lambda r: -r[-1].m)
    write_table(f"perclass_{k}", ["Model"] + classes + ["F1-EVAL"], prow,
                comments=["Per-class F1 over the classes present in each seed's test set; Generic is not part of F1-EVAL."])
    return A


def t_controlled():
    D = seed_files("controlled_ablation")
    P = {}  # (cond, model) -> S
    for d in D.values():
        for e in d:
            for cond, ms in e["conditions"].items():
                for m, r in ms.items():
                    P.setdefault((cond, m), []).append(r["f1_eval"])
    P = {k: S(v) for k, v in P.items()}
    spec = [("A: SAR", "A1_PCAP_only", "A2_PCAP_SAR", "A1: PCAP-only (no SMOTE, no FS)", "A2: PCAP+SAR (no SMOTE, no FS)", "sar"),
            ("B: SMOTE", "B1_no_SMOTE", "B2_SMOTE_ON", "B1: PCAP+SAR, no SMOTE, no FS", "B2: PCAP+SAR, SMOTE, no FS", "smote"),
            ("C: HEFS", "C1_no_FS", "C2_HEFS20", "C1: PCAP+SAR, SMOTE, all 134 feat", "C2: PCAP+SAR, SMOTE, HEFS top-20", "hefs")]
    rows = []
    for i, (ex, c1, c2, l1, l2, key) in enumerate(spec):
        if i:
            rows.append("MID")
        rows.append([ex, l1] + [P[(c1, m)] for m, _ in ORDER3])
        rows.append(["", l2] + [P[(c2, m)] for m, _ in ORDER3])
        rows.append(["", "$\\Delta$ (row 2 minus row 1, paired by seed)"] + [S.delta(P[(c1, m)], P[(c2, m)]) for m, _ in ORDER3])
        for m, _ in ORDER3:
            put_s(f"controlled_{key}_{m}_before", P[(c1, m)]); put_s(f"controlled_{key}_{m}_after", P[(c2, m)])
            put_s(f"controlled_{key}_{m}_delta", S.delta(P[(c1, m)], P[(c2, m)]))
    # A1 and A2 are evaluated on different test partitions
    sup = {c: jload(MET / "controlled_ablation_s42.json")[0]["conditions"][c]["xgboost"]["support"] for c in ("A1_PCAP_only", "A2_PCAP_SAR")}
    FLAGS["controlled_ablation_A"] = ("A1 (PCAP-only split) and A2 (fusion split) have different test supports "
                                      f"(seed 42 Benign {sup['A1_PCAP_only']['Benign']} vs {sup['A2_PCAP_SAR']['Benign']}), so the SAR delta is not a single-variable change.")
    write_table("controlled", ["Exp", "Condition", "XGBoost", "RF", "LightGBM"], rows, colspec="llccc",
                comments=["FLAG: " + FLAGS["controlled_ablation_A"], "Delta rows: mean +/- std of the per-seed paired difference."])


def t_hefs_ablation():
    cfgs = ["No-selection", "MI-only", "Gini-only", "HEFS-full", "Perm-only"]
    for exp, name, label in (("hefs_ablation", "hefs_ablation", "no SMOTE"), ("hefs_ablation_smote", "hefs_ablation_smote", "SMOTE")):
        D = seed_files(exp)
        rows = []
        for c in cfgs:
            cells = [S([d[c][m]["f1_eval"] for d in D.values()]) for m in ("xgboost", "rf")]
            for m, s in zip(("xgboost", "rf"), cells):
                put_s(f"{name}_{c}_{m}", s)
            # exp_hefs_ablation "HEFS-full" is plain top_k(combined score), no greedy redundancy penalty
            disp = "Top-20 combined (no redundancy)" if c == "HEFS-full" else c
            rows.append([disp + (" (134 feat.)" if c == "No-selection" else "" if c == "HEFS-full" else " (top-20)")] + cells)
        write_table(name, ["Configuration", "XGB", "RF"], rows, bold=[1, 2],
                    comments=[f"Feature-selection ablation, fusion data, {label}; F1-EVAL (Benign, DarkNexus, Gafgyt, Mirai).",
                              "NOTE: 'Top-20 combined (no redundancy)' is plain top-20 by the combined Gini+permutation+MI score, WITHOUT the greedy redundancy penalty of the HEFS selector."])


def t_cross_arch():
    D = seed_files("cross_arch")
    rows = []
    for pair in next(iter(D.values())):
        cells = [S([d[pair][m]["f1_eval"] for d in D.values()]) for m in ("XGBoost", "RF", "LightGBM")]
        tag = pair.replace("→", "_to_").lower()
        for m, s in zip(("xgboost", "rf", "lgbm"), cells):
            put_s(f"cross_arch_{tag}_{m}", s)
        zf = {d[pair]["XGBoost"].get("n_missing_feats_zero_filled", 0) for d in D.values()}
        put(f"cross_arch_{tag}_n_zero_filled_features_max", max(zf))
        rows.append([pair.replace("X86", "x86")] + cells)
    FLAGS["cross_arch"] = ("Flawed design: mismatched feature columns are zero-filled and inputs clipped at +/-50 sigma "
                           "before inference, so cross-architecture scores mix real transfer with imputation artefacts.")
    write_table("cross_arch", ["Train → Test", "XGBoost", "RF", "LightGBM"], rows, bold=[1, 2, 3],
                comments=["FLAG: " + FLAGS["cross_arch"]])


def t_stats():
    D = seed_files("exp_5seed_sweep")
    cfgs = [("A_nosmote_xgb", "A: NoSMOTE/XGBoost"), ("B_nosmote_lgbm", "B: NoSMOTE/LightGBM"),
            ("C_smote_rf", "C: SMOTE/RF"), ("D_tiered_lgbm", "D: Tiered-SMOTE/LightGBM")]
    keys = [("f1_eval", "F1-EVAL"), ("darknexus_f1", "DarkNexus-F1"), ("gafgyt_f1", "Gafgyt-F1"), ("f1_macro", "F1-macro")]
    from scipy import stats
    rows, per = [], {}
    for c, lab in cfgs:
        cells = []
        for k, _ in keys:
            s = S([rec(d, config=c)[k] for d in D.values()])
            cells.append(s); put_s(f"stats_{c}_{k}", s)
            if k == "f1_eval":
                per[c] = s.v
                if s.n > 1:
                    put(f"stats_{c}_f1_eval_ci95_t", stats.t.ppf(0.975, s.n - 1) * s.v.std(ddof=1) / math.sqrt(s.n))
        rows.append([lab] + cells)
    write_table("stats_ci", ["Configuration"] + [h for _, h in keys], rows, bold=[1, 2, 3, 4],
                comments=["NOTE: feature selection in this sweep is plain top-20 by combined score (no greedy redundancy penalty).", "Per-seed 5-seed sweep (exp_5seed_sweep). CSV carries mean/std/n; the t-based 95% CI half-width of F1-EVAL is in numbers.json (stats_*_f1_eval_ci95_t)."])
    wrows, pmin = [], 1.0
    names = dict(cfgs)
    cl = [c for c, _ in cfgs]
    for i in range(len(cl)):
        for j in range(i + 1, len(cl)):
            x, y = per[cl[i]], per[cl[j]]
            try:
                p = float(stats.wilcoxon(x, y).pvalue)
            except ValueError:
                p = 1.0
            pmin = min(pmin, p)
            put(f"wilcoxon_f1eval_{cl[i][0]}_vs_{cl[j][0]}_p", p)
            wrows.append([f"{names[cl[i]]} vs {names[cl[j]]}", f"{p:.4f}", f"{len(x)}"])
    put("wilcoxon_f1eval_min_p", pmin)
    write_table("stats_wilcoxon", ["Pair", "p (two-sided)", "n seeds"], wrows,
                comments=["Wilcoxon signed-rank on per-seed F1-EVAL; with n=5 the smallest attainable two-sided p is 0.0625."])


def t_modality():
    cfgs = ["A_eq10", "B_sar15", "C_pcap15", "D_sar20", "E_pcap20"]
    ms = [("xgboost", "XGBoost"), ("rf", "RF"), ("lgbm", "LightGBM")]
    for exp, name, tag in (("exp2b_modality_hefs", "modality", "SMOTE"), ("exp2b_nosmote", "modality_nosmote", "no SMOTE")):
        D = seed_files(exp)
        rows = []
        for c in cfgs:
            rs = [r for d in D.values() for r in d if r["config"] == c]
            if not rs:  # e.g. exp2b_nosmote has no C_pcap15
                continue
            nsar, npc = np.mean([r["n_sar_sel"] for r in rs]), np.mean([r["n_pcap_sel"] for r in rs])
            cells = [S([rec(d, config=c, model=m)["f1_eval"] for d in D.values()]) for m, _ in ms]
            for (m, _), s in zip(ms, cells):
                put_s(f"{name}_{c}_{m}_f1eval", s)
            put(f"{name}_{c}_n_sar_selected_mean", nsar); put(f"{name}_{c}_n_pcap_selected_mean", npc)
            rows.append([c, f"{nsar:.1f}", f"{npc:.1f}"] + cells)
        cm = ["Modality-constrained top-20 by combined score, no greedy redundancy penalty (SAR/PCAP budget), F1-EVAL, " + tag + ". SAR / PCAP columns = mean number of selected features actually chosen."]
        if name == "modality_nosmote":
            cm.append("NOTE: in this run D_sar20 (unconstrained HEFS) still selects PCAP features (see PCAP column), so it is not SAR-only.")
        write_table(name, ["Config", "SAR", "PCAP"] + [l for _, l in ms], rows, bold=[3, 4, 5], colspec="lcccccc", comments=cm)
    # true SAR-only / PCAP-only with every feature (exp4_no_hefs)
    D4 = seed_files("exp4_no_hefs")
    rows = []
    for sub, lab in (("all_134", "All 134 (PCAP+SAR)"), ("sar_106", "SAR-only (106)"), ("pcap_28", "PCAP-only (28)")):
        cells = [S([rec(d, subset=sub, model=m)["f1_eval"] for d in D4.values()]) for m, _ in ms]
        for (m, _), s in zip(ms, cells):
            put_s(f"exp4_{sub}_{m}_f1eval", s)
        rows.append([lab] + cells)
    write_table("exp4_no_hefs", ["Feature set (no HEFS)", "XGBoost", "RF", "LightGBM"], rows, bold=[1, 2, 3],
                comments=["All features of each modality, no feature selection, SMOTE, F1-EVAL."])
    put_s("sar_only_xgb_f1eval", S([rec(d, subset="sar_106", model="xgboost")["f1_eval"] for d in D4.values()]))
    put_s("pcap_only_xgb_f1eval", S([rec(d, subset="pcap_28", model="xgboost")["f1_eval"] for d in D4.values()]))
    put_s("sar_hefs20_xgb_f1eval", S([rec(d, config="D_sar20", model="xgboost")["f1_eval"] for d in seed_files("exp2b_modality_hefs").values()]))
    FLAGS["sar_only_definition"] = "sar_only_xgb_f1eval = all 106 SAR features, no HEFS (exp4_no_hefs); sar_hefs20_xgb_f1eval = HEFS-20 restricted to SAR (modality config D_sar20)."


def t_composition():
    rows, per_seed, same = [], {}, True
    tot_sar = tot_sel = 0
    pc_names = {}
    for m in MODEL_LABELS:
        rs = runs("fusion_smart", m)
        if not rs:
            continue
        sar = [sum(f.startswith("sar_") for f in r["selected_features"]) for r in rs]
        tot = [len(r["selected_features"]) for r in rs]
        pc = [t - s for s, t in zip(sar, tot)]
        rows.append([MODEL_LABELS[m], S(sar), S(pc)])
        put_s(f"hefs_n_sar_{m}", S(sar)); put_s(f"hefs_n_pcap_{m}", S(pc))
        tot_sar += sum(sar); tot_sel += sum(tot)
        for r in rs:
            sel = frozenset(r["selected_features"])
            if per_seed.setdefault(r["seed"], sel) != sel:
                same = False
            for f in r["selected_features"]:
                if not f.startswith("sar_"):
                    pc_names[f] = pc_names.get(f, 0) + 1
    rows.sort(key=lambda r: r[0])
    put("hefs_runs_total", len(rows) * len(per_seed)); put("hefs_features_selected_total", tot_sel)
    put("hefs_sar_selected_total", tot_sar); put("hefs_pcap_selected_total", tot_sel - tot_sar)
    put("hefs_sar_fraction", tot_sar / tot_sel)
    put("hefs_selection_identical_across_models_within_seed", int(same))
    put("hefs_distinct_selections", len(set(per_seed.values())))
    for s, sel in sorted(per_seed.items()):
        put(f"hefs_seed{s}_n_pcap", sum(not f.startswith("sar_") for f in sel))
    N["hefs_pcap_features_selected"] = sorted(pc_names)
    write_table("hefs_composition", ["Model", "SAR selected (of 20)", "PCAP selected (of 20)"], rows,
                comments=[f"HEFS-20 selection in the fusion_smart runs ({len(rows)} models x {len(per_seed)} seeds = {len(rows) * len(per_seed)} runs).",
                          "Selection is made once per seed and is identical across models within a seed" if same else "Selection differs across models within a seed."])
    return per_seed


def t_scaler():
    D = seed_files("exp56_scaler_ablation")
    std = {m: S([r_f1eval(r) for r in runs("fusion_smart", m)]) for m, _ in ORDER3}
    rows = []
    for m, lab in ORDER3:
        cells = [std[m]] + [S([rec(d, scaler=sc, model=m)["f1_eval"] for d in D.values()]) for sc in ("minmax", "none")]
        for sc, s in zip(("standard", "minmax", "none"), cells):
            put_s(f"scaler_{m}_{sc}", s)
        rows.append([lab] + cells)
    FLAGS["scaler_ablation"] = ("Flawed design: XGBoost/RF/LightGBM are tree models and invariant to monotone feature scaling, "
                                "so scaler differences measure run-to-run noise (HEFS re-selection, SMOTE), not scaling.")
    write_table("scaler_ablation", ["Model", "StandardScaler (fusion_smart)", "MinMax", "None"], rows, bold=[1, 2, 3],
                comments=["FLAG: " + FLAGS["scaler_ablation"]])


def t_learning():
    D = seed_files("learning_curves")
    fr = next(iter(D.values()))["fractions"]
    rows = []
    for i, f in enumerate(fr):
        row = [f"{f:.1f}"]
        for lab in ("XGBoost", "RF", "LightGBM"):
            tr = S([d["curves"][lab]["train"][i] for d in D.values()])
            te = S([d["curves"][lab]["test"][i] for d in D.values()])
            put_s(f"lc_{lab}_f{f}_train", tr); put_s(f"lc_{lab}_f{f}_test", te)
            row += [tr, te]
        rows.append(row)
    FLAGS["learning_curves"] = ("'train' is F1-EVAL measured on the training subset itself (resubstitution, no SMOTE), "
                                "not a held-out score; it is 1.0 by memorisation. Only 'test' is generalisation. Curves use top-20 by combined score (no redundancy penalty), no SMOTE.")
    write_table("learning_curves", ["Fraction", "XGB train", "XGB test", "RF train", "RF test", "LGBM train", "LGBM test"], rows,
                comments=["FLAG: " + FLAGS["learning_curves"]])


def t_timing():
    rows = []
    for m in MODEL_LABELS:
        rs = runs("fusion_smart", m)
        if not rs:
            continue
        tr = S([r["train_time_s"] for r in rs])
        inf = S([r["inference_time_s"] / r["n_test"] * 1e4 * 1e3 for r in rs])  # ms per 10k samples
        put_s(f"timing_train_s_{m}", tr); put_s(f"timing_infer_ms_per10k_{m}", inf)
        rows.append([MODEL_LABELS[m], tr, inf])
    rows.sort(key=lambda r: r[1].m)
    devs = sorted({r["device"] for m in MODEL_LABELS for r in runs("fusion_smart", m)})
    N["timing_devices"] = devs
    FLAGS["timing"] = f"Wall-clock timings on device(s) {devs}; GPU-capable models (XGBoost, LightGBM, deep) are not hardware-comparable with CPU-only models."
    write_table("timing", ["Model", "Train time (s)", "Inference (ms / 10k samples)"], rows,
                comments=["FLAG: " + FLAGS["timing"]])


def t_smote():
    D = seed_files("exp3_no_smote")
    rows = []
    for m in ("xgboost", "rf", "lgbm", "dt", "extratrees"):
        ns = S([rec(d, model=m)["f1_eval"] for d in D.values()])
        sm = S([r_f1eval(r) for r in runs("fusion_smart", m)])
        put_s(f"smote_ablation_{m}_nosmote", ns); put_s(f"smote_ablation_{m}_smote", sm)
        put(f"smote_ablation_{m}_delta_of_means", sm.m - ns.m)
        rows.append([MODEL_LABELS[m], ns, sm])
    write_table("smote_ablation", ["Model", "No SMOTE (exp3)", "SMOTE (fusion_smart)"], rows, bold=[1, 2],
                comments=["Fusion, HEFS-20, StandardScaler. The two arms come from separate runs (separate HEFS selections)."])


def t_misc_numbers():
    h = jload(MET / "hpo_results_s42.json")
    for m in ("xgboost", "rf"):
        for k in ("val_f1", "test_f1_eval"):
            put(f"hpo_{m}_{k}", h[m][k])
    for k, v in h["comparison"].items():
        put(f"hpo_{k}", v)
    FLAGS["hpo"] = "HPO result exists for seed 42 only (n=1); no spread available."
    sh = jload(MET / "shap_xgboost_s42.json")
    put("shap_n_explained", sh["n_explained"]); put("shap_f1_eval_of_explained_model", sh["f1_eval_of_explained_model"])
    N["shap_top_feature"] = sh["features_by_mean_abs_shap"][0]["feature"]
    put("shap_top_feature_mean_abs", sh["features_by_mean_abs_shap"][0]["mean_abs_shap"])
    FLAGS["shap"] = "SHAP exists for seed 42 only (n=1), 2000 test samples; mean |SHAP| is averaged over all 7 model outputs, including classes absent from the test set."
    # AdaBoost anomaly: what does it predict?
    for exp in ("fusion_smart", "baseline"):
        fr = {}
        for p in sorted((CHK / exp / "adaboost").glob("preds_seed_*.npz")):
            z = np.load(p); cn = list(z["class_names"])
            for k, c in zip(*np.unique(z["y_pred"], return_counts=True)):
                fr.setdefault(cn[int(k)], []).append(c / len(z["y_pred"]))
            for c in cn:
                fr.setdefault(c, [])
        nseed = len(list((CHK / exp / "adaboost").glob("preds_seed_*.npz")))
        for c, v in fr.items():
            put(f"adaboost_{exp}_pred_frac_{c}_mean", float(np.sum(v)) / nseed)
        pcs = [r["per_class_f1"] for r in runs(exp, "adaboost")]
        for c in ("Benign", "DarkNexus", "Gafgyt", "Mirai"):
            put(f"adaboost_{exp}_f1_{c}_mean", float(np.mean([p.get(c, 0.0) for p in pcs])))
    # fusion minus baseline, per model (paired over seeds; test partitions differ)
    for m in agg_models("fusion_smart"):
        fu = [r_f1eval(r) for r in runs("fusion_smart", m)]; ba = [r_f1eval(r) for r in runs("baseline", m)]
        put(f"fusion_minus_baseline_f1eval_{m}", np.mean(fu) - np.mean(ba))
    # RF-vs-XGB headline: separation between best fusion models
    A = agg_models("fusion_smart")
    top = sorted(A.values(), key=lambda a: -a["f1_eval_mean"])[:3]
    put("fusion_top1_minus_top2_f1eval", top[0]["f1_eval_mean"] - top[1]["f1_eval_mean"])
    put("fusion_top1_std", top[0]["f1_eval_std"])
    # data sanity
    put("n_seeds", len(seed_files("controlled_ablation"))); N["seeds"] = sorted(seed_files("controlled_ablation"))
    N["std_ddof"] = 0
    FLAGS["roc_curves"] = "Per-class ROC curves cannot be regenerated: preds_seed_*.npz store hard labels only (y_true, y_pred), no scores."
    FLAGS["test_partitions"] = "Test partitions differ by seed (n_test 118405..161050); fusion-vs-baseline comparisons are paired by seed index, not by identical samples."


def build_tables():
    N.clear(); FLAGS.clear(); TABLES.clear()
    t_perf("baseline", "baseline", "Exp 1")
    t_perf("fusion_smart", "fusion", "Exp 2")
    t_controlled(); t_hefs_ablation(); t_cross_arch(); t_stats(); t_modality(); t_composition()
    t_scaler(); t_learning(); t_timing(); t_smote(); t_misc_numbers()
    N["flags"] = dict(FLAGS)
    return TABLES, N


# ----------------------------------------------------------------------------- figures
def save(fig, stem):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.pdf", metadata={"CreationDate": None, "Creator": "make_v2.py", "Producer": "matplotlib"})
    fig.savefig(FIG / f"{stem}.png", metadata={"Software": "make_v2.py"})
    plt.close(fig)


def gbar(ax, groups, series, get, colors, rot=0, pts=False, hatches=None):
    k, width = len(series), 0.8
    w = width / k
    for j, s in enumerate(series):
        cells = [get(g, s) for g in groups]
        xs = np.arange(len(groups)) - width / 2 + w * (j + 0.5)
        ax.bar(xs, np.nan_to_num([c.m for c in cells]), w * 0.95, yerr=np.nan_to_num([c.sd for c in cells]), capsize=2,
               color=colors[j], label=s, error_kw=dict(lw=0.8, ecolor="#222"), hatch=hatches[j] if hatches else None,
               edgecolor="white" if not hatches else "#222", linewidth=0.4)
        if pts:
            rng = np.random.RandomState(0)
            for x, c in zip(xs, cells):
                ax.scatter(x + rng.uniform(-w * 0.25, w * 0.25, len(c.v)), c.v, s=7, color="#222", zorder=3, lw=0)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups, rotation=rot, ha="right" if rot else "center")


def f1_axis(ax, top=1.18):
    ax.set_ylim(0, top); ax.set_yticks(np.arange(0, 1.01, 0.2))


def short(n):
    for a, b in (("sar_network.", "net."), ("sar_memory.", "mem."), ("sar_cpu-load[0].", "cpu."), ("sar_disk[0].", "disk."),
                 ("sar_process-and-context-switch.", "ctx."), ("sar_serial[0].", "serial."), ("sar_paging.", "page."),
                 ("sar_io.", "io."), ("sar_queue.", "queue."), ("sar_filesystems[0].", "fs."), ("sar_", "")):
        if n.startswith(a):
            return b + n[len(a):]
    return n


def fig_perf_compare():
    B, F = agg_models("baseline"), agg_models("fusion_smart")
    order = sorted(F, key=lambda m: -F[m]["f1_eval_mean"])
    labs = [MODEL_LABELS[m] for m in order]
    fig, axs = plt.subplots(2, 1, figsize=(W2, 5.0), sharex=True)
    for ax, key, yl in zip(axs, ("f1_macro", "f1_eval"), ("F1-macro", "F1-EVAL")):
        gbar(ax, labs, ["PCAP-only", "PCAP+SAR fusion"], lambda g, s: agg_S((B if s == "PCAP-only" else F)[order[labs.index(g)]], key),
             [SKY, VERM], rot=40, hatches=[None, "//"])
        ax.set_ylabel(yl); ax.set_ylim(0, 1.0)
    axs[0].legend(loc="upper right", ncol=2)
    fig.tight_layout(); save(fig, "fig18_fusion_comparison")


def fig_confusion():
    from sklearn.metrics import confusion_matrix
    z = np.load(CHK / "fusion_smart" / "xgboost" / "preds_seed_42.npz")
    cn = list(z["class_names"]); labels = sorted(set(z["y_true"]) | set(z["y_pred"]))
    rows_l = [l for l in labels if l in set(z["y_true"])]
    cm = confusion_matrix(z["y_true"], z["y_pred"], labels=labels)[[labels.index(l) for l in rows_l]]
    rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    names, rnames = [cn[i] for i in labels], [cn[i] for i in rows_l]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.4))
    for ax, M, fmt, lab in ((axs[0], cm, "{:d}", "count"), (axs[1], rn, "{:.2f}", "row-normalised (recall)")):
        ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(len(rows_l)):
            for j in range(len(labels)):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8, color="white" if rn[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(rows_l)))
        ax.set_xticklabels(names, rotation=35, ha="right"); ax.set_yticklabels(rnames)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(lab)
    fig.tight_layout(); save(fig, "fig8_confusion_matrix")
    for i, n in enumerate(rnames):
        put(f"cm_xgb_seed42_recall_{n}", rn[i, labels.index(rows_l[i])])


def fig_timing():
    ms = [m for m in MODEL_LABELS if runs("fusion_smart", m)]
    tr = {m: N[f"timing_train_s_{m}_mean"] for m in ms}
    order = sorted(ms, key=lambda m: tr[m])
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.6))
    for ax, key, xl in ((axs[0], "timing_train_s", "Training time (s, log)"), (axs[1], "timing_infer_ms_per10k", "Inference (ms per 10k samples, log)")):
        y = np.arange(len(order))
        ax.barh(y, [N[f"{key}_{m}_mean"] for m in order], xerr=[N[f"{key}_{m}_std"] for m in order],
                color=[ORANGE if m in DEEP else BLUE for m in order], error_kw=dict(lw=0.8, ecolor="#222", capsize=2))
        ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels([MODEL_LABELS[m] for m in order]); ax.set_xlabel(xl)
        ax.grid(axis="y", alpha=0)
    axs[1].set_yticklabels([])
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    axs[1].legend(h, ["classical", "deep"], loc="lower right")
    fig.tight_layout(); save(fig, "fig13_timing")


def fig_controlled():
    D = seed_files("controlled_ablation")
    spec = [("A: SAR", "A1_PCAP_only", "A2_PCAP_SAR", "PCAP-only", "PCAP+SAR"), ("B: SMOTE", "B1_no_SMOTE", "B2_SMOTE_ON", "no SMOTE", "SMOTE"),
            ("C: HEFS", "C1_no_FS", "C2_HEFS20", "all 134", "HEFS top-20")]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 3.0), sharey=True)
    for ax, (t, c1, c2, l1, l2) in zip(axs, spec):
        get = lambda g, s: S([next(r for r in d if t[0] == r["experiment"][0])["conditions"][c1 if s == l1 else c2][dict((b, a) for a, b in ORDER3)[g]]["f1_eval"] for d in D.values()])
        gbar(ax, [l for _, l in ORDER3], [l1, l2], get, [SKY, VERM], pts=True)
        ax.set_title(t); f1_axis(ax, 1.3); ax.legend(loc="upper center", fontsize=7.5, handlelength=1.2)
    axs[0].set_ylabel("F1-EVAL")
    fig.tight_layout(); save(fig, "fig_controlled_ablation")


def fig_smote():
    D = seed_files("exp3_no_smote")
    ms = ("xgboost", "rf", "lgbm", "dt", "extratrees")
    g = {MODEL_LABELS[m]: m for m in ms}
    get = lambda lab, s: S([rec(d, model=g[lab])["f1_eval"] for d in D.values()]) if s == "No SMOTE" else S([r_f1eval(r) for r in runs("fusion_smart", g[lab])])
    fig, ax = plt.subplots(figsize=(W2, 3.0))
    gbar(ax, list(g), ["No SMOTE", "SMOTE"], get, [SKY, VERM], pts=True)
    ax.set_ylabel("F1-EVAL"); f1_axis(ax); ax.legend(loc="upper right", ncol=2)
    fig.tight_layout(); save(fig, "fig16_ablation_smote")


def fig_learning():
    D = seed_files("learning_curves")
    fr = next(iter(D.values()))["fractions"]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.9), sharey=True)
    for ax, lab in zip(axs, ("XGBoost", "RF", "LightGBM")):
        for k, col, st, nm in (("train", BLUE, "o-", "train (resubstitution)"), ("test", VERM, "s--", "test (held-out)")):
            arr = np.array([[np.nan if v is None else v for v in d["curves"][lab][k]] for d in D.values()], float)
            mu, sd = np.nanmean(arr, 0), np.nanstd(arr, 0)
            ax.plot(fr, mu, st, color=col, label=nm, ms=4); ax.fill_between(fr, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
        ax.set_title(lab); ax.set_xlabel("Training fraction"); ax.set_ylim(0, 1.05)
    axs[0].set_ylabel("F1-EVAL"); axs[0].legend(loc="lower center", fontsize=7.5)
    fig.tight_layout(); save(fig, "fig_learning_curves")


def fig_hefs_ablation():
    D = seed_files("hefs_ablation")
    cfgs = ["No-selection", "MI-only", "Gini-only", "HEFS-full", "Perm-only"]
    fig, ax = plt.subplots(figsize=(W2, 3.0))
    gbar(ax, cfgs, ["XGBoost", "RF"], lambda c, s: S([d[c]["xgboost" if s == "XGBoost" else "rf"]["f1_eval"] for d in D.values()]), [BLUE, ORANGE], pts=True)
    ax.set_xticks(range(len(cfgs))); ax.set_xticklabels(["Top-20 combined\n(no redundancy)" if c == "HEFS-full" else c for c in cfgs], fontsize=8)
    ax.set_ylabel("F1-EVAL"); f1_axis(ax); ax.legend(loc="upper right", ncol=2)
    fig.tight_layout(); save(fig, "fig14_hefs_ablation_f1eval")


def fig_scaler():
    D = seed_files("exp56_scaler_ablation")
    g = {l: m for m, l in ORDER3}
    def get(lab, s):
        m = g[lab]
        if s == "Standard":
            return S([r_f1eval(r) for r in runs("fusion_smart", m)])
        return S([rec(d, scaler=s.lower(), model=m)["f1_eval"] for d in D.values()])
    fig, ax = plt.subplots(figsize=(W2, 3.0))
    gbar(ax, list(g), ["Standard", "MinMax", "None"], get, [BLUE, ORANGE, GREEN], pts=True)
    ax.set_ylabel("F1-EVAL"); f1_axis(ax); ax.legend(loc="upper right", ncol=3)
    fig.tight_layout(); save(fig, "fig17_ablation_scaler")


def fig_cross_arch():
    D = seed_files("cross_arch")
    rows = list(next(iter(D.values())))
    ms = ("XGBoost", "RF", "LightGBM")
    cells = [[S([d[p][m]["f1_eval"] for d in D.values()]) for m in ms] for p in rows]
    M = np.array([[c.m for c in r] for r in cells])
    fig, ax = plt.subplots(figsize=(W2 * 0.7, 2.6))
    im = ax.imshow(M, cmap="cividis", vmin=M.min() - 0.02, vmax=M.max() + 0.02); ax.grid(False)
    for i, r in enumerate(cells):
        for j, c in enumerate(r):
            ax.text(j, i, f"{c.m:.3f}\n±{c.sd:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if im.norm(c.m) < 0.55 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(ms)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([p.replace("X86", "x86") for p in rows])
    ax.set_ylabel("Train → test architecture"); fig.colorbar(im, ax=ax, label="F1-EVAL")
    fig.tight_layout(); save(fig, "fig15_cross_arch")


def fig_hefs_scores():
    D = seed_files("exp2b_hefs_scores")
    names = next(iter(D.values()))["feature_names"]
    for key, stem, xl in (("gini", "fig03_hefs_gini", "Gini importance"), ("permutation", "fig04_hefs_permutation", "Permutation importance"),
                          ("mutual_info", "fig05_hefs_mi", "Mutual information"), ("combined", "fig06_hefs_ranking", "HEFS combined score")):
        arr = np.array([d[key] for d in D.values()], float)
        mu, sd = arr.mean(0), arr.std(0)
        top = np.argsort(-mu)[:20][::-1]
        fig, ax = plt.subplots(figsize=(W1, 4.6))
        ax.barh(range(20), mu[top], xerr=sd[top], color=[BLUE if names[i].startswith("sar_") else ORANGE for i in top],
                error_kw=dict(lw=0.8, ecolor="#222", capsize=1.5))
        ax.set_yticks(range(20)); ax.set_yticklabels([short(names[i]) for i in top], fontsize=8)
        ax.set_xlabel(f"{xl}" + chr(10) + f"(mean ± sd, n={len(D)} seeds)"); ax.grid(axis="y", alpha=0)
        ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)], ["SAR", "PCAP"], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
        fig.tight_layout(); save(fig, stem)
        put(f"hefs_scores_{key}_top20_n_sar", int(sum(names[i].startswith("sar_") for i in top)))


def fig_shap():
    z = np.load(MET / "shap_xgboost_s42.npz")
    sv, feats, cls = np.abs(z["shap_values"]), [str(f) for f in z["features"]], [str(c) for c in z["class_names"]]
    imp = sv.mean((0, 2)); top = np.argsort(-imp)[:15][::-1]
    fig, ax = plt.subplots(figsize=(W1, 4.2))
    ax.barh(range(15), imp[top], color=BLUE); ax.set_yticks(range(15)); ax.set_yticklabels([short(feats[i]) for i in top])
    ax.set_xlabel("Mean |SHAP|\n(XGBoost, seed 42)"); ax.grid(axis="y", alpha=0)
    fig.tight_layout(); save(fig, "fig10_shap_importance")
    present = [c for c in jload(CHK / "fusion_smart" / "xgboost" / next(p.name for p in (CHK / "fusion_smart" / "xgboost").glob("seed_42_run*.json")))["macro_over_classes"] if c in cls]
    ci = [cls.index(c) for c in present]
    top = np.argsort(-imp)[:12]
    M = sv.mean(0)[:, ci][top]
    fig, ax = plt.subplots(figsize=(W1, 4.2))
    im = ax.imshow(M, cmap="cividis", aspect="auto"); ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8, color="white" if im.norm(M[i, j]) < 0.6 else "black")
    ax.set_xticks(range(len(present))); ax.set_xticklabels(present, rotation=35, ha="right")
    ax.set_yticks(range(len(top))); ax.set_yticklabels([short(feats[i]) for i in top])
    fig.colorbar(im, ax=ax, label="Mean |SHAP|"); fig.tight_layout(); save(fig, "fig11_shap_perclass")


def fig_modality():
    D = seed_files("exp2b_modality_hefs")
    cfgs = ["A_eq10", "B_sar15", "C_pcap15", "D_sar20", "E_pcap20"]
    ms = dict((l, m) for m, l in ORDER3)
    fig, ax = plt.subplots(figsize=(W2, 3.2))
    gbar(ax, cfgs, list(ms), lambda c, l: S([rec(d, config=c, model=ms[l])["f1_eval"] for d in D.values()]), [BLUE, ORANGE, GREEN], pts=True)
    ax.set_ylabel("F1-EVAL"); ax.set_xlabel("Top-20 modality budget (SAR/PCAP): 10/10, 15/5, 5/15, 20/0, 0/20")
    f1_axis(ax); ax.legend(loc="upper right", ncol=3)
    fig.tight_layout(); save(fig, "fig_modality_hefs")


def fig_composition(per_seed):
    ms = [m for m in MODEL_LABELS if runs("fusion_smart", m)]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw={"width_ratios": [2.2, 1]})
    sar = [N[f"hefs_n_sar_{m}_mean"] for m in ms]; pc = [N[f"hefs_n_pcap_{m}_mean"] for m in ms]
    x = np.arange(len(ms))
    axs[0].bar(x, sar, color=BLUE, label="SAR"); axs[0].bar(x, pc, bottom=sar, color=ORANGE, label="PCAP")
    axs[0].set_xticks(x); axs[0].set_xticklabels([MODEL_LABELS[m] for m in ms], rotation=40, ha="right")
    axs[0].set_ylabel("Selected features (of 20)"); axs[0].set_ylim(0, 25); axs[0].set_yticks([0, 5, 10, 15, 20]); axs[0].legend(loc="upper center", ncol=2)
    sd = sorted(per_seed); s2 = [sum(f.startswith("sar_") for f in per_seed[s]) for s in sd]
    axs[1].bar(range(len(sd)), s2, color=BLUE); axs[1].bar(range(len(sd)), [20 - v for v in s2], bottom=s2, color=ORANGE)
    axs[1].set_xticks(range(len(sd))); axs[1].set_xticklabels([str(s) for s in sd]); axs[1].set_xlabel("Seed"); axs[1].set_ylim(0, 25); axs[1].set_yticks([0, 5, 10, 15, 20])
    fig.tight_layout(); save(fig, "fig_hefs_composition")


def build_figures():
    per_seed = {r["seed"]: frozenset(r["selected_features"]) for r in runs("fusion_smart", "xgboost")}
    for f in (fig_perf_compare, fig_confusion, fig_timing, fig_controlled, fig_smote, fig_learning, fig_hefs_ablation,
              fig_scaler, fig_cross_arch, fig_hefs_scores, fig_shap, fig_modality):
        f()
    fig_composition(per_seed)


def write_numbers():
    OUT.mkdir(parents=True, exist_ok=True)
    N["flags"] = dict(FLAGS)
    (OUT / "numbers.json").write_text(json.dumps(N, indent=1, sort_keys=True, default=str), encoding="utf-8")


def main():
    build_tables()
    build_figures()
    write_numbers()
    print(f"tables: {len(TABLES)}  numbers: {len(N)}  -> {OUT}")


if __name__ == "__main__":
    main()
