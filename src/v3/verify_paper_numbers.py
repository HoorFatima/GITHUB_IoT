"""
Independent check of results/v3/paper/numbers.json: recompute the values the paper quotes from saved predictions and per-seed result
files, without using make_v3.py or stats_v3.py. Exit code 1 on any mismatch.

    python src/v3/verify_paper_numbers.py

Sample-level benchmark scores need data/v3/<exp>_s<seed>/hash_test.npy (dataset-derived, not in the repository); skipped without it.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
R, SEEDS = ROOT / "results" / "v3", range(42, 52)
EVAL, FAM = ["Benign", "DarkNexus", "Gafgyt", "Mirai"], ["DarkNexus", "Gafgyt", "Mirai"]
N = json.loads((R / "paper" / "numbers.json").read_text(encoding="utf-8"))
bad, done, skipped = [], Counter(), Counter()


def jl(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def check(block, key, value, tol=1e-6):
    done[block] += 1
    if key not in N or abs(N[key] - value) > tol:
        bad.append(f"{key}: numbers.json {N.get(key)} vs recomputed {value}")


def stats(block, key, v):
    check(block, key + "_mean", np.mean(v)); check(block, key + "_sd", np.std(v, ddof=1))


def p_of(d):
    return wilcoxon(d).pvalue if np.any(np.asarray(d) != 0) else 1.0


def holm(p):
    out, run = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1.0, (len(p) - i) * p[k])); out[k] = run
    return out


def macro(y, p, names, classes):
    return f1_score(y, p, labels=[names.index(c) for c in classes], average="macro", zero_division=0)


def vote(y, p, h, tie):
    """One label per run. tie='index': lowest class index (stats_v3, benchmark); 'first': label seen first (to_hash_level, validity tests)."""
    g = pd.DataFrame({"h": h, "y": y, "p": p}).groupby("h", sort=False)
    pick = (lambda s: int(np.bincount(s).argmax())) if tie == "index" else (lambda s: Counter(s.tolist()).most_common(1)[0][0])
    return g["y"].first().to_numpy(), g["p"].agg(pick).to_numpy()


def benchmarks():
    for exp in ("fusion_smart", "baseline"):
        flow = {}
        for d in sorted((R / "checkpoints" / exp).iterdir()):
            fl, sa = [], []
            for s in SEEDS:
                z = np.load(d / f"preds_seed_{s}.npz", allow_pickle=False)
                y, p, names = z["y_true"].astype(int), z["y_pred"].astype(int), [str(x) for x in z["class_names"]]
                fl.append(macro(y, p, names, EVAL))
                hf = ROOT / "data" / "v3" / f"{exp}_s{s}" / "hash_test.npy"
                if hf.exists():
                    yh, ph = vote(y, p, np.load(hf, allow_pickle=False), "index")
                    sa.append((macro(yh, ph, names, EVAL), macro(yh, ph, names, FAM)))
            flow[d.name] = np.array(fl)
            stats(exp, f"{exp}_{d.name}_flow_f1_eval", fl)
            if sa:
                stats(exp, f"{exp}_{d.name}_hash_f1_eval", [a for a, _ in sa]); stats(exp, f"{exp}_{d.name}_hash_family_f1", [b for _, b in sa])
            else:
                skipped[f"{exp} sample level"] += 1
        best = max(flow, key=lambda m: flow[m].mean())
        assert best == N[f"{exp}_best"], best
        for m, hp in holm({m: p_of(flow[best] - v) for m, v in flow.items() if m != best}).items():
            check(exp, f"{exp}_{m}_holm_p", hp)


def sandbox():
    fam = {}
    for task in ("all", "sameday"):
        for c in ("full", "no_hoststate", "behaviour", "pcap", "sar", "sar_network"):
            v = []
            for s in SEEDS:
                z = np.load(R / "sandbox_preds" / f"xgboost_s{s}" / f"{task}_{c}.npz", allow_pickle=True)   # our own files
                names = jl(R / "metrics" / f"sandbox_xgboost_s{s}.json")["tasks"][task]["class_names"]
                v.append(macro(*vote(z["y_test"].astype(int), z["pred"].astype(int), z["hash_test"], "first"), names, FAM))
            fam[task, c] = np.array(v)
            stats("sandbox", f"sb_{task}_{c}_hash_family_f1", v)
    d = fam["sameday", "sar"] - fam["sameday", "pcap"]
    check("sandbox", "sameday_sar_minus_pcap_mean", d.mean()); check("sandbox", "sameday_sar_minus_pcap_min", d.min())
    check("sandbox", "sameday_sar_minus_pcap_p", p_of(d))


def campaigns():
    for sc in ("mipsel_jun_to_sep", "arm_apr_to_jun", "arm_jun_to_apr"):
        rs = [jl(R / "metrics" / f"campaign_{sc}_s{s}.json") for s in SEEDS]
        for key in rs[0]["results"]:
            v = []
            for r in rs:
                h = r["results"][key]["heldout"]
                v.append(1 - h["pred_counts"].get("Benign", 0) / h["n_hashes"])
            stats("campaign", f"camp_{sc}_{key.replace('/', '_')}_heldout", v)


def same_rows():
    rs = [jl(R / "metrics" / f"exp4_no_hefs_s{s}.json") for s in SEEDS]
    f = {(n, m): np.array([np.mean([next(x for x in r if x["subset"] == n and x["model"] == m)["per_class_f1"][c] for c in EVAL]) for r in rs])
         for n in ("pcap_28", "sar_106", "all_134") for m in ("xgboost", "rf", "lgbm")}
    for o, n in (("pcap", "pcap_28"), ("sar", "sar_106")):
        d = {m: f["all_134", m] - f[n, m] for m in ("xgboost", "rf", "lgbm")}
        hp = holm({m: p_of(x) for m, x in d.items()})
        for m in d:
            check("same rows", f"sh_{m}_both_minus_{o}_mean", d[m].mean())
            check("same rows", f"sh_{m}_both_minus_{o}_holm_p", hp[m])


def caos():
    C = ROOT / "results" / "caos_v3"
    for k, e in (("E3", "E3_unseen_x86"), ("E4", "E4_unseen_mips")):
        runs = {"caos": jl(C / f"{e}.json"), **{m: jl(C / "baselines" / f"{e}__{m}.json") for m in ("rf", "xgboost", "lgbm", "mlp_baseline")}}
        for lvl in ("flow", "hash"):
            v = {m: {r["seed"]: r["closed_set"][f"{lvl}_level"]["macro_f1"] for r in rs} for m, rs in runs.items()}
            for m in v:
                stats("CAOS-IDS", f"caos_{k}_{m}_{lvl}_f1", [v[m][s] for s in SEEDS])
            for m, hp in holm({m: p_of([v[m][s] - v["caos"][s] for s in SEEDS]) for m in v if m != "caos"}).items():
                check("CAOS-IDS", f"caos_{k}_{m}_{lvl}_holm_p", hp)


def independence():
    d = pd.read_csv(ROOT / "results/caos_v3/cluster_eval/design_effect.csv")
    d["deff"] = d["var_cluster"] / d["var_iid"]
    for exp, unit, tag in (("E5a_lofo", "family_DarkNexus", "mipsel_dn"), ("E5a_lofo", "family_Gafgyt", "mipsel_gaf"),
                           ("E5b_unseen_arch_family", "family_DarkNexus", "arm_dn")):
        g = d[(d["exp"] == exp) & (d["unit"] == unit)]
        check("design effect", f"deff_{tag}_design_effect_mean", g["deff"].mean(), 1e-3)
        check("design effect", f"deff_{tag}_ess_mean", (g["n_flows"] / g["deff"]).mean(), 1e-3)
    i = pd.read_csv(ROOT / "results/caos/iot23/iot23_replication.csv")
    check("design effect", "iot23_auroc_random_mean", i["auroc_random"].mean()); check("design effect", "iot23_auroc_grouped_mean", i["auroc_grouped"].mean())
    sel = [x for p in sorted((R / "checkpoints/fusion_smart/xgboost").glob("seed_*_run*.json")) for x in jl(p)["selected_features"]]
    check("features", "hefs_selected_total", len(sel)); check("features", "hefs_selected_pcap_total", sum(not x.startswith("sar_") for x in sel))
    check("features", "hefs_group_network", sum(x.startswith("sar_network") for x in sel))


def oversampling():
    per = lambda n, m, c=None: np.array([next(np.mean([r["per_class_f1"][k] for k in EVAL]) for r in jl(R / "metrics" / f"{n}_s{s}.json")
                                              if r["model"] == m and (c is None or r["config"] == c)) for s in SEEDS])
    for tag, c in (("bench", None), ("score", "D_sar20"), ("flows", "E_pcap20")):
        d = {}
        for m in ("xgboost", "rf", "lgbm"):
            a = per("exp2b_nosmote", m, c) if c else per("exp3_no_smote", m)
            b = per("exp2b_modality_hefs", m, c) if c else np.array([
                macro(*(lambda z: (z["y_true"].astype(int), z["y_pred"].astype(int), [str(x) for x in z["class_names"]]))(
                    np.load(R / "checkpoints" / "fusion_smart" / m / f"preds_seed_{s}.npz")), EVAL) for s in SEEDS])
            d[m] = b - a
            check("oversampling", f"os_{tag}_{m}_delta_mean", d[m].mean())
        for m, hp in holm({m: p_of(x) for m, x in d.items()}).items():
            check("oversampling", f"os_{tag}_{m}_holm_p", hp)


def september():
    rs = [jl(R / "metrics" / f"sep_factors_s{s}.json")["cells"] for s in SEEDS]
    rec = {}
    for c in rs[0]:
        rec[c] = np.array([r[c]["pred_counts"].get("Mirai", 0) / r[c]["n"] for r in rs])
        stats("September Mirai", f"sepf_{c.replace('/', '_')}_recall", rec[c])
        stats("September Mirai", f"sepf_{c.replace('/', '_')}_detected", [1 - r[c]["pred_counts"].get("Benign", 0) / r[c]["n"] for r in rs])
    check("September Mirai", "sepf_smote_p_agent_in", p_of(rec["none/agent_in"] - rec["smart/agent_in"]))
    check("September Mirai", "sepf_agent_p_smart", p_of(rec["smart/agent_out"] - rec["smart/agent_in"]))


for f in (benchmarks, sandbox, campaigns, same_rows, caos, independence, oversampling, september):
    f()
print("checked:", dict(done), "total", sum(done.values()))
if skipped:
    print("skipped (dataset not present):", dict(skipped))
print("\n".join(["MISMATCH " + b for b in bad]) or "0 mismatches")
sys.exit(bool(bad))
