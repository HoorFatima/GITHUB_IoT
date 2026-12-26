"""
Tables behind the answers to the review comments of 24 Dec 2026. Reads finished result files only; trains nothing.

  1  system calls on malware of another recording period   (exp_runlevel.py --task campaign [--runs executed])
  2  September: recording period or unnamed families       (exp_campaign.py, "unnamed_train_campaign")
  3  what a hash is, repeated runs, identical profiles     (raw sar/strace tables)
  4  how many runs really executed, benign vs malware      (raw strace tables)

  python src/v3/review_answers.py            # tables + facts.json
Output: results/v3_review/tables/*.csv, results/v3_review/facts.json
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_campaign import SCENARIOS  # noqa: E402
from exp_runlevel import GROUPS, MIN_CALLS, MODELS, n_calls, select_runs  # noqa: E402
from exp_sandbox import ROOT  # noqa: E402
from stats_v3 import holm  # noqa: E402

DS, NEW, OLD = ROOT.parent / "Dataset", ROOT / "results" / "v3_review", ROOT / "results" / "v3"
SAR = {a: ROOT / "data" / "raw" / f"{a}_sar.parquet" for a in ("mipsel", "mips", "x86")}
SAR["arm"] = DS / "arm" / "Parquet Format" / "sar.parquet"
STRACE = {a: DS / a / a / "Parquet_Format" / "strace.parquet" for a in ("mipsel", "mips", "x86")}
STRACE["arm"] = DS / "arm" / "Parquet Format" / "strace.parquet"
SOURCES = {"sys": "system calls", "sar": "host counters", "pcap": "flows", "sar+pcap": "host counters + flows", "all": "all three"}
facts = {}


def load(pattern, root=NEW):
    rs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "metrics").glob(pattern))]
    return {r["seed"]: r for r in rs}


def ms(x):
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def runs_of(arch) -> pd.DataFrame:
    """One row per recording: label, first/last sample, longest pause, number of samples."""
    d = pd.read_parquet(SAR[arch], columns=["Hash", "MalwareFamily", "timestamp"])
    d["t"] = pd.to_datetime(d["timestamp"], errors="coerce")
    d = d.sort_values(["Hash", "t"], kind="stable")
    d["gap"] = d.groupby("Hash")["t"].diff().dt.total_seconds()
    r = d.groupby("Hash").agg(label=("MalwareFamily", "first"), n_labels=("MalwareFamily", "nunique"), start=("t", "min"),
                              end=("t", "max"), longest_pause_s=("gap", "max"), samples=("t", "size"))
    r["span_s"] = (r["end"] - r["start"]).dt.total_seconds()
    return r


def hashes_and_execution():
    runs = {a: runs_of(a) for a in SAR}
    rows, ex, pauses = [], [], []
    for a, r in runs.items():
        ok = r.index.str.fullmatch(r"[0-9a-f]{64}")
        p = r[r["longest_pause_s"] > 60].assign(architecture=a)
        pauses.append(p)
        rows.append({"architecture": a, "recordings": len(r), "different_hashes": r.index.nunique(),
                     "sha256_format": int(ok.sum()), "not_a_hash": "; ".join(r.index[~ok]),
                     "hashes_with_two_labels": int((r["n_labels"] > 1).sum()),
                     "median_length_s": r["span_s"].median(), "longest_length_s": r["span_s"].max(),
                     "pause_over_60s": len(p), "of_these_benign": int((p["label"] == "Benign").sum()),
                     "longest_length_with_pause_s": p["span_s"].max() if len(p) else np.nan})
        h = pq.read_table(STRACE[a], columns=["Hash", "MalwareFamily"]).to_pandas()   # one row = one more system call
        n = h.groupby("Hash").size()
        lab = h.drop_duplicates("Hash").set_index("Hash")["MalwareFamily"]
        for kind, m in (("Benign", lab == "Benign"), ("Malware", lab != "Benign")):
            v = n[m.reindex(n.index)]
            ex.append({"architecture": a, "class": kind, "runs": len(v), "median_calls": v.median(),
                       "share_20_calls_or_fewer": (v <= 20).mean(), f"share_under_{MIN_CALLS}_calls": (v < MIN_CALLS).mean()})
    shared = {f"{a}-{b}": len(set(runs[a].index) & set(runs[b].index)) for a, b in itertools.combinations(runs, 2)}
    facts["hashes_shared_between_architectures"] = shared
    pd.concat(pauses)[["architecture", "label", "start", "samples", "longest_pause_s", "span_s"]].to_csv(
        NEW / "tables" / "3b_recordings_with_a_pause.csv")
    return runs, pd.DataFrame(rows), pd.DataFrame(ex)


def profiles(runs):
    """Runs with an identical system-call profile, and the profile key of every run."""
    rows, keys = [], {}
    for a in ("mipsel", "arm"):
        s = pd.read_parquet(ROOT / "data" / "v3" / f"strace_{a}_byhash.parquet")
        x = s.join(runs[a][["label", "start"]], how="inner")
        k = pd.util.hash_pandas_object(x[s.columns].round(9), index=False)
        x["key"], x["month"] = k.to_numpy(), x["start"].dt.strftime("%Y-%m")
        x["size"] = x["key"].map(x["key"].value_counts())
        keys[a] = x
        for lab, g in [("all runs", x), *x.groupby("label")]:
            rows.append({"architecture": a, "label": lab, "runs": len(g), "different_profiles": g["key"].nunique(),
                         "runs_sharing_a_profile": int((g["size"] > 1).sum()), "largest_identical_group": int(g["key"].value_counts().iloc[0])})
    return pd.DataFrame(rows), keys


def system_calls(keys):
    rows, tests = [], []
    for sc, (arch, train_m, held_m) in SCENARIOS.items():
        for runs_, tag in (("all", ""), ("executed", "executed_")):
            x = select_runs(keys[arch], runs_)
            held = x[x["month"].isin(held_m) & (x["label"] != "Benign")].sort_index()
            train = x[x["month"].isin(train_m + ("2026-01",))]
            ran = (n_calls(held[[c for c in held.columns if c not in ("label", "start", "key", "month", "size")]]) >= MIN_CALLS).to_numpy()
            new = ~held["key"].isin(set(train["key"])).to_numpy()           # profile never seen in the training period
            benign = sorted(set(train["label"])).index("Benign")            # label order of LabelEncoder
            val = {}
            for g in GROUPS:
                rs = load(f"runlevel_campaign_{tag}{sc}_{g.replace('+', '_')}_s*.json")
                if not rs:
                    continue
                for m in MODELS:
                    r = [rs[s]["results"][m] for s in sorted(rs)]
                    det = [np.asarray(q["pred_heldout"]) != benign for q in r]
                    assert all(len(d) == len(held) for d in det), (sc, runs_, g, len(det[0]), len(held))
                    chk = [abs(d.mean() - q["heldout"]["detected_as_malware"]) for d, q in zip(det, r)]
                    assert max(chk) < 1e-9
                    val[g, m] = np.array([d.mean() for d in det])
                    fam = [q["heldout"]["family_f1"] for q in r]
                    rec = [q["heldout"]["per_label"]["Mirai"]["own_family_recall"] for q in r]
                    rows.append({"scenario": sc, "runs_used": runs_, "source": SOURCES[g], "model": m, "seeds": len(rs),
                                 "withheld_runs": len(held), "withheld_mirai": int((held["label"] == "Mirai").sum()),
                                 "benign_in_training_period": int((train["label"] == "Benign").sum()),
                                 "same_period_detected": ms([q["in_campaign_malware_detect_rate"] for q in r])[0],
                                 "benign_kept": ms([q["in_campaign_benign_specificity"] for q in r])[0],
                                 "withheld_detected": ms(val[g, m])[0], "withheld_detected_sd": ms(val[g, m])[1],
                                 "withheld_mirai_named_mirai": ms(rec)[0], "withheld_family_f1": ms(fam)[0],
                                 "withheld_family_f1_sd": ms(fam)[1], "families_scored": "+".join(r[0]["heldout"]["families"]),
                                 "withheld_runs_that_ran": int(ran.sum()), "detected_of_those_that_ran": ms([d[ran].mean() for d in det])[0],
                                 "detected_of_those_that_stopped": ms([d[~ran].mean() for d in det])[0] if (~ran).any() else np.nan,
                                 "runs_with_new_profile": int(new.sum()),
                                 "detected_with_new_profile": ms([d[new].mean() for d in det])[0] if new.any() else np.nan})
            for b in ("sar", "pcap", "all"):
                if ("sys", "xgboost") not in val or (b, "xgboost") not in val:
                    continue
                p = {m: float(wilcoxon(val["sys", m] - val[b, m]).pvalue) if np.any(val["sys", m] != val[b, m]) else 1.0 for m in MODELS}
                for m, q in holm(p).items():                               # Holm over the four models, as in the paper
                    d = val["sys", m] - val[b, m]
                    tests.append({"scenario": sc, "runs_used": runs_, "comparison": f"system calls minus {SOURCES[b]}", "model": m,
                                  "difference": float(d.mean()), "seeds_higher": int((d > 0).sum()), "seeds": len(d), "p": p[m], "holm_p": q})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def main_result_check():
    """Paper's main run-level result against one run per profile and executed runs only (MIPSEL, 7 classes)."""
    rows = []
    for tag, root, what in (("", OLD, "all runs (paper)"), ("unique_", NEW, "one run per identical profile"),
                            ("executed_", NEW, f"runs with {MIN_CALLS} or more calls")):
        for g in ("sys", "sar", "pcap"):
            rs = load(f"runlevel_{tag}{g}_s*.json", root)
            if rs:
                for m in MODELS:
                    v = ms([rs[s]["results"][m]["f1_eval"] for s in sorted(rs)])
                    n = next(iter(rs.values()))["n_hashes"]
                    rows.append({"runs_used": what, "source": SOURCES[g], "model": m, "seeds": len(rs), "runs": sum(n.values()),
                                 "test_runs": n["test"], "f1_four_classes": v[0], "sd": v[1]})
    return pd.DataFrame(rows)


def arm_traffic(keys):
    """Do ARM programs that stopped early send traffic of their own? Flows per run, by class and execution."""
    f = pd.read_parquet(DS / "arm" / "Parquet Format" / "pcap.parquet", columns=["Hash"]).groupby("Hash").size()
    x = keys["arm"].assign(flows=f, executed=n_calls(keys["arm"]) >= MIN_CALLS, kind=lambda d: np.where(d["label"] == "Benign", "Benign", "Malware"))
    return x.groupby(["kind", "executed"])["flows"].agg(runs="size", median_flows="median").reset_index()


def recording_order(runs):
    """Were named and unnamed malware runs of one period recorded in mixed order? Switches of the label along time."""
    rows = []
    for a, months in (("mipsel", ("2025-06", "2025-09")), ("arm", ("2025-04", "2025-06"))):
        r = runs[a][(runs[a]["label"] != "Benign")].sort_values("start", kind="stable")
        for m in months:
            x = r[r["start"].dt.strftime("%Y-%m") == m]
            u = (x["label"] == "Unknown").to_numpy()
            rows.append({"architecture": a, "period": m, "named_runs": int((~u).sum()), "unnamed_runs": int(u.sum()),
                         "days_named": x["start"][~u].dt.date.nunique(), "days_unnamed": x["start"][u].dt.date.nunique(),
                         "days_in_common": len(set(x["start"][~u].dt.date) & set(x["start"][u].dt.date)),
                         "label_switches_in_time_order": int((u[1:] != u[:-1]).sum()),
                         "switches_expected_if_mixed_at_random": 2 * int(u.sum()) * int((~u).sum()) / len(u)})
    return pd.DataFrame(rows)


def september():
    rows, worst = [], {}
    for sc in SCENARIOS:
        new, old = load(f"campaign_{sc}_s*.json"), load(f"campaign_{sc}_s*.json", OLD)
        if not new:
            continue
        diff = {}
        for key in next(iter(new.values()))["results"]:
            model, feats = key.split("/")
            r = [new[s]["results"][key] for s in sorted(new)]
            for s in new:
                d = abs(new[s]["results"][key]["heldout"]["detected_as_malware"] - old[s]["results"][key]["heldout"]["detected_as_malware"])
                diff[key] = max(diff.get(key, 0.0), d)
            lab = r[0]["heldout"]["per_label"]
            named = [k for k in lab if k != "Unknown"]
            w = np.array([lab[k]["n"] for k in named])
            rows.append({"scenario": sc, "model": model, "features": feats, "seeds": len(r),
                         "same_period_named_detected": ms([q["in_campaign_malware_detect_rate"] for q in r])[0],
                         "same_period_unnamed_runs": r[0]["unnamed_train_campaign"]["n_hashes"],
                         "same_period_unnamed_detected": ms([q["unnamed_train_campaign"]["detected_as_malware"] for q in r])[0],
                         "same_period_unnamed_sd": ms([q["unnamed_train_campaign"]["detected_as_malware"] for q in r])[1],
                         "other_period_named_runs": int(w.sum()),
                         "other_period_named_detected": ms([np.average([q["heldout"]["per_label"][k]["detected_as_malware"] for k in named], weights=w) for q in r])[0],
                         "other_period_unnamed_runs": lab["Unknown"]["n"],
                         "other_period_unnamed_detected": ms([q["heldout"]["per_label"]["Unknown"]["detected_as_malware"] for q in r])[0],
                         "other_period_unnamed_sd": ms([q["heldout"]["per_label"]["Unknown"]["detected_as_malware"] for q in r])[1],
                         "benign_kept": ms([q["in_campaign_benign_specificity"] for q in r])[0]})
        worst[sc] = {"seeds": len(new), "largest_difference_to_published": max(diff.values()),
                     "where": max(diff, key=diff.get), "per_setting": diff}
    facts["rerun_against_published"] = worst
    return pd.DataFrame(rows)


def main():
    (NEW / "tables").mkdir(parents=True, exist_ok=True)
    runs, h, ex = hashes_and_execution()
    prof, keys = profiles(runs)
    t1, t1p = system_calls(keys)
    for name, t in (("1a_system_calls_other_period", t1), ("1b_system_calls_tests", t1p), ("1c_main_result_check", main_result_check()),
                    ("2_september_period_or_family", september()), ("2b_order_of_named_and_unnamed_runs", recording_order(runs)),
("3a_hashes_and_recordings", h),
                    ("3c_identical_system_call_profiles", prof), ("4_did_the_program_run", ex), ("4b_arm_traffic", arm_traffic(keys))):
        t.to_csv(NEW / "tables" / f"{name}.csv", index=False, float_format="%.8f")
        print(f"{name}: {len(t)} rows")
    (NEW / "facts.json").write_text(json.dumps(facts, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
