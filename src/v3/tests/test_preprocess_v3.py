"""Leakage guarantees of src/v3/preprocess_v3.build: run with
venv312/Scripts/python -m pytest src/v3/tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess_v3 import build, cross_split_duplicates  # noqa: E402

CFG = {"data": {"drop_labels": [], "test_size": 0.2, "val_size": 0.1},
       "preprocessing": {"correlation_threshold": 0.95}}


def _tables(seed=0, n_hash=60, rows=20):
    rng = np.random.default_rng(seed)
    hashes = np.repeat([f"h{i}" for i in range(n_hash)], rows)
    labels = np.repeat(["A", "B", "C"] * (n_hash // 3), rows)
    pcap = pd.DataFrame({"f1": rng.normal(size=len(hashes)), "f2": rng.normal(size=len(hashes)),
                         "const": 1.0, "Hash": hashes, "_label": labels})
    pcap["f2_dup"] = pcap["f2"] * 2.0                    # correlated with f2 -> one is dropped
    pcap.loc[::7, "f1"] = np.nan                          # imputed with TRAIN medians
    pcap = pcap[["f1", "f2", "f2_dup", "const", "Hash", "_label"]]
    sh = np.repeat([f"h{i}" for i in range(n_hash)], 3)                  # raw SAR: 3 rows per hash
    sar = pd.DataFrame({"sar_x": rng.normal(size=len(sh)), "sar_const": 5.0, "Hash": sh})
    hmeta = pd.DataFrame({"Hash": [f"h{i}" for i in range(n_hash)], "label": labels[::rows]})
    return pcap, sar, hmeta


def test_test_rows_do_not_change_fitted_cleaning():
    pcap, sar, hmeta = _tables()
    a = build(CFG, seed=1, tables=(pcap, sar, hmeta))
    test_h = set(a["hash_test"])
    p2 = pcap.copy()
    m = p2["Hash"].isin(test_h)
    p2.loc[m, "const"] = np.random.default_rng(9).normal(size=m.sum())   # would survive zero-variance if fitted on all rows
    p2.loc[m, "f2_dup"] = np.random.default_rng(8).normal(size=m.sum())  # would break the correlation if fitted on all rows
    p2.loc[m, "f1"] = 1e6                                                 # would move a global median
    s2 = sar.copy()
    ms = s2["Hash"].isin(test_h)
    s2.loc[ms, "sar_const"] = np.random.default_rng(7).normal(size=ms.sum())
    b = build(CFG, seed=1, tables=(p2, s2, hmeta))
    assert a["feature_names"] == b["feature_names"]
    assert "const" not in a["feature_names"] and "sar_const" not in a["feature_names"]
    for k in ("pcap", "sar"):
        assert a["cleaners"][k]["medians"].equals(b["cleaners"][k]["medians"])
    np.testing.assert_array_equal(a["X_train"], b["X_train"])


def test_hash_ids_align_and_are_disjoint():
    pcap, sar, hmeta = _tables()
    d = build(CFG, seed=3, tables=(pcap, sar, hmeta))
    for k in ("train", "val", "test"):
        assert len(d[f"hash_{k}"]) == len(d[f"y_{k}"]) == len(d[f"X_{k}"])
    assert not (set(d["hash_train"]) & set(d["hash_test"]) or set(d["hash_train"]) & set(d["hash_val"])
                or set(d["hash_val"]) & set(d["hash_test"]))
    lab = dict(zip(pcap["Hash"], pcap["_label"]))                        # each row keeps its own hash's label
    assert all(d["class_names"][y] == lab[h] for y, h in zip(d["y_test"], d["hash_test"]))


def test_cross_split_duplicates():
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert cross_split_duplicates(a, np.array([[3.0, 4.0], [5.0, 6.0], [1.0, 2.0]])) == 2
