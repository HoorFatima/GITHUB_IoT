import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stats_v3 import f1_from_confusion, holm, per_hash_counts  # noqa: E402


def test_confusion_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    yt, yp = rng.integers(0, 5, 2000), rng.integers(0, 5, 2000)
    h = rng.integers(0, 90, 2000).astype(str)
    cm = per_hash_counts(yt, yp, h, 5).sum(0)
    for labels in ([0, 1, 2, 3, 4], [1, 3]):
        assert np.isclose(f1_from_confusion(cm, labels), f1_score(yt, yp, labels=labels, average="macro"))


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)
