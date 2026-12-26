import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocessing import hash_group_split, assert_hash_disjoint, smote_exclusions  # noqa: E402


def _data(n_hash=300):
    rng = np.random.RandomState(0)
    cls = np.where(np.arange(n_hash) < 2, 4, rng.randint(0, 4, n_hash))   # class 4 has 2 hashes -> singleton
    reps = rng.randint(1, 6, n_hash)
    return np.repeat([f"h{i}" for i in range(n_hash)], reps), np.repeat(cls, reps)


def test_split_is_disjoint_complete_and_seed_driven():
    h, y = _data()
    a = hash_group_split(h, y, 0.2, 0.1, seed=1)
    b = hash_group_split(h, y, 0.2, 0.1, seed=1)
    c = hash_group_split(h, y, 0.2, 0.1, seed=2)
    assert set(a["h_test"]) == set(b["h_test"])          # deterministic per seed
    assert set(a["h_test"]) != set(c["h_test"])          # real variation across seeds
    assert len(a["h_train"]) + len(a["h_val"]) + len(a["h_test"]) == len(set(h))
    assert a["singleton_classes"] == {4} and set(a["h_singleton"]) <= set(a["h_train"])


def test_assert_catches_leakage():
    with pytest.raises(AssertionError):
        assert_hash_disjoint(["a", "b"], ["c"], ["b"])


def test_smote_modes():
    assert smote_exclusions("none", {3}) is None
    assert smote_exclusions("full", {3}) == set()
    assert smote_exclusions("smart", {3}) == {3}
