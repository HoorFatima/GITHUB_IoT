"""Withheld-campaign scoring: detection counts any malware class, recall only the run's own family."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp_campaign import unseen_rates  # noqa: E402


def test_unseen_rates():
    names = ["Benign", "Gafgyt", "Mirai"]
    r = unseen_rates([2, 1, 0, 0, 2], ["Mirai", "Mirai", "Mirai", "Unknown", "Unknown"], names)
    assert r["n_hashes"] == 5 and r["detected_as_malware"] == 3 / 5
    assert r["per_label"]["Mirai"] == {"n": 3, "detected_as_malware": 2 / 3, "own_family_recall": 1 / 3}
    assert r["per_label"]["Unknown"] == {"n": 2, "detected_as_malware": 0.5, "own_family_recall": None}
    assert r["pred_counts"] == {"Benign": 2, "Gafgyt": 1, "Mirai": 2}
