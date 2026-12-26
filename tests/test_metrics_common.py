import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics_common import EVAL_CLASSES, classification_metrics, f1_eval, per_class_f1  # noqa: E402

NAMES = ["Agent", "Benign", "DarkNexus", "Gafgyt", "Generic", "Mirai", "Rudedevil"]


def test_per_class_alignment_when_first_class_absent():
    # Reproduces the fusion test set: Agent (0) and Rudedevil (6) absent.
    y_true = np.array([1, 1, 2, 2, 3, 3, 4, 5, 5, 5])
    y_pred = np.array([1, 1, 2, 3, 3, 3, 4, 5, 5, 5])
    pc = per_class_f1(y_true, y_pred, NAMES)
    assert set(pc) == {"Benign", "DarkNexus", "Gafgyt", "Generic", "Mirai"}
    assert pc["Benign"] == 1.0 and pc["Mirai"] == 1.0 and pc["Generic"] == 1.0
    assert pc["DarkNexus"] == pytest.approx(2 / 3)


def test_prediction_of_absent_class_does_not_add_zero_term():
    y_true = np.array([1, 1, 2, 2, 3, 3, 5, 5])
    y_pred = np.array([1, 0, 2, 2, 3, 3, 5, 5])  # one Agent prediction, Agent not in test
    m = classification_metrics(y_true, y_pred, NAMES)
    assert m["macro_over_classes"] == ["Benign", "DarkNexus", "Gafgyt", "Mirai"]
    assert "Agent" not in m["per_class_f1"]
    assert m["f1_eval"] == pytest.approx(np.mean([m["per_class_f1"][c] for c in EVAL_CLASSES]))


def test_f1_eval_raises_when_evaluable_class_missing():
    with pytest.raises(ValueError):
        f1_eval({"Benign": 1.0, "DarkNexus": 1.0, "Gafgyt": 1.0})
