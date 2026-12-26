"""Runs make_v2's table builders on the real results/v2 (writing to a temp dir) and sanity-checks them."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "figures"))
import make_v2 as mv  # noqa: E402

pytestmark = pytest.mark.skipif(not mv.MET.exists(), reason="results/v2 not present")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("paper")
    mv.OUT, mv.TAB, mv.FIG = out, out / "tables", out / "figures"
    tables, numbers = mv.build_tables()
    return tables, numbers, out


def _finite(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            _finite(v, f"{path}.{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            _finite(v, f"{path}[{i}]")
    elif isinstance(x, float):
        assert math.isfinite(x), path


def test_every_table_nonempty(built):
    tables, _, out = built
    assert {"baseline", "fusion", "controlled", "hefs_ablation", "hefs_ablation_smote", "cross_arch", "stats_ci",
            "modality", "hefs_composition"} <= set(tables)
    for name, rows in tables.items():
        assert rows, name
        assert (out / "tables" / f"{name}.tex").stat().st_size > 0 and (out / "tables" / f"{name}.csv").stat().st_size > 0


def test_numbers_finite_and_flagged(built):
    _, numbers, _ = built
    assert numbers
    _finite(numbers)
    for k in ("cross_arch", "scaler_ablation", "learning_curves"):
        assert k in numbers["flags"]
    assert numbers["best_fusion_f1eval_n"] == numbers["n_seeds"]


def test_f1_eval_in_range(built):
    for r in built[0]["fusion"]:
        assert 0.0 <= r[2].m <= 1.0 and r[2].n == built[1]["n_seeds"]
