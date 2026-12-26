"""
After caos_v3: cluster-aware open-set evaluation (bootstrap CIs, design effect, threshold drift, LOFO calibration)
and the CAOS LaTeX tables, on results/caos_v3 instead of results/caos (frozen code, paths redirected).

    python src/v3/caos_v3_post.py [--n-boot 1000]
    python src/v3/caos_v3_post.py --tables-only      (reuse the existing cluster_eval CSVs; seconds, not minutes)
Writes results/caos_v3/cluster_eval/*.csv and results/caos_v3/tables/*.tex
"""
import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from caos import run_cluster_eval as rce  # noqa: E402
from caos import tables  # noqa: E402

OUT = Path("results/caos_v3")

if __name__ == "__main__":
    if "--tables-only" not in sys.argv:
        rce.PRED_ROOT, rce.OUT_ROOT = OUT / "predictions", OUT / "cluster_eval"
        rce.OUT_ROOT.mkdir(parents=True, exist_ok=True)
        rce.main()
    sys.argv = [sys.argv[0], "--results-dir", str(OUT), "--out-dir", str(OUT / "tables")]
    # The frozen tables.py uses the population SD and says "five seeds"; the paper reports ddof=1 over ten seeds.
    np.std = partial(np.std, ddof=1)
    tables.main()
    for f in (OUT / "tables").glob("*.tex"):
        f.write_text(f.read_text(encoding="utf-8").replace("five seeds", "ten seeds"), encoding="utf-8")
