"""
v3 entry point for src/train.py (frozen v2 code, imported unchanged):
  * seeds 42..51 (train.SEEDS is read by multi_run at call time);
  * adds "caos": the CAOS-IDS dual-branch encoder (src/caos/model.py) as a 15th model, closed-set,
    cross-entropy only (single architecture, so no GRL / prototype loss). Its PCAP and SAR branches
    receive the HEFS-selected PCAP and SAR columns respectively.

Same CLI as src/train.py, e.g.
  python src/v3/train_v3.py --experiment fusion_smart --models caos --n_runs 10 \
      --data-dir-template data/v3/fusion_smart_s{seed} --results-root results/v3 --no-save-model
  --force-cpu   run every model on the CPU (timing benchmark on one device)
"""
import os
import sys
from pathlib import Path

FORCE_CPU = "--force-cpu" in sys.argv          # hardware-consistent timing: hide the GPU before torch loads
if FORCE_CPU:
    sys.argv.remove("--force-cpu")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
import torch.nn as nn

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
import train  # noqa: E402
from caos.model import CAOSEncoder  # noqa: E402

SEEDS = list(range(42, 52))
_selected = {"names": None}


class CAOSClosedSet(nn.Module):
    def __init__(self, names: list, n_classes: int):
        super().__init__()
        p = [i for i, n in enumerate(names) if not n.startswith("sar_")]
        s = [i for i, n in enumerate(names) if n.startswith("sar_")]
        self.register_buffer("p", torch.tensor(p, dtype=torch.long))
        self.register_buffer("s", torch.tensor(s, dtype=torch.long))
        self.enc = CAOSEncoder(max(len(p), 1), max(len(s), 1))
        self.head = nn.Linear(128, n_classes)

    def _take(self, x, idx):  # an empty branch gets a constant zero input
        return x[:, idx] if idx.numel() else x.new_zeros(len(x), 1)

    def forward(self, x):
        return self.head(self.enc(self._take(x, self.p), self._take(x, self.s)))


def _apply_hefs(*a, **k):
    out = _orig_apply_hefs(*a, **k)
    _selected["names"] = list(out[3])
    return out


def _get_deep_model(name, input_dim, n_classes):
    if name == "caos":
        assert _selected["names"] is not None and len(_selected["names"]) == input_dim
        return CAOSClosedSet(_selected["names"], n_classes)
    return _orig_get_deep_model(name, input_dim, n_classes)


_orig_apply_hefs, _orig_get_deep_model = train.apply_hefs, train.get_deep_model
train.apply_hefs, train.get_deep_model = _apply_hefs, _get_deep_model
if FORCE_CPU:
    assert not torch.cuda.is_available()
    _orig_cls = train.get_classical_model

    def _cls(name, seed=42):
        m = _orig_cls(name, seed=seed)
        if name == "xgboost":
            m.set_params(device="cpu")
        return m
    train.get_classical_model = _cls

    def _zero_tiny(opt, *_):
        # Weight decay drives unused weights to denormals (<1e-38), which slow CPU maths ~50x. set_flush_denormal
        # does not reach oneDNN's worker threads (torch 2.3.1, Windows), so zero them after each step instead.
        with torch.no_grad():
            for g in opt.param_groups:
                for q in g["params"]:
                    for t in (q, *(v for v in opt.state[q].values() if torch.is_tensor(v) and v.shape == q.shape)):
                        t.masked_fill_(t.abs() < 1e-30, 0.0)
    from torch.optim.optimizer import register_optimizer_step_post_hook
    register_optimizer_step_post_hook(_zero_tiny)
train.SEEDS = SEEDS
train.DEEP_NAMES.append("caos")
train.ALL_MODEL_NAMES.append("caos")

if __name__ == "__main__":
    train.main()
