"""Detection of malware from a capture campaign withheld from training (campaign_*_s*.json) -> fig_v3_campaign.pdf.

    venv312\\Scripts\\python.exe src/figures/plot_v3_campaign.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODEL_LABELS, ROOT, plt  # noqa: E402

OUT = ROOT / "results" / "v3" / "paper" / "figures" / "fig_v3_campaign.pdf"
SCEN = [("mipsel_jun_to_sep", "MIPSEL, June to September"), ("arm_apr_to_jun", "ARM, April to June"),
        ("arm_jun_to_apr", "ARM, June to April")]
FEATS = [("pcap", "PCAP\nonly"), ("behaviour", "PCAP +\nbehaviour"), ("no_hoststate", "No host\nstate"), ("full", "All")]
STYLE = {"xgboost": ("#0072B2", "o"), "lgbm": ("#E69F00", "s"), "rf": ("#009E73", "^"), "mlp": ("#CC79A7", "D")}

fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7), sharey=True)
for ax, (sc, title) in zip(axes, SCEN):
    rs = [json.loads(p.read_text()) for p in sorted((ROOT / "results/v3/metrics").glob(f"campaign_{sc}_s*.json"))]
    assert len(rs) == 10, (sc, len(rs))
    for i, (m, (col, mk)) in enumerate(STYLE.items()):
        x, mean, sd = [], [], []
        for j, (f, _) in enumerate(FEATS):
            if f"{m}/{f}" in rs[0]["results"]:
                v = [r["results"][f"{m}/{f}"]["heldout"]["detected_as_malware"] for r in rs]
                x.append(j + (i - 1.5) * 0.16); mean.append(np.mean(v)); sd.append(np.std(v, ddof=1))
        ax.errorbar(x, mean, yerr=sd, fmt=mk, color=col, ms=4.5, lw=1, capsize=2, label=MODEL_LABELS[m])
    ax.set_title(title, fontsize=8.5)
    ax.set_xticks(range(len(FEATS)), [l for _, l in FEATS], fontsize=7)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.04)
axes[0].set_ylabel("Unseen malware runs\nlabelled malware", fontsize=8)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.07))
fig.tight_layout(w_pad=0.8)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.with_suffix(".png"), dpi=200)
print(OUT)
