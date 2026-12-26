"""Study workflow: data sources -> one row per run -> split by run -> models -> validity tests -> fig_v3_workflow.pdf.

    venv312\\Scripts\\python.exe src/figures/plot_v3_workflow.py
"""
import sys
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, plt  # noqa: E402

PAPER = ROOT / "results" / "v3" / "paper"
BOXES = [  # (title, lines, fill colour)
    ("Dataset", ["CIC-YNU-IoTMal2026", "network flows (PCAP)", "host counters (SAR)", "system calls (strace)"], "#E8F1FA"),
    ("One row per run", ["flows: mean", "SAR: mean", "system calls:", "share of each call"], "#EAF5EA"),
    ("Split by run", ["train / val / test", "70 / 10 / 20 %", "no run in two sets", "10 seeds"], "#FFF4E0"),
    ("Models", ["XGBoost, RF,", "LightGBM, MLP", "CAOS-IDS (test case)"], "#F3EAF7"),
    ("Validity tests", ["one-day family task", "withheld campaign", "campaign probe", "unseen architecture", "or family"], "#FDEBE7"),
]
NOTE = "Evaluation choices varied one at a time: oversampling, feature filter, flow- vs run-level scoring"

fig, ax = plt.subplots(figsize=(7.16, 1.95))
ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
w, gap, y0, h = 16.9, 3.6, 7.0, 21.5
for i, (title, lines, col) in enumerate(BOXES):
    x = 0.8 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=col, ec="0.35", lw=0.8))
    ax.text(x + w / 2, y0 + h - 2.6, title, ha="center", va="center", fontsize=7.2, weight="bold")
    for j, line in enumerate(lines):
        ax.text(x + w / 2, y0 + h - 7.0 - j * 3.3, line, ha="center", va="center", fontsize=6.1)
    if i:
        ax.add_patch(FancyArrowPatch((x - gap + 0.35, y0 + h / 2), (x - 0.35, y0 + h / 2), arrowstyle="-|>",
                                     mutation_scale=9, lw=0.9, color="0.3"))
ax.text(50, 2.6, NOTE, ha="center", va="center", fontsize=6.8, style="italic", color="0.25")
out = PAPER / "figures" / "fig_v3_workflow.pdf"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=200)
print(out)
