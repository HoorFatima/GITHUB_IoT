"""Capture campaigns per architecture and the runs each validity test uses (capture_days.csv from make_v3.py) -> fig_v3_timeline.pdf.

    venv312\\Scripts\\python.exe src/figures/plot_v3_timeline.py
"""
import sys
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, plt  # noqa: E402

PAPER = ROOT / "results" / "v3" / "paper"
d = pd.read_csv(PAPER / "capture_days.csv", parse_dates=["day"])
d["month"] = d["day"].dt.to_period("M")
ARCH = ["MIPSEL", "ARM", "MIPS", "x86"]
STYLE = {"malware": ("#D55E00", "o", "Malware runs"), "benign": ("#0072B2", "s", "Benign runs")}

fig, ax = plt.subplots(figsize=(7.16, 2.75))
pos = {}
for (arch, kind, month), g in d.groupby(["arch", "kind", "month"]):
    x, n, y = g["day"].min() + (g["day"].max() - g["day"].min()) / 2, int(g["runs"].sum()), -ARCH.index(arch)
    col, mk, lab = STYLE[kind]
    ax.plot(x, y, mk, color=col, ms=8, label=lab if lab not in ax.get_legend_handles_labels()[1] else None)
    ax.annotate(f"{n:,}", (x, y), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7.5)
    pos[arch, kind, str(month)] = x
ARROWS = [("MIPSEL", "2025-06", "2025-09", 0.10, "withheld: September"), ("ARM", "2025-04", "2025-06", 0.10, "withheld, one at a time")]
for arch, a, b, dy, text in ARROWS:
    y = -ARCH.index(arch) + dy
    xa, xb = pos[arch, "malware", a], pos[arch, "malware", b]
    gap = pd.Timedelta(days=4)
    ax.annotate("", (xb - gap, y + 0.1), (xa + gap, y + 0.1), arrowprops=dict(arrowstyle="<->" if arch == "ARM" else "->", lw=0.9, color="0.35"))
    ax.text(xa + (xb - xa) / 2, y + 0.16, text, ha="center", va="bottom", fontsize=7, color="0.25")
ax.annotate("one-day family task\n(29 June)", (pos["MIPSEL", "malware", "2025-06"], 0.07), xytext=(-30, 9), textcoords="offset points", ha="right", va="center",
            fontsize=7, color="0.25", arrowprops=dict(arrowstyle="-", lw=0.7, color="0.5"))
ax.axvspan(pd.Timestamp("2025-12-20"), pd.Timestamp("2026-01-28"), color="#0072B2", alpha=0.07, lw=0)
ax.set_yticks([-i for i in range(len(ARCH))], ARCH, fontsize=8.5)
ax.set_ylim(-3.5, 0.65)
ax.set_xlim(pd.Timestamp("2025-04-08"), pd.Timestamp("2026-01-28"))
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.tick_params(axis="x", labelsize=7.5)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
out = PAPER / "figures" / "fig_v3_timeline.pdf"
out.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=200)
print(out)
