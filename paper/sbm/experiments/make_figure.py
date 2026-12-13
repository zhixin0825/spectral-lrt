"""Plot the stored graph-level risk summaries without rerunning the simulations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd

root = Path(__file__).resolve().parent.parent
df = pd.read_csv(root / "experiments/production/summary.csv")
out = root / "figures"
out.mkdir(exist_ok=True)
styles = [
    ("two_blocks", r"$K=2,\ np=4\log n$", "#2566a6", "o"),
    ("three_blocks_log6", r"$K=3,\ np=6\log n$", "#ae5012", "s"),
    ("sublog_two_blocks", r"$K=2,\ np=6\sqrt{\log n}$", "#007965", "^"),
]
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                     "font.size": 10, "pdf.fonttype": 42, "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(7.1, 3.6))
for model, label, color, marker in styles:
    rows = df.loc[df.model.eq(model)].sort_values("n")
    y = rows.risk_ratio
    ax.errorbar(rows.n, y, yerr=[y - rows.ratio_ci_lower, rows.ratio_ci_upper - y],
                color=color, elinewidth=1, capsize=3, lw=1.35, marker=marker,
                ms=5, markeredgewidth=1.1, markerfacecolor="white", label=label)
ax.set_xscale("log", base=2)
ax.set_xticks(sorted(df.n.unique()))
ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
ax.set_ylim(.86, 3.61)
ax.set_yticks([1, 1.5, 2, 2.5, 3, 3.5])
ax.set_ylabel("Mean misclassification / oracle risk")
ax.set_xlabel(r"Number of vertices $n$")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#d3d9dd", lw=.5)
ax.set_axisbelow(True)
ax.axhline(1, color="#515e69", linestyle=(0, (5, 3)), linewidth=1.1)
ax.text(.98, 1.07, "Oracle", color="#384451", fontsize=9,
        transform=ax.get_yaxis_transform(), ha="right", va="bottom")
ax.legend(loc="center", bbox_to_anchor=(.5, .228), ncol=3, frameon=False,
          handlelength=1.9, columnspacing=1.65, fontsize=10)
fig.tight_layout(pad=.5)
fig.savefig(out / "risk_ratios.pdf", bbox_inches="tight", pad_inches=.04,
            metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)
