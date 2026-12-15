#!/usr/bin/env python3
"""Generate Figure 7 (network-based vs network-free throughput under molecule scaling)
matching Figures 4 (f3_speed_size.pdf) and 6 (f6_sbml_speed.pdf)."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Data from Table tab:nfsim (tools_bench.py, commit c5719a9, Ryzen 7 9700X + RTX 5070 Ti)
# Single-thread million events/s = 1 / (us per event)
rows = [
    # (label, nf_1t, bng_1t, eng_1t, nf_16t, gpu_rule)
    ("FcεRI-γ ×1\n(6,828 mol)",      1/5.78, 1/2.66, 1/0.072, 1.72, 1298.2),
    ("FcεRI-γ ×10\n(68,280 mol)",    1/4.93, 1/2.11, 1/0.058, 1.27,  835.1),
    ("FcεRI-γ ×100\n(682,800 mol)",  1/8.49, 1/2.94, 1/0.053, 0.95,  417.6),
    ("EGFR ×0.01\n(18,120 mol)",     1/1.23, 1/0.42, 1/0.043, 4.94, 1622.6),
    ("EGFR ×1\n(1,812,000 mol)",     1/9.77, 1/0.76, 1/0.066, 0.62,  468.6),
    ("BCR ×0.1\n(180,000 mol)",      1/5.66, 1/2.54, 1/0.050, 1.51, 1799.2),
]

# Single-line compact labels matching Figure 4 & Figure 6
labels_y = [
    "FcεRI-γ ×1 (6.8k mol)",
    "FcεRI-γ ×10 (68k mol)",
    "FcεRI-γ ×100 (683k mol)",
    "EGFR ×0.01 (18k mol)",
    "EGFR ×1 (1.8M mol)",
    "BCR ×0.1 (180k mol)",
]

BG = "#fcfcfb"
INK = "#52514e"
BAR = "#e4e3df"
C_GPU = "#2a78d6"    # ezgillespz rule-level GPU (blue circle)
C_CPU = "#1baf7a"    # ezgillespz faster kernel 1 CPU thread (teal-green triangle)
C_NF  = "#eb6834"    # NFsim (orange square: filled=16 proc, hollow=1 proc)
C_BNG = "#eda100"    # bngsim 1 proc (gold diamond)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.9,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
})

fig, ax = plt.subplots(figsize=(8.5, 4.25), facecolor=BG)
ax.set_facecolor(BG)

# Slight extra vertical separation between the 3 model groups (FceRI, EGFR, BCR)
y_pos = np.array([5.6, 4.6, 3.6, 2.2, 1.2, 0.0])

# Horizontal range bars
for y, (_, nf1, bng1, eng1, nf16, gpu) in zip(y_pos, rows):
    vals = [nf1, bng1, eng1, nf16, gpu]
    ax.hlines(y, min(vals), max(vals), color=BAR, linewidth=5.5, zorder=1)

# Subtle dashed group separators between FceRI / EGFR / BCR
for sep_y in [2.9, 0.6]:
    ax.axhline(sep_y, color="#dad9d4", linestyle="--", linewidth=0.8, zorder=0)

ax.set_xscale("log")
ax.set_xlim(0.05, 4.0e3)
ax.xaxis.grid(True, which="major", color=BAR, linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

ms = 8.5
for idx, (y, (_, nf1, bng1, eng1, nf16, gpu)) in enumerate(zip(y_pos, rows)):
    ax.plot(nf1, y, marker="s", markersize=ms - 0.6, markerfacecolor=BG,
            markeredgecolor=C_NF, markeredgewidth=1.8, linestyle="none", zorder=4,
            label="NFsim, 1 process" if idx == 0 else None)
    ax.plot(bng1, y, marker="D", markersize=ms - 0.7, color=C_BNG,
            linestyle="none", zorder=4,
            label="bngsim, 1 process" if idx == 0 else None)
    ax.plot(nf16, y, marker="s", markersize=ms - 0.5, color=C_NF,
            linestyle="none", zorder=5,
            label="NFsim, 16 processes*" if idx == 0 else None)
    ax.plot(eng1, y, marker="^", markersize=ms + 0.3, color=C_CPU,
            linestyle="none", zorder=6,
            label="ezgillespz, 1 CPU thread" if idx == 0 else None)
    ax.plot(gpu, y, marker="o", markersize=ms, color=C_GPU,
            linestyle="none", zorder=6,
            label="ezgillespz rule-level, GPU (RTX 5070 Ti)" if idx == 0 else None)

ax.set_yticks(y_pos)
ax.set_yticklabels(labels_y, fontsize=9.8)
ax.set_ylim(-0.65, 6.25)

ax.set_xlabel("million events per second, evolved ensembles (log scale)", fontsize=10.5, labelpad=6, color="#111111")
ax.set_ylabel("model & scale (molecules)", fontsize=10.5, labelpad=8, color="#111111")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", which="major", length=4, color=INK)
ax.tick_params(axis="x", which="minor", length=2.2, color=INK)

handles, labels = ax.get_legend_handles_labels()
order_names = [
    "ezgillespz rule-level, GPU (RTX 5070 Ti)",
    "ezgillespz, 1 CPU thread",
    "NFsim, 16 processes*",
    "bngsim, 1 process",
    "NFsim, 1 process",
]
by_label = dict(zip(labels, handles))
ordered_h = [by_label[n] for n in order_names]
ax.legend(
    ordered_h, order_names,
    loc="lower center", bbox_to_anchor=(0.45, 1.02),
    ncol=3, frameon=False, fontsize=8.8, handletextpad=0.4, columnspacing=1.0,
    labelcolor="#111111",
)

fig.tight_layout(rect=[0, 0, 1, 0.96])
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "f7_nfsim_scaling.pdf")
fig.savefig(out_path, facecolor=BG)
print("Wrote", out_path)
