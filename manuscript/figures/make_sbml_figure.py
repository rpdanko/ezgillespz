#!/usr/bin/env python3
"""Generate Figure 6 (SBML whole-machine throughput vs network size) matching Figure 4 style."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Exact values from SI Table si:tab:sbml (results_biomodels_compare_desktop*.txt, commit cf4d240)
models = [
    ("Toggle switch (4)",         604.5, 39830.0, 80.88, 222.6,  12.63, True),
    ("MAPK oscillator (10)",      242.5,   966.9, 84.12,  95.69, 11.57, False),
    ("Repressilator (12)",        461.5, 22390.0, 118.8,  84.80,  9.177, False),
    ("Circadian oscillator (16)", 414.8, 29510.0, 156.1,  93.57, 11.43, False),
    ("MAPK switch (27)",          312.4, 20770.0, 121.0,  63.11, 10.03, False),
    ("EGFR to MAPK (216)",        134.0,  3495.0, 132.8,  48.19,  3.689, False),
    ("ErbB signalling (1,327)",   131.3,   626.6, 32.04,  2.929,  0.7395, False),
]

# Palette matched directly to f3_speed_size.pdf (Figure 4)
BG = "#fcfcfb"
INK = "#52514e"
BAR = "#e4e3df"
C_GPU = "#2a78d6"    # ezgillespz GPU (blue circle)
C_CPU = "#1baf7a"    # ezgillespz CPU (teal-green triangle)
C_JMP = "#eb6834"    # JumpProcesses (orange square)
C_COP = "#eda100"    # COPASI (gold diamond)
C_LRR = "#7e57c2"    # libRoadRunner (purple inverted triangle)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.9,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
})

fig, ax = plt.subplots(figsize=(8.5, 4.35), facecolor=BG)
ax.set_facecolor(BG)

y_pos = np.arange(len(models))[::-1]  # smallest at top, largest at bottom (matches Figure 4)

# Horizontal range bars first
for y, (name, cpu, gpu, jmp, cop, lrr, is_fast) in zip(y_pos, models):
    vals = [cpu, gpu, jmp, cop, lrr]
    ax.hlines(y, min(vals), max(vals), color=BAR, linewidth=5.5, zorder=1)

# Subtle vertical log gridlines
ax.set_xscale("log")
ax.set_xlim(0.4, 1.0e5)
ax.xaxis.grid(True, which="major", color=BAR, linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

# Plot series (zorder tuned so overlapping markers on Schoeberl CPU=134.0 vs JumpProcesses=132.8 stay both visible)
ms = 8.5
# Slight vertical nudge ONLY on Schoeberl where CPU (134.0) and JumpProcesses (132.8) are within 1%
for idx, (y, (name, cpu, gpu, jmp, cop, lrr, is_fast)) in enumerate(zip(y_pos, models)):
    lbl_gpu = "ezgillespz, GPU (RTX 5070 Ti)" if idx == 1 else None
    lbl_cpu = "ezgillespz, 16 CPU threads" if idx == 0 else None
    lbl_jmp = "JumpProcesses, 16 threads" if idx == 0 else None
    lbl_cop = "COPASI, 16 processes" if idx == 0 else None
    lbl_lrr = "libRoadRunner, 16 processes" if idx == 0 else None

    ax.plot(lrr, y, marker="v", markersize=ms, color=C_LRR, linestyle="none", zorder=3, label=lbl_lrr)
    ax.plot(cop, y, marker="D", markersize=ms - 0.8, color=C_COP, linestyle="none", zorder=4, label=lbl_cop)

    # On Schoeberl (idx==5), CPU=134.0 and JumpProcesses=132.8 virtually coincide; keep triangle slightly above square
    if idx == 5:
        ax.plot(jmp, y - 0.08, marker="s", markersize=ms - 0.6, color=C_JMP, linestyle="none", zorder=4, label=lbl_jmp)
        ax.plot(cpu, y + 0.08, marker="^", markersize=ms + 0.2, color=C_CPU, linestyle="none", zorder=5, label=lbl_cpu)
    else:
        ax.plot(jmp, y, marker="s", markersize=ms - 0.6, color=C_JMP, linestyle="none", zorder=4, label=lbl_jmp)
        ax.plot(cpu, y, marker="^", markersize=ms + 0.2, color=C_CPU, linestyle="none", zorder=5, label=lbl_cpu)

    if is_fast:
        # Hollow blue circle + asterisk for 0.02 s toggle-switch GPU timing
        ax.plot(gpu, y, marker="o", markersize=ms, markerfacecolor=BG, markeredgecolor=C_GPU,
                markeredgewidth=2.0, linestyle="none", zorder=6)
        ax.text(gpu * 1.28, y + 0.02, "*", color=C_GPU, fontsize=12, fontweight="bold",
                va="center", ha="left", zorder=7)
    else:
        ax.plot(gpu, y, marker="o", markersize=ms, color=C_GPU, linestyle="none", zorder=6, label=lbl_gpu)

ax.set_yticks(y_pos)
ax.set_yticklabels([m[0] for m in models], fontsize=9.8)
ax.set_ylim(-0.55, len(models) - 0.45)

ax.set_xlabel("million events per second (log scale)", fontsize=10.5, labelpad=6, color="#111111")
ax.set_ylabel("SBML model (reactions)", fontsize=10.5, labelpad=8, color="#111111")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", which="major", length=4, color=INK)
ax.tick_params(axis="x", which="minor", length=2.2, color=INK)

# Ordered legend above plot matching Figure 4's clean frameless style
handles, labels = ax.get_legend_handles_labels()
order_names = [
    "ezgillespz, GPU (RTX 5070 Ti)",
    "ezgillespz, 16 CPU threads",
    "JumpProcesses, 16 threads",
    "COPASI, 16 processes",
    "libRoadRunner, 16 processes",
]
by_label = dict(zip(labels, handles))
ordered_h = [by_label[n] for n in order_names]
ax.legend(
    ordered_h, order_names,
    loc="lower center", bbox_to_anchor=(0.44, 1.02),
    ncol=3, frameon=False, fontsize=8.9, handletextpad=0.4, columnspacing=1.0,
    labelcolor="#111111",
)

fig.tight_layout(rect=[0, 0, 1, 0.96])
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "f6_sbml_speed.pdf")
fig.savefig(out_path, facecolor=BG)
print("Wrote", out_path)
