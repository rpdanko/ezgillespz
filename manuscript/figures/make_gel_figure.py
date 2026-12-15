#!/usr/bin/env python3
"""Generate Figure 9 (graph store vs NFsim scaling below and above the gel point)
matching Figures 4, 6, and 7 in style and palette."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Exact data from Table tab:gel (results_h2h_nfsim.txt, Ryzen 7 9700X + RTX 5070 Ti)
# (model, mol, largest, nf_1, gs_1, r_1, nf_16, gs_16, gs_gpu, r_gpu)
data = [
    ("TLBR, sol", 50, 10, 0.667, 0.994, 1.49, 4.75, 8.68, 70.4, 14.8),
    ("TLBR, sol", 100, 12, 0.660, 0.995, 1.51, 4.92, 9.55, 60.1, 12.2),
    ("TLBR, sol", 200, 15, 0.638, 0.987, 1.55, 4.71, 9.53, 54.5, 11.6),
    ("TLBR, sol", 400, 18, 0.628, 0.987, 1.57, 4.66, 9.03, 51.2, 11.0),
    ("TLBR, sol", 750, 20, 0.575, 0.966, 1.68, 4.30, 9.10, 49.3, 11.5),
    ("TLBR, sol", 3000, 28, 0.518, 0.979, 1.89, 2.46, 8.59, 42.3, 17.2),
    ("TLBR, gel", 50, 41, 0.823, 0.751, 0.91, 6.12, 7.04, 53.9, 8.8),
    ("TLBR, gel", 100, 81, 0.627, 0.696, 1.11, 4.73, 6.61, 40.7, 8.6),
    ("TLBR, gel", 200, 157, 0.464, 0.628, 1.35, 3.71, 4.93, 30.4, 8.2),
    ("TLBR, gel", 400, 308, 0.313, 0.544, 1.74, 2.48, 5.22, 24.5, 9.9),
    ("TLBR, gel", 750, 575, 0.193, 0.477, 2.47, 1.61, 4.52, 20.6, 12.8),
    ("TLBR, gel", 3000, 2284, 0.057, 0.313, 5.49, 0.400, 2.89, 13.1, 32.6),
    ("ft_tlbr, x1", 80, 22, 0.571, 0.883, 1.55, 4.30, 8.51, 59.0, 13.7),
    ("ft_tlbr, x10", 80, 65, 0.665, 0.714, 1.07, 5.16, 6.80, 45.2, 8.8),
    ("ft_tlbr, x1", 800, 55, 0.485, 0.852, 1.76, 3.44, 8.14, 43.7, 12.7),
    ("ft_tlbr, x10", 800, 623, 0.183, 0.457, 2.50, 1.47, 4.41, 20.6, 14.0),
    ("ft_tlbr, x1", 8000, 111, 0.381, 0.824, 2.16, 1.46, 6.24, 23.5, 16.1),
    ("ft_tlbr, x10", 8000, 6350, 0.017, 0.230, 13.5, 0.130, 2.08, 6.24, 48.0),
    ("ss_tlbr_rings", 200, 165, 0.477, 0.651, 1.36, 3.80, 5.91, 29.4, 7.7),
    ("combo_symmetric_rings", 70, 10, 0.902, 1.28, 1.42, 6.55, 12.0, 81.5, 12.4),
    ("ss_symmetric_homopoly", 200, 15, 0.549, 1.17, 2.13, 3.94, 10.6, 58.0, 14.7),
    ("nf_linear_polymer", 50, 11, 1.25, 1.25, 1.00, 8.70, 11.4, 85.1, 9.8),
    ("ss_long_polymer", 300, 19, 1.14, 1.20, 1.05, 7.79, 10.8, 56.5, 7.3),
]

BG = "#fcfcfb"
INK = "#52514e"
GRID = "#e4e3df"
C_GPU = "#2a78d6"    # graph store GPU
C_CPU = "#1baf7a"    # graph store 16 CPU threads
C_NF  = "#eb6834"    # NFsim 16 processes

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.9,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.1), facecolor=BG)
for ax in (ax1, ax2):
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

# --- Panel (a): TLBR sol vs gel whole-machine throughput vs molecule count ---
sol = [r for r in data if r[0] == "TLBR, sol"]
gel = [r for r in data if r[0] == "TLBR, gel"]

m_sol = [r[1] for r in sol]
m_gel = [r[1] for r in gel]

# Sol (dashed, hollow markers)
ax1.plot(m_sol, [r[8] for r in sol], "--o", color=C_GPU, markerfacecolor=BG, markeredgewidth=1.6,
         markersize=6.8, linewidth=1.4, alpha=0.85, zorder=3)
ax1.plot(m_sol, [r[7] for r in sol], "--^", color=C_CPU, markerfacecolor=BG, markeredgewidth=1.6,
         markersize=7.0, linewidth=1.4, alpha=0.85, zorder=3)
ax1.plot(m_sol, [r[6] for r in sol], "--s", color=C_NF,  markerfacecolor=BG, markeredgewidth=1.6,
         markersize=6.3, linewidth=1.4, alpha=0.85, zorder=3)

# Gel (solid, filled markers)
ax1.plot(m_gel, [r[8] for r in gel], "-o", color=C_GPU, markersize=7.0, linewidth=2.0, zorder=5,
         label="graph store, GPU")
ax1.plot(m_gel, [r[7] for r in gel], "-^", color=C_CPU, markersize=7.3, linewidth=2.0, zorder=5,
         label="graph store, 16 CPU threads")
ax1.plot(m_gel, [r[6] for r in gel], "-s", color=C_NF,  markersize=6.5, linewidth=2.0, zorder=5,
         label="NFsim, 16 processes")

# Subtle direct labels for sol vs gel style
ax1.plot([], [], linestyle="-", color=INK, linewidth=2.0, label="solid: gel (above gel point)")
ax1.plot([], [], linestyle="--", color=INK, linewidth=1.4, label="dashed: sol (below gel point)")

ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlim(38, 4200)
ax1.set_ylim(0.25, 130)
ax1.set_xlabel("molecules in TLBR system (log scale)", fontsize=9.8, color="#111111", labelpad=5)
ax1.set_ylabel("million events per second (log scale)", fontsize=9.8, color="#111111", labelpad=5)
ax1.set_title("(a) TLBR throughput below and above gel point", fontsize=9.8, fontweight="bold",
              color="#111111", loc="left", pad=8)

# --- Panel (b): Whole-machine speedup over 16-process NFsim vs largest complex size (all 23 configs) ---
largest = np.array([r[2] for r in data])
gpu_ratio = np.array([r[9] for r in data])
cpu_ratio = np.array([r[7] / r[6] for r in data])

ax2.axhline(1.0, color="#9a9893", linestyle=":", linewidth=1.1, zorder=1)

# Connect the two scaling gel families with light guide lines so trends pop
for fam in ("TLBR, gel", "ft_tlbr, x10"):
    sub = sorted([r for r in data if r[0] == fam], key=lambda x: x[2])
    xs = [r[2] for r in sub]
    ax2.plot(xs, [r[9] for r in sub], "-", color=C_GPU, alpha=0.35, linewidth=1.4, zorder=2)
    ax2.plot(xs, [r[7] / r[6] for r in sub], "-", color=C_CPU, alpha=0.35, linewidth=1.4, zorder=2)

ax2.scatter(largest, gpu_ratio, marker="o", s=46, color=C_GPU, edgecolors=BG, linewidths=0.5,
            zorder=5, label="graph store GPU / 16-proc NFsim")
ax2.scatter(largest, cpu_ratio, marker="^", s=50, color=C_CPU, edgecolors=BG, linewidths=0.5,
            zorder=5, label="graph store 16 CPU / 16-proc NFsim")

# Annotate the two largest gels cleanly
ax2.annotate("TLBR gel\n(32.6×)", xy=(2284, 32.6), xytext=(480, 44),
             fontsize=8.2, color=C_GPU, ha="center",
             arrowprops=dict(arrowstyle="-", color=C_GPU, lw=0.8, alpha=0.7))
ax2.annotate("ft_tlbr ×10\n(48.0×)", xy=(6350, 48.0), xytext=(2200, 62),
             fontsize=8.2, color=C_GPU, ha="center",
             arrowprops=dict(arrowstyle="-", color=C_GPU, lw=0.8, alpha=0.7))
ax2.annotate("16.0×", xy=(6350, 16.0), xytext=(3700, 7.6),
             fontsize=8.2, color=C_CPU, ha="center",
             arrowprops=dict(arrowstyle="-", color=C_CPU, lw=0.8, alpha=0.7))

ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlim(7, 1.1e4)
ax2.set_ylim(0.8, 105)
ax2.set_xlabel("largest complex observed, molecules (log scale)", fontsize=9.8, color="#111111", labelpad=5)
ax2.set_ylabel("speedup over 16-process NFsim (log scale)", fontsize=9.8, color="#111111", labelpad=5)
ax2.set_title("(b) Speedup across all 23 configurations", fontsize=9.8, fontweight="bold",
              color="#111111", loc="left", pad=8)

# Two-row top legend: row 1 = colored tools, row 2 = line styles
handles1, labels1 = ax1.get_legend_handles_labels()
fig.legend(
    handles1[:3], labels1[:3],
    loc="upper center", bbox_to_anchor=(0.50, 0.995),
    ncol=3, frameon=False, fontsize=8.9, handletextpad=0.45, columnspacing=1.5,
    labelcolor="#111111",
)
fig.legend(
    handles1[3:], labels1[3:],
    loc="upper center", bbox_to_anchor=(0.50, 0.935),
    ncol=2, frameon=False, fontsize=8.6, handletextpad=0.45, columnspacing=1.8,
    labelcolor=INK,
)

fig.tight_layout(rect=[0, 0, 1, 0.87])
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "f9_gel_scaling.pdf")
fig.savefig(out_path, facecolor=BG)
print("Wrote", out_path)
