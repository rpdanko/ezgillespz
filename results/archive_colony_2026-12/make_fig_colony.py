r"""make_fig_colony 1 (writing, 8 Dec 2026): manuscript Figure fig:colony (manuscript/figures/f7_colony.pdf).

Fraction of colonies still in quorum, P_high(t), against time, for the quorum-sensing colony of Section sec:colony:
  (a) fixed colony (panel A of the brief), N 64 / 128 / 256 cells, receptors frozen (identical cells) vs d_R 1/32;
  (b) growing, dividing colony in a chemostat at D_c 1/2, N0 64 / 128 / 256, the same two receptor arms.
Values are parsed from the 'P_high' rows of the results files (RTX 4090 rerun of 5 Dec 2026, copied into sources/); nothing is computed beyond plotting them. Writes f7_colony.pdf, f7_colony_preview.png and
results_fig_colony.txt (the parsed rows) next to this script's manuscript/figures.
"""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_A = os.path.join(HERE, "sources", "results_colony_paper_panels_b.txt")
SRC_B = os.path.join(HERE, "sources", "results_colony_paper_panels_c.txt")
OUT = os.path.join(HERE, "manuscript", "figures")
COL = {64: "#2a78d6", 128: "#eb6834", 256: "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def curves(path, head_re):
    lines = open(path, encoding="utf-8").read().splitlines()
    out = {}
    for i, line in enumerate(lines):
        m = re.match(head_re, line)
        if not m or "launches" not in line:
            continue
        n, d = int(m.group(1)), m.group(2)
        t = [float(v) for v in lines[i + 1].split()[1:]]
        p = [float(v) for v in lines[i + 2].split()[1:]]
        assert lines[i + 1].split()[0] == "t" and lines[i + 2].split()[0] == "P_high", (path, i)
        out[(n, d)] = (t, p)
    return out


def main():
    A = curves(SRC_A, r"^\s+N\s+(\d+) d_R (\S+)\s+W 16384")
    B = curves(SRC_B, r"^\s+N0\s+(\d+) D_c 1/2\s+d_R (\S+)\s+W 16384")
    log = ["make_fig_colony 1: %s, %s" % (SRC_A, SRC_B)]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, D, title in ((axs[0], A, "(a) fixed colony"), (axs[1], B, "(b) dividing colony, chemostat")):
        for n in (64, 128, 256):
            for d, ls, lab in (("inf", "-", "identical receptors"), ("1/32", "--", r"$d_R = 1/32$")):
                t, p = D[(n, d)]
                ax.plot(t, p, ls=ls, color=COL[n], lw=1.6, marker="o" if d == "inf" else "s", ms=2.6)
                log.append("%s N %d d_R %s: t %s P_high %s" % (title, n, d, t, p))
        ax.set_xscale("log")
        ax.set_xlabel(r"time ($1/k_{\mathrm{off}}$)")
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_ylim(0, 1.02)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("fraction of colonies in quorum")
    # legend: colour = size, line = receptors
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[n], lw=1.6, label="%d cells" % n) for n in (64, 128, 256)]
    h += [Line2D([], [], color=INK2, lw=1.6, ls="-", marker="o", ms=2.6, label="identical receptors"),
          Line2D([], [], color=INK2, lw=1.6, ls="--", marker="s", ms=2.6, label=r"receptors vary, $d_R = 1/32$")]
    axs[1].legend(handles=h, frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "f7_colony.pdf"))
    fig.savefig(os.path.join(HERE, "f7_colony_preview.png"), dpi=150)
    open(os.path.join(HERE, "results_fig_colony.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print("\n".join(log[:1]), "\ncurves:", len(A), len(B))


if __name__ == "__main__":
    main()
