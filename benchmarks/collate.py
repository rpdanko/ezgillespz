"""
Collect the results of several machines into one set of cross-GPU tables.

Give it one or more folders: the per-platform result trees that hpc/run_suite.sh writes
(<results root>/<tag>/<suite><pass>/...) and, for comparison, archived folders such as results/archive_rtx5060.
Each JSON result file is attributed to a platform by the env.json nearest above it (written by env_report.py; its
HPC_TAG names the platform), or else by the name of its top folder. Repeated passes of the same measurement on one
platform are combined as median [min-max].

Tables written (Markdown, plus a long CSV of every value):
  platforms           GPU, compute capability, CPU, commit, ACCESS credits per GPU-hour
  net_bench           best GPU kernel per network, evolved and start, M events/s; GPU / best CPU
  cross_bench         generated-code kernel vs best general kernel (small networks)
  ssa_bench           int64 fixed point vs f64 vs f32 peak rates (the arithmetic question)
  we_bench            whole weighted-ensemble loop, M events/s and ms per iteration
  scaling             peak rate, walkers to reach 90 % of it, break-even against the CPU node, largest ensemble
  M events per credit the best GPU rate of each network × 3600 / credits per GPU-hour
  repro               reproducibility fingerprints compared across every platform and device

Run:  python benchmarks/collate.py <folder> [<folder> ...] [--out collated]
"""
import argparse, csv, glob, io, json, os, statistics, sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# credits per GPU-hour (ACCESS exchange rates on 2026-10-08; env.json's HPC_CREDITS_PER_GPU_HOUR takes precedence)
DEFAULT_CREDITS = {"anvil_a100": 67.31, "anvil_h100": 134.61, "deltaai_gh200": 133.34, "expanse_v100": 53.85,
                   "bridges2_v100": 53.85, "bridges2_l40s": 53.85, "bridges2_h100": 107.69, "stampede3_h100": 63.88,
                   "jetstream2_a100": 64.0}


def nearest_env(path, stop):
    d = os.path.dirname(os.path.abspath(path))
    stop = os.path.abspath(stop)
    while True:
        p = os.path.join(d, "env.json")
        if os.path.exists(p):
            return p
        if d == stop or os.path.dirname(d) == d:
            return None
        d = os.path.dirname(d)


def platform_of(path, root, cache):
    envp = nearest_env(path, root)
    if envp:
        if envp not in cache:
            try:
                E = json.load(open(envp))
            except Exception:
                E = {}
            site = E.get("site") or {}
            devs = ((E.get("gpu") or {}).get("numba_devices") or [{}])
            tag = site.get("HPC_TAG") or (devs[0].get("name") if devs and devs[0] else None) or os.path.basename(os.path.dirname(envp))
            cache[envp] = (tag, E)
        return cache[envp]
    top = os.path.relpath(os.path.abspath(path), os.path.abspath(root)).split(os.sep)[0]
    if top.endswith(".json"):
        top = os.path.basename(os.path.abspath(root))
    return (top.replace("archive_", ""), {})


class Table:
    def __init__(self):
        self.v = {}            # (section, row, column, platform) -> [values]

    def add(self, section, row, col, plat, val, src, rows_csv):
        if val is None:
            return
        self.v.setdefault((section, row, col, plat), []).append(float(val))
        rows_csv.append({"section": section, "row": row, "column": col, "platform": plat, "value": val, "file": src})

    def cell(self, section, row, col, plat, scale=1e-6, fmt="%.1f"):
        xs = self.v.get((section, row, col, plat))
        if not xs:
            return "-"
        xs = [x * scale for x in xs]
        if len(xs) == 1:
            return fmt % xs[0]
        return (fmt + " [" + fmt + "–" + fmt + "]") % (statistics.median(xs), min(xs), max(xs))

    def median(self, section, row, col, plat):
        xs = self.v.get((section, row, col, plat))
        return statistics.median(xs) if xs else None

    def rows(self, section):
        seen = []
        for (s, r, c, p) in self.v:
            if s == section and r not in seen:
                seen.append(r)
        return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="collated", help="folder for collated.md and collated.csv")
    args = ap.parse_args()
    T, rows_csv, cache, plats, envs, repro_files = Table(), [], {}, [], {}, []

    def latest_versions(paths):
        """Within one folder keep only the newest numbered version of a benchmark (results_net5.json over
        results_net.json ... results_net4.json): the archive keeps superseded versions next to the current one."""
        best = {}
        for p in paths:
            stem = os.path.splitext(os.path.basename(p))[0]
            fam = stem.rstrip("0123456789")
            num = int(stem[len(fam):] or 0)
            key = (os.path.dirname(p), fam)
            if key not in best or num > best[key][0]:
                best[key] = (num, p)
        return sorted(p for _, p in best.values())

    for root in args.folders:
        for path in latest_versions(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
            base = os.path.basename(path)
            if base == "env.json":
                continue
            plat, E = platform_of(path, root, cache)
            try:
                R = json.load(open(path))
            except Exception:
                continue
            if E and plat not in envs:
                envs[plat] = E

            def add(*a, _plat=plat, _path=path):
                if a[4] is not None and _plat not in plats:
                    plats.append(_plat)
                T.add(*a, _path, rows_csv)

            if base.startswith("results_net") and isinstance(R.get("models"), dict):
                if "gpu" in R and plat not in envs:
                    envs.setdefault(plat, {"_gpu_name": R["gpu"].get("name")})
                for m, M in R["models"].items():
                    for reg in ("evolved", "start"):
                        S = (M.get(reg) or {}).get("summary") or {}
                        add("net_" + reg, m, "gpu_best", plat, S.get("gpu_best_events_per_s"))
                        add("net_" + reg, m, "gpu_compact", plat, S.get("gpu_compact_events_per_s"))
                        add("net_" + reg, m, "gpu_species", plat, S.get("gpu_species_events_per_s"))
                        add("net_" + reg, m, "best_cpu", plat, S.get("best_cpu_events_per_s"))
                        if reg == "evolved":
                            add("best_rate", m, "gpu", plat, S.get("gpu_best_events_per_s"))
            elif base.startswith("results_cross") and isinstance(R.get("models"), dict):
                for m, M in R["models"].items():
                    g = [r for r in M.get("gpu", []) if r.get("kernel") == "generated"]
                    o = [r for r in M.get("gpu", []) if r.get("kernel") != "generated"]
                    gen = max((r["events_per_s"] for r in g), default=None)
                    gen_ = max((r["events_per_s"] for r in o), default=None)
                    add("cross", m, "generated", plat, gen)
                    add("cross", m, "best_general", plat, gen_)
                    add("cross", m, "best_cpu", plat, max((M.get("cpu") or {}).values(), default=None))
                    best = max([x for x in (gen, gen_) if x is not None], default=None)
                    add("best_rate", m, "gpu", plat, best)
            elif base.startswith("results_precise") and "summary" in R:
                S = R["summary"].get("gpu_peak_events_per_s") or {}
                for k, v in S.items():
                    add("ssa", k, "gpu_peak", plat, v)
                for k, v in (R["summary"].get("cpu_all_threads_events_per_s") or {}).items():
                    add("ssa", k, "cpu_all_threads", plat, v)
            elif base.startswith("results_we_bench") and isinstance(R.get("models"), dict):
                for m, M in R["models"].items():
                    dev = M.get("device", "?")
                    add("we", "%s (%s)" % (m, dev), "loop", plat, M.get("loop_events_per_s"))
                    add("we", "%s (%s)" % (m, dev), "ms_per_iteration", plat, M.get("ms_per_iteration"))
            elif base.startswith("results_scaling") and isinstance(R.get("models"), dict):
                for m, M in R["models"].items():
                    for k, S in (M.get("summary") or {}).items():
                        row = "%s / %s" % (m, k)
                        add("scaling", row, "peak", plat, S.get("peak_events_per_s"))
                        add("scaling", row, "n90", plat, S.get("walkers_at_90pct_of_peak"))
                        add("scaling", row, "break_even", plat, S.get("break_even_walkers"))
                        add("scaling", row, "largest", plat, S.get("largest_walkers"))
                        add("best_rate", m, "gpu", plat, S.get("peak_events_per_s"))
                    add("scaling", "%s / CPU node" % m, "peak", plat, M.get("cpu_best_events_per_s"))
            elif "models" in R and "settings" in R and R.get("version") == 1 and any(
                    "kernels" in M for M in R["models"].values() if isinstance(M, dict)):
                repro_files.append(path)

    os.makedirs(args.out, exist_ok=True)
    md = []
    P = plats

    def table(title, section, cols, scale=1e-6, fmt="%.1f", note=None):
        rows = T.rows(section)
        if not rows:
            return
        md.append("\n## %s\n" % title)
        if note:
            md.append(note + "\n")
        hdr = ["row"] + ["%s: %s" % (p, c) for c, _ in cols for p in P]
        md.append("| " + " | ".join(hdr) + " |")
        md.append("|" + "---|" * len(hdr))
        for r in rows:
            cells = [T.cell(section, r, c, p, s, f) for c, (s, f) in cols for p in P]
            if any(x != "-" for x in cells):
                md.append("| " + " | ".join([r] + cells) + " |")

    # platforms
    md.append("# Cross-platform results\n")
    md.append("Rates are million events per second; repeated passes are shown as median [min–max].\n")
    md.append("| platform | GPU | cc | SMs | memory GB | CPU | commit | credits / GPU-hr |")
    md.append("|---|---|---|---:|---:|---|---|---:|")
    credits = {}
    for p in P:
        E = envs.get(p, {})
        d = (((E.get("gpu") or {}).get("numba_devices")) or [{}])[0] or {}
        site = E.get("site") or {}
        c = site.get("HPC_CREDITS_PER_GPU_HOUR") or DEFAULT_CREDITS.get(p)
        credits[p] = float(c) if c else None
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            p, d.get("name") or E.get("_gpu_name", "?"), d.get("compute_capability", "?"), d.get("multiprocessors", "?"),
            ("%.0f" % d["memory_total_GB"]) if d.get("memory_total_GB") else "?", (E.get("cpu") or {}).get("model", "?"),
            ((E.get("git") or {}).get("commit") or "?")[:10], ("%.2f" % credits[p]) if credits[p] else "-"))

    table("Network kernels, evolved ensembles (net_bench)", "net_evolved",
          [("gpu_best", (1e-6, "%.0f")), ("best_cpu", (1e-6, "%.0f"))])
    table("Network kernels, from the start (net_bench)", "net_start",
          [("gpu_best", (1e-6, "%.0f")), ("best_cpu", (1e-6, "%.0f"))])
    table("Generated-code kernel vs general kernels (cross_bench)", "cross",
          [("generated", (1e-6, "%.0f")), ("best_general", (1e-6, "%.0f"))])
    table("Arithmetic of the reaction choice (ssa_bench, ExMISA)", "ssa", [("gpu_peak", (1e-9, "%.2f"))],
          note="Billion events per second. On the RTX 5060 f64 was 16× slower than int64; on GPUs with full-rate FP64 the gap should shrink.")
    table("Whole weighted-ensemble loop (we_bench)", "we", [("loop", (1e-6, "%.0f")), ("ms_per_iteration", (1, "%.1f"))])
    table("Scaling sweep (scaling_bench)", "scaling",
          [("peak", (1e-6, "%.0f")), ("n90", (1, "%.0f")), ("break_even", (1, "%.0f")), ("largest", (1, "%.0f"))],
          note="peak: best M events/s; n90: walkers needed for 90 % of the peak; break_even: smallest ensemble that beats every CPU kernel on the node's cores; largest: biggest ensemble run.")

    # events per credit
    rows = T.rows("best_rate")
    if rows and any(credits.values()):
        md.append("\n## Simulation per ACCESS credit\n")
        md.append("Best GPU rate of each network on each platform (evolved where measured) × 3600 ÷ credits per GPU-hour: billion events per credit.\n")
        cp = [p for p in P if credits.get(p)]
        md.append("| network | " + " | ".join(cp) + " |")
        md.append("|---|" + "---:|" * len(cp))
        for r in rows:
            cells = []
            for p in cp:
                xs = T.v.get(("best_rate", r, "gpu", p))
                cells.append(("%.2f" % (max(xs) * 3600 / credits[p] / 1e9)) if xs else "-")
            md.append("| %s | %s |" % (r, " | ".join(cells)))

    # reproducibility
    if repro_files:
        import repro_hash
        buf = io.StringIO()
        with redirect_stdout(buf):
            runs = [repro_hash.flatten(json.load(open(p)), p) for p in repro_files]
            bad = repro_hash.compare(runs, print)
        md.append("\n## Reproducibility fingerprints\n")
        md.append("%d runs. %s\n" % (len(runs), "Every case identical on every platform and device." if not bad
                                     else "**%d cases differ** — see below." % bad))
        md.append("```\n" + buf.getvalue().strip() + "\n```")

    with open(os.path.join(args.out, "collated.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(args.out, "collated.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["section", "row", "column", "platform", "value", "file"])
        w.writeheader(); w.writerows(rows_csv)
    print("\n".join(md))
    print("\nWrote %s and %s" % (os.path.join(args.out, "collated.md"), os.path.join(args.out, "collated.csv")))


if __name__ == "__main__":
    main()
