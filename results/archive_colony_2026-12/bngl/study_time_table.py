"""study_time_table.py 1 - time for the whole Section 5 study on each tool, on the desktop (an estimate, not a run).

Events: every simulated event recorded in colony/results_colony_paper_panels_b.txt (fixed) and _c.txt (dividing):
main runs, scouts and both halves of the checks. Rates: results_bench_colony_tools.txt (desktop, RTX 5070 Ti, 16
threads), the mean of the N 64 and N 256 arms of each colony kind. BioNetGen and NFsim: events per CPU second of the
tool times 16 cores (ideal use of the machine; one process per trajectory, no start-up cost). Event counts per
trajectory agree between the tools (bench: colony CPU 19.6 k / 15.5 k, BNG 19.5 k / 15.6 k, fixed / dividing N 64).
Measured, for comparison: simulation seconds recorded in the two files (RTX 4090).
Writes results_study_time_table.txt.
"""
import re, os, datetime
HERE = os.path.dirname(os.path.abspath(__file__))
COL = "<project>/colony/"
FILES = [("fixed", COL + "results_colony_paper_panels_b.txt"), ("dividing", COL + "results_colony_paper_panels_c.txt")]
PATS = [r"\(W 512, ([\d.]+e[+-]\d+) events, ([\d.]+) s",            # scouts
        r"launches, ([\d.]+e[+-]\d+) events, ([\d.]+) s",            # main runs
        r"([\d.]+e[+-]\d+) events, kernel ([\d.]+) s",               # pool-fixed checks
        r"; ([\d.]+e[+-]\d+) events ([\d.]+) s$"]                     # dividing pool-fixed checks
PAIR = r"events ([\d.]+e[+-]\d+) / ([\d.]+e[+-]\d+), ([\d.]+) / ([\d.]+) s"   # GPU / CPU checks
ONE2 = r"; events ([\d.]+e[+-]\d+), ([\d.]+) / ([\d.]+) s"                    # dividing network checks

def tally(path):
    ev = sec = 0.0
    for l in open(path):
        l = l.rstrip()
        for p in PATS:
            for m in re.finditer(p, l):
                ev += float(m.group(1)); sec += float(m.group(2))
        for m in re.finditer(PAIR, l):
            ev += float(m.group(1)) + float(m.group(2)); sec += float(m.group(3)) + float(m.group(4))
        for m in re.finditer(ONE2, l):
            ev += float(m.group(1)); sec += float(m.group(2)) + float(m.group(3))
    return ev, sec

bench = {}
for l in open(os.path.join(HERE, "results_bench_colony_tools.txt")):
    m = re.match(r"(\S+)\s+(fixed|dividing) N0? (\d+), t \S+\s+\d+\s+(\d+)\s+[\d.]+\s+(\S+)\s+\S+\s+(\S+)", l)
    if m:
        tool, kind, n, ev, eps, cpu = m.groups()
        rate = float(eps) if cpu == "-" else 16 * int(ev) / float(cpu)
        bench.setdefault(tool, {}).setdefault(kind, []).append(rate)

out = ["study_time_table 1: the whole Section 5 study on one desktop, per tool (an estimate from rates, not a run)",
       "date %s; events from %s and %s; rates from results_bench_colony_tools.txt" % (
           datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), FILES[0][1], FILES[1][1])]
ev = {}; rec = 0.0
for kind, f in FILES:
    e, s = tally(f); ev[kind] = e; rec += s
    out.append("  %-8s %.3e events, %.0f s recorded simulation time (RTX 4090)" % (kind, e, s))
out.append("  total %.3e events; recorded simulation time %.0f s = %.1f min" % (sum(ev.values()), rec, rec / 60))
names = {"colony-gpu": "colony module, GPU (RTX 5070 Ti)", "colony-cpu": "colony module, CPU (16 threads)",
         "bng-ssa": "BioNetGen SSA, 16 cores ideal", "nfsim": "NFsim, 16 cores ideal"}
out.append("")
out.append("  %-34s %14s %14s %12s %10s %9s" % ("tool", "fixed ev/s", "dividing ev/s", "seconds", "hours", "days"))
for tool in ("colony-gpu", "colony-cpu", "bng-ssa", "nfsim"):
    r = {k: sum(v) / len(v) for k, v in bench[tool].items()}
    s = sum(ev[k] / r[k] for k in ev)
    out.append("  %-34s %14.3e %14.3e %12.0f %10.2f %9.2f" % (names[tool], r["fixed"], r["dividing"], s, s / 3600, s / 86400))
out.append("RESULT: estimate recorded (no pass mark)")
open(os.path.join(HERE, "results_study_time_table.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
