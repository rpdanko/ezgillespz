"""Prepares one comparison case: the evolved starting state, the segment length and the model files, written to
<out>/<name>_x<k>.npz (default out: results/westpa_compare/cases). Cases: exmisa:1 (the gene switch, from its initial
state, WEBNG's segment length tau = 100) or a rule-based model at an amount (fceri:1, fceri:100, egfr:1, bcr:0.1;
evolved for 200 segments of about 5,000 events, as in benchmarks/we_rule_bench.py).

  python benchmarks/westpa_compare/wecmp_prep.py fceri:1 [out]
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                  # benchmarks/: _paths puts the repository on sys.path
from _paths import ROOT, RESULTS
OUT = os.path.join(RESULTS, "westpa_compare")              # cases, plain trajectories, our runs
case = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, "cases")
name, k = case.split(":"); k = float(k)
os.makedirs(out, exist_ok=True)
t0 = time.time()
if name == "exmisa":                                        # WEBNG's sample model, with WEBNG's segment length
    from ezgillespz import network as nbm
    net = os.path.join(ROOT, "models", "exmisa.net")
    m = nbm.NetModel(open(net).read(), name)
    x_start, tau_e, xml, present = m.x0.astype(np.int32), 100.0, "", int((m.x0 > 0).sum())
else:
    from ezgillespz import rule_kernel as rk
    import rule_bench as rb, tools_bench as tb
    rm = rk.RuleModel.load(rb.RULES, name); m = rm.net
    m.x0 = np.rint(m.x0 * k).astype(np.int32)
    pool, tau_e, present = rb.prepare(rm, 5000.0, 200)
    x_start = pool[0].astype(np.int32)
    net = tb.scaled_net(name, k)
    xml = os.path.join(ROOT, "models", "nfsim", "%s_x%g.xml" % (name, k))
    xml = xml if os.path.exists(xml) else ""
W = np.random.default_rng(7).integers(1, 1000, size=(1, m.ns)).astype(np.float64)
path = os.path.join(out, "%s_x%g.npz" % (name, k))
G_names = sorted(m.groups); G = np.array([m.groups[g] for g in G_names], dtype=np.float64).reshape(len(G_names), m.ns)
np.savez(path, x_start=x_start, W=W, G=G, G_names=np.array(G_names), tau_e=tau_e, t_pre=200.0 * tau_e, net=os.path.abspath(net), xml=os.path.abspath(xml) if xml else "", name=name, k=k)
print("%s x %g: %d species, %d reactions; %d species present at the start, %d molecules; segment of about 5,000 events: tau %.5g; wrote %s (%.0f s)"
      % (name, k, m.ns, m.nr, int((x_start > 0).sum()), int(x_start.sum()), tau_e, path, time.time() - t0))
