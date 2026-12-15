import sys, time, numpy as np, warnings
warnings.filterwarnings("ignore")
from ezgillespz.nf import lazy_model as lz
xml, n, dt, wall_cap = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
lm = lz.LazyRuleModel(xml); lm.auto_scale()
eng = lz.LazyCpuEngine(lm, 64, rules="incr", species="scan")
SID, XC, N = eng.start(n)
t=0; k=0; T0=time.perf_counter()
while time.perf_counter()-T0 < wall_cap:
    e0=lm.stats["engine_seconds"]; ns0=lm.ns; s0=time.perf_counter()
    o = eng.segment(SID, XC, N, 11+k, dt, chunks=1, defer=True, budget=0)
    w=time.perf_counter()-s0
    if o["flag"] is not None: print("FLAG", o["flag"], flush=True); break
    SID, XC, N = o["SID"], o["CNT"], o["N"]; t+=dt; k+=1
    ev=float(np.asarray(o["events"]).sum())
    # largest complex held by any walker
    big=0
    for i in range(n):
        for j in range(int(N[i])):
            big=max(big, lm.eng.key(int(SID[i,j])).count("("))
    print(f"t={t:.3f} events={ev:.0f} wall={w:.2f}s ev/s={ev/w:.3g} new_species={lm.ns-ns0} total={lm.ns} engine_s={lm.stats['engine_seconds']-e0:.2f} kernel_s={o.get('kernel_seconds',0):.2f} largest={big} slots_max={int(N.max())}", flush=True)
