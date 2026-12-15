import sys, time, resource, numpy as np, warnings
warnings.filterwarnings("ignore")
from ezgillespz.nf import lazy_model as lz
xml, n, dt, T_end, wall_cap, S = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
lm = lz.LazyRuleModel(xml); lm.auto_scale()
C = 64
t=0; k=0; awake=0.0
bonds_cache={}
def bonds(sid):
    b=bonds_cache.get(sid)
    if b is None: b=bonds_cache[sid]=lm.eng.key(sid).count("!")//2
    return b
while True:
    try:
        eng = lz.LazyCpuEngine(lm, C, rules="incr", species="scan"); SID, XC, N = eng.start(n); break
    except Exception as e: print("start", e); raise
while t < T_end*(1-1e-12) and awake < wall_cap:
    e0=lm.stats["engine_seconds"]; ns0=lm.ns; s0=time.perf_counter()
    o = eng.segment(SID, XC, N, 11+k, dt, chunks=1, defer=True, budget=0)
    w=time.perf_counter()-s0; awake+=w
    if o["flag"] is not None:
        print("FLAG", o["flag"], "C", C, flush=True)
        if "cap" in str(o["flag"]): 
            C*=2; eng=lz.LazyCpuEngine(lm, C, rules="incr", species="scan"); SID,XC,N=eng.start(n); t=0; continue
        break
    SID, XC, N = o["SID"], o["CNT"], o["N"]; t+=dt; k+=1
    ev=float(np.asarray(o["events"]).sum())
    fb=[sum(bonds(int(SID[i,j]))*int(XC[i,j]) for j in range(int(N[i])))/S for i in range(n)]
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30
    print(f"t={t:.2f} events={ev:.0f} wall={w:.2f}s ev/s={ev/w:.4g} new_species={lm.ns-ns0} total={lm.ns} engine_s={lm.stats['engine_seconds']-e0:.2f} bound_frac={np.mean(fb):.4f}+-{np.std(fb)/np.sqrt(n):.4f} rssGB={rss:.2f} slots_max={int(N.max())}", flush=True)
