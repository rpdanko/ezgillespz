import subprocess, sys, json, time, os
py, probe = sys.argv[1], sys.argv[2]
jobs = json.loads(sys.argv[3])   # [[xml, walkers, dt, wallcap, hardlimit], ...]
for xml, n, dt, cap, hard in jobs:
    name=os.path.basename(xml)[:-4]; logf=os.path.join(os.path.dirname(probe), f"run_{name}_w{n}.log")
    t0=time.time(); status="ok"
    with open(logf,"w") as fh:
        try:
            subprocess.run([py,"-u",probe,xml,str(n),str(dt),str(cap)],stdout=fh,stderr=subprocess.STDOUT,text=True,timeout=hard)
        except subprocess.TimeoutExpired:
            status="TIMEOUT"
    out=open(logf).read().strip().splitlines()
    print(f"### {name} walkers={n} dt={dt} status={status} wall={time.time()-t0:.0f}s segments={len(out)}", flush=True)
    for l in out[:2]+["..."]+out[-3:]: print("   ", l, flush=True)
