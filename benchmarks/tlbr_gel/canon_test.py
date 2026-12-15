import sys, time, re, random, numpy as np, warnings
warnings.filterwarnings("ignore")
from ezgillespz.nf import lazy_model as lz
lm = lz.LazyRuleModel(sys.argv[1]); lm.auto_scale()
eng = lz.LazyCpuEngine(lm, 64, rules="incr", species="scan"); SID, XC, N = eng.start(1)
t=0; k=0; target=int(sys.argv[2])
while True:
    o = eng.segment(SID, XC, N, 5+k, 0.005, chunks=1, defer=True, budget=0); k+=1
    SID, XC, N = o["SID"], o["CNT"], o["N"]
    keys=[lm.eng.key(int(SID[0,j])) for j in range(int(N[0]))]
    big=max(keys,key=lambda s:s.count("("))
    if big.count("(")>=target or k>200: break
nmol=big.count("("); nb=big.count("!")//2
print(f"largest aggregate: {nmol} molecules, {nb} bonds, after {k} segments; dictionary {lm.ns}", flush=True)
# 1) canonicalize the same complex written with relabelled bonds (defeats any string cache)
ids=sorted(set(re.findall(r"!(\d+)",big)),key=int); perm=dict(zip(ids,random.Random(1).sample(ids,len(ids))))
big2=re.sub(r"!(\d+)",lambda m:"!"+perm[m.group(1)],big)
for label,s in (("same string",big),("relabelled",big2)):
    t0=time.perf_counter(); sid=lm.eng.add_species(s); dt=time.perf_counter()-t0
    print(f"add_species ({label}): {dt*1e3:.2f} ms -> id {sid}", flush=True)
# 2) enumerate unbinding products of this species (rule index of the reverse half)
er=[i for i,r in enumerate(lm.model.rules) if len(r.reactants)==1]
print("unimolecular engine rules:", er, [lm.model.rules[i].name for i in er], flush=True)
sid=lm.eng.add_species(big)
for i in er:
    t0=time.perf_counter(); rx=lm.eng.reactions(i,[sid]); dt=time.perf_counter()-t0
    print(f"reactions(rule {i}) on the aggregate: {len(rx)} distinct product sets in {dt:.2f} s", flush=True)
# 3) binding entries: the aggregate with each free monomer, and with itself-sized partners present in the walker
free=[lm.eng.add_species("L(r,r,r)"), lm.eng.add_species("R(l,l)")]
for p in free:
    for order in ([sid,p],[p,sid]):
        t0=time.perf_counter()
        try: rx=lm.eng.reactions(0,order); n=len(rx)
        except Exception as e: n=f"err {e}"
        print(f"reactions(rule 0, {order}): {n} in {time.perf_counter()-t0:.3f} s", flush=True)
others=sorted(set(int(SID[0,j]) for j in range(int(N[0]))) - {sid}, key=lambda s:-lm.eng.key(s).count("("))[:3]
for p in others:
    t0=time.perf_counter(); rx=lm.eng.reactions(0,[sid,p]); print(f"reactions(rule 0, aggregate x {lm.eng.key(p).count('(')}-mer): {len(rx)} in {time.perf_counter()-t0:.3f} s", flush=True)
