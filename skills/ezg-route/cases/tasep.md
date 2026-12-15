# Worked case: a ribosome TASEP on one mRNA

**The model.** One mRNA of L codons. A ribosome covers `l` = 10 codons, initiates when the first `l` codons are
free, hops one codon when the next is free (and the codon `l` ahead is free), and terminates at the last codon. One
mRNA per trajectory; the free ribosome pool never empties.

**What was tried, and why it failed.** The model arrived as rules (BNGL / PySB), so the rule engines looked right.

- `nf.lazy_model` ran, slower and slower: each arrangement of ribosomes on the mRNA is one complex, hence one
  species. 1,040 species at 32 codons, 3.0 M at 90; 27.8 microseconds per event at 90 codons, stopped beyond.
- `nf.gstore` refused the bond form ("a bond pattern whose reaction centre is not the bond's two ends") and a
  rewrite with codon occupancy as component states ("a one-molecule pattern whose reaction centre is 2 components
  (v1a: one)"). The graph form's 4-5-molecule patterns and `TotalRate` are outside its class too.

The API was used correctly both times. The formulation was wrong for the engines.

**What works.** The state is Markov on which codons hold a ribosome's A site. Write it as counts: species `O_i`
(occupied) and `F_i` (free), each 0 or 1, and L + 1 mass-action reactions, so every propensity is `k` or 0:

```
initiation      F_0 + ... + F_{l-1}  ->  O_0 + F_1 + ... + F_{l-1}        k_init
elongation i    O_i + F_{i+1} [+ F_{i+l}]  ->  F_i + O_{i+1} [+ F_{i+l}]  k_elong   (the bracket while i + l <= L - 2)
termination     O_{L-1}  ->  F_{L-1}                                      k_term
```

```python
import ezgillespz as gg
from ezgillespz import network as nw
m = nw.NetModel(net_text, "tasep")       # the .net text built in a loop over codons
nw.choose_scale(m, T)                    # pilot over the WHOLE run, not a few seconds
eng = nw.CpuEngine2(m)                   # reaction-centred; the old name nw.CpuEngine gives the same walkers
out = eng.segment(gg.tile(m.x0, 512), 111, T)
assert out["flag"] is None
```

**The trap.** `choose_scale(m, 5.0)` instead of `choose_scale(m, T)` set too fine a scale at 512 codons: the total
rate rises as ribosomes load, and every walker flagged overflow.

**Reference numbers** (rates 1, `l` = 10, T = 20,000 s, 512 walkers, seed 111):

| codons | events per trajectory (sd) | ribosomes on the mRNA at the end | microseconds per event, 16 threads |
|---:|---:|---:|---:|
| 32 | 44,372 (271) | 2.5 | 0.011-0.014 |
| 64 | 80,865 (396) | 4.9 | 0.012 |
| 90 | 110,622 (509) | 6.9 | 0.012 |
| 128 | 154,213 (661) | 9.7 | 0.012 |
| 256 | 300,269 (1,088) | 19.5 | 0.013 |
| 512 | 588,989 (1,763) | 38.7 | 0.014 |

The lazy engine's own run gave 44,374 and 80,772 events at 32 and 64 codons: the same process.

**When this stops being exact.** Several mRNAs sharing a limiting ribosome pool: copy the species per mRNA and
make initiation a functional rate of the pool (then use `"compact"` or `"generated"`). Not yet checked: occupancy
profiles against NFsim (only event counts were compared), GPU runs.

**The general lesson.** When one molecule carries many independent occupants, do not use a species dictionary and
do not expect a local-rule store to accept the move. Name the sites as species and flatten.
