# Rings and a crowded lattice for rule-based models (experimental)

Two experimental modules beside the graph store. Experimental means the interface and one rate convention (`kc` on the
lattice, below) may change between releases, and that some checks listed at the end are not done. `nf/gstore.py` is
unchanged.

| Module | What it runs |
|---|---|
| `ezgillespz.nf.gstore_rings` | the graph store with ring closure and ring opening, well mixed |
| `ezgillespz.nf.gstore_lattice` | the same rules on a 2-D or 3-D lattice, one molecule per site |

## Try it

```
python examples/lattice_rings/run.py
python -m pytest tests/test_gstore_lattice.py
```

Both modules run on the CPU, using every core, and that is the way to run the lattice for now: at 256 walkers a desktop CPU made
about 1e8 hop attempts per second, some 17 times its NVIDIA card's rate (one run each, on machines doing other work). The GPU path
needs CUDA; there is no Metal version. The first run compiles for half a minute or so.

## Writing a model

Rings form only if the model says so. In BNGL, then `writeXML()`:

```
bind:   L(r) + R(l) -> L(r!1).R(l!1)  kb      # joins two different complexes
unbind: L(r!1).R(l!1) -> L(r) + R(l)  ku      # nothing happens if the bond is in a ring
close:  L(r).R(l) -> L(r!1).R(l!1)    kc      # two molecules of the same complex
open:   L(r!1).R(l!1) -> L(r).R(l)    ko      # nothing happens unless the bond is in a ring
```

```python
from ezgillespz.nf import gstore_lattice as gl
lm = gl.LatticeModel("rings.xml", shape=(200, 200), h=0.01, D={"L": 0.5, "R": 0.1})   # + boundary="walls", size_exponent, flex, x0
e = gl.Engine(lm, n=32, seed=1)
e.run(1.0)
e.sizes(0), e.rings(0), e.bonds(), e.grid(0)      # grid: molecule index per site, -1 = empty
```

**One bond per pair.** By default `close` can put a second bond between two molecules that are already bonded to each other, if
both have a free site for it. Where a bond stands for one cross-link per neighbouring pair, switch that off (either store):

```python
gl.LatticeModel("rings.xml", shape=(200, 200), h=0.01, D={"L": 0.5, "R": 0.1}, one_bond_per_pair=True)
gr.GStoreModel("rings.xml", one_bond_per_pair=True)                              # gr = ezgillespz.nf.gstore_rings
```

All other pairs keep their rates, and larger rings still form. In the well-mixed store the refused pairs are counted as null events.

`shape` with two numbers is a flat sheet. `h` and `D` are in any consistent length unit; `run` is in the model's time unit.

## Models with many patterns (well-mixed store)

When space is written into the rules (a state per voxel), a model has hundreds of patterns and rules. `gstore_rings` now visits only
the ones an event can change, instead of all of them. It does so by itself from 8 patterns; `gr.Engine(gm, n, sparse=False)` gives the
old loops. The walkers are the same either way, bit for bit. Models with no ring rules run here too, and more than 64 patterns now
build (except with the `delta` variants, which refuse them).

No timings are given here: they have not been measured on a quiet machine. The lattice store does not have this change.

Checked: same walkers with the change on or off, on ring, small and voxel models (up to 344 patterns), CPU and GPU, and event
by event against a rebuild. Not done: timings on a quiet machine.

## Before reading results

- **`kc` on the lattice is the rate for two molecules that already touch.** The well-mixed store's `kc` also averages over how
  often they meet, so the same number means different things in the two modules. This convention is a proposal and may change.
- **`kb` is the usual well-mixed constant per pair** (volume already divided out). Neighbours bind at `kb * sites / neighbours`.
- **The lattice gives different answers from the well-mixed store on purpose:** molecules crowd each other and have to meet.
- **No odd rings with walls or with every periodic side even.** The lattice is a checkerboard then. L-R rings are always even.
- **Cost is hop attempts:** `2 * dimensions * D / h^2` per molecule per unit time. Halving `h` costs four times as much.
- Not supported: rules that create or delete molecules, seeds that are complexes, functional rates, 3+ molecules in a pattern.

## What has been checked

The lattice sampler against the exact law of small systems with and without rings, one event at a time against a from-scratch
rebuild on 40 molecules, the mean binding time of one pair in 3-D against its exact value, and GPU = CPU. The well-mixed ring store
against exact small systems and the exact ring-polymer law at 200 molecules. Not checked: large gels on the lattice against any
independent reference, and speed on a quiet machine.

Always look at `e.flags()`: it must be 0.
