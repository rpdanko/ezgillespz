# Third-party notices

ezgillespz is © 2026 University of Pittsburgh and is licensed under the terms in [LICENSE](LICENSE). Section 3 of that
licence grants no rights in third-party materials. The materials below come from other projects and keep their own
licences. **The University's licence does not apply to them, and its restrictions (no redistribution, no modification,
non-commercial use only) do not limit what their own licences allow.** Each licence's notice is reproduced below, as
those licences require.

**CC BY 4.0 models.** 382 files in `models/` (4 loose files and 378 model folders in `models/nf_corpus.zip`) are
adapted from BNGL-Models and licensed under CC BY 4.0, not under the University's licence. They are listed, with their
attribution, in [models/LICENSES.md](models/LICENSES.md), which also ships in the package next to the example models.

## What comes from where

| Material in this repository | From | Licence |
|---|---|---|
| `nfengine/bngl_grammar/*.g4` and the parser generated from them, `ezgillespz/nf/bngl_antlr/` | BNG3, [RuleWorld/bng3](https://github.com/RuleWorld/bng3) commit 744073e (`cpp/parser/`) | MIT |
| Models in `models/` (see [models/PROVENANCE.csv](models/PROVENANCE.csv), one row per model) | [RuleHub](https://github.com/RuleWorld/RuleHub) | MIT |
| | [RuleMonkey](https://github.com/richardposner/RuleMonkey) | MIT |
| | [BNGL-Models](https://github.com/wshlavacek/BNGL-Models) | CC-BY-4.0 |
| | [bngsim](https://github.com/lanl/bngsim)'s curated benchmark models | MIT |
| `benchmarks/paper_v2/truml_py3/`, a modified copy (ported to Python 3) | [TRuML](https://github.com/lanl/TRuML) commit 32906bf | BSD-3-Clause; notice in its [LICENSE.md](benchmarks/paper_v2/truml_py3/LICENSE.md) |
| Rust crates compiled into the rule engine `rbe` | crates.io; listed in [nfengine/rust/THIRD_PARTY_LICENSES.md](nfengine/rust/THIRD_PARTY_LICENSES.md), which is also shipped in each `rbe` wheel | MIT, BSD-2-Clause, Apache-2.0 WITH LLVM-exception, Unicode-3.0 |

**Models.** `models/PROVENANCE.csv` gives, for each model file, the upstream file it was traced to (repository, path
and commit), and any other upstream collection that holds a model of the same name. The trace used the per-file
provenance records of bngsim's model corpus (`parity_checks/bng_parity/manifest.csv` and
`benchmarks/models/README.md` in lanl/bngsim), which pins each model to its original repository and commit, and a
search of the BioNetGen repository. Matching was by model name; for the FcεRI, EGFR and BCR benchmark models it was
confirmed by their parameters (the BCR model is Barua et al. 2012 from RuleHub; the EGFR model is BioNetGen's
`Models2/egfr_net.bngl`, mirrored in RuleHub). Many of these models are distributed byte-identically by more than one
of these collections; all of them are listed here, so every licence that could apply is covered. Most files in
`models/` are not the upstream `.bngl` files themselves but networks (`.net`) or BioNetGen XML generated from them by
BioNetGen 2.9.3, some with changed initial amounts (for example `egfr_x0.01`, `fceri_x100`).

Models with no upstream match (the energy-pattern test models `en_*`, the `profile/` and `speed/` chains, the
kinetic-proofreading models in `models/kpr/`, `tr_distinct`, and the small test networks `birth_death`, `schlogl`,
`gate_fn`, `fn_test`, `toggle2_fn`, `sir_ring_*`, `growing_cell`, `reset_immigration_death`) are marked "none found" in
the table and are taken to be written for ezgillespz.

**ExMISA.** `models/exmisa.net` is the reaction network BioNetGen 2.9.3 generates from the ExMISA gene switch in WEBNG
(`tests/test.bngl` in [RuleWorld/webng](https://github.com/RuleWorld/webng), as at commit c44ee31d; same species,
rules and parameters). WEBNG is under the MIT licence, below.

**WEBNG.** Three files in `benchmarks/westpa_compare/sim/` are adapted from WEBNG
([RuleWorld/webng](https://github.com/RuleWorld/webng)): `bngsim_propagator.py` (its libRoadRunner propagator, with
bngsim in place of libRoadRunner), `restart_plugin.py` (its restart plugin) and `system_voronoi.py` (the system file
`webng setup` writes for adaptive Voronoi binning). Each file's first lines say what was changed.
`data/ensemble_iter40.npy` holds 3,400 walker states from iteration 40 of a WEBNG run of the ExMISA model. WEBNG's licence
(added to the repository on 24 December 2026, commit 169e1ee8), which also covers the ExMISA model above:

> MIT License
>
> Copyright (c) 2019-2026 James R. Faeder
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

**fdlibm.** The deterministic elementary functions in `ezgillespz/nf/dmath.py` (exp, log, sin, cos, atan), and the
Metal and HIP kernel text generated from them, are translations of fdlibm's routines and carry its coefficient
tables. fdlibm's notice:

> Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
> Developed at SunPro, a Sun Microsystems, Inc. business.
> Permission to use, copy, modify, and distribute this software is freely granted, provided that this notice is
> preserved.

**The bngsim method.** The reaction-centred kernel (`ezgillespz/network.py`) uses the same method as bngsim's SSA:
Gillespie's direct method with a dependency graph and a sum tree over the propensities. It is a new implementation of
that method (Numba, fixed-point integer propensities, one flat tree per walker), not a translation of bngsim's C++
code, so it carries no bngsim notice of its own. bngsim is credited in the README; its notice below covers the four
bngsim benchmark models.

bngsim is also an optional dependency (`pip install ezgillespz[reference]`). It is installed from its own distribution
and is not included here.

---

## BNG3

Source: https://github.com/RuleWorld/bng3

```
MIT License

Copyright (c) 2024-2026 BioNetGen Development Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The BNG3 lexer grammar says it was ported from [RuleWorld/BNGParser](https://github.com/RuleWorld/BNGParser).

## RuleHub

Source: https://github.com/RuleWorld/RuleHub (commit 479d6d62)

```
MIT License

Copyright (c) 2018 

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## RuleMonkey

Source: https://github.com/richardposner/RuleMonkey (commit 0f701125)

```
MIT License

Copyright (c) 2026 Bill Hlavacek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## BNGL-Models

Source: https://github.com/wshlavacek/BNGL-Models (commit 81c90d8f)

The models marked BNGL-Models in `models/PROVENANCE.csv` are adapted from "BNGL-Models" by Bill Hlavacek
(https://github.com/wshlavacek/BNGL-Models), © 2026 Bill Hlavacek, licensed under the Creative Commons Attribution
4.0 International License (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.

Changes made: each model was converted by BioNetGen 2.9.3 from BNGL into BioNetGen XML and, for some, a generated
reaction network; some copies passed through bngsim's model corpus, which removed comments and reformatted them
without changing the model; some have changed initial amounts, as their file names show. These adapted files are
licensed under CC BY 4.0 as well, and not under the University of Pittsburgh licence.

## bngsim

Source: https://github.com/lanl/bngsim

```
This software is open source software available under the MIT license.

© 2026. Triad National Security, LLC. All rights reserved. This program was produced under U.S. Government contract
89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for
the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by
Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The
Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
license in this material to reproduce, prepare derivative works, distribute copies to the public, perform publicly
and display publicly, and to permit others to do so.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
