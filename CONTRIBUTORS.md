# Contributors

ezgillespz is written by Robin P. Danko and Achyudhan Kutuva, with James R. Faeder; cite it as the LICENSE says.

This repository is published as snapshots of a development repository, so its commit history does not show who wrote
what. This file does.

The code, tests and documentation were written with the help of AI assistants (Claude, Anthropic; Gemini, Google;
ChatGPT, OpenAI) working under the authors' direction.

## Achyudhan Kutuva (akutuva21)

- **Apple Metal.** The GPU backend interface the engines share, the Metal runtime (buffer pool, batched dispatch) and the
  Python-to-Metal translator, with double-precision arithmetic in software; the Metal engines for the generated, compact,
  species-centred, reaction-centred and rule-level kernels, parameter sweeps, time-varying rates, growth and division,
  weighted ensemble, the score-carrying walkers, cloning, SBML events, reaction-diffusion, the network-free engine and
  the graph store; the Metal benchmarks and identity records.
- **CPU.** The native integer backend and the SIMD walker engine.
- **GPU workspaces.** Reuse of device memory across segments for the compact, generated and species-centred engines.
- **Rate constants per walker** on the compact kernel (`compact_params`).
- **Functional rates by thinning** on the compact kernel.
- **Graph store.** Rate constants per walker and rates that change in time, exactly by thinning (`nf.gstore_params`).
- **Weighted ensemble.** Custom and binless resampling (REVO, k-means) and nonlinear progress coordinates
  (`we_resamplers`).
- **Network-free analysis.** Dynamic influence networks (`nf.din`, `nf.lazy_din`) and rule-level causal traces
  (`nf.trace`).
- **Graph store with rings.** The per-event check of ring closure and ring opening (`nf.gstore_rings`) follows his work on
  BioNetGen.
- **Found:** rate constants below one fixed-point unit were rounded with a large error at a coarse scale; they are now
  rounded up and thinned.

The AMD backend builds on his Python-to-Metal translator and on his Metal kernels for reaction-diffusion, the
network-free engine and the graph store, which it converts.
