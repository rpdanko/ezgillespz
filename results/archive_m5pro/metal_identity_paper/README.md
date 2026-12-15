# Apple M5 Pro Metal Identity Runs for the manuscript (`si:identity`, Q21, Thinning)

Recorded CPU-vs-Metal bit-exact identity runs on **`main` (`0a0c8293b2e7`)** covering every kernel requested for the manuscript (Q21: rule-level on-the-fly kernel `nf/_metal_nf.py` and graph store `nf/_gstore_metal.py`, plus reaction-level kernels, energy/Arrhenius rate laws, gel-regime cooperative warp BFS, and `thin=True` / `exact_choice=True` on Metal).

## Hardware & Software Environment

- **Machine:** Apple M5 Pro (16 GPU cores, 16 CPU threads, Metal 4), `macOS-27.0.1-arm64`
- **Software:** Python 3.14.6, NumPy 2.4.6, Numba 0.68.0, `rbe` 0.6.0-dev.1, pytest 9.1.1
- **Measured commit:** `main` (`0a0c8293b2e7`) for `repro_hash_m5pro` and `feature_check_m5pro`; `0a0c8293b2e7` + `thinning.py:236-238` indentation fix (this change) for `companion_identity_m5pro`
- **Date:** 2026-12-05

## File Index

| File | Produced By | Summary |
|---|---|---|
| `repro_hash_m5pro.json` / `.txt` | `benchmarks/repro_hash.py --devices cpu,gpu --gstore ft_tlbr,edg_branched_polymer,ss_tlbr_rings,combo_symmetric_rings,ss_symmetric_homopoly,nf_linear_polymer,ss_long_polymer` | **46 / 46 SHA-256 identical (0 differ)** at 4,096 walkers × 3 segments: all 32 reaction-level cases across 11 networks (up to `fceri_gamma`, including functional rate laws `toggle2_fn` and `fceri_ji_fn`) + all 14 graph-store (`gstore`) cases across all 7 corpus gelation models in both `base` and `base+coop` (`gstore+coop == gstore` bit-for-bit on every model). |
| `feature_check_m5pro.txt` | `validation/nf/feature_check.py --parts 12` | **71 / 71 bit-identical (0 differ)** for the rule-level on-the-fly kernel (`LazyGpuEngine`, `nf/_metal_nf.py`): all **60** feature/functional/local-function cases (20 models × 3 configs, `lanes=8`, `tail=0`, 2,000 walkers × 2 segments) + all **11** `icore_check` cases on `fceri_x1`, `egfr_x1`, `bcr_x0.1`, `tcr` (2,000 walkers × 2 compacted segments, both `GPU linear` and `GPU indexed`). |
| `companion_identity_m5pro.json` / `.txt` | Companion identity suite (Parts A–D) | **90 / 90 unflagged bit-identical (0 differ):** **A (Energy/Arrhenius):** 27 / 27 identical (`lanes=8`, `tail=0`, 2,000 walkers × 2 segments). **B1 (1-lane on-the-fly, `tail=0`):** 12 / 12 identical (`fceri_x1`, `egfr_x1`, `bcr_x0.1`, `tcr` × `generated/scan`, `incr/scan`, `incr/bitmap`). **B2 (Cooperative G-lane on-the-fly, `tail=0` forced):** 11 / 11 identical (22 / 22 Metal runs, zero CPU tail handoff). **C (Graph store above gel point, all 5 variants):** 20 / 20 identical across `ft_tlbr` gel (`×1`, `×10`) and `edg_branched_polymer` (`×10`, `×100`), largest complexes up to 974 molecules and up to 42,913 cooperative warp BFS handoffs. **D (Thinning & `exact_choice`, 4,096 walkers, all 4 network kernels):** 20 / 20 unflagged bit-identical across `b1` ($2^3$, `exact=False/True`) and `erk_activation` ($2^{40}$ and $2^{46}$, `exact=False/True`). |

## Key Findings

1. **Rule-level kernel on the fly (`nf/_metal_nf.py`, Q21):**
   - **110 / 110** cases bit-identical to CPU across the full protocol (`60` feature/functional/local-function cases + `27` energy/Arrhenius cases + `12` 1-lane cases with `tail=0` + `11` cooperative G-lane `icore_check` cases run both with default tail and with `tail=0` forced across both `linear` and `indexed` core pick), with **0** discrepancies.
2. **Graph store (`nf/_gstore_metal.py`, Q21):**
   - **14 / 14** `repro_hash.py --gstore` cases SHA-256 identical to CPU across all 7 corpus gelation models (4,096 walkers × 3 segments, `base` and `base+coop`, 75.8M events total).
   - **20 / 20** gel-regime cases bit-identical to CPU across all 5 Metal variants (`base`, `base+uf`, `base+delta+coop`, `base+uf+coop`, `leaf+delta+uf+coop`) on `ft_tlbr` gel (`×1`, `×10`; max complex 769) and `edg_branched_polymer` (`×10`, `×100`; max complex 974), exercising up to 42,913 cooperative warp connectivity searches per run.
3. **Reaction-level kernels + thinning (`si:identity` & `si:thinning`):**
   - **32 / 32** `repro_hash.py` reaction-level cases SHA-256 identical to CPU (11 networks up to `fceri_gamma`, 4,096 walkers × 3 segments).
   - **20 / 20** `thin=True` / `exact_choice` cases (`b1` at $2^3$, `erk_activation` at $2^{40}$ and $2^{46}$, 4,096 walkers × 4 kernels) unflagged and bit-identical on Metal vs CPU.
   - `tests/test_thinning.py` passes **40 / 40** on Metal (1 CUDA-only PTX test skipped).
4. **Fixes included in this change:**
   - **`ezgillespz/thinning.py:236-238` (`compact` + `exact_choice=True` on CPU, CUDA, and Metal):** Fixed 24-vs-28-space indentation mismatch when patching `r2 = mulhi(z3, Uc[leaf] + hx + BX[i, 2 * sl])` in `compact_kernel.walk5` (previously swallowed `if r2 < Uc[leaf]:` inside `if lmr_lo < lmr_t:`, causing `flag='badsel'` on multi-reaction species). Tightened `_same()` in `tests/test_thinning.py` to assert `flag is None` and added multi-reaction `exact_choice=True` regression coverage.
   - **`tests/test_metal_nf_gstore.py:64`:** Updated after sweep 1 Dec F2 (`3011961`) to assert `ValueError` for `tau ∈ {-1.0, nan, inf}` instead of passing `-1.0` as a valid segment.
   - **`tests/test_metal_generated_params.py:63-78`:** Updated after audit 1 Dec A2 (`1b690ab`) to reflect that `CpuEngineG` flags `flag="count"` via host `_sk.count_wraps` when `counts=False`, whereas `GpuEngineG` on Metal intentionally skips `_sk.count_wraps` (`codegen_kernel.py:2904`).

## Reproduction Commands

```bash
.venv/bin/python benchmarks/repro_hash.py --devices cpu,gpu \
    --gstore ft_tlbr,edg_branched_polymer,ss_tlbr_rings,combo_symmetric_rings,ss_symmetric_homopoly,nf_linear_polymer,ss_long_polymer \
    --out results/archive_m5pro/metal_identity_paper/repro_hash_m5pro.json

.venv/bin/python validation/nf/feature_check.py --parts 12 \
    --out archive_m5pro/metal_identity_paper/feature_check_m5pro.txt

EZGILLESPZ_RUN_METAL_RULE_QUAL=1 .venv/bin/pytest -v -rs \
    tests/test_metal_rule_qualification.py tests/test_metal_nf_lazy.py tests/test_gstore.py tests/test_nf.py tests/test_thinning.py
```
