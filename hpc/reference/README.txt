repro_rtx5060.json goes here: run windows\record_reference.bat on the RTX 5060 machine (after applying fixes/0001).
Suite A on every ACCESS system compares its fingerprints with this file.

repro_rtx5070ti.json / .txt: the same suite on the RTX 5070 Ti (desktop), run with
--reference repro_rtx5060.json, package at 8f6e3a9 (10 Oct 2026; the
.txt header says "commit ?" because git was not on the runner's PATH, the .json's git.describe names 8f6e3a9).
Result: 32 cases CPU = GPU, 64 comparisons with the 5060 reference, 0 differ.

Since 6 Dec 2026 repro_rtx5070ti.json is the reference (gate step 5, the nightly, sites.env): it pins the 11
models and the two gstore cases (gstore:ft_tlbr, gstore:edg_branched_polymer), which repro_rtx5060.json never held,
and repro_hash --reference now fails on a case the reference lacks. The 5060 file is kept; it equals the 5070 Ti file
on every case it holds.
