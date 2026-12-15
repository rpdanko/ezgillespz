@echo off
rem run_bench_colony_tools (writing, 8 Dec 2026): the Section 5 quorum colony timed on the desktop with the colony module
rem (GPU, CPU), BioNetGen run_network and NFsim, same model, starts and horizons. Needs an idle machine (a timing).
cd /d <project>\writing\ezg_colony\bngl_colony
<project>\gpu\.venv\Scripts\python.exe bench_colony_tools.py --threads 16
