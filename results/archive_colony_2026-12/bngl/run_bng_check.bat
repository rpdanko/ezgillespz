@echo off
rem run_bng_check (writing, 8 Dec 2026): BioNetGen's SSA on the class-count colony networks against the colony module's
rem recorded results (colony\results_colony_paper_panels_b.txt section K, N 64 d_R 1/32; _c.txt N0 64 d_R 1/32 D_c 1/2).
rem Fixed colony to t 80.5 every 0.5 (hits the recorded grid 11.5, 23, ..., 80.5); dividing colony to t 30.
cd /d <project>\writing\ezg_colony\bngl_colony
set PY=<project>\gpu\.venv\Scripts\python.exe
%PY% run_bng.py colony_fixed_N64_dR1_32.net --n 64 --m0 33 --q0 357 --mu-thr 23 --tmax 80.5 --dt 0.5 --runs 8192 --threads 16 > results_bng_fixed_N64_dR1_32_big.txt 2>&1
if errorlevel 1 exit /b 1
%PY% run_bng.py colony_divide_N64_dR1_32_Dc1_2.net --n 64 --m0 33 --q0 357 --mu-thr 23 --pu 0.3533 --tmax 30 --dt 0.25 --runs 2048 --threads 16 --s0 16 > results_bng_divide_N64_dR1_32_Dc1_2_big.txt 2>&1
if errorlevel 1 exit /b 1
echo RESULT: done (compare with the recorded curves; no pass mark)
