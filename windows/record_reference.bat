@echo off
rem Records the reproducibility fingerprints on this machine (the RTX 5060) as the reference that every ACCESS
rem system is compared with: hpc\reference\repro_rtx5060.json. A few minutes; keep the machine idle.
rem Every model and kernel runs on the CPU and the GPU from the same seeds; the two must already agree here.
rem Uses the repositorys .venv if windows\setup.bat made one, otherwise python on the PATH.
setlocal
cd /d "%~dp0\.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set HPC_TAG=rtx5060
"%PY%" benchmarks\repro_hash.py --devices cpu,gpu --out hpc\reference\repro_rtx5060.json
set CODE=%errorlevel%
echo.
if "%CODE%"=="0" (echo Reference recorded: CPU and GPU agree on every case.) else (echo repro_hash exited with %CODE%: 1 = some case differs between CPU and GPU, 2 = errors. See hpc\reference\repro_rtx5060.txt)
pause
exit /b %CODE%
