@echo off
rem Creates .venv (Python 3.13) in the repository folder and installs everything in requirements.txt.
rem Uses uv to fetch Python 3.13 if it is not installed. Run once; then use windows\run.bat.
setlocal
cd /d "%~dp0\.."
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY (
  echo Python was not found. Install Python 3.10-3.13 from python.org, then run this file again.
  pause & exit /b 1
)
if exist ".venv\Scripts\python.exe" goto install
echo Creating .venv with Python 3.13 ...
%PY% -m pip install --user uv > setup_log.txt 2>&1
%PY% -m uv venv --python 3.13 .venv >> setup_log.txt 2>&1
if errorlevel 1 (
  echo uv could not create the environment; trying the Python on PATH ^(must be 3.10-3.13^) ...
  %PY% -m venv .venv >> setup_log.txt 2>&1 || (echo Could not create .venv; see setup_log.txt & pause & exit /b 1)
)
:install
echo Installing numpy, numba, numba-cuda with the CUDA 12 libraries, bngsim and pytest (a few hundred MB, first time only) ...
%PY% -m uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt >> setup_log.txt 2>&1
if errorlevel 1 ".venv\Scripts\python.exe" -m pip install -r requirements.txt >> setup_log.txt 2>&1
if errorlevel 1 (echo The install failed; see setup_log.txt & pause & exit /b 1)
".venv\Scripts\python.exe" -c "import ezgillespz as gg; print('ezgillespz', gg.__version__, '- GPU available:', gg.gpu_available())"
echo Done. Try:  windows\run.bat examples\01_first_simulation.py --device gpu
pause
