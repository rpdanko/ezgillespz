@echo off
rem Runs a script of this repository with the .venv made by windows\setup.bat, from the repository folder.
rem   windows\run.bat examples\01_first_simulation.py --device gpu
rem   windows\run.bat benchmarks\net_bench.py --quick
rem   windows\run.bat -m pytest tests
rem Keep the machine otherwise idle while GPU benchmarks run: the display shares the GPU and the timings are wall-clock.
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (echo Run windows\setup.bat first. & pause & exit /b 1)
".venv\Scripts\python.exe" %*
set CODE=%errorlevel%
echo.
if not "%CODE%"=="0" echo The script stopped with an error ^(code %CODE%^). If it wrote one, results\error_log.txt has the details.
pause
exit /b %CODE%
