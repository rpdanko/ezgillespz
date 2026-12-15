@echo off
rem Points this clone's git hooks at the repository's .githooks folder (pre-push: no direct commits pushed to main).
rem Run once per clone. Undo: git config --unset core.hooksPath
cd /d "%~dp0.."
git config core.hooksPath .githooks
if errorlevel 1 (echo Could not set core.hooksPath & pause & exit /b 1)
echo Hooks installed: git uses .githooks\ in this clone (pre-push refuses a non-merge commit pushed to main).
pause
