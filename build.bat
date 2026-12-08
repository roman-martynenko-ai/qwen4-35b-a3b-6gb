@echo off
setlocal DisableDelayedExpansion
where py.exe >nul 2>nul
if errorlevel 1 goto use_python
py.exe -3 "%~dp0qf_build.py" %*
exit /b %errorlevel%
:use_python
python.exe "%~dp0qf_build.py" %*
exit /b %errorlevel%
