@echo off
rem Build the teacher-forced quality gate against a finished qf_build.py build directory.
rem usage: build_tf_gate.bat <build-dir>   (the v7-<date>-<id> folder that contains src\ and cmake\)
setlocal
if "%~1"=="" ( echo usage: %~nx0 ^<build-dir^> & exit /b 2 )
set S=%~1\src
set B=%~1\cmake
rem run from an "x64 Native Tools Command Prompt for VS 2022", or set VCVARS=<path to vcvars64.bat>
if defined VCVARS call "%VCVARS%" >nul
cd /d "%~dp0"
cl /nologo /O2 /std:c++17 /EHsc /MD /I"%S%\include" /I"%S%\common" /I"%S%\ggml\include" /I"%S%\vendor" tf_gate.cpp /Fe:tf_gate.exe /link "%B%\src\llama.lib" "%B%\common\llama-common.lib" "%B%\common\llama-common-base.lib" "%B%\ggml\src\ggml.lib" "%B%\ggml\src\ggml-base.lib"
exit /b %errorlevel%
