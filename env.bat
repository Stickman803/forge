@echo off
if not defined FORGE_HOME for %%I in ("%~dp0build") do set "FORGE_HOME=%%~fI"
if not defined FORGE_ROCM if defined HIP_PATH set "FORGE_ROCM=%HIP_PATH%"
if not defined FORGE_ROCM (
  echo Set FORGE_ROCM to a ROCm/HIP SDK root, the folder that holds lib\llvm\bin\clang++.exe. 1>&2
  exit /b 1
)
if "%FORGE_ROCM:~-1%"=="\" set "FORGE_ROCM=%FORGE_ROCM:~0,-1%"
set "FORGE_ROCM=%FORGE_ROCM:/=\%"
set "R=%FORGE_ROCM%"
if not exist "%R%\lib\llvm\bin\clang++.exe" (
  echo No lib\llvm\bin\clang++.exe under "%R%". 1>&2
  exit /b 1
)
if not defined FORGE_VCVARS set "FORGE_VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCToolsVersion if exist "%FORGE_VCVARS%" call "%FORGE_VCVARS%" >nul 2>&1
exit /b 0
