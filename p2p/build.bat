@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\p2p"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "FLAGS=-O3 -std=c++20 -mavx2 -D_CRT_SECURE_NO_WARNINGS"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -D__HIP_PLATFORM_AMD__=1 --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h"
for %%F in (peer ping ping2 exch bridge delay\hop delay\hop2 delay\keep delay\lay delay\lay2 delay\cpuin) do (
  %CXX% %HIP% %FLAGS% "%~dp0%%F.cpp" -o "%OUT%\%%~nF.exe" -L"%R%\lib" -lamdhip64 -ld3d12 -ldxgi
  if errorlevel 1 goto end
  echo %%F OK
)
for %%F in (lda delay\rambusy) do (
  %CXX% %FLAGS% "%~dp0%%F.cpp" -o "%OUT%\%%~nF.exe" -ld3d12 -ldxgi
  if errorlevel 1 goto end
  echo %%F OK
)
if not defined VULKAN_SDK goto end
for %%F in (echo2 echo3) do (
  "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.3 "%~dp0delay\%%F.comp" -o "%OUT%\%%F.spv"
  if errorlevel 1 goto end
)
for %%F in (awake push push2 push3 push4 vkin2) do (
  %CXX% %FLAGS% -I"%VULKAN_SDK%\Include" "%~dp0delay\%%F.cpp" -o "%OUT%\%%F.exe"
  if errorlevel 1 goto end
  echo %%F OK
)
:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
