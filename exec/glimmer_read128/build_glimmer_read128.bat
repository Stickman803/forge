@echo off
setlocal
call "%~dp0..\..\env.bat" || exit /b 1
set "DIR=%~dp0"
for %%I in ("%DIR%..\..") do set "FORGE=%%~fI"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\glimmer_read128"
set "CHECK=%FORGE%\core\ops\check"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1"

for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%DIR%glimmer_read128_device.cu" -o "%OUT%\glimmer_read128.%%A.s"
  if %ERRORLEVEL% neq 0 goto end
  echo %%A glimmer_read128 code OK
)
%CXX% %HIP% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h "%DIR%glimmer_read128_device.cu" -o "%OUT%\glimmer_read128.obj"
if %ERRORLEVEL% neq 0 goto end

python -B "%DIR%check_read128.py" "%OUT%" "%CHECK%"
if %ERRORLEVEL% neq 0 goto end

%CXX% %WARN% -Wno-unused-function -O2 -mavx2 -mfma -mf16c "-I%CHECK%\lanes" "-I%FORGE%\core" "-I%DIR%." "%DIR%glimmer_read128_check.cpp" -o "%OUT%\glimmer_read128_check.exe"
if %ERRORLEVEL% neq 0 goto end
"%OUT%\glimmer_read128_check.exe"
if %ERRORLEVEL% neq 0 goto end

%CXX% %HIP% -DFORGE_READ128_BUILD_DLL=1 -shared --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%DIR%glimmer_read128_bench.cu" -o "%OUT%\forge_glimmer_read128.dll" -L"%R%\lib" -lamdhip64
if %ERRORLEVEL% neq 0 goto end

%CXX% %HIP% -DFORGE_READ128_BUILD_EXE=1 --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%DIR%glimmer_read128_bench.cu" -o "%OUT%\forge_glimmer_read128_bench.exe" -L"%R%\lib" -lamdhip64
if %ERRORLEVEL% neq 0 goto end

:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
