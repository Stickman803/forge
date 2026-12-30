@echo off
setlocal
call "%~dp0..\..\env.bat" || exit /b 1
set "OPS=%~dp0"
if not defined OUT set "OUT=%FORGE_HOME%\ops"
set "WHAT=%~1"
if "%WHAT%"=="" set "WHAT=all"
set "ONLY=%~2"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 -D__HIP_PLATFORM_AMD__=1"
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -ferror-limit=30 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX"
if "%WHAT%"=="golden" goto golden
if "%WHAT%"=="host" goto host
if "%WHAT%"=="layers" goto layers
if "%WHAT%"=="pair" goto pair
if "%WHAT%"=="kda" goto kda
if "%WHAT%"=="twobit" goto twobit
call :compile ops device_check.cu
if errorlevel 1 goto end
:pair
call :compile tp tp_device.cu
if errorlevel 1 goto end
call :trace tp tp_device.cu
if errorlevel 1 goto end
call :trace tp_control tp_control.cu
if errorlevel 1 goto end
python -B "%OPS%check\peer_check.py"
if errorlevel 1 goto end
python -B "%OPS%check\args_check.py" tp
if errorlevel 1 goto end
python -B "%OPS%check\isa_check.py" tp
if errorlevel 1 goto end
if "%WHAT%"=="pair" (
  set "ONLY=pair"
  goto host
)
:layers
call :compile layers layer_device.cu
if errorlevel 1 goto end
call :compile control control.cu
if errorlevel 1 goto end
set "NAMES=ops layers"
if "%WHAT%"=="layers" set "NAMES=layers"
python -B "%OPS%check\args_check.py" %NAMES%
if errorlevel 1 goto end
python -B "%OPS%check\isa_check.py" %NAMES%
if errorlevel 1 goto end
if "%WHAT%"=="layers" goto end
if "%WHAT%"=="device" goto end
:host
%CXX% %WARN% -Wno-unused-function -ftemplate-backtrace-limit=2 -O2 -mavx2 -mfma -mf16c "-I%OPS%check\lanes" "%OPS%check\host_check.cpp" "%OPS%check\norms_check.cpp" "%OPS%check\attn_check.cpp" "%OPS%check\deltanet_check.cpp" "%OPS%check\moe_check.cpp" "%OPS%check\gemm_i4_check.cpp" "%OPS%check\steps_check.cpp" "%OPS%check\split_check.cpp" "%OPS%check\tp_check.cpp" -o "%OUT%\host_check.exe"
if errorlevel 1 goto end
"%OUT%\host_check.exe" %ONLY%
if errorlevel 1 goto end
if not "%ONLY%"=="" goto end
:golden
%CXX% %WARN% -Wno-unused-function -ftemplate-backtrace-limit=2 -O2 -mavx2 -mfma -mf16c "-I%OPS%check\lanes" "%OPS%check\layer_check.cpp" -o "%OUT%\layer_check.exe"
if errorlevel 1 goto end
python -B "%OPS%check\layer_golden.py" "%OUT%\layer_check.exe"
if errorlevel 1 goto end
if not "%WHAT%"=="all" goto end
:kda
call :extra kda kda_device.cu kda_check.cpp %FORGE_KDA_LAYER%
if errorlevel 1 goto end
call :audit bench_kda
if errorlevel 1 goto end
if not "%WHAT%"=="all" goto end
:twobit
call :extra twobit ..\..\..\bench\bench_twobit.cu twobit_check.cpp
:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
:compile
for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% %WARN% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%OPS%check\%2" -o "%OUT%\%1.%%A.s"
  if errorlevel 1 exit /b 1
  echo %%A %1 code OK
)
%CXX% %HIP% %WARN% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h "%OPS%check\%2" -o "%OUT%\%1.obj"
exit /b %ERRORLEVEL%

:trace
for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% %WARN% --offload-device-only -emit-llvm -S -fno-discard-value-names --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%OPS%check\%2" -o "%OUT%\%1.%%A.ll"
  if errorlevel 1 exit /b 1
)
exit /b 0

:extra
call :compile %1 %2
if errorlevel 1 exit /b 1
python -B "%OPS%check\args_check.py" %1
if errorlevel 1 exit /b 1
python -B "%OPS%check\isa_check.py" %1
if errorlevel 1 exit /b 1
%CXX% %WARN% -Wno-unused-function -ftemplate-backtrace-limit=2 -O2 -mavx2 -mfma -mf16c "-I%OPS%check\lanes" "%OPS%check\%3" -o "%OUT%\%1_check.exe"
if errorlevel 1 exit /b 1
"%OUT%\%1_check.exe" %4
exit /b %ERRORLEVEL%

:audit
call :compile %1 ..\..\..\bench\%1.cu
if errorlevel 1 exit /b 1
python -B "%OPS%check\args_check.py" %1
if errorlevel 1 exit /b 1
python -B "%OPS%check\isa_check.py" %1
exit /b %ERRORLEVEL%
