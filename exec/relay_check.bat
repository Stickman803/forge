@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "EXEC=%~dp0"
set "CHECK=%~dp0..\core\ops\check"
if not defined OUT set "OUT=%FORGE_HOME%\ops"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1"
set "THIRD=-DFORGE_THIRD=3584 -DFORGE_THIRD_HEAD=36864"
set "NAME=relay"
set "SRC=relay_device.cu"
set "EXE=relay_check"
set "END=exe"
if "%~1"=="real" (
  set "NAME=real_layer"
  set "SRC=real_layer.cpp"
  set "EXE=real_layer"
  goto device
)
if "%~1"=="pair" (
  set "NAME=real_pair"
  set "SRC=real_pair.cpp"
  set "EXE=real_pair"
  goto device
)
if "%~1"=="split" (
  set "NAME=real_split"
  set "SRC=real_split.cpp"
  set "EXE=real_split"
  goto device
)
if "%~1"=="serve" (
  set "NAME=split_serve"
  set "SRC=hip_split_backend.cu"
  set "EXE=forge_hip_split"
  set "END=dll"
  set "HIP=%HIP% -DFORGE_HIP_BUILD_DLL=1"
  goto device
)
if "%~1"=="split3" (
  set "NAME=real_split3"
  set "SRC=real_split.cpp"
  set "EXE=real_split3"
  set "HIP=%HIP% %THIRD%"
  goto device
)
if "%~1"=="serve3" (
  set "NAME=split_serve3"
  set "SRC=hip_split_backend.cu"
  set "EXE=forge_hip_split3"
  set "END=dll"
  set "HIP=%HIP% -DFORGE_HIP_BUILD_DLL=1 %THIRD%"
  goto device
)
if "%~1"=="scan" (
  set "NAME=scan_bench"
  set "SRC=..\bench\scan_bench.cu"
  set "EXE=scan_bench"
  set "HIP=%HIP% -DFORGE_HIP_BUILD_DLL=1 %THIRD%"
  goto device
)
if "%~1"=="slab" (
  set "NAME=bench_vram_slab"
  set "SRC=..\bench\bench_vram_slab.cu"
  set "EXE=bench_vram_slab"
  goto device
)
if "%~1"=="read3" (
  set "NAME=split_read3"
  set "SRC=hip_split_read.cu"
  set "EXE=forge_hip_split_read3"
  set "END=dll"
  set "HIP=%HIP% -DFORGE_HIP_BUILD_DLL=1 %THIRD%"
  goto device
)
if "%~1"=="split3_lanes" (
  %CXX% %WARN% -Wno-unused-function -O3 -march=native %THIRD% "-I%CHECK%\lanes" "%EXEC%real_split.cpp" -o "%OUT%\real_split3_lanes.exe"
  goto end
)
if "%~1"=="split_lanes" (
  %CXX% %WARN% -Wno-unused-function -O3 -march=native "-I%CHECK%\lanes" "%EXEC%real_split.cpp" -o "%OUT%\real_split_lanes.exe"
  goto end
)
if "%~1"=="lanes" (
  %CXX% %WARN% -Wno-unused-function -O3 -march=native "-I%CHECK%\lanes" "%EXEC%real_pair.cpp" -o "%OUT%\real_pair_lanes.exe"
  goto end
)
if "%~1"=="rollover" (
  %CXX% %HIP% --offload-arch=gfx1031 -no-hip-rt -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%test_rollover.cpp" -o "%OUT%\test_rollover.exe"
  if errorlevel 1 goto end
  "%OUT%\test_rollover.exe"
  goto end
)
if "%~1"=="device" goto device
%CXX% %WARN% -O2 "%EXEC%relay_check.cpp" -o "%OUT%\relay_host_check.exe"
if errorlevel 1 goto end
"%OUT%\relay_host_check.exe"
if errorlevel 1 goto end
if "%~1"=="host" goto end
:device
if "%END%"=="dll" set "SHARED=-shared"
for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%%SRC%" -o "%OUT%\%NAME%.%%A.s"
  if errorlevel 1 goto end
  echo %%A %NAME% code OK
)
%CXX% %HIP% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%%SRC%" -o "%OUT%\%NAME%.obj"
if errorlevel 1 goto end
python -B "%CHECK%\args_check.py" %NAME%
if errorlevel 1 goto end
python -B "%CHECK%\isa_check.py" %NAME%
if errorlevel 1 goto end
%CXX% %HIP% %SHARED% --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%%SRC%" -o "%OUT%\%EXE%.%END%" -L%R%\lib -lamdhip64
:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
