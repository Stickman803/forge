@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "EXEC=%~dp0"
set "FORGE=%EXEC%.."
set "CHECK=%FORGE%\core\ops\check"
set "OUT=%~1"
if "%OUT%"=="" (
  echo usage: build_stage4_inkling.bat OUT_DIR
  exit /b 2
)
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX=%R%\lib\llvm\bin\clang++.exe"
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1"
set "NAME=stage4_inkling_check"
set "SRC=%EXEC%stage4_inkling_check.cpp"
python -B "%FORGE%\planner.py" inkling-2-mini --cards 3,6,12 --json "%OUT%\inkling_plan.json"
if errorlevel 1 goto end
python -B "%FORGE%\core\codegen.py" --out "%OUT%" --from-plan "%OUT%\inkling_plan.json" --ir "%FORGE%\specs\inkling-2-mini.json" --name inkling_2_mini
if errorlevel 1 goto end
for %%A in (gfx1031 gfx1032) do (
  "%CXX%" %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h -I "%FORGE%\core" -I "%OUT%" "%SRC%" -o "%OUT%\%NAME%.%%A.s"
  if errorlevel 1 goto end
  echo %%A %NAME% code OK
)
"%CXX%" %HIP% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h -I "%FORGE%\core" -I "%OUT%" "%SRC%" -o "%OUT%\%NAME%.obj"
if errorlevel 1 goto end
echo host %NAME%.obj OK
"%CXX%" %WARN% -Wno-unused-function -O3 -march=native -I "%CHECK%\lanes" -I "%FORGE%\core" -I "%OUT%" "%SRC%" -o "%OUT%\stage4_inkling_lanes.exe"
if errorlevel 1 goto end
echo lanes stage4_inkling_lanes.exe OK
python -B "%EXEC%stage4_check_asm.py" "%OUT%" "%NAME%" "%CHECK%"
if errorlevel 1 goto end
:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
