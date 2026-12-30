@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "EXEC=%~dp0"
for %%I in ("%EXEC%..") do set "FORGE=%%~fI"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\glimmer3_unified"
set "CHECK=%FORGE%\core\ops\check"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -ferror-limit=30 -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1 -DFORGE_HIP_BUILD_DLL=1"
set "INC=-I"%FORGE%\sched" -I"%EXEC%.""

for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_glimmer_3card_unified.cu" -o "%OUT%\hip_glimmer_3card_unified.%%A.s"
  if errorlevel 1 goto end
  echo %%A hip_glimmer_3card_unified code OK
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%CHECK%\control.cu" -o "%OUT%\control.%%A.s"
  if errorlevel 1 goto end
)

%CXX% %HIP% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_glimmer_3card_unified.cu" -o "%OUT%\hip_glimmer_3card_unified.obj"
if errorlevel 1 goto end

python -B "%EXEC%check_unified_3card.py" "%OUT%" "%CHECK%"
if errorlevel 1 goto end

%CXX% %HIP% -shared --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_glimmer_3card_unified.cu" -o "%OUT%\forge_hip_glimmer3_unified.dll" -L"%R%\lib" -lamdhip64
if errorlevel 1 goto end

%CXX% -O2 %WARN% %INC% "%EXEC%test_unified_3card.cpp" -o "%OUT%\test_unified_3card.exe"
if errorlevel 1 goto end

%CXX% %WARN% -Wno-unused-function -O3 -march=native -DFORGE_LANES=1 "-I%CHECK%\lanes" "-I%FORGE%\core" "-I%EXEC%." "%EXEC%test_unified_3card.cpp" -o "%OUT%\test_unified_3card_lanes.exe"
if errorlevel 1 goto end

:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
