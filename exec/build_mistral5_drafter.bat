@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "EXEC=%~dp0"
for %%I in ("%EXEC%..") do set "FORGE=%%~fI"
set "CHECK=%FORGE%\core\ops\check"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\mistral5_drafter"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -ferror-limit=30 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1 -DFORGE_HIP_BUILD_DLL=1"
set "CPUFLAGS=-mavx2 -mfma -mf16c -Wno-unused-function -ftemplate-backtrace-limit=2"
set "INC=-I"%FORGE%" -I"%EXEC%.""

for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% %CPUFLAGS% %INC% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_mistral5_drafter.cu" -o "%OUT%\hip_mistral5_drafter.%%A.s"
  if errorlevel 1 goto fail
  echo %%A hip_mistral5_drafter device code OK
)

%CXX% %HIP% %CPUFLAGS% %INC% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_mistral5_drafter.cu" -o "%OUT%\hip_mistral5_drafter.obj"
if errorlevel 1 goto fail
echo host hip_mistral5_drafter.obj OK

python -B "%EXEC%stage4_check_asm.py" "%OUT%" hip_mistral5_drafter "%CHECK%"
if errorlevel 1 goto fail

%CXX% %HIP% %CPUFLAGS% %INC% -shared --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_mistral5_drafter.cu" -o "%OUT%\forge_hip_mistral5_drafter.dll" -L"%R%\lib" -lamdhip64
if errorlevel 1 goto fail
echo linked forge_hip_mistral5_drafter.dll OK

%CXX% %WARN% %CPUFLAGS% -O2 "-I%CHECK%\lanes" %INC% "%EXEC%test_mistral5_drafter.cpp" -o "%OUT%\test_mistral5_drafter.exe"
if errorlevel 1 goto fail
echo built test_mistral5_drafter.exe OK

echo VPDPBUSD_DRAFTER_DLL:
"%R%\lib\llvm\bin\llvm-objdump.exe" -d "%OUT%\forge_hip_mistral5_drafter.dll" | "%SystemRoot%\System32\findstr.exe" /i "vpdpbusd" | "%SystemRoot%\System32\find.exe" /c /v ""
echo VPDPBUSD_TEST_DRAFTER:
"%R%\lib\llvm\bin\llvm-objdump.exe" -d "%OUT%\test_mistral5_drafter.exe" | "%SystemRoot%\System32\findstr.exe" /i "vpdpbusd" | "%SystemRoot%\System32\find.exe" /c /v ""
echo BUILD_EXIT=0
exit /b 0

:fail
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
