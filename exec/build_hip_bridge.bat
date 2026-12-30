@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "EXEC=%~dp0"
for %%I in ("%EXEC%..") do set "FORGE=%%~fI"
for %%I in ("%FORGE%\..") do set "ROOT=%%~fI"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\glimmer"
set "CHECK=%FORGE%\core\ops\check"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1 -DFORGE_HIP_BUILD_DLL=1"
set "INC=-I"%FORGE%\sched" -I"%EXEC%.""

%CXX% -O2 %WARN% %INC% "%EXEC%forge_engine.cpp" -o "%OUT%\forge_engine.exe"
if errorlevel 1 goto end
%CXX% -O2 %WARN% %INC% "%EXEC%test_kv_spec_sampler.cpp" -o "%OUT%\test_kv_spec_sampler.exe"
if errorlevel 1 goto end
if exist "%ROOT%\tests\test_drafter_host.cpp" (
  %CXX% -O2 %WARN% %INC% "%ROOT%\tests\test_drafter_host.cpp" -o "%OUT%\test_drafter_host.exe"
  if errorlevel 1 goto end
)

for %%U in (hip_glimmer_backend hip_glimmer_drafter) do (
  for %%A in (gfx1031 gfx1032) do (
    %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%%%U.cu" -o "%OUT%\%%U.%%A.s"
    if errorlevel 1 goto end
    echo %%A %%U code OK
  )
  %CXX% %HIP% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%%%U.cu" -o "%OUT%\%%U.obj"
  if errorlevel 1 goto end
)

python -B -c "import pathlib,re,sys; out=pathlib.Path(sys.argv[1]); chk=pathlib.Path(sys.argv[2]); sys.path.insert(0,str(chk)); import args_check,isa_check; args_check.OUT=out; isa_check.code=lambda n,c:(out/f'{n}.{c}.s').read_text(); names=['hip_glimmer_backend','hip_glimmer_drafter']; ba=sum(map(args_check.check,names)); known=isa_check.known(); bi=sum(isa_check.check(n,c,known) for n in names for c in isa_check.CHIPS); sys.exit(bool(ba+bi))" "%OUT%" "%CHECK%"
if errorlevel 1 goto end

%CXX% %HIP% -shared --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_glimmer_backend.cu" -o "%OUT%\forge_hip_glimmer.dll" -L"%R%\lib" -lamdhip64
if errorlevel 1 goto end

%CXX% %HIP% -shared --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_glimmer_drafter.cu" -o "%OUT%\forge_hip_drafter.dll" -L"%R%\lib" -lamdhip64
if errorlevel 1 goto end

if exist "%ROOT%\tests\test_hip_backend_lanes.cpp" (
  %CXX% %WARN% -Wno-unused-function -O2 "-I%CHECK%\lanes" "-I%FORGE%\core" "-I%EXEC%." "%ROOT%\tests\test_hip_backend_lanes.cpp" -o "%OUT%\test_hip_backend_lanes.exe"
  if errorlevel 1 goto end
)

if exist "%ROOT%\tests\test_drafter_lanes.cpp" (
  %CXX% %WARN% -Wno-unused-function -O2 "-I%CHECK%\lanes" "-I%FORGE%\core" "-I%EXEC%." "%ROOT%\tests\test_drafter_lanes.cpp" -o "%OUT%\test_drafter_lanes.exe"
  if errorlevel 1 goto end
)

:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
