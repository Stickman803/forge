@echo off
setlocal
call "%~dp0..\..\..\env.bat" || exit /b 1
set "ROOT=%~dp0"
for %%I in ("%ROOT%..\..\..") do set "FORGE=%%~fI"
set "CHECK=%FORGE%\core\ops\check"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\mistral"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -ferror-limit=30 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1"
set "CPUFLAGS=-mavx2 -mfma -mf16c -mavxvnni -Wno-unused-function -ftemplate-backtrace-limit=2"
for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%ROOT%real_mistral.cpp" -o "%OUT%\real_mistral.%%A.s"
  if errorlevel 1 goto fail
  echo %%A real_mistral device code OK
)
%CXX% %HIP% --offload-host-only -c --offload-arch=gfx1031 %CPUFLAGS% -isystem "%R%\include" -include hip/hip_runtime.h "%ROOT%real_mistral.cpp" -o "%OUT%\real_mistral.obj"
if errorlevel 1 goto fail
echo host real_mistral.obj OK
python -B -c "import pathlib,re,sys; out=pathlib.Path(sys.argv[1]); chk=pathlib.Path(sys.argv[2]); sys.path.insert(0,str(chk)); import args_check,isa_check; args_check.OUT=out; isa_check.code=lambda n,c:(out/f'{n}.{c}.s').read_text(); ba=args_check.check('real_mistral'); known=isa_check.known(); bi=sum(isa_check.check('real_mistral',c,known) for c in isa_check.CHIPS); sys.exit(bool(ba+bi))" "%OUT%" "%CHECK%"
if errorlevel 1 goto fail
%CXX% %HIP% --offload-arch=gfx1031 --offload-arch=gfx1032 %CPUFLAGS% -isystem "%R%\include" -include hip/hip_runtime.h "%ROOT%real_mistral.cpp" -o "%OUT%\real_mistral.exe" -L"%R%\lib" -lamdhip64
if errorlevel 1 goto fail
echo linked real_mistral.exe OK
%CXX% %WARN% %CPUFLAGS% -O2 "-I%CHECK%\lanes" "%ROOT%real_mistral.cpp" -o "%OUT%\real_mistral_lanes.exe"
if errorlevel 1 goto fail
echo built real_mistral_lanes.exe OK
%CXX% %WARN% %CPUFLAGS% -O2 "-I%CHECK%\lanes" "%ROOT%test_mistral.cpp" -o "%OUT%\test_mistral.exe"
if errorlevel 1 goto fail
echo built test_mistral.exe OK
echo BUILD_EXIT=0
exit /b 0
:fail
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
