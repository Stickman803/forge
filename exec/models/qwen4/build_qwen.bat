@echo off
setlocal
call "%~dp0..\..\..\env.bat" || exit /b 1
set "ROOT=%~dp0"
for %%I in ("%ROOT%..\..\..") do set "FORGE=%%~fI"
set "CHECK=%FORGE%\core\ops\check"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\qwen"
set "WHAT=%~2"
if "%WHAT%"=="" set "WHAT=all"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -ferror-limit=30 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1"
if "%WHAT%"=="lanes" goto lanes
if "%WHAT%"=="head" goto head
if "%WHAT%"=="indexer" goto indexer
if "%WHAT%"=="chunk" goto chunk
if "%WHAT%"=="reader" goto reader
if "%WHAT%"=="handover" goto handover
for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%ROOT%real_qwen.cpp" -o "%OUT%\real_qwen.%%A.s"
  if errorlevel 1 goto end
  echo %%A real_qwen code OK
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%CHECK%\control.cu" -o "%OUT%\control.%%A.s"
  if errorlevel 1 goto end
)
%CXX% %HIP% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h "%ROOT%real_qwen.cpp" -o "%OUT%\real_qwen.obj"
if errorlevel 1 goto end
python -B -c "import pathlib,re,sys; out=pathlib.Path(sys.argv[1]); chk=pathlib.Path(sys.argv[2]); sys.path.insert(0,str(chk)); import args_check,isa_check; args_check.OUT=out; isa_check.code=lambda n,c:(out/f'{n}.{c}.s').read_text(); ba=args_check.check('real_qwen')+args_check.control(); known=isa_check.known(); bi=sum(isa_check.check('real_qwen',c,known) for c in isa_check.CHIPS)+isa_check.control(); sys.exit(bool(ba+bi))" "%OUT%" "%CHECK%"
if errorlevel 1 goto end
%CXX% %HIP% --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%ROOT%real_qwen.cpp" -o "%OUT%\real_qwen.exe" -L"%R%\lib" -lamdhip64
if errorlevel 1 goto end
if "%WHAT%"=="device" goto end
:lanes
%CXX% %WARN% -Wno-unused-function -O3 -march=native "-I%CHECK%\lanes" "%ROOT%real_qwen.cpp" -o "%OUT%\real_qwen_lanes.exe"
if errorlevel 1 goto end
if "%WHAT%"=="lanes" goto end
:head
%CXX% %WARN% -Wno-unused-function -O3 -march=native "-I%CHECK%\lanes" "%ROOT%test_head.cpp" -o "%OUT%\test_qwen_head.exe"
if errorlevel 1 goto end
if "%WHAT%"=="head" goto end
:indexer
%CXX% %WARN% -Wno-unused-function -O3 -march=native "-I%CHECK%\lanes" "%ROOT%test_indexer.cpp" -o "%OUT%\test_indexer.exe"
if errorlevel 1 goto end
if "%WHAT%"=="indexer" goto end
:chunk
%CXX% %WARN% -Wno-unused-function -O3 -march=native "-I%CHECK%\lanes" "%ROOT%test_chunk.cpp" -o "%OUT%\test_chunk.exe"
if errorlevel 1 goto end
if "%WHAT%"=="chunk" goto end
:reader
%CXX% %WARN% -Wno-unused-function -O3 -march=native "-I%CHECK%\lanes" "%ROOT%test_reader.cpp" -o "%OUT%\test_reader.exe"
if errorlevel 1 goto end
if "%WHAT%"=="reader" goto end
:handover
%CXX% %WARN% -Wno-unused-function -O3 -march=native "-I%CHECK%\lanes" "%ROOT%test_handover.cpp" -o "%OUT%\test_handover.exe"
:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
