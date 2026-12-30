@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "EXEC=%~dp0"
for %%I in ("%EXEC%..") do set "FORGE=%%~fI"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\qwen4"
set "CHECK=%FORGE%\core\ops\check"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -ferror-limit=30 -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1 -DFORGE_HIP_BUILD_DLL=1"
set "INC=-I"%FORGE%\sched" -I"%EXEC%.""

%CXX% -O2 %WARN% %INC% "%EXEC%forge_engine.cpp" -o "%OUT%\forge_engine.exe"
if errorlevel 1 goto end
%CXX% -O2 %WARN% %INC% "%EXEC%test_kv_spec_sampler.cpp" -o "%OUT%\test_kv_spec_sampler.exe"
if errorlevel 1 goto end

for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_qwen4_backend.cu" -o "%OUT%\hip_qwen4_backend.%%A.s"
  if errorlevel 1 goto end
  echo %%A hip_qwen4_backend code OK
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%CHECK%\control.cu" -o "%OUT%\control.%%A.s"
  if errorlevel 1 goto end
)
%CXX% %HIP% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_qwen4_backend.cu" -o "%OUT%\hip_qwen4_backend.obj"
if errorlevel 1 goto end

python -B -c "import pathlib,re,sys; out=pathlib.Path(sys.argv[1]); chk=pathlib.Path(sys.argv[2]); sys.path.insert(0,str(chk)); import args_check,isa_check; args_check.OUT=out; isa_check.code=lambda n,c:(out/f'{n}.{c}.s').read_text(); names=['hip_qwen4_backend']; ba=sum(map(args_check.check,names))+args_check.control(); known=isa_check.known(); bi=sum(isa_check.check(n,c,known) for n in names for c in isa_check.CHIPS)+isa_check.control(); sys.exit(bool(ba+bi))" "%OUT%" "%CHECK%"
if errorlevel 1 goto end

for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%models\qwen4\whole.cu" -o "%OUT%\whole.%%A.s"
  if errorlevel 1 goto end
)
python -B "%CHECK%\whole_check.py" "%OUT%"
if errorlevel 1 goto end
%CXX% %HIP% -march=native -c --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%models\qwen4\whole.cu" -o "%OUT%\whole.obj"
if errorlevel 1 goto end
%CXX% %HIP% -c --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_qwen4_backend.cu" -o "%OUT%\backend.obj"
if errorlevel 1 goto end
%CXX% -shared "%OUT%\backend.obj" "%OUT%\whole.obj" -o "%OUT%\forge_hip_qwen4.dll" -L"%R%\lib" -lamdhip64
if errorlevel 1 goto end

%CXX% %WARN% -Wno-unused-function -O3 -march=native "-I%CHECK%\lanes" "-I%FORGE%\core" "-I%EXEC%." "%EXEC%models\qwen4\real_qwen.cpp" -o "%OUT%\real_qwen_lanes.exe"
if errorlevel 1 goto end
%CXX% %WARN% -Wno-unused-function -O2 -march=native "-I%CHECK%\lanes" "%EXEC%test_sight.cpp" -o "%OUT%\test_sight.exe"
if errorlevel 1 goto end
"%OUT%\test_sight.exe"
if errorlevel 1 goto end

:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
