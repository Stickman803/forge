@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "EXEC=%~dp0"
for %%I in ("%EXEC%..") do set "FORGE=%%~fI"
set "CHECK=%FORGE%\core\ops\check"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\mistral5"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -ferror-limit=30 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX"
if not defined FORGE_M5_KV8 set "FORGE_M5_KV8=1"
set "WARN=%WARN% -DFORGE_M5_KV8=%FORGE_M5_KV8%"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1 -DFORGE_HIP_BUILD_DLL=1"
set "CPUFLAGS=-mavx2 -mfma -mf16c -mavxvnni -Wno-unused-function -ftemplate-backtrace-limit=2"
set "INC=-I"%FORGE%" -I"%EXEC%.""

for %%A in (gfx1031 gfx1032) do (
  %CXX% %HIP% %CPUFLAGS% %INC% --offload-device-only -S --offload-arch=%%A -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_mistral5_backend.cu" -o "%OUT%\hip_mistral5_backend.%%A.s"
  if errorlevel 1 goto fail
  echo %%A hip_mistral5_backend device code OK
)

%CXX% %HIP% %CPUFLAGS% %INC% --offload-host-only -c --offload-arch=gfx1031 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_mistral5_backend.cu" -o "%OUT%\hip_mistral5_backend.obj"
if errorlevel 1 goto fail
echo host hip_mistral5_backend.obj OK

python -B -c "import pathlib,re,sys; out=pathlib.Path(sys.argv[1]); chk=pathlib.Path(sys.argv[2]); sys.path.insert(0,str(chk)); import args_check,isa_check; args_check.OUT=out; isa_check.code=lambda n,c:(out/f'{n}.{c}.s').read_text(); ba=args_check.check('hip_mistral5_backend'); known=isa_check.known(); bi=sum(isa_check.check('hip_mistral5_backend',c,known) for c in isa_check.CHIPS); sp=[sum(int(re.search(rf'\.{k}:\s+(\d+)',b)[1]) for b in bs for k in ('vgpr_spill_count','sgpr_spill_count','private_segment_fixed_size')) for c in isa_check.CHIPS for t in [(out/f'hip_mistral5_backend.{c}.s').read_text()] for bs in [re.findall(r'\n  - (?=\.a)(.*?)(?=\n  - \.a|\n\.\.\.)',t[t.index('amdhsa.kernels:'):],re.S)] if not print(c,'spills:','kernels='+str(len(bs)),'max_vgpr='+str(max(int(re.search(r'\.vgpr_count:\s+(\d+)',b)[1]) for b in bs)),'max_sgpr='+str(max(int(re.search(r'\.sgpr_count:\s+(\d+)',b)[1]) for b in bs)),'vs='+str(sum(int(re.search(r'\.vgpr_spill_count:\s+(\d+)',b)[1]) for b in bs)),'ss='+str(sum(int(re.search(r'\.sgpr_spill_count:\s+(\d+)',b)[1]) for b in bs)),'priv='+str(sum(int(re.search(r'\.private_segment_fixed_size:\s+(\d+)',b)[1]) for b in bs)))]; sys.exit(bool(ba+bi+sum(sp)))" "%OUT%" "%CHECK%"
if errorlevel 1 goto fail

%CXX% %HIP% %CPUFLAGS% %INC% -shared --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_mistral5_backend.cu" -o "%OUT%\forge_hip_mistral5.dll" -L"%R%\lib" -lamdhip64
if errorlevel 1 goto fail
echo linked forge_hip_mistral5.dll OK

%CXX% %WARN% %CPUFLAGS% -O2 "-I%CHECK%\lanes" %INC% "%EXEC%test_mistral5_dll.cpp" -o "%OUT%\test_mistral5_dll.exe"
if errorlevel 1 goto fail
echo built test_mistral5_dll.exe OK

%CXX% %WARN% %CPUFLAGS% -O2 "-I%CHECK%\lanes" "%EXEC%models\mistral5\test_mistral.cpp" -o "%OUT%\test_mistral.exe"
if errorlevel 1 goto fail
echo built test_mistral.exe OK

echo VPDPBUSD_DLL:
"%R%\lib\llvm\bin\llvm-objdump.exe" -d "%OUT%\forge_hip_mistral5.dll" | "%SystemRoot%\System32\findstr.exe" /i "vpdpbusd" | "%SystemRoot%\System32\find.exe" /c /v ""
echo VPDPBUSD_TEST_MISTRAL:
"%R%\lib\llvm\bin\llvm-objdump.exe" -d "%OUT%\test_mistral.exe" | "%SystemRoot%\System32\findstr.exe" /i "vpdpbusd" | "%SystemRoot%\System32\find.exe" /c /v ""
echo BUILD_EXIT=0
exit /b 0

:fail
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
