@echo off
setlocal
call "%~dp0..\..\..\env.bat" || exit /b 1
set "ROOT=%~dp0"
for %%I in ("%ROOT%..\..\..") do set "FORGE=%%~fI"
set "CHECK=%FORGE%\core\ops\check"
set "WHAT=%~1"
if "%WHAT%"=="" set "WHAT=all"
set "OUT=%~2"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\minicpmo55"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -Wno-unused-function -fno-caret-diagnostics -ferror-limit=30 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -DFORGE_HIP_BUILD_DLL=1"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1 -march=native -isystem "%R%\include" -include hip/hip_runtime.h"
if "%WHAT%"=="all" (
  for %%T in (cells dll obj gfx1031 gfx1032 check lanes layers cardlayers bench ref parity) do call "%~f0" %%T "%OUT%" || exit /b 1
  exit /b 0
)
goto %WHAT%

:dll
%CXX% %HIP% -shared --offload-arch=gfx1031 "%ROOT%minicpmo55_dll.cu" -o "%OUT%\forge_minicpmo55.dll" -Wl,/implib:"%OUT%\forge_minicpmo55.lib" -L"%R%\lib" -lamdhip64
goto end

:gfx1031
:gfx1032
%CXX% %HIP% --offload-device-only -S --offload-arch=%WHAT% "%ROOT%minicpmo55_dll.cu" -o "%OUT%\minicpmo55.%WHAT%.s"
if errorlevel 1 goto end
%CXX% %HIP% --offload-device-only -S --offload-arch=%WHAT% "%CHECK%\control.cu" -o "%OUT%\control.%WHAT%.s"
goto end

:obj
%CXX% %HIP% --offload-host-only -c --offload-arch=gfx1031 "%ROOT%minicpmo55_dll.cu" -o "%OUT%\minicpmo55.obj"
goto end

:cells
%CXX% -std=c++20 -Wall -Wextra -Werror -O2 "%ROOT%test_minicpmo55_cells.cpp" -o "%OUT%\test_cells.exe" && "%OUT%\test_cells.exe"
goto end

:check
python -B "%ROOT%check_minicpmo55.py" "%OUT%" "%CHECK%"
goto end

:lanes
%CXX% %WARN% -O3 -march=native "-I%CHECK%\lanes" -shared -x c++ "%ROOT%minicpmo55_dll.cu" -o "%OUT%\forge_minicpmo55_lanes.dll" -Wl,/implib:"%OUT%\forge_minicpmo55_lanes.lib"
goto end

:layers
%CXX% %WARN% -O3 -march=native -fno-access-control "-I%CHECK%\lanes" "%ROOT%test_minicpmo55_layers.cpp" -o "%OUT%\test_layers.exe"
goto end

:cardlayers
%CXX% %HIP% -fno-access-control --offload-arch=gfx1031 "%ROOT%test_minicpmo55_layers.cpp" -o "%OUT%\test_card_layers.exe" -L"%R%\lib" -lamdhip64
goto end

:bench
%CXX% %HIP% -fno-access-control --offload-arch=gfx1031 "%ROOT%bench_minicpmo55.cpp" -o "%OUT%\bench_minicpmo55.exe" -L"%R%\lib" -lamdhip64
goto end

:ref
if not defined LLAMA_OMNI_DIR (
  echo ref_minicpmo55 skipped: set LLAMA_OMNI_DIR to a llama.cpp-omni checkout
  exit /b 0
)
set "OMNI=%LLAMA_OMNI_DIR%"
if not defined LLAMA_OMNI_LIBS set "LLAMA_OMNI_LIBS=%OMNI%\build-ref"
set "LIBS=%LLAMA_OMNI_LIBS%"
cl /nologo /std:c++20 /O2 /EHsc /MD /W3 /D_CRT_SECURE_NO_WARNINGS /I"%OMNI%\include" /I"%OMNI%\ggml\include" "%ROOT%ref_minicpmo55.cpp" /Fo"%OUT%\\" /Fe"%OUT%\ref_minicpmo55.exe" /link "%LIBS%\src\llama.lib" "%LIBS%\ggml\src\ggml.lib" "%LIBS%\ggml\src\ggml-cpu.lib" "%LIBS%\ggml\src\ggml-base.lib" advapi32.lib
goto end

:parity
%CXX% -std=c++20 -Wall -Wextra -Werror -O2 -march=native -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX "%ROOT%parity_minicpmo55.cpp" -o "%OUT%\parity_minicpmo55.exe"
goto end

:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
