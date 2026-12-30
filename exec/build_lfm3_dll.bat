@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "EXEC=%~dp0"
for %%I in ("%EXEC%..") do set "FORGE=%%~fI"
set "LFM3=%EXEC%models\lfm3"
set "CHECK=%FORGE%\core\ops\check"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\lfm3"
set "PACK=%~2"
if "%PACK%"=="" if defined FORGE_MODELS_DIR (set "PACK=%FORGE_MODELS_DIR%\forge\lfm3-1.7b-qad") else set "PACK=%~dp0..\models\forge\lfm3-1.7b-qad"
if not exist "%OUT%" mkdir "%OUT%"
set "PATH=%R%\bin;%R%\lib\llvm\bin;%PATH%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "WARN=-std=c++20 -Wall -Wextra -Werror -Wno-unused-function -fno-caret-diagnostics -ferror-limit=30 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX"
set "HIP=-x hip --rocm-path=%R:\=/% --rocm-device-lib-path=%R:\=/%/lib/llvm/amdgcn/bitcode -O3 %WARN% -D__HIP_PLATFORM_AMD__=1 -DFORGE_HIP_BUILD_DLL=1"

%CXX% %HIP% -shared --offload-arch=gfx1031 --offload-arch=gfx1032 -isystem "%R%\include" -include hip/hip_runtime.h "%EXEC%hip_lfm3.cu" -o "%OUT%\forge_hip_lfm3.dll" -L"%R%\lib" -lamdhip64
if errorlevel 1 goto end
%CXX% %WARN% -ftemplate-backtrace-limit=2 -O2 -mavx2 -mfma -mf16c "-I%CHECK%\lanes" "%LFM3%\test_lfm3.cpp" -o "%OUT%\test_lfm3.exe"
if errorlevel 1 goto end
if not exist "%PACK%" (
  echo No LFM3 pack at "%PACK%", so the host check was not run.
  goto end
)
"%OUT%\test_lfm3.exe" "%PACK%"

:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
