@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "MEM=%~dp0"
if not defined OUT set "OUT=%FORGE_HOME%\ops"
if not exist "%OUT%" mkdir "%OUT%"
set "CXX="%R%\lib\llvm\bin\clang++.exe""
set "FLAGS=-O2 -std=c++20 -Wall -Wextra -Werror -fno-caret-diagnostics -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -mavx2 -mfma -mf16c -mpopcnt -mavxvnni"
%CXX% %FLAGS% -shared -DPACED_MODULE "%MEM%test_paced_loader.cpp" -o "%OUT%\test_paced_module.dll"
if errorlevel 1 goto end
for %%T in ("%MEM%test_moves.cpp" "%MEM%test_later.cpp" "%MEM%test_heal.cpp" "%MEM%test_edges.cpp" "%MEM%test_scatter.cpp" "%MEM%test_vram_slab.cpp" "%MEM%test_paced_loader.cpp" "%MEM%..\core\cpu\test_crew.cpp" "%MEM%..\core\test_card_room.cpp") do (
  %CXX% %FLAGS% "%%~T" -o "%OUT%\%%~nT.exe"
  if errorlevel 1 goto end
  "%OUT%\%%~nT.exe"
  if errorlevel 1 goto end
)
%CXX% %FLAGS% -isystem "%R%\include" -D__HIP_PLATFORM_AMD__=1 "%MEM%test_ring.cpp" -o "%OUT%\test_ring.exe"
if errorlevel 1 goto end
"%OUT%\test_ring.exe"
:end
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
