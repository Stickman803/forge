@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "ROOT=%~dp0"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\serve"
if not exist "%OUT%" mkdir "%OUT%"
set "CXX=%R%\lib\llvm\bin\clang++.exe"
set "FLAGS=-O2 -std=c++20 -Wall -Wextra -Werror -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS"
set "INC=-I"%ROOT%..\sched" -I"%ROOT%.""
"%CXX%" %FLAGS% %INC% "%ROOT%forge_engine.cpp" -o "%OUT%\forge_engine.exe"
if errorlevel 1 exit /b %ERRORLEVEL%
"%CXX%" %FLAGS% %INC% "%ROOT%test_kv_spec_sampler.cpp" -o "%OUT%\test_kv_spec_sampler.exe"
if errorlevel 1 exit /b %ERRORLEVEL%
"%CXX%" %FLAGS% "%ROOT%test_chat_shelf.cpp" -o "%OUT%\test_chat_shelf.exe"
if errorlevel 1 exit /b %ERRORLEVEL%
"%CXX%" %FLAGS% "%ROOT%forge_door.cpp" -o "%OUT%\forge_door.exe"
if errorlevel 1 exit /b %ERRORLEVEL%
"%CXX%" %FLAGS% -shared -DFORGE_HIP_BUILD_DLL=1 "%ROOT%mock_recurrent.cpp" -o "%OUT%\mock_recurrent.dll"
if errorlevel 1 exit /b %ERRORLEVEL%
echo BUILD_EXIT=0
exit /b 0
