@echo off
setlocal
call "%~dp0..\env.bat" || exit /b 1
set "EXEC=%~dp0"
set "KIND=%~1"
set "OUT=%~2"
if "%KIND%"=="" set "KIND=mock"
if "%OUT%"=="" set "OUT=%FORGE_HOME%\bin\forge_%KIND%.exe"
for %%I in ("%OUT%") do if not exist "%%~dpI" mkdir "%%~dpI"
set "CXX=%R%\lib\llvm\bin\clang++.exe"
set "FLAGS=-O2 -std=c++20 -Wall -Wextra -Werror -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS"
if "%KIND%"=="mock" "%CXX%" %FLAGS% "%EXEC%mock_engine.cpp" -o "%OUT%" -lsynchronization -ladvapi32
set "RC=%ERRORLEVEL%"
echo BUILD_EXIT=%RC%
exit /b %RC%
