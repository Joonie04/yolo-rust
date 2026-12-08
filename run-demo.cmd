@echo off
rem yolo-rust demo launcher: starts `serve --demo` and opens the browser. Ctrl+C stops.
setlocal
cd /d "%~dp0"

rem Prefer the packaged binary, then a release build that supports --demo, then debug.
set "BIN=%~dp0yolo-rust.exe"
if exist "%BIN%" goto found

set "BIN=%~dp0target\release\yolo-rust.exe"
if not exist "%BIN%" goto trydebug
"%BIN%" --help 2>nul | findstr /C:"--demo" >nul
if not errorlevel 1 goto found

:trydebug
set "BIN=%~dp0target\debug\yolo-rust.exe"
if exist "%BIN%" goto found

echo yolo-rust.exe not found. Run "cargo build --release" first, or use the release package.
pause
exit /b 1

:found
"%BIN%" --help 2>nul | findstr /C:"--demo" >nul
if errorlevel 1 (
  echo This binary does not support --demo and looks outdated.
  echo Rebuild with "cargo build --release", or use the release package.
  pause
  exit /b 1
)

set "URL=http://127.0.0.1:8000"
:parse
if "%~1"=="" goto run
if /i "%~1"=="--port" (
  set "URL=http://127.0.0.1:%~2"
  shift
)
shift
goto parse

:run
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; Start-Process '%URL%'"
"%BIN%" serve --demo %*
