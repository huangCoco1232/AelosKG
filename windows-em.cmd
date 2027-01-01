@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set "AELOS_ROBOT=%~1"
if not defined AELOS_ROBOT set /p "AELOS_ROBOT=EM user@IP: "
if not defined AELOS_ROBOT exit /b 1
where ollama >nul || exit /b 1
where ssh >nul || exit /b 1
if not exist .venv\Scripts\python.exe (
  py -3.11 -m venv .venv || exit /b 1
)
set "PY=%CD%\.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements-windows.txt || exit /b 1
pushd memory
"%PY%" -m unittest longterm.tests
if errorlevel 1 (
  popd
  exit /b 1
)
popd
ollama show qwen3.5:4b >nul 2>nul || ollama pull qwen3.5:4b || exit /b 1
ssh -T -o HashKnownHosts=no "%AELOS_ROBOT%" "command -v python3 && command -v parec && command -v paplay && pactl get-default-source && pactl get-default-sink" || exit /b 1
start "AelosKG memory" "%PY%" memory\kg_server.py
"%PY%" dialogue\windows_em.py
