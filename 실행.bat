@echo off
setlocal
cd /d "%~dp0"
set "IMPORTS=import streamlit, google.genai, openai, anthropic, pdfplumber, pydantic"

if /i "%~1"=="--check" goto check

rem 1) Create .venv on first run
if not exist ".venv\Scripts\python.exe" (
  echo [SETUP] Creating Python environment .venv ...
  py -3 -m venv .venv >nul 2>&1
  if not exist ".venv\Scripts\python.exe" python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Python 3.11 or newer was not found.
  echo Install it from https://www.python.org/downloads/ and run this file again.
  pause
  exit /b 1
)

rem 2) Install or repair packages when an import fails
".venv\Scripts\python.exe" -c "%IMPORTS%" >nul 2>&1
if errorlevel 1 (
  echo [SETUP] Installing packages from requirements.txt ...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
".venv\Scripts\python.exe" -c "%IMPORTS%" >nul 2>&1
if errorlevel 1 (
  echo [SETUP] Repairing packages ^(force reinstall^) ...
  ".venv\Scripts\python.exe" -m pip install --force-reinstall -r requirements.txt
)
".venv\Scripts\python.exe" -c "%IMPORTS%"
if errorlevel 1 (
  echo [ERROR] Packages could not be installed. Check the messages above.
  pause
  exit /b 1
)

echo Starting AI Judge. Keep this window open while using the app.
".venv\Scripts\python.exe" -m streamlit run "app.py" --server.address=127.0.0.1
if errorlevel 1 pause
exit /b 0

:check
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Python environment was not found in this project.
  exit /b 1
)
".venv\Scripts\python.exe" -c "%IMPORTS%" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Install dependencies first:
  echo .venv\Scripts\python.exe -m pip install -r requirements.txt
  exit /b 1
)
echo Launcher check OK
exit /b 0
