@echo off
setlocal
title Explainability of Vision Transformers
cd /d "%~dp0" || goto startup_failed

set "VIT_APP_URL=http://127.0.0.1:8000/"
set "VIT_APP_TITLE=<title>Explainability of Vision Transformers</title>"
set "VIT_PYTHON=%~dp0.venv\Scripts\python.exe"
set "VIT_POWERSHELL=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"

rem Reuse this project if its server is already listening.
"%VIT_POWERSHELL%" -NoLogo -NoProfile -NonInteractive -Command "$ProgressPreference = 'SilentlyContinue'; try { if ((Invoke-WebRequest -UseBasicParsing -Uri $env:VIT_APP_URL -TimeoutSec 2).Content.Contains($env:VIT_APP_TITLE)) { exit 0 } } catch {}; exit 1"
if not errorlevel 1 (
    start "" "%VIT_APP_URL%"
    exit /b 0
)

if not exist "%VIT_PYTHON%" (
    echo Could not find the project Python environment at "%VIT_PYTHON%".
    pause
    exit /b 1
)

echo Starting Explainability of Vision Transformers at %VIT_APP_URL%
echo Press Ctrl+C in this window to stop the app.

rem Open the browser once the homepage responds, while the server runs below.
start "" /b "%VIT_POWERSHELL%" -NoLogo -NoProfile -NonInteractive -Command "$ProgressPreference = 'SilentlyContinue'; $timer = [Diagnostics.Stopwatch]::StartNew(); while ($timer.Elapsed.TotalSeconds -lt 30) { try { if ((Invoke-WebRequest -UseBasicParsing -Uri $env:VIT_APP_URL -TimeoutSec 2).Content.Contains($env:VIT_APP_TITLE)) { Start-Process $env:VIT_APP_URL; exit } } catch {}; Start-Sleep -Milliseconds 350 }"
"%VIT_PYTHON%" -m uvicorn app.web_app:app --host 127.0.0.1 --port 8000
if not errorlevel 1 exit /b 0

:startup_failed
echo The app could not start. Review any errors above.
pause
exit /b 1
