@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0deploy.ps1"
if errorlevel 1 (
  echo Offline deployment did not complete. Read the messages above.
  pause
  exit /b 1
)
echo Setup finished. Continue with the workstation checks.
pause
