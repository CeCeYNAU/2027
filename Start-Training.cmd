@echo off
setlocal
title Fungi VLM - Verified 8B workstation training
echo This starts installation, GPU checks and the strict M1 / B1 / M2 experiments.
echo Keep this window open. The status log is in fungi-vlm\runs\workstation-status.txt
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0Install-Training.ps1" -StartTraining
if errorlevel 1 (
  echo Stopped before the next stage. See the error and log above.
  pause
  exit /b 1
)
echo All requested runs completed.
pause
