@echo off
setlocal
title Fungi VLM - Verified 8B workstation training
echo This downloads verified data, Qwen 8B and Windows packages on the workstation.
echo The first run trains new adapters after GPU checks. Reruns resume local checkpoints.
echo Keep this window open. See fungi-vlm\runs\download-status.txt and workstation-status.txt.
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0Install-Training.ps1" -Online -StartTraining
if errorlevel 1 (
  echo Stopped before the next stage. See the error and log above.
  pause
  exit /b 1
)
echo All requested runs completed.
pause
