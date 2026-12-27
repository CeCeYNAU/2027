#Requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateSet("Check","Single","Dual","Baseline","Train","Resume","Evaluate","Final","Export","Predict")]
    [string]$Action = "Check",
    [ValidateSet("strict","forest","mixed")][string]$Profile = "strict",
    [ValidateSet("B1","M1","M2")][string]$Variant = "M1",
    [ValidateSet(448,512,640)][int]$Pixels = 640,
    [string]$Image = ""
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Exe = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Exe)) { throw "Run scripts\setup.ps1 first." }
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONNOUSERSITE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$Arguments = @("-u","-m","fungi.ops.workstation","--action",$Action,"--profile",$Profile,"--variant",$Variant,"--pixels",$Pixels)
if ($Image) { $Arguments += @("--image",(Resolve-Path -LiteralPath $Image).Path) }
Push-Location -LiteralPath $Root
try {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Workstation stage failed ($Action, exit $LASTEXITCODE)." }
} finally {
    Pop-Location
}
