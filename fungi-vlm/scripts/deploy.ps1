#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Destination = "",
    [ValidateSet("Workstation","Laptop")][string]$Mode = "Workstation",
    [switch]$SkipSetup
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
function Get-ArchiveSha256 {
    param([string]$Path)
    $Algorithm = [System.Security.Cryptography.SHA256]::Create()
    $Stream = [System.IO.File]::OpenRead($Path)
    try {
        return [System.BitConverter]::ToString($Algorithm.ComputeHash($Stream)).Replace("-", "")
    } finally {
        $Stream.Dispose()
        $Algorithm.Dispose()
    }
}

$env:PYTHONUTF8 = "1"
$env:PYTHONNOUSERSITE = "1"
if (-not $Destination) { $Destination = Join-Path $PSScriptRoot "installed" }
$Destination = [System.IO.Path]::GetFullPath($Destination)
$Project = Join-Path $Destination "fungi-vlm"
if (Test-Path -LiteralPath $Project) {
    throw "The project already exists: $Project. Choose another -Destination or use scripts\setup.ps1 inside the existing project."
}
$Index = Get-Content -Encoding UTF8 -LiteralPath (Join-Path $PSScriptRoot "packages.json") -Raw | ConvertFrom-Json
$Names = @("fungi-vlm.zip","fungi-data.zip","windows-cu126.zip")
if ($Mode -eq "Laptop") { $Names += "qwen3-vl-2b.zip" } else { $Names += "qwen3-vl-8b.zip" }
$Volume = New-Object System.IO.DriveInfo([System.IO.Path]::GetPathRoot($Destination))
$Needed = if ($Mode -eq "Laptop") { 16GB } else { 30GB }
if ($Volume.IsReady -and $Volume.AvailableFreeSpace -lt $Needed) {
    throw "Insufficient disk space. Select a destination with at least $($Needed/1GB) GiB free."
}
foreach ($Name in $Names) {
    $Entry = $Index.files.PSObject.Properties[$Name].Value
    $Pack = Join-Path $PSScriptRoot $Name
    Write-Output "Checking $Name..."
    if ((Get-Item -LiteralPath $Pack).Length -ne $Entry.bytes) { throw "Wrong archive size: $Name" }
    if ((Get-ArchiveSha256 -Path $Pack) -ne $Entry.sha256) {
        throw "Archive checksum mismatch: $Name"
    }
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
foreach ($Name in $Names) {
    Write-Output "Extracting $Name..."
    [System.IO.Compression.ZipFile]::ExtractToDirectory((Join-Path $PSScriptRoot $Name), $Destination)
}
if (-not $SkipSetup) {
    & (Join-Path $Project "scripts\setup.ps1")
    if ($LASTEXITCODE -ne 0) { throw "Offline setup failed." }
    Push-Location -LiteralPath $Project
    try {
        $Exe = Join-Path $Project ".venv\Scripts\python.exe"
        & $Exe -m fungi verify
        if ($LASTEXITCODE -ne 0) { throw "Training data verification failed." }
        $Size = if ($Mode -eq "Laptop") { 2 } else { 8 }
        & $Exe -m fungi.models.download --size $Size --check
        if ($LASTEXITCODE -ne 0) { throw "Model verification failed." }
    } finally {
        Pop-Location
    }
}
Write-Output "Project ready in $Project"
Write-Output "No training was started. Open the .code-workspace file in the new folder."
