#Requires -Version 5.1
[CmdletBinding()]
param([string]$Python = "")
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

$Root = Split-Path -Parent $PSScriptRoot
$Runtime = Join-Path $Root "runtime\python.3.11.9.nupkg"
$Expected = "9283876D58C017E0E846F95B490DA3BCA0FC0A6EE1134B2870677CFB7EEC3C67"
$Venv = Join-Path $Root ".venv"
$Exe = Join-Path $Venv "Scripts\python.exe"
$Lock = Join-Path $Root "requirements-win-cu126.lock"
$Wheels = Join-Path $Root "wheelhouse"
$env:PYTHONUTF8 = "1"
$env:PYTHONNOUSERSITE = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PIP_NO_INDEX = "1"

function Confirm-Interpreter {
    param([string]$Path)
    & $Path -I -c "import sys,struct; print(sys.version); sys.exit(0 if sys.version_info[:2]==(3,11) and struct.calcsize('P')==8 else 1)"
    if ($LASTEXITCODE -ne 0) { throw "Use 64-bit CPython 3.11. Pass -Python C:\path\python.exe." }
}

Push-Location -LiteralPath $Root
try {
    if (-not (Test-Path -LiteralPath $Wheels -PathType Container) -or -not (Test-Path -LiteralPath $Lock)) {
        throw "Missing wheelhouse or requirements-win-cu126.lock. Extract the offline dependency pack first."
    }
    if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) {
        if (Test-Path -LiteralPath $Venv) { throw "Incomplete .venv. Move the old .venv aside before retrying." }
        if (-not $Python -and (Test-Path -LiteralPath $Runtime)) {
            if ((Get-ArchiveSha256 -Path $Runtime) -ne $Expected) {
                throw "Python runtime archive failed SHA256 verification."
            }
            $Base = Join-Path $Root ".local\python-3.11.9"
            $Python = Join-Path $Base "tools\python.exe"
            if (-not (Test-Path -LiteralPath $Base)) {
                Write-Output "Unpacking Python 3.11.9 x64 into the project..."
                Add-Type -AssemblyName System.IO.Compression.FileSystem
                [System.IO.Compression.ZipFile]::ExtractToDirectory($Runtime, $Base)
            }
        } elseif (-not $Python -and (Get-Command py.exe -ErrorAction SilentlyContinue)) {
            $Detected = & py.exe -3.11 -I -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0) { $Python = $Detected }
        }
        if (-not $Python) { $Python = "python.exe" }
        Confirm-Interpreter -Path $Python
        & $Python -I -m venv $Venv
        if ($LASTEXITCODE -ne 0) { throw "Could not create the local .venv." }
    }
    Confirm-Interpreter -Path $Exe
    & $Exe -I -X utf8 -m pip --isolated --disable-pip-version-check install --no-index --find-links $Wheels --only-binary=:all: --require-hashes --no-compile -r $Lock
    if ($LASTEXITCODE -ne 0) { throw "Offline installation failed. Check disk space, the lock and wheelhouse." }
    & $Exe -I -X utf8 -m pip --isolated --disable-pip-version-check check
    if ($LASTEXITCODE -ne 0) { throw "Dependency verification failed." }
    & $Exe -I -c "import torch, torchvision, bitsandbytes, transformers, peft; print('Torch',torch.__version__,'CUDA build',torch.version.cuda); assert torch.version.cuda == '12.6'"
    if ($LASTEXITCODE -ne 0) { throw "GPU runtime failed to import. Check NVIDIA driver and Microsoft VC++ x64 runtime." }
    & $Exe -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw "Project tests failed." }
    Write-Output "Offline setup passed. No training was started."
} finally {
    Pop-Location
}
