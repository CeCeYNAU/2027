#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$ResourceDir = 'D:\FungiDrop',
    [ValidateSet(448,512,640)][int]$Pixels = 640,
    [ValidateRange(1,12)][int]$Jobs = 6,
    [switch]$Online,
    [switch]$StartTraining,
    [switch]$VerifyOnly
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($VerifyOnly -and $StartTraining) { throw 'Choose either verification or training.' }
$Project = Join-Path $PSScriptRoot 'fungi-vlm'
$ResourceDir = [IO.Path]::GetFullPath($ResourceDir)
$ExpectedIndex = '282595f9eb44d730874e3cdbfa462aadffd38f815377a74dfda958d28a665903'
$IndexFile = Join-Path $ResourceDir 'packages.json'
$Names = @('fungi-vlm.zip','fungi-data.zip','windows-cu126.zip','qwen3-vl-8b.zip')
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUTF8='1'
$env:PYTHONNOUSERSITE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:PYTHONPATH=''
$env:PIP_NO_INDEX='1'
# Keep this launcher isolated from any previous workstation or laptop run.
foreach ($setting in 'FUNGI_MODEL_8B','FUNGI_DATA','FUNGI_RUNS') {
    [Environment]::SetEnvironmentVariable($setting, $null, 'Process')
}

function Get-StreamDigest([IO.Stream]$Stream) {
    $hash = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($hash.ComputeHash($Stream)).Replace('-','').ToLowerInvariant() }
    finally { $hash.Dispose() }
}
function Get-LocalDigest([string]$Path) {
    $inputStream = [IO.File]::OpenRead($Path)
    try { return Get-StreamDigest $inputStream } finally { $inputStream.Dispose() }
}
function Write-Stage([string]$Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $Message"
    Write-Host $line -ForegroundColor Cyan
    [IO.File]::AppendAllText($StatusFile, $line + [Environment]::NewLine, [Text.Encoding]::UTF8)
}
function Find-Archive([string]$Name, $Meta) {
    $archive = Join-Path $ResourceDir $Name
    $length = [long]$Meta.bytes
    if (-not [IO.File]::Exists($archive)) {
        $parts = Join-Path $ResourceDir 'parts'
        $pieces = @()
        [long]$sum=0
        while ($sum -lt $length) {
            $piece=Join-Path $parts ('{0}.{1:D3}' -f $Name,$pieces.Count)
            if (-not [IO.File]::Exists($piece)) { throw "Missing transfer file $piece" }
            $size=([IO.FileInfo]$piece).Length
            if ($size -le 0 -or $sum+$size -gt $length) { throw "Partial or invalid file $piece" }
            $sum+=$size
            $pieces+=$piece
        }
        $tmp=$archive+'.new-'+[guid]::NewGuid().ToString('N')
        $dest=[IO.File]::Open($tmp,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
        try {
            foreach ($piece in $pieces) {
                Write-Host "Joining $([IO.Path]::GetFileName($piece))"
                $part=[IO.File]::OpenRead($piece)
                try { $part.CopyTo($dest,4194304) } finally { $part.Dispose() }
            }
        } finally { $dest.Dispose() }
        if ((Get-LocalDigest $tmp) -ne $Meta.sha256) { throw "Transfer hash mismatch for $Name. Keep the parts for inspection." }
        [IO.File]::Move($tmp,$archive)
    } elseif (([IO.FileInfo]$archive).Length -ne $length -or (Get-LocalDigest $archive) -ne $Meta.sha256) {
        throw "Size or SHA-256 mismatch for $Name"
    }
    return $archive
}
function Get-CheckedPath([string]$Relative) {
    if ($Relative -notmatch '^fungi-vlm/' -or $Relative.Contains('\') -or $Relative.Contains(':') -or $Relative -match '(^|/)\.\.(/|$)') {
        throw "Unexpected archive path $Relative"
    }
    $resolved = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $Relative))
    if (-not $resolved.StartsWith($Project+'\',[StringComparison]::OrdinalIgnoreCase)) { throw "Path outside project $Relative" }
    return $resolved
}
function Test-GitSource([string]$Path) {
    $zip=[IO.Compression.ZipFile]::OpenRead($Path)
    try {
        if ($zip.Entries.Count -ne 74) { throw 'Unexpected source file count.' }
        foreach ($entry in $zip.Entries) {
            $target = Get-CheckedPath $entry.FullName
            $fromZip=$entry.Open()
            try { $expected=Get-StreamDigest $fromZip } finally { $fromZip.Dispose() }
            if (-not [IO.File]::Exists($target) -or (Get-LocalDigest $target) -ne $expected) {
                throw "Git file differs from tested build: $($entry.FullName). Check the branch and preserve your edits."
            }
        }
    } finally { $zip.Dispose() }
}
function Add-OfflineResources([string]$Path) {
    $zip=[IO.Compression.ZipFile]::OpenRead($Path)
    try {
        foreach ($entry in $zip.Entries) {
            if ($entry.FullName -notmatch '^fungi-vlm/(artifacts|runtime|wheelhouse|models/Qwen3-VL-8B-Instruct)/') {
                throw "Not a resource path: $($entry.FullName)"
            }
            $target = Get-CheckedPath $entry.FullName
            if ([IO.File]::Exists($target)) {
                if (([IO.FileInfo]$target).Length -ne $entry.Length) {throw "Existing resource differs: $target"}
                continue
            }
            $null=[IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target))
            $tmp=$target+'.new-'+[guid]::NewGuid().ToString('N')
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$tmp,$false)
            if (([IO.FileInfo]$tmp).Length -ne $entry.Length) { throw "Incomplete extraction: $target" }
            [IO.File]::Move($tmp,$target)
        }
    } finally { $zip.Dispose() }
}
if (-not [IO.Directory]::Exists($Project)) { throw 'Keep this script beside the Git fungi-vlm folder.' }
$null=[IO.Directory]::CreateDirectory((Join-Path $Project 'runs'))
$StatusFile=Join-Path $Project 'runs\workstation-status.txt'
$lockFile=Join-Path $Project 'runs\workstation.lock'
$handle=[IO.File]::Open($lockFile,[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
$startedLog=$false
try {
    $log=Join-Path $Project ('runs\workstation-'+(Get-Date -Format 'yyyyMMdd-HHmmss')+'.log')
    Start-Transcript -LiteralPath $log -Append | Out-Null
    $startedLog=$true
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    if ($Online) {
        Write-Stage 'Checking GitHub data and official model sources'
        . (Join-Path $PSScriptRoot 'delivery\Receive.ps1')
        Receive-WorkstationFiles
        if ($VerifyOnly) { return }
        Write-Stage 'Installing the verified research data'
        Add-OfflineResources (Join-Path $ResourceDir 'fungi-data.zip')
    } else {
        Write-Stage 'Checking offline delivery and exact Git version'
        if (-not [IO.File]::Exists($IndexFile)) { throw "Missing $IndexFile. Use -Online to fetch resources." }
        if ((Get-LocalDigest $IndexFile) -ne $ExpectedIndex) { throw 'This resource index does not match the tested Git build.' }
        $index=Get-Content -Raw -Encoding UTF8 -LiteralPath $IndexFile | ConvertFrom-Json
        if ($index.mode -ne 'workstation') { throw 'Expected the 8B workstation kit.' }
        $archives=@{}
        foreach ($name in $Names) {
            Write-Stage "Verifying $name"
            $archives[$name]=Find-Archive $name $index.files.PSObject.Properties[$name].Value
        }
        Test-GitSource $archives['fungi-vlm.zip']
        Write-Stage 'All four archives and all 74 Git source files matched.'
        if ($VerifyOnly) { return }
        foreach ($name in $Names[1..3]) {
            Write-Stage "Installing verified resources from $name"
            Add-OfflineResources $archives[$name]
        }
    }
    Push-Location -LiteralPath $Project
    try {
        Write-Stage 'Setting up the offline local Python environment'
        & (Join-Path $Project 'scripts\setup.ps1')
        if ($LASTEXITCODE) { throw 'Environment setup failed.' }
        $python=Join-Path $Project '.venv\Scripts\python.exe'
        & $python -m fungi verify
        if ($LASTEXITCODE) { throw 'Data verification failed.' }
        & $python -m fungi.models.download --size 8 --check
        if ($LASTEXITCODE) { throw 'Weights failed verification.' }
        & $python -m fungi.models.inspect_architecture --require-all
        if ($LASTEXITCODE) { throw '8B model architecture check failed.' }
        $runner=Join-Path $Project 'scripts\workstation.ps1'
        Write-Stage 'Computing the strict two-fold BioCLIP reference'
        & $runner -Action Baseline -Profile strict
        if ($LASTEXITCODE) { throw 'Baseline failed.' }
        if (-not $StartTraining) { Write-Stage 'Preparation complete. No training requested.'; return }
        foreach ($action in @('Check','Single','Dual')) {
            Write-Stage "Workstation $action, $Pixels pixels"
            & $runner -Action $action -Profile strict -Pixels $Pixels
            if ($LASTEXITCODE) { throw "Failed: $action" }
        }
        foreach ($variant in @('M1','B1','M2')) {
            $runDir=Join-Path $Project "runs\strict\$variant"
            $trainAction=if (Test-Path -LiteralPath $runDir) {'Resume'} else {'Train'}
            Write-Stage "$trainAction strict $variant, one independent fold per GPU"
            & $runner -Action $trainAction -Profile strict -Variant $variant -Pixels $Pixels
            if ($LASTEXITCODE) { throw "Failed: $variant" }
            & $runner -Action Evaluate -Profile strict -Variant $variant -Pixels $Pixels
            if ($LASTEXITCODE) { throw "Failed: evaluate $variant" }
            Write-Stage "Completed strict $variant"
        }
        Write-Stage 'Training and evaluation passed. See fungi-vlm\runs\strict.'
    } finally { Pop-Location }
} catch {
    Write-Stage "STOPPED: $($_.Exception.Message)"
    throw
} finally {
    if ($startedLog) { Stop-Transcript | Out-Null }
    $handle.Dispose()
}
