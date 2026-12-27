#Requires -Version 5.1
# Dot-sourced by Install-Training.ps1. Source, dependency and data locations are separate.

function Get-ReceiverPython($Spec) {
    $runtime = Join-Path $Project 'runtime\python.3.11.9.nupkg'
    $expected = '9283876d58c017e0e846f95b490da3bca0fc0a6ee1134b2870677cfb7eec3c67'
    if ($Spec.sha256 -ne $expected) { throw 'Unexpected Python version hash.' }
    $null = [IO.Directory]::CreateDirectory((Split-Path -Parent $runtime))
    if (-not [IO.File]::Exists($runtime)) {
        Write-Stage 'Fetching verified Python 3.11.9 x64 from NuGet'
        $tmp = $runtime + '.partial'
        $client = New-Object Net.WebClient
        $client.Headers['User-Agent'] = 'Fungi-VLM-Workstation/1.1'
        try {
            for ($attempt = 0; $attempt -lt 6; $attempt++) {
                $uri = $Spec.urls[$attempt % $Spec.urls.Count]
                try {
                    $client.DownloadFile($uri, $tmp)
                    if ((Get-LocalDigest $tmp) -ne $expected) { throw 'Python archive SHA-256 mismatch' }
                    [IO.File]::Move($tmp, $runtime)
                    break
                } catch {
                    if ($attempt -eq 5) { throw }
                    Write-Stage "NuGet request failed. Retrying with another official endpoint."
                    Start-Sleep -Seconds (2 + $attempt)
                }
            }
        } finally { $client.Dispose() }
    }
    if ((Get-LocalDigest $runtime) -ne $expected) { throw 'Existing Python archive differs. Preserve it and move it aside first.' }
    $base = Join-Path $Project '.local\python-3.11.9'
    $exe = Join-Path $base 'tools\python.exe'
    if (-not [IO.Directory]::Exists($base)) {
        $tmp = $base + '.new-' + [guid]::NewGuid().ToString('N')
        [IO.Compression.ZipFile]::ExtractToDirectory($runtime, $tmp)
        [IO.Directory]::Move($tmp, $base)
    }
    if (-not [IO.File]::Exists($exe)) { throw "Incomplete local runtime under $base" }
    return $exe
}

function Receive-WorkstationFiles {
    $manifestFile = Join-Path $PSScriptRoot 'manifest.json'
    if ((Get-LocalDigest $manifestFile) -ne '518eb719cb0103ebf924a724b24a99ebc7382ac2e589d46f464a07ebaa17974d') {
        throw 'Download manifest differs from the pinned release. Check the Git branch.'
    }
    $manifest = Get-Content -LiteralPath $manifestFile -Encoding UTF8 -Raw | ConvertFrom-Json
    $key = Join-Path $ResourceDir ($manifest.data.tag + '.key')
    $data = Join-Path $ResourceDir 'fungi-data.zip'
    if (-not [IO.File]::Exists($data) -and (-not [IO.File]::Exists($key) -or ([IO.FileInfo]$key).Length -ne 32)) {
        throw "Missing separately delivered data key $key"
    }
    $hashes = [ordered]@{}
    $changes = @()
    foreach ($entry in $manifest.source.PSObject.Properties) {
        $file = Get-CheckedPath $entry.Name
        if (-not [IO.File]::Exists($file)) { throw "Missing project file $($entry.Name)" }
        $hashes[$entry.Name] = Get-LocalDigest $file
        if ($entry.Value -ne $hashes[$entry.Name]) { $changes += $entry.Name }
    }
    if ($hashes.Count -ne 74) { throw 'Source file index incomplete.' }
    if ($changes.Count -gt 0) {
        Write-Stage ("Source changes since the reference build: " + ($changes -join ', '))
    } else {
        Write-Stage 'All 74 reference training files matched.'
    }
    $commit = 'unavailable'
    if ((Get-Command git.exe -ErrorAction SilentlyContinue) -and (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $Project) '.git'))) {
        $current = & git.exe -C $Project rev-parse HEAD
        if ($LASTEXITCODE -eq 0 -and $current -match '^[0-9a-f]{40}$') { $commit = $current }
    }
    $record = [ordered]@{commit=$commit; files=$hashes; changes=$changes; model=$manifest.revision; data=$manifest.data.sha256}
    $record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $Project 'runs\source-version.json') -Encoding UTF8
    Write-Stage "Workstation source revision $commit"
    $py = Get-ReceiverPython $manifest.python
    Write-Stage 'Fetching encrypted GitHub data, then official Qwen 8B and pinned wheels. Progress in runs\download-status.txt'
    & $py -I -B -u (Join-Path $PSScriptRoot 'fetch.py') --resource $ResourceDir --jobs $Jobs
    if ($LASTEXITCODE -ne 0) { throw 'Workstation download failed. Keep partial files and rerun after correcting the reported issue.' }
    if ((Get-LocalDigest $data) -ne $manifest.data.sha256) { throw 'Data archive verification failed.' }
    Write-Stage 'Verified data, model and Windows dependencies'
    return
}
