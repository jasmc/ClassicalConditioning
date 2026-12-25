# Shared manifest completion predicate; scientific cohort selection stays in stages.
function Test-CompleteCandidateRun {
    param([string]$ManifestPath, [int]$ExpectedRecordings)
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) { return $false }
    $manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
    return ($manifest.status -eq 'complete' -and @($manifest.recording_ids).Count -eq $ExpectedRecordings)
}

function Assert-WorkflowLocations {
    param([string]$Repo, [string]$RawDir, [string]$ProjectDir)
    $python = Join-Path $Repo '.venv/Scripts/python.exe'
    & $python -B (Join-Path $Repo 'scripts/maintenance/check_work_locations.py') --expect raw $RawDir --expect data $ProjectDir --expect data (Join-Path $ProjectDir Metadata) | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Acquisition or run path failed validation.' }
}

function Assert-DelayConfig {
    param([string]$ConfigPath, [string]$RawDir, [string]$ProjectDir)
    $config = Get-Content -LiteralPath $ConfigPath -Encoding UTF8 -Raw | ConvertFrom-Json
    if ($config.raw_dir -ne $RawDir -or $config.save_dir -ne $ProjectDir -or $config.experiment -ne 'allDelay') {
        throw 'Saved Delay configuration belongs to a different source, experiment or run.'
    }
}
