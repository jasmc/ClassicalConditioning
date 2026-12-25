<#
.SYNOPSIS
Refreshes the fixed-trace preflight and starts its candidate pipeline.

.DESCRIPTION
All derived artifacts go below the explicit versioned ProjectDir. The preflight
rejects increasing-trace protocols. With AllowIncomplete, it selects every
complete fixed-trace/control triplet and records incomplete groups separately.
#>
param(
    [Parameter(Mandatory)][string]$RawDir,
    [Parameter(Mandatory)][string]$ProjectDir,
    [switch]$AllowIncomplete
)

$commandRepo = $PSScriptRoot
while (-not (Test-Path -LiteralPath (Join-Path $commandRepo 'pyproject.toml'))) {
    $parent = Split-Path -Parent $commandRepo
    if (-not $parent -or $parent -eq $commandRepo) { throw 'Repository root unavailable' }
    $commandRepo = $parent
}
$ErrorActionPreference = 'Stop'
$repo = $commandRepo
Set-Location -LiteralPath $repo
$PythonPath = Join-Path $repo '.venv-trace\Scripts\python.exe'
$cli = Join-Path $repo '.venv-trace\Scripts\classical-conditioning.exe'
$preflightArgs = @('--raw-dir', $RawDir, '--project-dir', $ProjectDir)
if ($AllowIncomplete) { $preflightArgs += '--allow-incomplete' }
function Get-TraceSelection {
    $json = & $PythonPath -B (Join-Path $commandRepo 'scripts/workflows/trace/prepare_runs.py') @preflightArgs
    if ($LASTEXITCODE -ne 0) { throw "Trace preflight failed with exit code $LASTEXITCODE" }
    $report = $json | Out-String | ConvertFrom-Json
    if ($report.status -notin @('ready','ready_partial') -or -not $report.config_path) {
        throw 'Missing fresh Trace selection'
    }
    return $report
}
$launch = Get-TraceSelection
$configPath = $launch.config_path
$planned = @($launch.selected_recording_ids)

& $cli run-pipeline --config $configPath
if ($LASTEXITCODE -ne 0) {
    throw "Trace pipeline failed with exit code $LASTEXITCODE"
}

# A second preflight catches files added during the run. A complete candidate
# manifest must cover exactly the same fish selected at launch.
$current = @((Get-TraceSelection).selected_recording_ids)
if (@(Compare-Object $planned $current).Count -ne 0) {
    throw 'Trace recordings changed during the pipeline run; the output does not cover every current fish'
}
$project = $ProjectDir
$summaryPath = Join-Path $project 'Metadata\all3sTrace-full_pipeline_run.json'
$summary = Get-Content -LiteralPath $summaryPath -Raw | ConvertFrom-Json
if ($summary.status -ne 'complete' -or
    @(Compare-Object $planned @($summary.recording_ids)).Count -ne 0 -or
    @(Compare-Object $planned @($summary.active_recording_ids)).Count -ne 0 -or
    -not $summary.candidate_runner_status) {
    throw 'Pipeline summary is not complete for every selected trace and control fish'
}
Write-Output "Completed fixed-trace pipeline for $($planned.Count) fish: $project"
