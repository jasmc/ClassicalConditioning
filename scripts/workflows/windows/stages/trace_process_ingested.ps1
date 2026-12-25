<#
.SYNOPSIS
Processes every fully ingested 3 s trace or control fish through per-fish trial summaries.

.DESCRIPTION
Waits for an optional intake process to finish, then reads the source manifests
in ProjectDir. Run again after more complete raw triplets have been ingested.
The cohort analysis is deliberately separate because the raw cohort is still
receiving files.
#>
param(
    [Parameter(Mandatory)][string]$RawDir,
    [Parameter(Mandatory)][string]$ProjectDir,
    [int]$IntakePid = 0
)

$commandRepo = $PSScriptRoot
while (-not (Test-Path -LiteralPath (Join-Path $commandRepo 'pyproject.toml'))) {
    $parent = Split-Path -Parent $commandRepo
    if (-not $parent -or $parent -eq $commandRepo) { throw 'Repository root unavailable' }
    $commandRepo = $parent
}
$ErrorActionPreference = 'Stop'
$repo = $commandRepo
. (Join-Path $PSScriptRoot '../common.ps1')
Assert-WorkflowLocations $repo $RawDir $ProjectDir
$cli = Join-Path $repo '.venv-trace\Scripts\classical-conditioning.exe'
$metadata = Join-Path $ProjectDir 'Metadata'

while ($IntakePid -gt 0 -and (Get-Process -Id $IntakePid -ErrorAction SilentlyContinue)) {
    Start-Sleep -Seconds 15
}

$inventory = Get-Content -LiteralPath (Join-Path $metadata 'recording_inventory.json') -Raw | ConvertFrom-Json
if ($inventory.input_root -ne $RawDir -or -not $inventory.source_hashes_included) {
    throw 'Expected a source-hashed inventory for the supplied acquisition directory.'
}
$manifests = @(Get-ChildItem -LiteralPath $metadata -File -Filter '*_source_manifest.json' | Sort-Object Name)
$failures = @()
foreach ($manifest in $manifests) {
    $id = $manifest.Name.Replace('_source_manifest.json', '')
    Write-Output "Processing $id"
    $stages = @(
        @{Marker="${id}_corrected-preprocess_complete.json"; Args=@('preprocess','--experiment','all3sTrace')},
        @{Marker="${id}_candidate-corrected_complete.json"; Args=@('activity-metrics','--recipe','corrected')},
        @{Marker="${id}_movement-candidate-corrected_complete.json"; Args=@('movement-state','--recipe','movement-candidate-corrected')},
        @{Marker="${id}_candidate-temporal-outcomes-corrected_complete.json"; Args=@('temporal-profiles','--recipe','candidate-temporal-outcomes-corrected','--experiment','all3sTrace')}
    )
    foreach ($stage in $stages) {
        if (Test-Path -LiteralPath (Join-Path $metadata $stage.Marker) -PathType Leaf) {
            continue
        }
        $command = @($stage.Args[0],
            '--project-dir',$ProjectDir,'--recording-id',$id) + @($stage.Args | Select-Object -Skip 1)
        & $cli @command
        if ($LASTEXITCODE -ne 0) {
            $failures += "${id}: $($stage.Args[0]) (exit $LASTEXITCODE)"
            break
        }
    }
}

Write-Output "Processed $($manifests.Count) ingested fish; failures: $($failures.Count)"
if ($failures.Count) {
    $failures | ForEach-Object { Write-Error $_ }
    exit 1
}
