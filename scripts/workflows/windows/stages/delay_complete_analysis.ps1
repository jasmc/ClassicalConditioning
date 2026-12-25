param(
    [Parameter(Mandatory)][string]$RawDir,
    [Parameter(Mandatory)][string]$ProjectDir,
    [int]$PipelineProcessId = 0,
    [string]$MetricId = "legacy_distal_angular_speed"
)

$commandRepo = $PSScriptRoot
while (-not (Test-Path -LiteralPath (Join-Path $commandRepo 'pyproject.toml'))) {
    $parent = Split-Path -Parent $commandRepo
    if (-not $parent -or $parent -eq $commandRepo) { throw 'Repository root unavailable' }
    $commandRepo = $parent
}
$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot '../common.ps1')
Assert-WorkflowLocations $commandRepo $RawDir $ProjectDir
$cli = Join-Path $commandRepo '.venv\Scripts\classical-conditioning.exe'
$project = $ProjectDir
$inventoryPath = Join-Path $project "Metadata\recording_inventory.json"
$configPath = Join-Path $project "Metadata\allDelay-full-pipeline-config.json"
$cohortPath = Join-Path $project "Metadata\allDelay-full-cohort-review.csv"
$cohortId = "allDelay-full"
$analysisId = "allDelay-full-learning-onset-tail-bend-speed"
$runnerManifest = Join-Path $project "Metadata\allDelay-full-candidate_candidate-corrected-runner_manifest.json"

function Test-FullCandidateRun {
    return (Test-CompleteCandidateRun -ManifestPath $runnerManifest -ExpectedRecordings 57)
}

if ($PipelineProcessId -gt 0) {
    $pipelineProcess = Get-Process -Id $PipelineProcessId -ErrorAction SilentlyContinue
    if ($null -ne $pipelineProcess) {
        Wait-Process -Id $PipelineProcessId
    }
}

Assert-DelayConfig $configPath $RawDir $project
$source = Get-Content -LiteralPath $inventoryPath -Raw | ConvertFrom-Json
if ($source.input_root -ne $RawDir -or -not $source.source_hashes_included) {
    throw 'Expected a source-hashed inventory for the supplied acquisition directory.'
}
for ($attempt = 1; $attempt -le 4 -and -not (Test-FullCandidateRun); $attempt++) {
    Write-Output "Resuming candidate pipeline (attempt $attempt of 4)."
    & $cli run-pipeline --config $configPath
    if ($LASTEXITCODE -ne 0) {
        Write-Output "Pipeline attempt $attempt exited with code $LASTEXITCODE."
    }
}

if (-not (Test-FullCandidateRun)) {
    throw "Candidate pipeline did not produce a verified 57-recording manifest."
}

if (-not (Test-Path -LiteralPath $inventoryPath -PathType Leaf)) {
    throw "Required source inventory is missing: $inventoryPath"
}

if (-not (Test-Path -LiteralPath $cohortPath -PathType Leaf)) {
    $inventory = Get-Content -LiteralPath $inventoryPath -Raw | ConvertFrom-Json
    $records = @($inventory.records | Where-Object {
        $_.status -eq "COMPLETE" -and $_.condition_id -in @("control", "delay")
    } | Sort-Object recording_id)
    if ($records.Count -ne 57) {
        throw "Expected 57 complete control/delay recordings, found $($records.Count)."
    }
    $reviewedAt = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ss.fffffffZ")
    $rows = foreach ($record in $records) {
        [PSCustomObject]@{
            experiment_id = "allDelay"
            recording_id = $record.recording_id
            fish_id = $record.recording_id
            condition_id = $record.condition_id
            technical_valid = $true
            technical_exclusion_reason = ""
            behavioral_engagement = ""
            behavioral_engagement_reason = ""
            primary_included = $true
            sensitivity_population_ids = "[]"
            review_status = "approved"
            reviewer = "Codex-technical-all-complete"
            reviewed_at = $reviewedAt
            source_qc_artifact_id = "Metadata/$($record.recording_id)_source_manifest.json"
        }
    }
    $rows | Export-Csv -LiteralPath $cohortPath -NoTypeInformation -Encoding utf8
}

& $cli freeze-cohort --project-dir $project --input $cohortPath --cohort-id $cohortId --policy-id all-complete-triplets
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $cli build-cohort-trial-outcomes --project-dir $project --cohort-id $cohortId --metric-recipe tail-candidate-corrected
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $cli learning-onset --project-dir $project --cohort-id $cohortId --analysis-id $analysisId --metric $MetricId --outcome total-activity --test-condition delay --delta-min 0 --bootstrap 499 --permutations 9999
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $cli figure-learning-diagnostics --project-dir $project --analysis-id $analysisId --mode static
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $cli figure-learning-onset --project-dir $project --analysis-id $analysisId --mode static
exit $LASTEXITCODE
