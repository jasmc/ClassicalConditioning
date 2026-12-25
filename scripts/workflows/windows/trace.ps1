# Scoped platform dispatcher. Forward explicit inputs and stage-specific named options.
param(
    [Parameter(Mandatory)][string]$RawDir,
    [Parameter(Mandatory)][string]$ProjectDir,
    [ValidateSet('pipeline', 'process-ingested')]
    [string]$Stage = 'pipeline',
    [switch]$AllowIncomplete,
    [int]$IntakePid
)
$ErrorActionPreference = 'Stop'
$stages = @{
    'pipeline' = 'trace_pipeline.ps1'
    'process-ingested' = 'trace_process_ingested.ps1'
}
$command = Join-Path (Join-Path $PSScriptRoot 'stages') $stages[$Stage]
$arguments = @{}
foreach ($key in $PSBoundParameters.Keys) {
    if ($key -ne 'Stage') { $arguments[$key] = $PSBoundParameters[$key] }
}
& $command @arguments
exit $LASTEXITCODE
