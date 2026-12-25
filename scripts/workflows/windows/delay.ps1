# Scoped platform dispatcher. Forward explicit inputs and stage-specific named options.
param(
    [Parameter(Mandatory)][string]$RawDir,
    [Parameter(Mandatory)][string]$ProjectDir,
    [ValidateSet('pipeline-analysis', 'resume', 'complete-analysis')]
    [string]$Stage = 'pipeline-analysis',
    [string]$AnalysisId,
    [string]$CohortId,
    [string]$LearningAnalysisId,
    [string]$MetricId,
    [int]$InventoryProcessId,
    [int]$PipelineProcessId
)
$ErrorActionPreference = 'Stop'
$stages = @{
    'pipeline-analysis' = 'delay_pipeline_analysis.ps1'
    'resume' = 'delay_resume.ps1'
    'complete-analysis' = 'delay_complete_analysis.ps1'
}
$command = Join-Path (Join-Path $PSScriptRoot 'stages') $stages[$Stage]
$arguments = @{}
foreach ($key in $PSBoundParameters.Keys) {
    if ($key -ne 'Stage') { $arguments[$key] = $PSBoundParameters[$key] }
}
& $command @arguments
exit $LASTEXITCODE
