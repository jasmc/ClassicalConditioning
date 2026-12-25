param(
    [Parameter(Mandatory)][string]$RawDir,
    [Parameter(Mandatory)][string]$ProjectDir,
    [int]$InventoryProcessId = 0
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

if ($InventoryProcessId -gt 0) {
    $inventoryProcess = Get-Process -Id $InventoryProcessId -ErrorAction SilentlyContinue
    if ($null -ne $inventoryProcess) {
        Wait-Process -Id $InventoryProcessId
    }
}

Assert-DelayConfig $configPath $RawDir $project
if (-not (Test-Path -LiteralPath $inventoryPath -PathType Leaf)) {
    throw "The hash inventory did not complete: $inventoryPath is missing."
}

$inventory = Get-Content -LiteralPath $inventoryPath -Raw | ConvertFrom-Json
if ($inventory.input_root -ne $RawDir -or -not $inventory.source_hashes_included) {
    throw "The inventory at $inventoryPath does not contain source SHA-256 hashes."
}

& $cli run-pipeline --config $configPath
exit $LASTEXITCODE
