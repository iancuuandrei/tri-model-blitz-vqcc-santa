[CmdletBinding()]
param(
    [ValidateRange(0, 2147483647)][int]$TimeBudget = 600,
    [ValidateRange(1, 256)][int]$Threads = 16,
    [switch]$Practice,
    [switch]$Download,
    [string]$DataDirectory = 'data',
    [string]$ResultsDirectory = 'results\official',
    [string[]]$ImportCsv = @()
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$previousTarget = $env:CARGO_TARGET_DIR
$previousTemp = $env:TEMP
$previousTmp = $env:TMP
Push-Location -LiteralPath $root
try {
    $env:CARGO_TARGET_DIR = Join-Path $root 'target'
    $env:TEMP = Join-Path $env:CARGO_TARGET_DIR 'tmp'
    $env:TMP = $env:TEMP
    $data = [IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DataDirectory))
    New-Item -ItemType Directory -Force -Path $data,$env:TEMP | Out-Null
    $dataset = if ($Practice) { 'practice_puzzles' } else { 'puzzles' }
    $sourceCsv = Join-Path $data "$dataset.csv"
    if (-not (Test-Path -LiteralPath $sourceCsv -PathType Leaf) -and $Download) {
        if (-not (Get-Command kaggle -ErrorAction SilentlyContinue)) {
            throw 'The optional -Download switch needs the authenticated Kaggle CLI. Alternatively drop the CSV into data yourself.'
        }
        $stage = Join-Path $env:TEMP ("download-" + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $stage | Out-Null
        & kaggle competitions download -c santa-2026 -p $stage
        if ($LASTEXITCODE -ne 0) { throw 'Kaggle download failed. Check competition entry and Kaggle CLI sign-in.' }
        $archive = Join-Path $stage 'santa-2026.zip'
        if (Test-Path -LiteralPath $archive) {
            Expand-Archive -LiteralPath $archive -DestinationPath $stage
        }
        foreach ($name in @('puzzles.csv','practice_puzzles.csv','sample_submission.csv')) {
            $candidate = Join-Path $stage $name
            $dest = Join-Path $data $name
            if ((Test-Path -LiteralPath $candidate) -and -not (Test-Path -LiteralPath $dest)) {
                [IO.File]::Copy($candidate, $dest, $false)
            }
        }
    }
    if (-not (Test-Path -LiteralPath $sourceCsv -PathType Leaf)) {
        throw "Missing $sourceCsv. Drop in the Kaggle CSV or use -Download."
    }

    # Prevent accidentally submitting a partial or practice fixture as scored data.
    $prefix = if ($Practice) { 'practice' } else { 'scored' }
    $expectedCount = if ($Practice) { 200 } else { 1000 }
    $rows = @(Import-Csv -LiteralPath $sourceCsv)
    if ($rows.Count -ne $expectedCount) { throw "Expected $expectedCount $prefix IDs." }
    $ids = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($row in $rows) { [void]$ids.Add($row.id) }
    for ($i = 1; $i -le $expectedCount; $i++) {
        $id = '{0}_{1:d4}' -f $prefix,$i
        if (-not $ids.Contains($id)) { throw "Missing expected ID $id." }
    }

    & cargo build --release --workspace --locked
    if ($LASTEXITCODE -ne 0) { throw 'Release build failed.' }
    $exe = Join-Path $env:CARGO_TARGET_DIR 'release\elf-calc.exe'
    $destDir = Join-Path $ResultsDirectory $prefix
    $submission = Join-Path $destDir 'submission.csv'
    $registry = Join-Path $destDir 'db.json'
    $solverArgs = @('solve','--input',$sourceCsv,'--output',$submission,'--registry',$registry,'--threads',$Threads,'--time-budget',$TimeBudget)
    foreach ($item in $ImportCsv) { $solverArgs += @('--import',$item) }
    & $exe @solverArgs
    if ($LASTEXITCODE -ne 0) { throw 'Solver failed. No new submission is certified.' }
    & $exe verify --input $sourceCsv --submission $submission --registry $registry
    if ($LASTEXITCODE -ne 0) { throw 'Independent verification failed.' }
    & $exe checksum $submission
    if ($LASTEXITCODE -ne 0) { throw 'Checksum failed.' }
    Write-Host "Verified local $prefix output at $submission"
}
finally {
    Pop-Location
    $env:CARGO_TARGET_DIR = $previousTarget
    $env:TEMP = $previousTemp
    $env:TMP = $previousTmp
}
