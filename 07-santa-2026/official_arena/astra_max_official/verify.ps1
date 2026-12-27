param([switch]$Rebuild)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $root = (Get-Item -LiteralPath ..\..).FullName
    $data = Join-Path $root 'data\official'
    $env:CARGO_TARGET_DIR = Join-Path $PSScriptRoot 'target'
    $env:TEMP = $PSScriptRoot
    $env:TMP = $PSScriptRoot
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $exe = Join-Path $env:CARGO_TARGET_DIR 'release\astra-official-santa.exe'
    if ($Rebuild -or -not (Test-Path -LiteralPath $exe)) {
        cargo build --locked --release
        if ($LASTEXITCODE -ne 0) {throw 'Release build failed'}
    }
    foreach ($name in @('official','practice')) {
        $csv = if ($name -eq 'official') {'puzzles.csv'} else {'practice_puzzles.csv'}
        $puzzles = Join-Path $data $csv
        $solution = 'submission_' + $name + '_astra.csv'
        & $exe --input $puzzles --verify $solution --sample "$data\sample_submission.csv" 2>&1 | Tee-Object -FilePath "internal_$name.log"
        if ($LASTEXITCODE -ne 0) {throw "Internal verification failed on $name"}
        & "$root\target\release\elf-calc.exe" verify --input $puzzles --submission $solution 2>&1 | Tee-Object -FilePath "referee_$name.log"
        if ($LASTEXITCODE -ne 0) {throw "External verification failed on $name"}
    }
    python -B .\analyze_official.py 2>&1 | Tee-Object -FilePath analysis.log
    if ($LASTEXITCODE -ne 0) {throw 'Independent arithmetic replay failed'}
}
finally {
    Pop-Location
}

