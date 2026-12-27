param(
    [ValidateSet('checkpoint','cold','fused')][string]$Source = 'checkpoint',
    [ValidateRange(1,32)][int]$Threads = 16
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $root = (Get-Item -LiteralPath ..\..).FullName
    $data = Join-Path $root 'data\official'
    $env:CARGO_TARGET_DIR = Join-Path $PSScriptRoot 'target'
    $env:TEMP = $PSScriptRoot
    $env:TMP = $PSScriptRoot
    $exe = Join-Path $env:CARGO_TARGET_DIR 'release\astra-official-santa.exe'
    cargo build --locked --release
    if ($LASTEXITCODE -ne 0) {throw 'Build failed'}
    foreach ($name in @('official','practice')) {
        $csv = if ($name -eq 'official') {'puzzles.csv'} else {'practice_puzzles.csv'}
        $inputFile = Join-Path $data $csv
        $resultFile = "replay_$($Source)_$name.csv"
        $settings = @('--input',$inputFile,'--output',$resultFile,'--threads',$Threads)
        if ($Source -eq 'checkpoint') {
            $base = if ($name -eq 'official') {'pass6.csv'} else {'pass6practice.csv'}
            $settings += @('--warm',$base,'--start',20,'--rounds',0,'--lns',1,'--cap',108,'--width',12,'--closure',3,'--exchange',4)
        } else {
            if ($Source -eq 'fused' -and $name -eq 'official') {
                $settings += @('--warm',"$root\results\official\sub_official_fused_v1.csv")
            }
            $settings += @('--start',0,'--rounds',4,'--families',2,'--width',9,'--cap',104,'--lns',2,'--closure',6,'--exchange',4)
        }
        & $exe @settings
        if ($LASTEXITCODE -ne 0) {throw "Solver failed on $name"}
        & $exe --input $inputFile --verify $resultFile
        if ($LASTEXITCODE -ne 0) {throw "Internal verification failed on $name"}
        & "$root\target\release\elf-calc.exe" verify --input $inputFile --submission $resultFile
        if ($LASTEXITCODE -ne 0) {throw "Referee rejected $name"}
    }
}
finally {
    Pop-Location
}

