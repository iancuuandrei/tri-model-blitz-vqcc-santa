param([string]$Final = 'submission_alien_neural_hij.csv')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:CARGO_TARGET_DIR = Join-Path $PWD 'target'
$env:CARGO_HOME = Join-Path $PWD '.cargo'
$env:TEMP = Join-Path $PWD 'tmp'
$env:TMP = $env:TEMP
$exe = Join-Path $PWD 'target\release\alien.exe'
$verifier = (Resolve-Path '..\..\target\release\elf-calc.exe').Path
$inputFile = (Resolve-Path '..\..\data\official\puzzles.csv').Path
$practice = (Resolve-Path '..\..\data\official\practice_puzzles.csv').Path
$start = (Resolve-Path '..\..\competitors\neon_gen2_mitm_lll\submission_official_1000_p1_184315.csv').Path
function Get-AlienDigest([string]$File) { (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash.ToLowerInvariant() }
function Test-AlienSubmission([string]$File) {
    $abs = (Resolve-Path -LiteralPath $File).Path
    $log = & $verifier verify --input $inputFile --submission $abs
    if ($LASTEXITCODE) {throw "Verification failed for $File"}
    $hash = Get-AlienDigest $abs
    if ($log[0] -notmatch '^VERIFIED puzzles=1000 score=(\d+) coverage=InitialAndWrites input_sha256=([a-f0-9]+) submission_sha256=([a-f0-9]+)') {throw 'Failed to read verifier result'}
    $score = [int]$Matches[1]
    if ($Matches[2] -ne (Get-AlienDigest $inputFile) -or $Matches[3] -ne $hash) {throw "Hash mismatch for $File"}
    if ($File -eq $Final) { $log | Set-Content -Encoding utf8 -LiteralPath 'verify_submission.log' }
    Write-Host $log[0]
    [ordered]@{file=(Split-Path -Leaf $File);score=$score;sha256=$hash}
}
$certs = [ordered]@{}
$certs.reference=Test-AlienSubmission $start
if ($certs.reference.score -ne 184315 -or $certs.reference.sha256 -ne '7e3b8e15b052453b1af0de8a346bd96cf8bbbdd73a54a494424694a2aac7afda') { throw 'Reference checkpoint changed' }
foreach ($name in @('repair','warm','beam1','beam2','wide','study_full','study_log','study_memoryless','study_sequential','portfolio','logpass','polished','follow_log','follow_probe','follow_mixed','combined','extra','prejump','jumps')) {
    if (Test-Path -LiteralPath "$name.csv") { $certs[$name]=Test-AlienSubmission "$name.csv" }
}
$certs.final=Test-AlienSubmission $Final
& $exe report --base $Final --threads 6
if ($LASTEXITCODE) {throw 'Paired report failed'}
$measure=Get-Content -Raw -LiteralPath 'measured.json' | ConvertFrom-Json
if ($measure.reference_to_final.candidate_ops -ne $certs.final.score -or $measure.reference_to_final.losses -ne 0) {throw 'Paired audit failed'}
$summary=[ordered]@{}
$follow=[ordered]@{design='Exploratory retest on the same 200 rows with a different seed and memory disabled';seed=9751;rounds=2;goals=18;bank=54;scan_stride=6;width=4}
foreach($name in @('log','probe','mixed')) {
    $values=Import-Csv -LiteralPath "follow_$name.csv.metrics.csv"
    if ($values.Count -ne 200) {throw 'Expected 200 held-out rows'}
    $total=[int]($values | Measure-Object -Property after -Sum).Sum
    $startTotal=[int]($values | Measure-Object -Property before -Sum).Sum
    if (($certs.warm.score-$startTotal+$total) -ne $certs["follow_$name"].score) {throw 'Inconsistent exploratory result'}
    $follow[$name]=$total
}
foreach($key in $certs.Keys) {
    $file = "$key.csv.metrics.csv"
    if(!(Test-Path -LiteralPath $file)){continue}
    $r=Import-Csv -LiteralPath $file
    $totals=[ordered]@{}
    foreach ($col in @('calls','changes','jumps','injected','accepted_hubs','hubs','f1_sum','f2_sum','banks','feature_hits','feature_calls')) {
        if ($r[0].PSObject.Properties.Name -contains $col) {$totals[$col]=[long]($r | Measure-Object -Property $col -Sum).Sum}
    }
    $totals.f2_peak=[int]($r | Measure-Object -Property f2_peak -Maximum).Maximum
    $summary[$key]=$totals
}
$train=[ordered]@{}
foreach($name in @('model1','model2')) {
    $train[$name]=[ordered]@{sha256=Get-AlienDigest "$name.txt"; fit=(Get-Content -LiteralPath "$name.txt" -Tail 1)}
}
$result=[ordered]@{
    score=$certs.final.score; puzzles=1000; targets=26902; lower_bound=26898; sha256=$certs.final.sha256
    input_sha256=Get-AlienDigest $inputFile; practice_sha256=Get-AlienDigest $practice; verifier_sha256=Get-AlienDigest $verifier
    coverage='InitialAndWrites'; worker_limit=6; verifier_output=Get-Content 'verify_submission.log'
    verification='Local supplied elf-calc verifier, no upload'; reference_to_final=$measure.reference_to_final
    comparisons=$measure.ablation; exploratory=$follow; groups=$measure.groups; tiny_subset_of_indep_40b=$measure.tiny_subset_of_indep_40b
    classifier='Proxy grouping based on starting values, target bit span and limit bit length. The 16 tiny rows are included in the low-bit bucket.'
    training=$train; feature_benchmark=(Get-Content -Raw 'timing.json' | ConvertFrom-Json)
    solver_metrics=$summary; verified_csvs=$certs; per_puzzle_sha256=Get-AlienDigest 'per_puzzle.csv'
    goals=[ordered]@{below_130000=($certs.final.score -lt 130000);gap_to_123790=($certs.final.score-123790);gap_to_118811=($certs.final.score-118811)}
}
$result | ConvertTo-Json -Depth 15 | Set-Content -LiteralPath 'results_alien_neural_hij.json' -Encoding utf8
"$($certs.final.sha256)  $Final" | Set-Content -LiteralPath 'submission_alien_neural_hij.sha256' -Encoding ascii
$measure | ConvertTo-Json -Depth 10
