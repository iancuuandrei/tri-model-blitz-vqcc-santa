# Run in the arena. Use only reads of the released CSV, warm start and verifier.
$ErrorActionPreference = 'Stop'
if ((Get-Location).Path -ne $PSScriptRoot) { throw 'Run audit.ps1 from its own directory' }
$csv = 'submission_acd_lattice_v3.csv'
$warm = '..\..\results\official\sub_official_superfusion_v2.csv'
$inputFile = '..\..\data\official\puzzles.csv'
$report = Get-Content -Raw -LiteralPath 'results_acd_lattice_v3.json' | ConvertFrom-Json
function Assert-ElfHash([string]$Path, [string]$Expected) {
    $observed = (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
    if ($observed -cne $Expected) { throw "SHA-256 mismatch for $Path" }
}
Assert-ElfHash $csv $report.sha256
Assert-ElfHash $warm $report.warm_start_sha256
Assert-ElfHash $inputFile $report.input_sha256
Assert-ElfHash '..\..\data\official\practice_puzzles.csv' $report.practice_sha256
Assert-ElfHash '..\..\target\release\elf-calc.exe' $report.verifier_sha256
if ((Get-Content -TotalCount 1 -LiteralPath $csv) -cne 'id,program') { throw 'Unexpected CSV header' }
$old = @{}
foreach ($row in Import-Csv -LiteralPath $warm) {
    $old.Add($row.id,$row.program)
}
$rows = @{}
foreach ($row in $report.rows) { $rows.Add($row.id,$row) }
$seen = @{}
$sum = 0
$start = 0
$wins = 0
$stages = @('W1_shared','W2_bank','W3_tree','W4_cover','W5_local','integrated')
$counts = @{}
$savings = @{}
$awarded = @{}
foreach ($name in $stages + 'warm_start') { $counts[$name]=0; $savings[$name]=0; $awarded[$name]=0 }
$totals = @{}
foreach ($row in Import-Csv -LiteralPath $csv) {
    $id = $row.id
    $seen.Add($id,1)
    if (!$old.ContainsKey($id) -or !$rows.ContainsKey($id)) { throw "Unknown ID $id" }
    $a = [regex]::Matches($old[$id],'\[\s*"[+*/-]"').Count
    $b = [regex]::Matches($row.program,'\[\s*"[+*/-]"').Count
    $r = $rows[$id]
    if ($a -ne $r.warm -or $b -ne $r.score -or $a-$b -ne $r.saved -or $b -gt $a) { throw "Length mismatch $id" }
    if ($a -eq $b -and $old[$id] -cne $row.program) { throw "Unexpected tie replacement $id" }
    if ($b -lt $a) { $wins++ }
    $best = $a
    $winner = 'warm_start'
    foreach ($name in $stages) {
        $n = $r.scores.$name
        if ($n -lt 0 -or $n -gt $a) { throw "Invalid stage result $name $id" }
        if ($n -lt $a) { $counts[$name]++; $savings[$name]+=$a-$n }
        if ($n -lt $best) { $best=$n; $winner=$name }
    }
    if ($winner -cne $r.winner -or $best -ne $b) { throw "Attribution mismatch $id" }
    $awarded[$winner]++
    $label = $r.family_estimate
    if (!$totals.ContainsKey($label)) { $totals[$label] = @(0,0,0,0) }
    $totals[$label][0]++
    $totals[$label][1]+=$a
    $totals[$label][2]+=$b
    if ($b -lt $a) { $totals[$label][3]++ }
    $sum+=$b
    $start+=$a
}
if ($seen.Count -ne 1000 -or $old.Count -ne 1000 -or $rows.Count -ne 1000 -or $sum -ne $report.score -or $start -ne 153964 -or $wins -ne $report.summary.improved) { throw 'Aggregate mismatch' }
foreach ($name in $stages) {
    $stat = $report.comparisons_vs_warm.$name
    if ($counts[$name] -ne $stat.improved -or $savings[$name] -ne $stat.saved -or $awarded[$name] -ne $report.assigned_winners.$name.puzzles) { throw "Stage mismatch $name" }
}
foreach ($label in $totals.Keys) {
    $a = $totals[$label]
    $b = $report.families_estimated.$label
    if ($a[0] -ne $b.puzzles -or $a[1] -ne $b.warm -or $a[2] -ne $b.score -or $a[3] -ne $b.improved) { throw "Family mismatch $label" }
}
Write-Output "AUDITED ids=$($seen.Count) wins=$wins ties=$(1000-$wins) regressions=0 warm=$start score=$sum saved=$($start-$sum)"
& '..\..\target\release\elf-calc.exe' verify --input $inputFile --submission $csv
if ($LASTEXITCODE -ne 0) { throw 'Official verifier rejected submission' }

