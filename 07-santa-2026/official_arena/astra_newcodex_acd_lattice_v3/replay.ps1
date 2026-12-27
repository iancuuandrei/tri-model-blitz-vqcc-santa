param([string]$Snapshot = ".")
# Independent arithmetic replay using PowerShell with exact decimal registers.
# The largest valid product is 10^18. Decimal overflow is itself disqualifying.
$ErrorActionPreference = 'Stop'
if ((Get-Location).Path -ne $PSScriptRoot) { throw 'Run replay.ps1 from its own directory' }
$problems = @{}
foreach ($p in Import-Csv -LiteralPath '..\..\data\official\puzzles.csv') { $problems.Add($p.id,$p) }
$seen = @{}
$used = 0
$covered = 0
$tallies = @{'+'=0;'-'=0;'*'=0;'/'=0}
foreach ($record in Import-Csv -LiteralPath (Join-Path $Snapshot 'submission_acd_lattice_v3.csv')) {
    $id = $record.id
    $seen.Add($id,1)
    $p = $problems[$id]
    if (!$p -or $p.registers -ne '48') { throw "Unknown puzzle or register count $id" }
    $limit = [decimal]$p.value_limit
    $regs = [decimal[]]::new(48)
    $required = [Collections.Generic.HashSet[decimal]]::new()
    foreach ($t in (ConvertFrom-Json -InputObject $p.targets)) {
        if (!$required.Add([decimal]$t)) { throw "Duplicate target $id" }
    }
    $covered+=$required.Count
    $regIndex = 0
    foreach ($x in (ConvertFrom-Json -InputObject $p.starting_values)) {
        $regs[$regIndex++] = [decimal]$x
        [void]$required.Remove([decimal]$x)
    }
    $instructions = ConvertFrom-Json -InputObject $record.program -NoEnumerate
    if ($instructions.Count -gt 4096) { throw "Program too long $id" }
    foreach ($inst in $instructions) {
        if ($inst.Count -ne 4) { throw "Instruction shape $id" }
        $i = [int]$inst[1]
        $j = [int]$inst[2]
        $k = [int]$inst[3]
        if ($i -lt 0 -or $i -ge 48 -or $j -lt 0 -or $j -ge 48 -or $k -lt 0 -or $k -ge 48) { throw "Register $id" }
        $a = $regs[$i]
        $b = $regs[$j]
        if ($a -le 0 -or $b -le 0) { throw "Undefined operand $id" }
        switch -Exact ($inst[0]) {
            '+' { $x = $a+$b }
            '-' { $x = $a-$b }
            '*' { $x = $a*$b }
            '/' { if ($a % $b -ne 0) { throw "Division $id" }; $x = $a/$b }
            default { throw "Unrecognized operand $id" }
        }
        if ($x -le 0 -or $x -gt $limit) { throw "Illegal result $id" }
        $regs[$k] = $x
        [void]$required.Remove($x)
        $tallies[$inst[0]]++
        $used++
    }
    if ($required.Count) { throw "Uncovered targets $id" }
}
if ($seen.Count -ne 1000 -or $problems.Count -ne 1000) { throw 'Puzzle count mismatch' }
$report = Get-Content -Raw -LiteralPath (Join-Path $Snapshot 'results_acd_lattice_v3.json') | ConvertFrom-Json
if ($used -ne $report.score) { throw 'Independent score mismatch' }
Write-Output "REPLAYED ids=$($seen.Count) targets=$covered score=$used add=$($tallies['+']) sub=$($tallies['-']) mul=$($tallies['*']) div=$($tallies['/']) errors=0"



