# SPDX-License-Identifier: Apache-2.0
# Execute from PowerShell 7.5+ on Windows, no builds, no verifier imports.
$ErrorActionPreference = 'Stop'
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$root = (Get-Item -LiteralPath $PSScriptRoot).Parent.FullName
$env:TMP = $env:TEMP = Join-Path $root 'tmp'
if (-not (Test-Path -LiteralPath $env:TMP)) { $null = New-Item -Type Directory -Path $env:TMP }
$script = Join-Path $PSScriptRoot 'isolated.py'
$log = Join-Path $PSScriptRoot 'latest.jsonl'
if (Test-Path -LiteralPath $log) {
    $time = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    Copy-Item -LiteralPath $log -Destination (Join-Path $PSScriptRoot "replay-$time.jsonl")
}
[IO.File]::WriteAllText($log, '')
$cases = @('audit/intake.py', 'audit/phase.py', 'audit/budget.py', 'council/astra/cut.py',
           'council/chair/aligned.py', 'council/chair/join.py', 'council/chair/projective.py',
           'council/chair/front.py', 'council/chair/stress.py','council/chair/review_neon.py','council/chair/moments.py','council/chair/carry.py')
foreach ($rel in $cases) {
    $out = Join-Path $PSScriptRoot (([IO.Path]::GetFileNameWithoutExtension($rel)) + '.log')
    python -I -B $script $rel | Set-Content -LiteralPath $out -Encoding utf8NoBOM
    if ($LASTEXITCODE -ne 0) { throw "Failed $rel" }
    Get-Content -LiteralPath $out -Tail 1
}
$rows = @(Get-Content -LiteralPath $log | ConvertFrom-Json)
if ($rows.Count -ne $cases.Count) { throw 'incomplete replay' }
Write-Output "VERIFIED $($rows.Count) tests, max measured process peak $((($rows | Measure-Object -Property peak_RSS_bytes -Maximum).Maximum)) B."
