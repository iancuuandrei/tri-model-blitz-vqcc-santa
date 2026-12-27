# SPDX-License-Identifier: Apache-2.0
param(
    [ValidateSet('Prepare','Emit','Finish','Verify','All','Research')][string]$Step='All',
    [string]$SatPython='',
    [string]$ExpectedSha=''
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path .\tmp,.\receipts | Out-Null
$env:TMP=Join-Path $PSScriptRoot 'tmp'
$env:TEMP=$env:TMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:BLIS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
function Assert-DecoderStep([string]$Operation) {
    if ($LASTEXITCODE -ne 0) {throw "Failure in $Operation ($LASTEXITCODE)"}
}
function Invoke-DecoderLinux([string]$Log, [string[]]$Arguments) {
    $out=Join-Path (Join-Path $PSScriptRoot 'receipts') ($Log+'.log')
    $prefix=@()
    if ($env:DQI_PROJECT) {
        $mount=(wsl.exe -e wslpath -a -u $env:DQI_PROJECT).Trim()
        Assert-DecoderStep 'project path translation'
        $prefix=@('env',('DQI_PROJECT='+$mount))
    }
    $runtimeArgs=@()
    if ($Log -eq 'official') {$runtimeArgs=@('bash','compressed.sh')}
    wsl.exe -e @prefix bash limit.sh @runtimeArgs python -uB @Arguments 2>&1 | Tee-Object -FilePath $out
    Assert-DecoderStep $Log
}
if ($Step -eq 'Research') {
    if (!$SatPython) { $SatPython='python' }
    foreach ($prog in @('spectral','check_terms')) {
        g++ -std=c++20 -O3 -march=native -Wall -Wextra "$prog.cpp" -o ".\tmp\$prog.exe"
        Assert-DecoderStep "compile $prog"
    }
    & .\tmp\spectral.exe | Tee-Object -FilePath receipts\spectral.log
    Assert-DecoderStep 'unrestricted scan'
    & .\tmp\spectral.exe optimized | Tee-Object -FilePath receipts\optimized.log
    Assert-DecoderStep 'optimized unrestricted scan'
    foreach ($job in @('field_search','convolution','trace_plan','joint_leaf','direct_sat')) {
        & $SatPython -Bu "$job.py" | Tee-Object -FilePath "receipts\$job.log"
        Assert-DecoderStep $job
    }
    Get-Content -LiteralPath .\receipts\cross_terms.txt | .\tmp\check_terms.exe | Tee-Object -FilePath receipts\check_terms.log
    Assert-DecoderStep 'cross-rank validation'
}
if ($Step -in @('Prepare','All')) {
    if (Test-Path -LiteralPath .\stack) {throw 'Use a clean extraction for a source rebuild.'}
    python -B prepare.py stack --early
    Assert-DecoderStep 'prepare'
    python -B init_stack.py stack
    Assert-DecoderStep 'link'
    foreach ($file in @('stack_config.py','wave3_config.py','integrate.py')) {
        python -B $file
        Assert-DecoderStep $file
    }
}
if ($Step -in @('Emit','All')) {
    Invoke-DecoderLinux 'jet' @('jet_macros.py')
    Invoke-DecoderLinux 'build' @('stack/run.py')
}
if ($Step -in @('Finish','All')) {
    if (!(Test-Path -LiteralPath .\stack\wires.json)) {throw 'Source emission has not finished'}
    python -Bu local_lower.py stack 2>&1 | Tee-Object -FilePath .\receipts\lower.log
    Assert-DecoderStep 'local IR lowering'
    $meta=Get-Content -Raw -LiteralPath .\stack\lowering.json | ConvertFrom-Json
    if (Test-Path -LiteralPath .\dqi.kmb) {throw 'A circuit already exists in this copy'}
    python -Bu compact.py 2>&1 | Tee-Object -FilePath .\receipts\compact.log
    Assert-DecoderStep 'exact comparator compaction'
    $sha=(Get-FileHash -LiteralPath .\dqi.kmb -Algorithm SHA256).Hash.ToLowerInvariant()
    $compaction=Get-Content -Raw -LiteralPath .\receipts\compact.json | ConvertFrom-Json
    if ($meta.sha256 -ne $compaction.input -or $sha -ne $compaction.output) {throw 'Compaction digest mismatch'}
    if (!$ExpectedSha -and (Test-Path -LiteralPath .\expected.json)) {
        $ExpectedSha=(Get-Content -Raw -LiteralPath .\expected.json | ConvertFrom-Json).sha256
    }
    if ($ExpectedSha -and $sha -ne $ExpectedSha) {throw "Rebuild differs ($sha)"}
    Write-Output "dqi.kmb SHA256 $sha"
}
if ($Step -in @('Verify','All')) {
    Invoke-DecoderLinux 'cell' @('test_trace_scan.py')
    Invoke-DecoderLinux 'smoke' @('validate.py','smoke','dqi.kmb','receipts/verify','--threads','2')
    $sample=Get-Content -Raw -LiteralPath .\receipts\verify\smoke.json | ConvertFrom-Json
    if ($sample.verified_shots -ne 4096 -or $sample.status -ne 'PASS' -or ($sample.value_errors+$sample.phase_errors) -gt 3) {throw 'Inspect smoke test'}
    Invoke-DecoderLinux 'official' @('validate.py','official','dqi.kmb','receipts/verify','--threads','2')
    python -Bu account.py compile dqi.kmb receipts/counts 2>&1 | Tee-Object -FilePath .\receipts\charges.log
    Assert-DecoderStep 'charge dependency model'
    Invoke-DecoderLinux 'audit' @('account.py','audit','dqi.kmb','receipts/counts','receipts/verify/official-0.json')
}
