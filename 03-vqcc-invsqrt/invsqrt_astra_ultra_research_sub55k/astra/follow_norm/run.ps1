param([Parameter(Mandatory=$true)] [string]$Name,[Parameter(Mandatory=$true)] [string]$Tasks)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:TMPDIR=$PSScriptRoot
$env:XDG_CACHE_HOME=$PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
foreach ($task in $Tasks.Split(',')) {
    $extra = switch($task) {
        'ledger' {'output'}
        'branches' {'output/invsqrt.kmx'}
        'domain' {'output'}
        'audit_cost' {'output'}
        'proof_rewrites' {'output'}
        default {$null}
    }
    $file="$Name.$task.log"
    if($null -eq $extra){python -B -u launch.py $Name $task *> $file}
    else{python -B -u launch.py $Name $task $extra *> $file}
    if($LASTEXITCODE -ne 0){Get-Content $file -Tail 30;throw "Failure in $task"}
    Write-Output "$Name $task";Get-Content $file -Tail 2 | ForEach-Object {$_.Substring(0,[Math]::Min(600,$_.Length))}
}
