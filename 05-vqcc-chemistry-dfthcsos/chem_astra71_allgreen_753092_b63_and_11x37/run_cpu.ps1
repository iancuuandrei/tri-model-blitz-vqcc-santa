param([string]$Python, [string]$OutputPath, [string]$LogBase)
$ErrorActionPreference="Stop"
$env:PYTHONDONTWRITEBYTECODE="1"
$env:CUDA_VISIBLE_DEVICES=""
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"
$env:TEMP=(Get-Location).Path
$env:TMP=$env:TEMP
$start=Get-Date
$run=Start-Process -FilePath $Python -ArgumentList @("-B","-u","build.py","--out",$OutputPath) -PassThru -WindowStyle Hidden -RedirectStandardOutput "$LogBase.log" -RedirectStandardError "$LogBase.err"
$peak=0L
while (!$run.WaitForExit(600)) {
    $run.Refresh()
    $sum=([long]$run.WorkingSet64)
    $children=Get-CimInstance Win32_Process -Filter "ParentProcessId=$($run.Id)"
    foreach ($child in $children) {$sum+=[long]$child.WorkingSetSize}
    $peak=[Math]::Max($sum,$peak)
    if($sum -gt 500000000L) {throw 'Synthesis memory budget exceeded'}
}
[pscustomobject]@{exit=$run.ExitCode;sample_peak_bytes=$peak;pid=$run.Id;seconds=((Get-Date)-$start).TotalSeconds} | ConvertTo-Json | Set-Content -LiteralPath "$LogBase.json" -Encoding utf8NoBOM
Get-Content -LiteralPath "$LogBase.log" -Tail 4
Get-Content -LiteralPath "$LogBase.err"
if($run.ExitCode){throw 'Build failed'}
