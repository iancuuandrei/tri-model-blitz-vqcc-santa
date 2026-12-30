# SPDX-License-Identifier: Apache-2.0
param([string]$script="campaign")
. .\env.ps1
if ($script -notmatch '^[a-z0-9_]+$') {throw 'invalid local script'}
$logfile=Join-Path $PSScriptRoot ($script+"_"+(Get-Date -Format yyyyMMdd_HHmmss))
nvidia-smi | Out-File "$logfile.start"
$watch=Start-Process nvidia-smi -WindowStyle Hidden -ArgumentList '--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits','-lms','240' -RedirectStandardOutput "$logfile.csv" -PassThru
try {
    & $py -B -u "$script.py" > "$logfile.log" 2> "$logfile.err"
    $code=$LASTEXITCODE
} finally {
    if (!$watch.HasExited) {$watch.Kill();$watch.WaitForExit()}
    Start-Sleep -Seconds 2
    nvidia-smi | Out-File "$logfile.end"
}
Get-Content "$logfile.log" -Tail 2
Get-Content "$logfile.err" -Tail 12
exit $code
