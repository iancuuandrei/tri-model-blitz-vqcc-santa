# SPDX-License-Identifier: Apache-2.0
param([ValidateSet("build","checks","wsl")]$Phase)
$ErrorActionPreference="Stop"
$PSNativeCommandUseErrorActionPreference=$true
Set-Location -LiteralPath $PSScriptRoot
$env:PEAK161="$PSScriptRoot\logs\peak.jsonl"
$env:CUDA_VISIBLE_DEVICES=''
foreach($key in 'OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','RAYON_NUM_THREADS') { Set-Item "Env:$key" 1 }
$env:PYTHONDONTWRITEBYTECODE=1
$python=(Get-Command python).Source
$root=Split-Path (Split-Path $PSScriptRoot)
$official="$root\data\official\verifiers\dfthcsos"
$km="$(Split-Path $root)\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km"
if ($Phase -eq "build"){
 if ((Get-ChildItem release -Force).Count -gt 0){throw "Release already populated"}
 & $python -I -B -u run161.py prepare161
 & $python -I -B -u src/build.py --out release --log verify_logs/build.json
}
if ($Phase -eq "checks"){
 $jobs=[ordered]@{
  windows="run161.py verify161 windows"
  family="run161.py verify161 family"
  independent_zip_audit="src/audit_zip134.py release/best.zip src/inputs/lower.npz verify_logs/independent_zip_audit.json"
  clean_rebuild="src/clean_rebuild.py --package --source source.zip --best release/best.zip --log verify_logs/clean_rebuild.json"
  native_faults="src/native_faults.py release $official $km verify_logs/native_faults.json"
 }
 $pslist=@()
 foreach($job in $jobs.GetEnumerator()){
    $tag=$job.Key
    if(Test-Path "verify_logs\$tag.json"){ continue }
    $arguments=$job.Value
    if($tag -eq 'clean_rebuild' -and (Test-Path source.zip)){$arguments=$arguments.Replace('--package ','')}
    $pslist+=Start-Process -FilePath $python -WorkingDirectory $PSScriptRoot -ArgumentList "-I -B -u $arguments" -WindowStyle Hidden -RedirectStandardOutput "$PSScriptRoot\logs\$tag.txt" -RedirectStandardError "$PSScriptRoot\logs\$tag.err" -PassThru
    Write-Output "$tag PID $($pslist[-1].Id)"
 }
 foreach($proc in $pslist){$proc.WaitForExit();Write-Output "$($proc.Id) exit $($proc.ExitCode)"}
 if($pslist | Where-Object ExitCode -NE 0){throw "A release check failed"}
}
if ($Phase -eq "wsl"){
 $win=Get-Content verify_logs/windows.json -Raw | ConvertFrom-Json
 $family=Get-Content verify_logs/family.json -Raw | ConvertFrom-Json
 if($win.status -ne 'PASS' -or $win.submission_sha256 -ne $family.submission_or_family_sha256 -or !$family.verified){throw 'Windows checks incomplete'}
 if((Get-FileHash "$official\verify.py").Hash -ne '0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'){throw 'Verifier hash mismatch'}
 wsl.exe -d Ubuntu --exec env CUDA_VISIBLE_DEVICES= bash src/run_wsl_certify134.sh --threads 2 /mnt/d/tri-model-blitz/04-google-quantum-vqcc release verify_logs
}
