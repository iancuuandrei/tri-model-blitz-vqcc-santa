# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory)][string]$Official,[string]$Python='python.exe',[int]$Batches=16)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=Join-Path $PSScriptRoot 'tmp'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:VERIFIERS=Join-Path $Official 'verifiers'
$env:PYTHONDONTWRITEBYTECODE='1'
if ((Get-FileHash -LiteralPath 'kmbsim.cpp').Hash -ne '26630063562B32909B0FAF049AA7F6873580BC3C60608D92D7ACD80118FEC81F'){throw 'Simulator source mismatch'}
$sha=(Get-FileHash -LiteralPath 'dqi.kmb').Hash.ToLowerInvariant()
if ($sha -ne (Get-Content 'dqi.resources.json' -Raw | ConvertFrom-Json).sha256) {throw 'Circuit digest mismatch'}
& g++.exe -std=c++20 -O3 -march=native -o tmp\kmbsim.exe kmbsim.cpp
if ($LASTEXITCODE) {throw 'C++ build'}
& $Python -B gen_inputs.py tmp\smoke.bin --circuit-sha $sha --salt kf-native-only --batches $Batches
if ($LASTEXITCODE) {throw 'Sampler'}
$proc=Start-Process -FilePath "$PSScriptRoot\tmp\kmbsim.exe" -ArgumentList @('verify','dqi.kmb','tmp\smoke.bin',"$Batches") -WindowStyle Hidden -RedirectStandardOutput "$PSScriptRoot\receipts\smoke.json" -RedirectStandardError "$PSScriptRoot\receipts\smoke.log" -PassThru
$peak=0L
while (!$proc.HasExited){
    $proc.Refresh()
    $peak=[math]::Max($peak,$proc.PeakWorkingSet64)
    if($peak -gt 1930000000L){$proc.Kill(); throw 'native memory limit'}
    Start-Sleep -Milliseconds 150
}
$proc.WaitForExit()
if($proc.ExitCode -ne 0){throw 'Native simulator exited with an error'}
$r=Get-Content -LiteralPath 'receipts\smoke.json' -Raw | ConvertFrom-Json
[ordered]@{peak_working_set_bytes=$peak;sha256=$sha;batches=$Batches;sampler_salt='kf-native-only';result=$r} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath 'receipts\native.json' -Encoding utf8NoBOM
Get-Content -LiteralPath 'receipts\native.json'
if ($r.shots -ne 256*$Batches -or $r.value_errors -or $r.phase_errors) {throw 'Failed native smoke test'}
