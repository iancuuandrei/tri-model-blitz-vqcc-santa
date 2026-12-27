# SPDX-License-Identifier: Apache-2.0
param(
 [string]$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
 [string]$Project='D:\tri-model-blitz\04-google-quantum-vqcc',
 [string]$Boost=''
)
# The optional comparison starts with the user's continuous checkpoint, separate
# from the official-input-only generator in rebuild.ps1.
Set-Location -LiteralPath $PSScriptRoot
$ErrorActionPreference='Stop'
if(!$Boost){$Boost=Join-Path $Project 'sota_strike\chem_neon_fullxor_cotrain\boost_9_127_48_pos.npz'}
$Boost=(Resolve-Path $Boost).Path
if((Get-FileHash $Boost).Hash -ne '26ce96c6b2b51812c3225ad364d2b27dfa32f72ffc367518dff0c6c924763584'){throw 'Unexpected control checkpoint'}
$env:OPENBLAS_NUM_THREADS='2'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:DFTHCSOS=Join-Path $Project 'data\official\verifiers\dfthcsos'
$env:TEMP=$PWD.Path
$env:TMP=$PWD.Path
$env:CUDA_CACHE_PATH=Join-Path $PWD.Path '.cuda'
$env:PYTHONDONTWRITEBYTECODE='1'
function Invoke-ResearchStep {
    & $Python -B -u @args
    if($LASTEXITCODE -ne 0){throw "Python failed $args"}
}
& g++.exe -O3 -std=c++17 -ffast-math -static -shared one.cc -o one.dll
if($LASTEXITCODE -ne 0){throw 'Building one.cc failed'}
Invoke-ResearchStep raw.py --compact
Invoke-ResearchStep measure.py $Boost
Invoke-ResearchStep chains.py
Invoke-ResearchStep experiment.py $Boost boost '127,48' '111,48' '127,45' '127,46' '127,47'
Invoke-ResearchStep bounds.py boost_127_48 boost_111_48 boost_127_45 boost_127_46 boost_127_47
$env:OPENBLAS_NUM_THREADS='1'
Invoke-ResearchStep joint.py $Boost linked 2 -1
Invoke-ResearchStep descent.py linked_2 linked_lambda_0.09.npz linked stepped
if(Test-Path cone_127_48.npz){
    Invoke-ResearchStep joint.py cone_127_48.npz origin 2 -1
    $rec=Get-Content origin_lambda.json -Raw | ConvertFrom-Json | Where-Object {$_.e2_mHa -lt 19.95} | Sort-Object lambda_eff | Select-Object -First 1
    $price=$rec.price.ToString([Globalization.CultureInfo]::InvariantCulture)
    Invoke-ResearchStep descent.py origin_2 "origin_lambda_$price.npz" linked rawstepped
}
$env:OPENBLAS_NUM_THREADS='2'
Invoke-ResearchStep anchoring.py
Invoke-ResearchStep numeric_check.py
Invoke-ResearchStep tail_stress.py
Invoke-ResearchStep solver\design.py boost_127_48_p2\submission.npz d47
Invoke-ResearchStep solver\design.py tail_stress\submission.npz d47tail
$env:ANGLE_INPUT=Join-Path $PSScriptRoot 'boost_127_48_p2\submission.npz'
Push-Location solver
try{
    Invoke-ResearchStep native.py
    Invoke-ResearchStep solve143.py ../d38 4 0 1
}finally{Pop-Location}
$env:PROJECT=$Project
$env:WSLENV="PROJECT/p:"+$env:WSLENV
& wsl.exe -d Ubuntu --cd $PSScriptRoot -- bash compile.sh boost_127_48_p2 d47 d38
if($LASTEXITCODE -ne 0){throw 'Circuit compilation or proof failed'}
& wsl.exe -d Ubuntu --cd $PSScriptRoot -- bash compile.sh tail_stress d47tail d38
if($LASTEXITCODE -ne 0){throw 'Tail test compilation or proof failed'}
Write-Output 'Circuit diagnostic only. This table fails the numerical thresholds.'
