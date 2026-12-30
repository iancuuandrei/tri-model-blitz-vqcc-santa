# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory=$true)][string]$Arm,[ValidateSet("fast","tuned","strong","final")][string]$Profile="tuned",[ValidateRange(1,5)][int]$Workers=3)
. "$PSScriptRoot\env94.ps1"
if($Arm -notmatch '^[A-Za-z0-9]+$'){throw 'Invalid target'}
$dir="arms\$Arm"
$rc=(Get-Content "$dir\result.cpu.json" -Raw | ConvertFrom-Json)
if(-not $rc.passes){throw 'Chemistry must pass before synthesis'}
if((Get-FileHash "$dir\result.npz" -Algorithm SHA256).Hash -ne $rc.sha256){throw 'Chemistry receipt mismatch'}
if($Profile -eq 'final'){
 & $py -u -B leader96.py $Arm *> "$($Arm)_terminal.log"
 if($LASTEXITCODE -ne 0){throw 'terminal search'}
 & $py -u -B batch96.py "arms/$Arm" gather
 if($LASTEXITCODE -ne 0){throw 'trace gathering'}
}else{
 & $py -u -B queue96.py proof arms $Profile "$Workers" $Arm *> "$($Arm)_$Profile.log"
 if($LASTEXITCODE -ne 0){Get-Content "$($Arm)_$Profile.log" -Tail 10;throw 'Compilation did not complete'}
 Get-Content "$($Arm)_$Profile.log" -Tail 2
}
if(-not (Test-Path "$dir\lambda\summary.json")){
 & $py -u -B lambda96.py "arms/$Arm/result.npz" *> "$($Arm)_lambda.log"
 if($LASTEXITCODE -ne 0){throw 'normalization refit'}
}
$p=(Get-Content "$dir\proof.json" -Raw|ConvertFrom-Json)
$l=(Get-Content "$dir\lambda\summary.json" -Raw|ConvertFrom-Json)
if($p.checked -ne 44190 -or $p.max_nq -gt 128 -or $p.hmr_residual -ne 0 -or $p.killed -ne 90 -or $p.z_pow -ne 0){throw 'Trace verification'}
[PSCustomObject]@{arm=$Arm;pass_ccx=$p.ccx;checks=$p.checked;projected=(6439+2*$p.ccx)*405*$l.best.official.lambda_eff}
