# SPDX-License-Identifier: Apache-2.0
# Use a clean copy of the source set. Existing evidence is never overwritten.
. "$PSScriptRoot\env94.ps1"
if((Test-Path runs) -or (Test-Path inputs) -or (Test-Path fci_cache)){throw 'Use an empty output tree for numerical regeneration'}
function Invoke-CPU102([string]$FileName,[string[]]$Params,[string]$LogName) {
    $env:CUDA_VISIBLE_DEVICES='-1'
    & $py -u -B $FileName @Params *> "$LogName.log"
    if($LASTEXITCODE){throw "Check $LogName.log"}
}
function Invoke-Device102([string]$FileName,[string[]]$Params){
    & .\slot102.ps1 -JobFile $FileName -Params $Params -MaxChecks 360
    if($LASTEXITCODE){throw "Check $FileName"}
}
$start=nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,nounits
if($start[1] -notmatch '5050.*, 0,'){throw 'GPU not clear'}
$start | Set-Content -Encoding ascii gpu_start.csv
Invoke-CPU102 preflight102.py @() preflight
Invoke-Device102 lattice102.py @('A_unif','uniform','r9','native','14','150')
Invoke-Device102 lattice102.py @('A_weight','weighted','r9','refined','56','160')
Invoke-Device102 ramp102.py @('A_focus','r9','native','224','112')
Invoke-CPU102 score102.py @('A_unif','SHL_refit','A_weight','A_focus') score_A
Invoke-Device102 ste102.py @('B_ste','r9','refined','132')
Invoke-CPU102 score102.py @('B_ste') score_B
Invoke-CPU102 screen102.py @('SHL','SHL_refit') screen
Invoke-CPU102 polishcpu102.py @('C_A','A_focus','6') C_A
Invoke-CPU102 polishcpu102.py @('C_B','B_ste','3') C_B
Invoke-CPU102 score102.py @('C_A','C_B') score_CAB
Invoke-CPU102 polishcpu102.py @('C_shlCPU','SHL','6') C_shlCPU
Invoke-CPU102 score102.py @('C_shlCPU') score_Cpure
Invoke-CPU102 control102.py @() score_matched
Invoke-CPU102 pairs102.py @('30000') pairs_30000
Invoke-CPU102 pairs102.py @('50000') pairs_50000
Invoke-CPU102 pairs102.py @('50000','SHL_match') pairs_50000SHL_match
Invoke-CPU102 onecheck102.py @('C_shlCPU','C_A') onecheck
Invoke-CPU102 proxcheck102.py @() D_cpu
Invoke-CPU102 score102.py @('D_cpu') score_Dcpu
Invoke-CPU102 polishcpu102.py @('C_Dcpu','D_cpu','3') C_Dcpu
Invoke-CPU102 score102.py @('C_Dcpu') score_CDcpu
Invoke-Device102 polish102.py @('C_shl','SHL','8')
Invoke-CPU102 score102.py @('C_shl') score_Cshl
Invoke-Device102 admm102.py @('D_admm','r9','refined','144','96')
Invoke-CPU102 score102.py @('D_admm') score_D
Invoke-Device102 polish102.py @('C_D','D_admm','6')
Invoke-CPU102 score102.py @('C_D') score_CD
Invoke-CPU102 gates102.py @('--complete') gate_one
Invoke-Device102 depth102.py @('B95','b95','70000')
Invoke-CPU102 gates102.py @('--complete') gate_two
$g=Get-Content gates.json -Raw|ConvertFrom-Json
if($g.B95.pass_gate){throw '100k crossed the separate extension gate. See the 175k procedure.'}
Invoke-CPU102 audit102.py @() readback
& .\finish102.ps1

