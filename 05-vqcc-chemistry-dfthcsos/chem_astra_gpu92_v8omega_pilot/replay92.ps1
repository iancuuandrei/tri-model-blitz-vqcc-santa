# SPDX-License-Identifier: Apache-2.0
# Fresh replay from a code-only copy on a Windows reference machine.
. "$PSScriptRoot\env92.ps1"
if((Test-Path runs) -or (Test-Path prep)){throw 'Use a fresh code-only directory. This script preserves all prior evidence.'}
function Invoke-PilotProcess {
    param([string]$Program,[string[]]$Arguments,[bool]$Gpu=$false)
    if($Gpu){$env:CUDA_VISIBLE_DEVICES='0'}else{$env:CUDA_VISIBLE_DEVICES='-1'}
    & $py -u -B $Program @Arguments
    if($LASTEXITCODE -ne 0){throw "Failed $Program $Arguments"}
    $env:CUDA_VISIBLE_DEVICES='-1'
}
foreach($target in @('omega_perm85','bank_solver82','planted92','sequential92','local92','swaps92','joint92')){
    $options=@('-std=c++17','-O3','-march=x86-64-v3','-shared','-static')
    if($target -in @('local92','swaps92','joint92')){$options+='-ffast-math'}
    $output=if($target -eq 'bank_solver82'){'bank_solver82_v2.dll'}else{"$target.dll"}
    g++ @options -o $output "$target.cpp"
    if($LASTEXITCODE -ne 0){throw "Compilation failed $target"}
}
foreach($lib in @('hybrid77.dll','planes.dll')){
    Copy-Item -LiteralPath "..\chem_astra85_omega_coupled_cotrain\$lib" -Destination $PSScriptRoot
}
Invoke-PilotProcess receipt92.py @('--baseline')
foreach($m in @(256,128)){
    $steps=if($m -eq 256){12000}else{10000}
    Invoke-PilotProcess magnitudes92.py @("$m","$steps") $true
    $folder="runs/A1_$($m)_$($steps)/s$steps"
    Invoke-PilotProcess receipt92.py @('--vectors',$folder)
    if((Get-Content "$folder/cpu.json" -Raw | ConvertFrom-Json).packed_mHa -le 15){throw 'Different experimental outcome. Review affine gate.'}
}
Invoke-PilotProcess check_psd92.py @()
Invoke-PilotProcess control26.py @()
Invoke-PilotProcess control85.py @()
$oneA='omega_37_16_12_1 local_37_80_8_1 local_42_80_8_1 local_24_186_7_1 plant_37_10_12_1'.Split(' ')
$oneB='omega_42_16_12_1 plant_37_8_12_1 local_37_30_7_1 local_42_30_7_1 local_24_120_7_1 plant_37_12_12_1'.Split(' ')
$twoA='omega_37_16_12_2 omega_42_16_12_2 local_37_80_8_2 local_42_80_8_2 local_24_186_7_2'.Split(' ')
$twoB='plant_37_8_12_2 plant_37_10_12_2 plant_37_12_12_2 local_37_30_7_2 local_42_30_7_2 local_24_120_7_2'.Split(' ')
$oneS='local_37_80_8_1_swap local_42_80_8_1_swap local_24_186_7_1_swap'.Split(' ')
$twoS='local_37_80_8_2_swap local_42_80_8_2_swap local_24_186_7_2_swap'.Split(' ')
foreach($group in @($oneA,$oneB,$twoA,$twoB,$oneS,$twoS)){
    Invoke-PilotProcess prepare92.py $group
    Invoke-PilotProcess series92.py $group $true
    Invoke-PilotProcess recover92.py (@('primary')+$group)
}
$match='omega_37_16_12_2 omega_42_16_12_2 plant_37_8_12_2 local_37_80_8_2 local_42_80_8_2 local_24_186_7_2'.Split(' ')
Invoke-PilotProcess sequential92.py $match
$seq=@($match|ForEach-Object {"$($_)_seq"})
Invoke-PilotProcess series92.py $seq $true
Invoke-PilotProcess recover92.py (@('primary')+$seq)
Invoke-PilotProcess recover92.py (@('deep','omega_37_16_12_1','omega_37_16_12_2','omega_42_16_12_2','plant_37_8_12_1')+$oneS)
Invoke-PilotProcess one92.py @('omega_42_16_12_1','primary')
Invoke-PilotProcess full92.py @('all','omega_37_16_12_1/deep','omega_42_16_12_1/primary_one')
Invoke-PilotProcess gauge92.py @('omega_37_16_12_1/deep','omega_42_16_12_1/primary_one')
Invoke-PilotProcess reopen92.py @('3','omega_37_16_12_2','omega_42_16_12_2')
Invoke-PilotProcess reopen92.py @('2','local_37_80_8_1_swap','local_42_80_8_1_swap','plant_37_8_12_1','local_24_186_7_1_swap')
Invoke-PilotProcess finish92.py @('7,3','local_37_80_8_1_swap')
Invoke-PilotProcess finish42.py @('7,3','local_42_80_8_1_swap')
Invoke-PilotProcess offset92.py @('local_42_80_8_1_swap','reopen4')
Invoke-PilotProcess pairs92.py @('local_42_80_8_1_swap','reopen5')
Invoke-PilotProcess gauge92.py @('local_42_80_8_1_swap/reopen5_pairs')
Invoke-PilotProcess finish42.py @('8,4','omega_42_16_12_2')
Invoke-PilotProcess mixed92.py @()
Invoke-PilotProcess raw92.py @()
# EXPERIMENT_END
Invoke-PilotProcess floor92.py @()
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free --format=csv | Set-Content -Encoding ascii -LiteralPath 'gpu_final.csv'
Invoke-PilotProcess receipt92.py @('--raw','runs/omega_37_16_12_1/deep_gauge/table.cpu.json')
Invoke-PilotProcess audit92.py @()
Invoke-PilotProcess report92.py @()
Invoke-PilotProcess publish92.py @()
Invoke-PilotProcess chart92.py @()
python -B schema92.py
if($LASTEXITCODE -ne 0){throw 'Discovery validation failed'}
Invoke-PilotProcess quality92.py @()
Invoke-PilotProcess checksums92.py @('--build')
