# SPDX-License-Identifier: Apache-2.0
# Run only in a fresh source copy at the same directory depth.
. "$PSScriptRoot\env94.ps1"
function Invoke-AstraReproduction {
    & $py -u -B @args
    if($LASTEXITCODE -ne 0){throw "Python stage failed $args"}
}
if((Test-Path 'runs') -or (Test-Path 'best_submission.npz') -or (Test-Path 'control')){throw 'Use an empty source extraction'}
& .\native94.ps1
Invoke-AstraReproduction compile94.py
Invoke-AstraReproduction reference94.py
Invoke-AstraReproduction pins94.py
Invoke-AstraReproduction bank94.py
Invoke-AstraReproduction bankprove94.py
Invoke-AstraReproduction zero94.py
Invoke-AstraReproduction syntheticfull94.py
Invoke-AstraReproduction leader94.py
Invoke-AstraReproduction proof94.py
foreach($sweep in 'bzero94.py','short94.py','late94.py','anchors94.py'){Invoke-AstraReproduction $sweep}
Invoke-AstraReproduction scale94.py ..\chem_astra89_certify_v7apex_267m_allgreen\release\submission.npz control/scaled 3814
Invoke-AstraReproduction raw93.py control/scaled/scale2.npz control/scaled/scale3.npz
Invoke-AstraReproduction costfit94.py control/scaled/scale3.npz fixed
Invoke-AstraReproduction raw93.py control/fixed/t3.npz control/fixed/t4.npz
Invoke-AstraReproduction extension94.py control/fixed/t3.npz extended
Invoke-AstraReproduction raw93.py control/extended/t1.npz control/extended/t2.npz control/extended/t3.npz
& .\gpu94.ps1 A1_12 12 10 0 2041
& .\gpu94.ps1 A2_12 12 10 1 2041
& .\serial94.ps1 -Jobs @('A1R_12/12/10/0/2041','B1_12/12/12/0/2145','B1_14/14/12/0/2145','A2R_12/12/10/1/2041','B2_12/12/12/1/2145')
& .\periodic94.ps1 B2_14 14 12 1 2145
& .\periodic94.ps1 M1_14 14 mix 0 2145
& .\cell94.ps1 A1C_10 10 10 0 2041
& .\periodic94.ps1 A2R_14 14 10 1 2041
foreach($label in 'A1_12','A2_12','A1R_12','B1_12','B1_14','A2R_12','B2_12','B2_14','M1_14','A1C_10','A2R_14'){
    & .\post94.ps1 $label
    Invoke-AstraReproduction diag94.py $label
    Invoke-AstraReproduction controls94.py $label
    if($label -in @('A1R_12','B1_14','B2_12','B2_14','M1_14','A1C_10','A2R_14')){Invoke-AstraReproduction proof94.py "runs\$label\table.npz"}
}
Invoke-AstraReproduction fixedgrid94.py
Invoke-AstraReproduction export94.py
Invoke-AstraReproduction verify94.py
Invoke-AstraReproduction publish94.py
Invoke-AstraReproduction report94.py
Invoke-AstraReproduction chart94.py
Invoke-AstraReproduction archive94.py
& python -B schema94.py
if($LASTEXITCODE -ne 0){throw 'Schema validation failed'}
Invoke-AstraReproduction checksum94.py --build



