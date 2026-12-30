# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
$g=Get-Content .\gate95.json -Raw | ConvertFrom-Json
foreach($item in $g.promote){
    $sub=$item.Split('/')
    $tag="free_$($sub[1])_$($sub[2])"
    $state="$($sub[1])/$($sub[2])"
    $scale=if((Get-Content -LiteralPath $item -Raw | ConvertFrom-Json).e_c_mHa -gt 20){'0.18'}else{'1'}
    .\gpu95.ps1 $tag unconstrained95.py $tag $state $scale
    & $py -u -B checkfree95.py $tag *> "$tag.cpu.log"
    if($LASTEXITCODE -ne 0){Get-Content "$tag.cpu.log" -Tail 10;throw 'Unconstrained CPU stage failed'}
    Get-Content "$tag.cpu.log" -Tail 1
}
