# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env.ps1"
foreach($tag in '24_63_22','D24_k2','26_63_20'){
    if(Test-Path halt){break}
    if(-not (Test-Path "receipts\${tag}_base.raw.json")){
        & .\stage135.ps1 -Tag $tag -Phases @('lock','base')
    }
    $verdict=Get-Content "receipts\${tag}_base.raw.json" -Raw | ConvertFrom-Json
    if($tag -eq 'D24_k2' -and -not $verdict.chemistry_pass){
        & .\stage135.ps1 -Tag $tag -Phases @('repair')
        $verdict=Get-Content "receipts\${tag}_repair.raw.json" -Raw | ConvertFrom-Json
        if(-not $verdict.chemistry_pass){continue}
    }
    & .\stage135.ps1 -Tag $tag -Phases @('even','more')
}

