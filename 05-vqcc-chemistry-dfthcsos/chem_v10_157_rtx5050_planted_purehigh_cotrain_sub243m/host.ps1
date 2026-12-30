# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
$env:HOST_CAP='230000000'
$env:CUDA_VISIBLE_DEVICES='-1'
foreach ($tag in 'P7_m16_35','P9_mix_35','P11_sota_35','P9_mix_37','P7_m16_12','shared7_37','dense15'){
    while (!(Test-Path -LiteralPath "work\${tag}_h2.npz")){
        if (Test-Path -LiteralPath halt.host) {return}
        Start-Sleep -Seconds 8
    }
    if (!(Test-Path -LiteralPath "checks\${tag}.json")) {
        python -B -u finish.py $tag *> "logs\finish_$tag.log"
        if ($LASTEXITCODE -ne 0) {Get-Content "logs\finish_$tag.log" -Tail 12; throw "host fit failed $tag"}
    }
    if ($tag -in 'P7_m16_35','P9_mix_35','P11_sota_35','shared7_37') {
        python -B -u actual.py *>> logs\actual.log
        if ($LASTEXITCODE -ne 0) {Get-Content logs\actual.log -Tail 12; throw "pair check failed $tag"}
    }
}
