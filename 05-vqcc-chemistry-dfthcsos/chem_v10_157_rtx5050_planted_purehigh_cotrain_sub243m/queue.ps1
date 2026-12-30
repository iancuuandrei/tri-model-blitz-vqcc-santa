# SPDX-License-Identifier: Apache-2.0
param([string[]]$Arms=@('P7_m16_35,160,50,94','P9_mix_35,108,36,74','P11_sota_35,108,36,74','P9_mix_37,120,40,78','P7_m16_12,108,36,74','shared7_37,108,36,74','dense15,254,68,135'))
. .\env.ps1
if (!(Test-Path -LiteralPath work\push.done)) {throw 'Deep push pending'}
$pending=@()
foreach ($arm in $Arms) {
    $id=$arm.Split(',')[0]
    if (!(Test-Path -LiteralPath "work\${id}_h2.npz")) {$pending+=$arm}
}
if ($pending.Length -gt 0) {
    $file="logs\queue_$([DateTime]::Now.Ticks).log"
    & $py -u -B train.py @pending *> $file
    $code=$LASTEXITCODE
    Get-Content -LiteralPath $file -Tail 10
    if ($code -ne 0) { throw 'Training worker stopped' }
}
nvidia-smi --query-gpu=name,memory.used --format=csv
