# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
$env:CUDA_VISIBLE_DEVICES='-1'
function Test-OccupiedByOtherJob {
    $last=(Get-Content logs\availability.log -Tail 1).Split(' ')
    return ($last.Length -ge 3 -and $last[2] -eq '39112' -and [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) -gt 0)
}
Set-Content hold.cpu 'Reference CPU runs during external contention'
try {
    foreach ($tag in 'P9_mix_35','P11_sota_35','P9_mix_37','P7_m16_12','dense15'){
        if (!(Test-OccupiedByOtherJob)) {break}
        if (Test-Path -LiteralPath "checks\cpu_$tag.npz") {continue}
        if ($tag -eq 'dense15') { $front=58; $steps=24 } else { $front=29; $steps=16 }
        python -B -u cpu157.py $tag $front $steps *> "logs\cpu_$tag.log"
        if ($LASTEXITCODE -ne 0) {Get-Content "logs\cpu_$tag.log" -Tail 12; throw 'CPU control failed'}
        if (!(Test-Path -LiteralPath "work\cpu_${tag}_h2.npz") -or !(Test-OccupiedByOtherJob)) {break}
        python -B -u finish.py "cpu_$tag" *> "logs\finish_cpu_$tag.log"
        if ($LASTEXITCODE -ne 0) {Get-Content "logs\finish_cpu_$tag.log" -Tail 12; throw 'CPU fitting failed'}
        if (!(Test-OccupiedByOtherJob)) {break}
        python -B -u raw.py "checks/cpu_$tag.npz" *> "logs\raw_cpu_$tag.log"
        Get-Content "logs\raw_cpu_$tag.log" -Tail 1
        if ($LASTEXITCODE -ne 0) {throw 'Control replay failed'}
    }
} finally {Remove-Item -LiteralPath .\hold.cpu}
