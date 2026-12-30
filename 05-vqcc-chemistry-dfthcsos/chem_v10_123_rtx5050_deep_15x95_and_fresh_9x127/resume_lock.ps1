# SPDX-License-Identifier: Apache-2.0
param([int]$maxMinutes=80,[string]$name='D15')
. "$PSScriptRoot\env.ps1"
$end=[DateTime]::UtcNow.AddMinutes($maxMinutes)
while ([DateTime]::UtcNow -lt $end){
    $used=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    $compute=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if($used -gt 0 -or $compute.Count){
        "$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds()),$used,$($compute -join '|')" | Add-Content -LiteralPath 'external.csv'
        Start-Sleep -Seconds 15
        continue
    }
    $tag="resume_$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())"
    if(Test-Path halt){
        if((Get-Content halt) -notmatch '^hardware pause (deepResume|resume_\d+)$'){throw 'Review pause'}
        Move-Item -LiteralPath "$PSScriptRoot\halt" -Destination "$PSScriptRoot\runs\$tag.previous"
    }
    $ck="runs\$name.npz"
    if(!(Test-Path $ck)){throw "No lock checkpoint"}
    Get-FileHash $ck -Algorithm SHA256 | Select-Object -ExpandProperty Hash
    try {
        & "$PSScriptRoot\launch.ps1" $tag deep.py @($name)
        return
    }catch{
        $tail=(Get-Content 'hardware.csv' -Tail 1)
        if(($tail -like "$tag,*exit4" -and (Test-Path halt)) -or ($_ -match 'External GPU activity') -or ((Test-Path "runs/$tag.err") -and (Select-String -Quiet -LiteralPath "runs/$tag.err" -Pattern 'assert free>=5120'))){continue}
        throw
    }
}
throw 'Timed out before completing the lock'
