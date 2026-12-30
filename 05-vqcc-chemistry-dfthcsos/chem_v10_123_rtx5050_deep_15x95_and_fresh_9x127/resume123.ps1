# SPDX-License-Identifier: Apache-2.0
# Rerun from the saved checkpoint when the local device becomes available.
. "$PSScriptRoot\env.ps1"
function Assert-DeviceIdle123 {
    if((nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) -or [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -ne 0){
        throw 'RTX 5050 already in use, no new process launched'
    }
    if(Test-Path halt){
        if((Get-Content halt) -notmatch '^hardware pause (resume_[0-9]+|deepResume|cold[A-B]_[0-9]+|runF[0-9]+_[0-9]+)$'){throw 'Review paused worker'}
        Move-Item -LiteralPath 'halt' -Destination ("runs\observed_{0}.previous" -f [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds())
    }
}
Assert-DeviceIdle123
if (!(Test-Path 'checks/D15_base0.npz')){
    & .\resume_lock.ps1
}
foreach($job in @('coldA','coldB')){
    Assert-DeviceIdle123
    $seed=if($job -eq 'coldA'){'123001'}else{'123002'}
    $file="restart\$($job)_polish.npz"
    if(!(Test-Path $file)){
        $tag=$job+'_'+[DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        & .\launch.ps1 $tag r9.py @($job,$seed,'810')
    }
}
$steps=@(0,6500,6500,6200,5600,5600,4600,4200,3600,3400,3200,3000)
foreach($n in 1..11){
    Assert-DeviceIdle123
    if(Test-Path "checks/F$($n)_fit0.npz"){continue}
    $mode=if($n -eq 1){'all20'}else{'mix'}
    $tag="runF$($n)_"+[DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $effort=[int]($n -le 5)
    $arg123="F$($n),best,$n,$mode,$(12360+$n),$($steps[$n]),$effort"
    & .\launch.ps1 $tag expand.py @($arg123)
}
& .\verify.ps1
