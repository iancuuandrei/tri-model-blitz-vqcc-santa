# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
$end=[DateTime]::UtcNow.AddMinutes(10)
while(-not (Test-Path 'extensions\PH1fit\best.json')){
 if([DateTime]::UtcNow -gt $end){throw 'First fit missing'}
 Start-Sleep -Seconds 5
}
& $py -u -B jointfit96.py extensions/PH1mixfit/step5.npz PH1more 6 *> PH1more.log
if($LASTEXITCODE -ne 0){throw 'Repeated mixed trial failed'}
& $py -u -B continue98.py secondfit 1 PH1right/fit/6 PH1reorder/fit/6 *> secondfit.log
if($LASTEXITCODE -ne 0){throw 'A second-stage arm failed'}
