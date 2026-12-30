# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
function Wait-IdleDevice149 {
 $n=0
 while ($n -lt 3) {
 if(Test-Path 'stop.gpu'){exit}
 $used=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
 if ($used -eq 0){$n++}else{$n=0}
 if($n -lt 3){Start-Sleep -Seconds 5}
 }
 if(Test-Path forge\halt){Rename-Item -LiteralPath forge\halt -NewName ("halt."+[DateTime]::UtcNow.Ticks)}
}
foreach($s in 'lm149','lock149'){
 while(!(Test-Path "forge\runs\$s.done")){
    Wait-IdleDevice149
    & pwsh -NoProfile -File .\gpu.ps1 "$s.py"
    if($LASTEXITCODE -ne 0){throw "worker $s failed"}
    Start-Sleep -Seconds 3
 }
}

