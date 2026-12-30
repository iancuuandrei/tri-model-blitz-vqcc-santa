# SPDX-License-Identifier: Apache-2.0
param([string]$tag,[string]$script,[string[]]$params123=@())
. "$PSScriptRoot\env.ps1"
$env:COUPLED_GPU='1'
$env:BRANCH111='1'
$env:CUDA_MODULE_LOADING='LAZY'
$env:VECLIB_MAXIMUM_THREADS=$env:BLIS_NUM_THREADS='1'
$env:PYTHONNOUSERSITE='1'
if (Test-Path "runs/$tag.out"){throw "run tag already used"}
$pr=Start-Process -FilePath $py -ArgumentList (@('-B','-u',$script)+$params123) -PassThru -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "runs/$tag.out" -RedirectStandardError "runs/$tag.err" -WindowStyle Hidden
$mine=$pr.Id
$owner=$pr
while(!$pr.WaitForExit(2200)){
 $pr.Refresh()
 if($mine -eq $pr.Id){
  $child=Get-CimInstance Win32_Process -Filter "ParentProcessId=$mine AND Name='python.exe'" | Select-Object -First 1
  if($child){$mine=$child.ProcessId; $owner=Get-Process -Id $mine}
 }
 if($owner.HasExited){break} else {$owner.Refresh()}
 $mem=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
 $foreign=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | Where-Object {$_ -and [int]$_ -ne $mine})
 "$tag,$mine,$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds()),$mem,$($owner.PeakWorkingSet64),$($foreign -join '|')" | Add-Content -LiteralPath 'hardware.csv'
 if($foreign.Count -or $mem -gt 3680 -or $owner.PeakWorkingSet64 -gt 830000000){
   Set-Content -LiteralPath 'halt' -Value "hardware pause $tag"
 }
}
$pr.WaitForExit()
$pr.Refresh()
 $owner=$pr
$mem=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
"$tag,$mine,$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds()),$mem,$($owner.PeakWorkingSet64),exit$($pr.ExitCode)" | Add-Content -LiteralPath 'hardware.csv'
Get-Content "runs/$tag.err" -Tail 18
Get-Content "runs/$tag.out" -Tail 3
if($pr.ExitCode -ne 0){throw "failure $tag"}



