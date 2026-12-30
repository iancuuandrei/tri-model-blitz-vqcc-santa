# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env.ps1"
$env:CUDA_VISIBLE_DEVICES='-1'
$used=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
$protected=Get-Process -Id 58852 -ErrorAction SilentlyContinue
$receipt=[ordered]@{
  time_utc=(Get-Date).ToUniversalTime().ToString('o')
  used_MiB=$used
  baseline_MiB=246
  baseline_restored=($used -eq 246)
  pid_58852_present=($null -ne $protected)
}
$receipt | ConvertTo-Json | Set-Content -Encoding utf8NoBOM release.json
foreach ($program in 'blend24.py','prepare111.py','replay.py','continuous111.py','audit111.py','results111.py','verify_handoff.py','chart111.py') {
  Write-Output $program
  & $py -B -u $program
  if ($LASTEXITCODE -ne 0) {throw "Verification stopped while running $program"}
}

