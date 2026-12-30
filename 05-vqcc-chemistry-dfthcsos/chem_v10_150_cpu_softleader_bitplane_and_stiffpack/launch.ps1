# SPDX-License-Identifier: Apache-2.0
param([string]$batch,[string]$prog,[int]$count,[string[]]$tasks)
$env:CUDA_VISIBLE_DEVICES=""
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:PYTHONDONTWRITEBYTECODE="1"
$env:RSS143="218000000"
New-Item -ItemType Directory -Force -Path logs | Out-Null
$py=(Get-Command python).Source
$workers=@()
for($i=0;$i -lt $count;$i++){
  $keys=for($j=$i;$j -lt $tasks.Length;$j+=$count){$tasks[$j]}
  $name="logs/$batch$i"
  $p=Start-Process -FilePath $py -ArgumentList (@("-B","-u",$prog)+@($keys)) -WindowStyle Hidden -PassThru -RedirectStandardOutput "$name.out" -RedirectStandardError "$name.err" -WorkingDirectory $PWD.Path
  $workers+=$p
  "$name $($p.Id)"
}
foreach($p in $workers){$p.WaitForExit(); "$($p.Id) $($p.ExitCode)"}
