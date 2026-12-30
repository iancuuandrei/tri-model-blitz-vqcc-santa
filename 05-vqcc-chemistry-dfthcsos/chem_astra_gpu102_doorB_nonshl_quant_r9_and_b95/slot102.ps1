# SPDX-License-Identifier: Apache-2.0
param([string]$JobFile,[string[]]$Params,[int]$MaxChecks=80)
. .\env94.ps1
$tag=$Params[0]
if(Test-Path -LiteralPath (Join-Path 'runs' $tag)){throw "Run already exists $tag"}
for($i=0;$i -lt $MaxChecks;$i++){
    $used=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
    if($LASTEXITCODE -ne 0){throw 'nvidia-smi failed'}
    Add-Content -Path slot.csv -Value ("{0},{1},{2}" -f (Get-Date -Format o),$tag,$used)
    if($used -eq 0){
        $env:CUDA_VISIBLE_DEVICES='0'
        & $py -u -B $JobFile @Params *> "$tag.log"
        $status=$LASTEXITCODE
        Get-Content "$tag.log" -Tail 4
        if($status -ne 0){throw "$tag failed"}
        return
    }
    Start-Sleep -Seconds 10
}
throw "No idle GPU for $tag"
