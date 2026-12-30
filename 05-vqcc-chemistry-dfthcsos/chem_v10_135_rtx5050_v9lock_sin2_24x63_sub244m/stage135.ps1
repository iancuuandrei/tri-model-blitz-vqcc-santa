# SPDX-License-Identifier: Apache-2.0
param([string]$Tag,[string[]]$Phases=@('lock','base','even','more'))
. "$PSScriptRoot\env.ps1"
foreach($phase in $Phases){
    if(Test-Path halt){break}
    $label="${phase}_$Tag"
    $log="logs\$label.log"
    if($phase -eq 'lock'){
        & $py -B -u lock135.py $Tag *> $log
    } elseif($phase -eq 'base'){
        python -B -u base135.py $Tag *> $log
    } else {
        & $py -B -u ladder135.py $Tag $phase *> $log
    }
    if ($LASTEXITCODE -ne 0){Get-Content $log -Tail 16;throw "$label failed"}
    nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total --format=csv | Set-Content "receipts\post_$label.csv"
    Get-Content $log -Tail 2
    if($phase -in 'even','more','repair'){
        $files=@(Get-ChildItem -Path "exports\$Tag*.npz" | Where-Object { -not (Test-Path "receipts\$($_.BaseName).raw.json") } | ForEach-Object FullName)
        if($files.Count -gt 0){
            python -B -u replay135.py @files *> "logs\raw_$label.log"
            if($LASTEXITCODE -ne 0){Get-Content "logs\raw_$label.log" -Tail 16;throw "raw $label failed"}
            Get-Content "logs\raw_$label.log" -Tail 2
        }
    }
}


