# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory=$true)][string[]]$Labels)
. "$PSScriptRoot\env94.ps1"
foreach($label in $Labels){
 $report=Get-Content -LiteralPath "runs\$label\report.json" -Raw | ConvertFrom-Json
 if ($report.waves -ne 320){throw "Incomplete $label"}
 if (Test-Path -LiteralPath "runs\$label\table.cpu.json"){throw "Already recovered $label"}
 $worker=if($report.variant -eq 'bounded'){'polish94.py'}else{'recover94.py'}
 & $py -u -B $worker $label *> "recover_$label.log"
 Get-Content "recover_$label.log" -Tail 5
 if($LASTEXITCODE -ne 0){throw "Recovery failed $label"}
}

