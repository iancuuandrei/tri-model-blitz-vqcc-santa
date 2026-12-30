# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory=$true)][string[]]$Jobs)
. "$PSScriptRoot\env94.ps1"
foreach($task in $Jobs) {
 $parts=$task.Split('/')
 if($parts.Length -ne 5){throw "Expected label/depth/checks/planted/seed"}
 $label=$parts[0]
 if(Test-Path -LiteralPath "runs\$label"){throw "Already exists $label"}
 & "$PSScriptRoot\bounded94.ps1" $label ([int]$parts[1]) $parts[2] ([int]$parts[3]) ([int]$parts[4])
 if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath "runs\$label\report.json")){throw "Failed $task"}
 Copy-Item gpu_final.csv -Destination "runs\$label\released.csv"
}

