# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory=$true)][string[]]$Names)
. "$PSScriptRoot\env.ps1"
foreach($name in $Names){
    if($name -notmatch '^(D[23]4|T24|B1|P1)_k[23]$'){throw "Unexpected wave $name"}
    $path=Join-Path $PSScriptRoot "exports\$name.npz"
    if(-not (Test-Path -LiteralPath $path)){
        & $py -B -u soft133.py $name *> "logs\$name.log"
        if($LASTEXITCODE -ne 0){Get-Content "logs\$name.log" -Tail 10;throw "$name stopped in locking"}
    }
    python -B -u check133.py $name *> "logs\${name}_raw.log"
    if($LASTEXITCODE -ne 0){Get-Content "logs\${name}_raw.log" -Tail 12;throw "$name stopped in raw replay"}
    Get-Content "logs\${name}_raw.log" -Tail 2
    $receipt=Get-Content "receipts\raw_$name.json" -Raw | ConvertFrom-Json
    if($receipt.checks[-1].strict_pass){Write-Output "Strict chemistry accepted $name"}
    nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv | Set-Content "receipts\post_$name.csv"
}
