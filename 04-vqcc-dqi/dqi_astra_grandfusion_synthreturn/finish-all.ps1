param([string]$Python)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$required=Get-Process -Id 11252,34468,33268 -ErrorAction SilentlyContinue | Where-Object ProcessName -In 'pwsh','python'
if ($required) {Wait-Process -InputObject $required}
foreach($n in 'release\scan\results.json','release\scan\evidence.zip','work\isolated-proof\dqi.kmb','receipts\native-resident.json'){
 if(-not (Test-Path -LiteralPath $n)){throw "missing $n"}
}
if(Test-Path 'release\proof\isolated_rebuild.json'){throw 'already checked proof archive'}
& $Python -B tools\limit.py $Python -uB work\audit_proof.py *> receipts\proof-audit.txt
if($LASTEXITCODE){throw 'proof package audit'}
if(Test-Path 'RESULTS.md'){throw 'delivery already present'}
& $Python -B tools\limit.py $Python -uB work\deliver.py *> receipts\finalize.txt
if($LASTEXITCODE){throw 'final summary'}
Write-Output "Completed $(Get-Date -Format o)"
