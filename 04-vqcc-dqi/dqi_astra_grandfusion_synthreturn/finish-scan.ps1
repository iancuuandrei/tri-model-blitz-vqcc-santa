param([string]$Python)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$required=Get-Process -Id 30744,19300,35676 -ErrorAction SilentlyContinue | Where-Object ProcessName -eq 'pwsh'
if ($required) {Wait-Process -InputObject $required}
foreach($n in 'second\receipts\2c100925857547f0\official.json','work\isolated-scan\dqi.kmb','second\receipts\projected_guards.csv'){
 if(-not (Test-Path -LiteralPath $n)){throw "missing $n"}
}
if(Test-Path 'receipts\stage2-tally.txt'){throw 'already launched'}
& pwsh.exe -NoProfile -File second\breakdown.ps1 -Python $Python -Tally > receipts\stage2-tally.txt 2> receipts\stage2-tally-error.txt
if($LASTEXITCODE){throw 'second tally'}
& $Python -B tools\limit.py $Python -uB work\audit.py scan certified *> receipts\stage2-final-audit.txt
if($LASTEXITCODE){throw 'second audit'}
Write-Output "Completed $(Get-Date -Format o)"
