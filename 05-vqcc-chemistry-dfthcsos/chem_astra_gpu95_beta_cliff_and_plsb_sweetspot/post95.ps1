# SPDX-License-Identifier: Apache-2.0
param([string]$Label,[string]$Counts='15,4,2,0',[switch]$Fast,[switch]$Proof)
. "$PSScriptRoot\env94.ps1"
$extra=@()
if ($Fast){$extra+='--fast'}
& $py -u -B recovery95.py $Label $Counts @extra *> "$Label.cpu.log"
if ($LASTEXITCODE -ne 0){Get-Content "$Label.cpu.log" -Tail 16;throw 'CPU recovery failed'}
Get-Content "$Label.cpu.log" -Tail 6
if ($Proof){
    $p="runs\$Label\patchall\initial.npz"
    & $py -u -B proof95.py $p *> "$Label.proof.log"
    if ($LASTEXITCODE -ne 0){Get-Content "$Label.proof.log" -Tail 16;throw 'Proof failed'}
    Get-Content "$Label.proof.log" -Tail 2
}
