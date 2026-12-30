# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
function Invoke-Verified101([string]$Interpreter,[string[]]$Arguments){
 & $Interpreter -B -u @Arguments
 if($LASTEXITCODE){throw "Validation failed for $Arguments"}
}
Invoke-Verified101 $py @('manifest98.py','--verify')
Invoke-Verified101 $py @('vectors101.py','--verify')
Invoke-Verified101 $py @('domain101.py','--verify')
if(Test-Path independent_best.json){Invoke-Verified101 $py @('replay101.py','--verify')}
Invoke-Verified101 $py @('audit101.py','--verify')
Invoke-Verified101 'python' @('schema101.py')
Invoke-Verified101 $py @('manifest98.py','--verify')

