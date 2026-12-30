# SPDX-License-Identifier: Apache-2.0
# CPU-only verification of the preserved export, without rerunning training.
. "$PSScriptRoot\env94.ps1"
function Invoke-Verified98([string]$Interpreter,[string[]]$Params){
 & $Interpreter -u -B @Params
 if($LASTEXITCODE -ne 0){throw "Check failed $Params"}
}
Invoke-Verified98 $py @('manifest98.py','--verify')
Invoke-Verified98 'python' @('schema98.py')
Invoke-Verified98 $py @('unit96.py')
Invoke-Verified98 $py @('unit98.py')
Invoke-Verified98 $py @('vectors98.py','--verify')
$best=(Get-Content 'independent_best.json' -Raw | ConvertFrom-Json).arm
Invoke-Verified98 $py @('replay96.py','--only',$best,'--verify')
Invoke-Verified98 $py @('audit98.py','--verify')
Invoke-Verified98 $py @('data98.py','--verify')
Invoke-Verified98 $py @('manifest98.py','--verify')

