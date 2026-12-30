# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env91.ps1"
function Invoke-Scout91Python {
    & $py -B -u @args
    if ($LASTEXITCODE -ne 0) {throw "Scout worker exited with code $LASTEXITCODE"}
}
if (Test-Path -LiteralPath 'runs') {throw 'Use a fresh destination for the cold run.'}
Invoke-Scout91Python prepare91.py
Invoke-Scout91Python provenance91.py
Invoke-Scout91Python campaign91.py
Invoke-Scout91Python ledger91.py
Invoke-Scout91Python audit91.py
Invoke-Scout91Python independent91.py
Invoke-Scout91Python raw_audit91.py
Invoke-Scout91Python gpu_final91.py
Invoke-Scout91Python results91.py
python -B validate91.py
if ($LASTEXITCODE -ne 0) {throw 'Schema check failed.'}
Invoke-Scout91Python manifest91.py
Invoke-Scout91Python manifest91.py --check
