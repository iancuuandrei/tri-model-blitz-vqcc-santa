# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
function Invoke-Astra95Check {
    & $py -u -B @args
    if($LASTEXITCODE -ne 0){throw "Check failed: $args"}
}
Invoke-Astra95Check manifest95.py --verify
& python -B schema95.py
if($LASTEXITCODE -ne 0){throw 'Schema mismatch'}
Invoke-Astra95Check verify95.py synthetic/r8_p1_fb0 synthetic/r8_p1_fb2 synthetic/r6_p1_fb0 synthetic/r6_p1_fb2
Invoke-Astra95Check audit95.py
