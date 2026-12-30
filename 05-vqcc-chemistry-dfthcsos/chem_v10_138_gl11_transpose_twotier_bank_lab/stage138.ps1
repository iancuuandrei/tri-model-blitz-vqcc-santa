# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$attempt=0
do {
    $id=Get-Date -Format 'MMdd_HHmmss_fff'
    $log="compile_$id.log"
    python -B -u circuits138.py *> $log
    $code=$LASTEXITCODE
    if ($code -eq 0){break}
    if ($code -eq 42){$attempt=0;continue}
    if ((Select-String -LiteralPath $log -SimpleMatch 'Failed to create temporary file.') -and $attempt -lt 3) {
        $attempt++
        continue
    }
    Get-Content -LiteralPath $log -Tail 25
    throw "check $log"
} while ($true)
