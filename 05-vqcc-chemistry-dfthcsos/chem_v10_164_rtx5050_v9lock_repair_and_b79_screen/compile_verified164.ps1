# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory=$true)][string]$Tag)
. "$PSScriptRoot\env.ps1"
if($Tag -notmatch '^[A-Za-z0-9_]+$'){throw 'Invalid receipt name'}
$raw=Get-Content "receipts\$Tag.raw.json" -Raw | ConvertFrom-Json
$input164=Join-Path $PSScriptRoot "exports\$Tag.npz"
if(!$raw.chemistry_pass -or (Get-FileHash -LiteralPath $input164 -Algorithm SHA256).Hash -ne $raw.sha256){throw 'Requires matching raw chemistry pass'}
if((Get-FileHash v10_hybrid_compile_v159.py).Hash -ne (Get-FileHash "..\chem_v10_159_neon_hybrid_compiler_and_a1219_a1360_repair\v10_hybrid_compile_v159.py").Hash){throw 'Compiler digest mismatch'}
$eff164=([double]$raw.metrics.lambda_eff).ToString('R',[System.Globalization.CultureInfo]::InvariantCulture)
$dir164=Join-Path $PSScriptRoot "compiled\$Tag"
& (Get-Command python).Source -u -B v10_hybrid_compile_v159.py --input $input164 --out $dir164 --lam $eff164 --verify-shots 64 --official-verify --emit-zip "$dir164\candidate.zip" --fast 1>"logs\$Tag.compile.log" 2>"logs\$Tag.compile.err"
if($LASTEXITCODE){throw "Compilation failed $Tag"}
$manifest164=Get-Content "$dir164\compile_manifest.json" -Raw | ConvertFrom-Json
$check164=$manifest164.official_verify
if($manifest164.family_verify.word_errors -ne 0 -or $manifest164.family_verify.phase_errors -ne 0 -or $manifest164.family_verify.shots_per_addr_per_dir -ne 64 -or $check164.status -ne 'PASS'){throw "Verification failed $Tag"}
if($check164.score -lt 255449772.35){
    if(!(Test-Path best.json) -or $check164.score -lt (Get-Content best.json -Raw | ConvertFrom-Json).score) {
        Copy-Item -LiteralPath "$dir164\candidate.zip" -Destination best.zip
        $check164 | ConvertTo-Json -Depth 20 | Set-Content best.json
    }
}
$check164
