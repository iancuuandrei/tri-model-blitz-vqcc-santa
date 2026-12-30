# SPDX-License-Identifier: Apache-2.0
param([Parameter(Mandatory=$true)][string]$Name,[switch]$Proof,[switch]$Native,[switch]$Extras,[switch]$Existing)
$ErrorActionPreference='Stop'
$root=(Get-Item -LiteralPath $PSScriptRoot).Parent.FullName
$experiment=Join-Path $root "work\$Name"
if($Name -notmatch '^[A-Za-z0-9_]+$'){throw $Name}
$arena=Join-Path (Get-Item -LiteralPath $root).Parent.Parent.Parent.FullName '00-alphaevolve-arena'
$py=Join-Path $arena 'sota_infra\win_gpu_venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1';$env:RAYON_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''; $env:PYTHONDONTWRITEBYTECODE='1'
$env:QHDL_SCRIPTS="$arena\research\sota_repos\manwithacat-tools\scripts"
$env:PYTHONPATH="$arena\council_invsqrt_v2\scripts_astra\_km"
$env:TEMP="$experiment\tmp";$env:TMP=$env:TEMP; $env:TMPDIR=$env:TEMP
$env:QHDL_WORK="$env:TEMP\qhdl";$env:QHDL_INVSQRT_REF_CACHE="$env:TEMP\reference.npz"
[System.IO.Directory]::CreateDirectory($env:TEMP) | Out-Null
function Invoke-VerifiedCode([string[]]$arguments) {
  $label=$arguments[0].Split('.')[0].Split('\')[-1]
  $out=Join-Path $experiment "$label.log"
  & $py -B -u "$root\research\bounded.py" @arguments *> $out
  if ($LASTEXITCODE -ne 0) {Get-Content -LiteralPath $out -Tail 16;throw $label}
  Get-Content -LiteralPath $out -Tail 2 | ForEach-Object {$_.Substring(0,[Math]::Min(390,$_.Length))}
}
Push-Location -LiteralPath $experiment
try{
  if ($Existing) {
    if(-not (Test-Path -LiteralPath 'output/stages.json')){throw 'No existing ledger'}
  } else {
    Invoke-VerifiedCode @('build.py')
    Invoke-VerifiedCode @('ledger.py','output')
  }
  if($Proof){Invoke-VerifiedCode @('branches.py','output/invsqrt.kmx')}
  if($Native){Invoke-VerifiedCode @("$root\research\check_candidate.py",$Name)}
  if($Extras){
    Invoke-VerifiedCode @('verify_logic.py')
    Invoke-VerifiedCode @('edges.py')
    Invoke-VerifiedCode @('proof_rewrites.py','output')
    Invoke-VerifiedCode @('domain.py','output')
    Invoke-VerifiedCode @('audit_cost.py','output')
  }
}finally{Pop-Location}
