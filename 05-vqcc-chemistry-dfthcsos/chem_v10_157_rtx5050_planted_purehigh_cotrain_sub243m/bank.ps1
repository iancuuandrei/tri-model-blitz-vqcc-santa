# SPDX-License-Identifier: Apache-2.0
param([string]$Source='dense15')
. .\env.ps1
$env:BASE149=(Resolve-Path ".\checks\$Source.npz").Path
$env:PYTHONPATH="$PSScriptRoot\bank;D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
$env:CUDA_VISIBLE_DEVICES=''
$env:V7_FAST=$env:CPU_SEARCH144=$env:SEARCH144='1'
Set-Location -LiteralPath .\bank
$label="H1-$Source"
python -B -u arms149.py 15_95_29 $label
if ($LASTEXITCODE -ne 0) {throw 'H1 screening failed'}
Copy-Item -LiteralPath ".\work\15_95_29\$label\screen.npz" -Destination "..\checks\$label.npz"


