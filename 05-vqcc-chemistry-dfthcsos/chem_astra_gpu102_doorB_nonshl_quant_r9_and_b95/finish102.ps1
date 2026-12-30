# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
$end=nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,nounits
$end | Set-Content -Encoding ascii gpu_final.csv
if($end[1] -notmatch '5050.*, 0,'){throw 'GPU not clear'}
& $py -B report102.py
if($LASTEXITCODE){throw 'Report generation failed'}
& python -B schema102.py
if($LASTEXITCODE){throw 'Schema validation failed'}
& $py -B manifest102.py
if($LASTEXITCODE){throw 'Manifest generation failed'}
& $py -B manifest102.py --check
if($LASTEXITCODE){throw 'Manifest mismatch'}
