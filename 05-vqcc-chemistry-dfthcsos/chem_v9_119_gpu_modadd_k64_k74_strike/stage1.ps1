# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
if (Test-Path .\events.jsonl) {throw 'Use a fresh peer directory for trajectory reproduction'}
& $py -B -u pilot.py 15 74 perbank deep 8 130
if ($LASTEXITCODE) {throw 'pilot'}
.\launch.ps1 initial119
if ($LASTEXITCODE) {throw 'initial'}
.\launch.ps1 projected
if ($LASTEXITCODE) {throw 'projected'}
.\launch.ps1 refine119
if ($LASTEXITCODE) {throw 'refinement'}
.\launch.ps1 depth119
if ($LASTEXITCODE) {throw 'depth'}
.\launch.ps1 lm119
if ($LASTEXITCODE) {throw 'LM'}
.\launch.ps1 settle119
if ($LASTEXITCODE) {throw 'settle'}
.\launch.ps1 trust119
if ($LASTEXITCODE) {throw 'trust'}
.\launch.ps1 extra119
if ($LASTEXITCODE) {throw 'extra'}
$env:CUDA_VISIBLE_DEVICES='-1'
& $py -B -u replay119.py continuous
if ($LASTEXITCODE) {throw 'independent replay'}




& $py -B -u audit119.py
if ($LASTEXITCODE) {throw 'independent audit'}
