# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
.\build.ps1
.\launch.ps1 fallback
if ($LASTEXITCODE) {throw 'fallback'}
.\launch.ps1 recover119
if ($LASTEXITCODE) {throw 'recovery'}
.\launch.ps1 triple119
if ($LASTEXITCODE) {throw 'triples'}
.\launch.ps1 bridge119
if ($LASTEXITCODE) {throw 'bridge'}
$env:CUDA_VISIBLE_DEVICES='-1'
& $py -B -u blend119.py
if ($LASTEXITCODE) {throw "blend"}
& $py -B -u collect119.py list
if ($LASTEXITCODE) {throw 'list'}
& $py -B -u replay119.py words
if ($LASTEXITCODE) {throw 'independent replay'}
& $py -B -u collect119.py select
if ($LASTEXITCODE) {throw 'handoff'}
& $py -B -u report119.py



