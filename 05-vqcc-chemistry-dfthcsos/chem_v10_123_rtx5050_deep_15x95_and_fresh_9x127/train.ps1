# SPDX-License-Identifier: Apache-2.0
# Start in a fresh sibling copy with sources, notices, inputs.json and context.npz.
. "$PSScriptRoot\env.ps1"
if(Test-Path events.jsonl){throw 'Use a fresh output directory to avoid overwriting retained experiments.'}
foreach ($folder in 'runs','exports','checks','restart','checkpoints'){New-Item -Type Directory -Force -Name $folder | Out-Null}
& .\build.ps1
& .\launch.ps1 warm9 r9.py @('warm9','0','265')
$env:CUDA_VISIBLE_DEVICES='-1'
$env:COUPLED_GPU='0'
$env:BRANCH111='1'
& $py -B -u controls.py
if($LASTEXITCODE){throw 'control failure'}
& $py -B -u l12control.py
if($LASTEXITCODE){throw 'pair refit failure'}
& $py -B -u cpu_l12.py '1,mix,margin_fit2,12301' '5,mix,margin_fit2,12305' '8,mix,margin_fit2,12308' '1,all20,margin_fit2,12401' '2,mix,margin_fit2,12402' '5,mix,margin_fit2,12405' '6,mix,margin_fit2,12406' '7,mix,margin_fit2,12407' '8,mix,margin_fit2,12408' '9,mix,margin_fit2,12409' '10,mix,margin_fit2,12410' '11,mix,margin_fit2,12411'
if($LASTEXITCODE){throw 'CPU L12 failure'}
& $py -B -u cpu_seeds.py 123001 123002
if($LASTEXITCODE){throw 'seed failure'}
& $py -B -u positive123.py 2 120
if($LASTEXITCODE){throw 'positive CPU failure'}
& $py -B -u cpu_cold.py 70 123001 123002
if($LASTEXITCODE){throw 'CPU shrink or LM failure'}
& .\launch.ps1 deep15 deep.py @('D15')
& .\launch.ps1 coldA r9.py @('coldA','123001','810')
& .\launch.ps1 coldB r9.py @('coldB','123002','810')
& .\followers123.ps1
& .\verify.ps1

