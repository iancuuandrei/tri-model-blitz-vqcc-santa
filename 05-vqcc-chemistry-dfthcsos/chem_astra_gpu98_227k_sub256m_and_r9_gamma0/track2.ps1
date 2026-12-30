# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
if(-not (Test-Path 'runs\SHL1280_early\cpu.json')){throw 'The primary lock has not finished'}
if(Test-Path 'runs\depth9'){throw 'Continuation already started'}
.\gpu98.ps1 r9
& $py -u -B checkpoint98.py depth9 *> depth9_cpu.log
if($LASTEXITCODE -ne 0){throw 'R9 CPU readback'}
.\gpu98.ps1 r9lock
Get-Content 'depth9_cpu.log' -Tail 1
