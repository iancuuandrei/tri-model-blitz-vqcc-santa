# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env94.ps1"
if(-not (Test-Path 'runs\SHL1280_early\cpu.json')){throw 'Missing GPU lock'}
if(-not (Test-Path 'runs\endgame\report.json')){
 & $py -u -B endgame96.py SHL1280_early endgame *> endgame.log
 if($LASTEXITCODE -ne 0){Get-Content 'endgame.log' -Tail 6; throw 'Joint refit'}
}
& $py -u -B prep98.py
if($LASTEXITCODE -ne 0){throw 'Anchor selection'}
& $py -u -B primary98.py 4
if($LASTEXITCODE -ne 0){throw 'Check per-arm logs.'}
