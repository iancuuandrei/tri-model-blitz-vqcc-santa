# SPDX-License-Identifier: Apache-2.0
param([string]$Shape,[string]$Tag,[string]$Arms='')
. "$PSScriptRoot\env94.ps1"
$env:CUDA_VISIBLE_DEVICES='0'
$env:SEARCH144='1'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:False'
$env:LOCALAPPDATA=$PSScriptRoot
$env:APPDATA=$PSScriptRoot
$env:USERPROFILE=$PSScriptRoot
$proc=Start-Process -FilePath $py -ArgumentList "-u -B run144.py $Shape $Arms" -PassThru -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "$Tag.log" -RedirectStandardError "$Tag.err"
$proc.Id | Set-Content "$Tag.pid"
$proc.Id
