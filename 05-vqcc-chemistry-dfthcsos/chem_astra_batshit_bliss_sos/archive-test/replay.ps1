# SPDX-License-Identifier: Apache-2.0
param(
    [string]$Project = 'D:\tri-model-blitz\04-google-quantum-vqcc',
    [string]$Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [switch]$UseCheckpoint
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:DFTHCSOS = Join-Path $Project 'data\official\verifiers\dfthcsos'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TMP = $PWD.Path
$env:TEMP = $PWD.Path
if (-not $UseCheckpoint) {
    & $Python -B -u train_clean.py
    if ($LASTEXITCODE -ne 0) {throw 'GPU retraining failed'}
    $factor = 'clean.npz'
} else {
    $factor = 'checkpoint/clean.npz'
}
$linuxProject = (wsl.exe -- wslpath -a -u ($Project.Replace('\','/'))).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxProject) {throw 'WSL project path lookup failed'}
wsl.exe -- env "PROJECT=$linuxProject" FE76_CPUS=6,20 bash run_wsl.sh emit $factor reproduced 10
if ($LASTEXITCODE -ne 0) {throw 'Compiler or symbolic proof failed'}
wsl.exe -- env "PROJECT=$linuxProject" FE76_CPUS=6,20 bash run_wsl.sh proof reproduced
if ($LASTEXITCODE -ne 0) {throw 'Second proof failed'}
wsl.exe -- env "PROJECT=$linuxProject" FE76_CPUS=6,20 bash run_wsl.sh verify reproduced
if ($LASTEXITCODE -ne 0) {throw 'Official admission failed'}
& $Python -B check_receipt.py reproduced
if ($LASTEXITCODE -ne 0) {throw 'Evidence checks failed'}
