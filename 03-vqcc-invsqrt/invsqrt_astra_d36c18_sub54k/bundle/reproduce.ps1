# SPDX-License-Identifier: Apache-2.0
[CmdletBinding()]
param(
    [string]$Python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [switch]$Synthesis,
    [switch]$Verify,
    [switch]$Proof
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
New-Item -ItemType Directory -Force -Path tmp | Out-Null
# A detached Windows host can launch a native application asynchronously.
# Always wait for its process handle before consuming the generated file.
function Invoke-D36BuildStep {
    param([string]$Executable, [string[]]$Arguments)
    $info = [System.Diagnostics.ProcessStartInfo]::new()
    $info.FileName = (Get-Command -CommandType Application $Executable).Source
    $info.WorkingDirectory = $PSScriptRoot
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    foreach ($arg in $Arguments) { $info.ArgumentList.Add($arg) }
    $process = [System.Diagnostics.Process]::Start($info)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        Write-Output $stdout.GetAwaiter().GetResult()
        $errText = $stderr.GetAwaiter().GetResult()
        if ($process.ExitCode -ne 0) { throw "$Executable $Arguments returned $($process.ExitCode) $errText" }
        if ($errText) { Write-Output $errText }
    } finally { $process.Dispose() }
}
if ($Synthesis) {
    foreach ($unit in @('screen','intervals')) {
        Invoke-D36BuildStep 'g++.exe' @('-std=c++17','-O3','-march=native','-static','-shared',"$unit.cpp",'-o',"tmp\$unit.dll")
    }
    foreach ($file in @('refit.py','alternatives.py','decisions.py','synth_lift.py','resynth.py')) {
        Invoke-D36BuildStep $Python @('-B','-u',$file)
    }
}
Invoke-D36BuildStep $Python @('-B','build.py')
$expected = (Get-Content -LiteralPath 'expected.sha256' -Raw).Split(' ')[0]
$actual = (Get-FileHash -LiteralPath 'output\invsqrt.kmb' -Algorithm SHA256).Hash
if ($actual -ne $expected) { throw "KMB digest mismatch $actual" }
Write-Output "KMB byte identity verified $actual"
Invoke-D36BuildStep $Python @('-B','test_route.py')
Invoke-D36BuildStep $Python @('-B','witness.py')
if ($Proof) { Invoke-D36BuildStep $Python @('-B','prove.py') }
if ($Verify) { Invoke-D36BuildStep 'wsl.exe' @('-e','bash','check.sh','output','all') }
