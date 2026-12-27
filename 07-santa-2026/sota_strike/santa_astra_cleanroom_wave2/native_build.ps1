param([string[]]$Names=@('repair_wave','reverse','sniper'))
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP="$PSScriptRoot\tmp"
$env:TEMP=$env:TMP
$env:OMP_NUM_THREADS='1'
$env:Path="C:\msys64\ucrt64\bin;"+$env:PATH
$vendor='D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos'
$gc="$vendor\zikuanqi-santa\vendor\slow_cooling"
$gpu="$PSScriptRoot\..\santa_astra_gpu_sniper"
$gm="$PSScriptRoot\..\santa_astra_cleanroom_grandmaster"
$flags=@('-std=c++20','-O3','-march=native','-pthread','-static','-Wl,--stack,67108864')
foreach ($name in $Names) {
  $build=switch($name){
    'repair_wave' { @('native_wave.cpp',"-I$gc","-I$gpu") }
    'reverse' { @('reverse.cpp',"-I$gpu") }
    'sniper' { @("$gpu\santa_sniper.cpp",'-DUSE_CUDA',"-I$gm") }
    default { throw $name }
  }
  & 'C:\msys64\ucrt64\bin\g++.exe' @flags @build -o "$name.exe" 2> "$name.winbuild.log"
  if ($LASTEXITCODE -ne 0) { Get-Content "$name.winbuild.log" -Tail 16;throw $name }
  Write-Output "Compiled $name"
}
