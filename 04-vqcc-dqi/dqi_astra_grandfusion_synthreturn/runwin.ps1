param([string]$Source='src',[string]$Prefix='stage1b',[switch]$SkipEmit,[switch]$SkipScreen)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$Data=(Resolve-Path '..\..\data\official').Path
$HomeJob=$PSScriptRoot
$Km="$HomeJob\tools"
$Log="$HomeJob\receipts\$Prefix"
Set-Location -LiteralPath $Source
$env:PYTHONPATH="$Km;$PWD\vendor\scripts;$PWD"
$env:OFFICIAL=$Data
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONHASHSEED='0'
$env:TEMP="$PWD\tmp"
$env:TMP=$env:TEMP
function Invoke-DqiPass([string]$Key,[string[]]$Params){
    Write-Output "$(Get-Date -Format o) begin $Key"
    if(Test-Path -LiteralPath "$Log-$Key.log"){throw 'Log already exists'}
    & $Python -B limit.py $Python -uB @Params *> "$Log-$Key.log"
    if($LASTEXITCODE){Get-Content -LiteralPath "$Log-$Key.log" -Tail 18;throw "failed $Key"}
    Write-Output "$(Get-Date -Format o) finished $Key"
}
if(-not $SkipEmit){
   Invoke-DqiPass 'border' @('test_pair67.py')
   Invoke-DqiPass 'emit' @('stack\code\component.py','--src',"$PWD\stack\conf_build",'--official',$Data,'--out',"$PWD\stack",'fullnp')
}
Invoke-DqiPass 'jets' @('jet_macros.py')
Invoke-DqiPass 'lower' @('local_lower.py','stack')
Invoke-DqiPass 'audit' @('audit_calls.py','receipts\accounting')
Invoke-DqiPass 'sites' @('sites.py')
if(-not $SkipScreen){
  Write-Output "$(Get-Date -Format o) begin verification"
  & .\screen.ps1 -Python $Python -Data $Data -Km $Km -Sim "$Km\kmbsim.exe" *> "$Log-screen.log"
  if($LASTEXITCODE){throw 'verification'}
}
Write-Output "$(Get-Date -Format o) done"
