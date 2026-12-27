# Rebuild the research receipts only, never a full circuit.
param(
    [string]$Python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe',
    [string]$LinuxPython='/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python',
    [switch]$ProofOnly
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$env:TEMP=$env:TMPDIR=$PSScriptRoot
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:SCAN55='Clean'
function Invoke-ResearchStep([string[]]$Arguments){
    & $Python -B @Arguments
    if ($LASTEXITCODE -ne 0){throw "Research step failed $Arguments"}
}
function Build-KernelProgram([string]$Stem){
    Invoke-ResearchStep @('safety.py','g++.exe','-std=c++20','-O3','-march=native','-static',"$Stem.cpp",'-o',"$Stem.exe")
}
Build-KernelProgram 'restrict'
foreach ($k in 0,1,2){
    Invoke-ResearchStep @('safety.py','.\restrict.exe',"$k",'full') | Tee-Object -FilePath "restrict$k.log"
    Invoke-ResearchStep @('safety.py','.\restrict.exe',"$k") | Tee-Object -FilePath "filtered$k.log"
    if ((Get-FileHash -LiteralPath "spaces$k.txt").Hash -ne (Get-FileHash -LiteralPath "solutions$k.txt").Hash){throw 'catalog mismatch'}
}
Invoke-ResearchStep @('lift7.py')
Build-KernelProgram 'lift7'
Invoke-ResearchStep @('safety.py','.\lift7.exe') | Tee-Object -FilePath 'lift7.log'
Invoke-ResearchStep @('sections8.py')
Invoke-ResearchStep @('two68.py')
Invoke-ResearchStep @('witness68.py')
if($ProofOnly){return}
Invoke-ResearchStep @('prepare68.py')
Invoke-ResearchStep @('package68.py')
Invoke-ResearchStep @('trace68.py') | Tee-Object -FilePath 'trace68.log'
Invoke-ResearchStep @('audit68.py')
Invoke-ResearchStep @('charts68.py')
Build-KernelProgram 'aligned_check'
Invoke-ResearchStep @('safety.py','.\aligned_check.exe') | Tee-Object -FilePath 'aligned_check.json'
Invoke-ResearchStep @('block68.py')
Invoke-ResearchStep @('rare68.py')
Invoke-ResearchStep @('safety.py','g++.exe','-std=c++20','-O3','-march=native','-shared','-static','dag68.cpp','-o','dag68.dll')
Invoke-ResearchStep @('search68.py') | Tee-Object -FilePath 'dag.log'
Invoke-ResearchStep @('check_outer.py','--patched')
Invoke-ResearchStep @('check_hmr.py')
$here='/mnt/'+$PSScriptRoot.Substring(0,1).ToLowerInvariant()+$PSScriptRoot.Substring(2).Replace('\','/')
wsl.exe -d Ubuntu --cd $here --exec /usr/bin/env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TMPDIR=$here $LinuxPython -B native68.py
if ($LASTEXITCODE -ne 0){throw 'Native component checks failed'}
Invoke-ResearchStep @('summarize68.py')

