param([ValidateSet("audit","all")][string]$Mode="audit",
      [string]$Python="D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe")
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:TMPDIR=$PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=""
$env:PYTHONDONTWRITEBYTECODE="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"
function Invoke-LabWorker([string]$ScriptFile) {
    & $Python -u -B $ScriptFile
    if ($LASTEXITCODE -ne 0) {throw "Worker failed in $ScriptFile"}
}
if ($Mode -eq "all") {
    foreach ($Name in @("trees","moments","planes","pack","trellis")) {
        $Options=@("-std=c++20","-O3","-march=native","-shared","-static")
        if ($Name -eq "trees") {$Options+=@("-ffp-contract=fast","-fno-math-errno")}
        if ($Name -eq "moments") {$Options+="-ffast-math"}
        & g++ @Options -o "$Name.dll" "$Name.cpp"
        if ($LASTEXITCODE -ne 0) {throw "Build failed in $Name"}
    }
    foreach ($ScriptFile in @("prepare.py","search.py","polish.py","chem.py","partition.py","expect.py","stochastic.py","grid.py","pack.py","quad.py","chains.py","same_order.py","codesign.py","prototype_chem.py","summary.py","chart.py")) {
        Invoke-LabWorker -ScriptFile $ScriptFile
    }
}
foreach ($ScriptFile in @("verify_prototypes.py","audit.py")) {Invoke-LabWorker -ScriptFile $ScriptFile}
