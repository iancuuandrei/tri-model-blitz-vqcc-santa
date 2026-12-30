param([ValidateSet("audit","all","replay")][string]$Mode="audit",
      [string]$Python="D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe")
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:TMPDIR=$PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=""
$env:PYTHONDONTWRITEBYTECODE="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"
$env:BLIS_NUM_THREADS="1"
$env:VECLIB_MAXIMUM_THREADS="1"
$env:PYTHONIOENCODING="utf-8"
function Invoke-SixLaneWorker([string]$Name) {
    & $Python -u -B $Name
    if($LASTEXITCODE -ne 0){throw "Worker failed in $Name"}
}
if($Mode -eq "all") {
    foreach($d in @("inputs","trees","cache","results","traces","receipts","chem")) {
        New-Item -ItemType Directory -Force -Path $d | Out-Null
    }
    foreach($n in @("trees","chain81","planes","planes81","precision81","steer81","replay81")){
        $options=@("-std=c++20","-O3","-march=native","-static","-shared")
        if($n -eq "trees"){$options+=@("-ffp-contract=fast","-fno-math-errno")}
        if($n -eq "replay81"){$options=@("-std=c++20","-O2","-fno-tree-vectorize","-static","-shared")}
        & g++ @options "$n.cpp" -o "$n.dll"
        if($LASTEXITCODE -ne 0){throw "Could not build $n"}
    }
    foreach($name in @("prepare.py","optimize.py","polish.py","certificate.py","chemistry81.py","more81.py","proof81.py")){Invoke-SixLaneWorker $name}
    $env:J6_REBUILD="1"
    Invoke-SixLaneWorker "sweep81.py"
    Invoke-SixLaneWorker "passes81.py"
    Invoke-SixLaneWorker "realorder81.py"
    Invoke-SixLaneWorker "ordered_pass81.py"
}
if($Mode -in @("all","replay")){
    Invoke-SixLaneWorker "recheck81.py"
    Invoke-SixLaneWorker "summary81.py"
    Invoke-SixLaneWorker "report81.py"
}
Invoke-SixLaneWorker "inspect81.py"


