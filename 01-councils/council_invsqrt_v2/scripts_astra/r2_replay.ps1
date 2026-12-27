param([switch]$Recompute)
$ErrorActionPreference = 'Stop'
$root = 'D:\tri-model-blitz\00-alphaevolve-arena'
$python = Join-Path $root 'sota_infra\win_gpu_venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:RAYON_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Recompute) {
        $runs = @('root','meter cut','meter lane','sign cut','sign lane','rank',
                  'patch cut','patch lane','local','roll','partial','dd6',
                  'fuse cut','fuse lane','width','care','assist','ho','combine35',
                  'angles','refold','mac','native','cross')
        foreach ($spec in $runs) {
            $parts = $spec.Split(' ')
            $file = "r2_$($parts[0]).py"
            Write-Output "Running $spec"
            if ($parts.Length -eq 1) { & $python -B $file }
            else { & $python -B $file $parts[1] }
            if ($LASTEXITCODE -ne 0) { throw "Failed $spec" }
        }
    }
    & $python -B r2_receipts.py
    if ($LASTEXITCODE -ne 0) { throw 'Receipt verification failed' }
} finally {
    Pop-Location
}
