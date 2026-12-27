# SPDX-License-Identifier: Apache-2.0
# Native Windows training for the saved grids. Verification always runs in WSL.
[CmdletBinding()]
param([ValidateSet("seven", "lean7", "lean8", "probes")][string]$Case = "seven")
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = Join-Path (Get-Item ../..).FullName 'data/official/verifiers'
function Invoke-TrainingStage {
    python -u @args
    if ($LASTEXITCODE -ne 0) {throw "Training failed at $args"}
}
New-Item -ItemType Directory -Force -Path runs | Out-Null
switch ($Case) {
    'seven' {
        $env:OPENBLAS_NUM_THREADS = '4'
        Invoke-TrainingStage lift.py --source refined --parts 521 --bits 7
        $env:OPENBLAS_NUM_THREADS = '1'
        Invoke-TrainingStage refit.py runs/refined_521_0.0001.npz --steps 10 --rounds 3 --damping 0.003 --stem runs/control3
        Invoke-TrainingStage refit.py runs/control3.npz --steps 10 --rounds 6 --damping 0.0004 --stem runs/control3_fine
        Invoke-TrainingStage align.py runs/control3_fine.npz replay7
    }
    'lean7' {
        Invoke-TrainingStage adaptive.py runs/rebuild7 --bits 7 --cap 159 --threshold 0.003 --upper 0.023
        Invoke-TrainingStage refit.py runs/rebuild7.npz --steps 10 --rounds 6 --damping 0.0004
        Invoke-TrainingStage grid.py runs/rebuild7_cg.npz runs/rebuild7_grid --steps 14
        Invoke-TrainingStage grid.py runs/rebuild7_grid.npz runs/rebuild7_last --steps 40 --fraction .03
        Invoke-TrainingStage polish.py runs/rebuild7_last.npz runs/rebuild7_final --sweeps 2
        Invoke-TrainingStage align.py runs/rebuild7_final.npz replayLean7
    }
    'lean8' {
        Invoke-TrainingStage adaptive.py runs/rebuild8 --bits 8 --cap 132 --threshold 0.023 --upper 100
        Invoke-TrainingStage refit.py runs/rebuild8.npz --steps 10 --rounds 2 --damping 0.001
        Invoke-TrainingStage grid.py runs/rebuild8_cg.npz runs/rebuild8_grid --steps 30 --fraction .22
        Invoke-TrainingStage grid.py runs/rebuild8_grid.npz runs/rebuild8_last --steps 58 --fraction .03
        Invoke-TrainingStage polish.py runs/rebuild8_last.npz runs/rebuild8_final --sweeps 2
        Invoke-TrainingStage align.py runs/rebuild8_final.npz replayLean8
    }
    'probes' {
        Invoke-TrainingStage audit_data.py
        Invoke-TrainingStage probe.py
        Invoke-TrainingStage compact.py --steps 70
    }
}
