<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing the CPU study

Run the following from the Seat 128 directory in PowerShell with Python 3.13, NumPy, SciPy and psutil. The runner resolves the Apache research inputs relative to this directory. The supplied results use the Windows process peak working set and one thread per numerical library. No GPU runtime is needed for these commands.

Use a fresh output directory under the same research root for an independent reproduction. Copy only the Seat 128 Python sources there. The scaling jobs skip existing per-case JSON files. The first peel builds the read-only row Gram cache for the subsequent jobs.

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
python test_follow_sub200m_cpu.py
python real_smoke.py
python derivatives_cpu.py
python raw_target.py
foreach ($rank in 144,120,168) { python peel.py $rank }
python nested.py bounds
python nested.py 15
python nested.py 20
python core_bound.py
python symmetric_bound.py
foreach ($id in '100','106','111','111b') { python campaign.py $id }
foreach ($id in '100','111','111b') { python preserve.py $id 10 }
foreach ($id in '15','24') {
    python scaling.py $id 0 1 2 3 4 5 6
    python soft_cpu.py $id
    python soft_cpu.py $id 0 1 3 4 5 6
}
python campaign.py controls
python soft_cpu.py 22
python soft_cpu.py 26
python report.py
python chart.py
```

A trial's timing is cumulative within its own worker. Timings and peak memory can change with scheduling and worker partitioning. The reported study used separate processes for the shapes and subsets of the menu. The primary metric is the recomputed residual. Files from different machines can differ in the last digits and at degenerate discrete ties.

The optional accelerator script is for a separate Colab host. It requires the official evaluator and pinned numerical data in the #113 kit. No accelerator, external upload, mirroring to Drive or competition submission is part of the CPU reproduction.
