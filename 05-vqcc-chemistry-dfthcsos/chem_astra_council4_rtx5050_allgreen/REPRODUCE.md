# Reproducing V1-APEX

The source is Apache-2.0. The official FeMoCo data and checker stay in the competition package. No data downloads, trained seeds, compiler, circuits or upload tools are used.

## Environment

Run from the trainer directory in native Windows PowerShell. The measured installation has Python 3.13, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128, the PyTorch NVRTC DLL and the NVIDIA driver for the RTX 5050 Laptop GPU. The trainer expects an idle device 0. The PyTorch allocator is limited to 3,072 MiB to leave headroom for the driver and other device allocations. The stage log distinguishes sampled device memory from PyTorch high-water marks.

The trainer reads the official package relative to the workspace by default. Set `DFTHCSOS` to the directory containing the official `scoreinfra` package if it has moved. The cold source validates SHA-256 digests before each fit.

| Required input | SHA-256 |
| --- | --- |
| FeMoCo76o113e.fcidump | e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd |
| FeMoCo76o113e.fixed_shifts.npz | 7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87 |
| scoreinfra/dfthc_math.py | ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8 |

## Execution

Use a fresh suffix. The code refuses to reuse a run directory. Each process makes its own reference, dual, polar rotation, group assignment, tree and parameters from the checked raw inputs. The rotation angle width is seven bits. The seed race itself stays in memory. Measured budgets for each trajectory appear in its first event and in the results file.

```powershell
$python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
& $python -B -u .\train_council4_apex.py --run ladder --suffix _fresh
nvidia-smi --query-gpu=name,memory.used --format=csv
```

The default ladder now selects the budgets used for the four primary runs. Set `--run R0`, `--run R1`, `--run R2` or `--run R3` for one layout. Every promoted start receives 20,000 continuous steps, including its 2,000-step pilot where applicable. The SHL 40 budget is 36 inner steps. The SHL 160 budgets for R0, R1, R2 and R3 are 88, 135, 135 and 155 steps. R0 uses 100 steps per soft-tail wave and the others use 125. The last all-weight wave has at least 220 steps.

The extra centered R0 trajectory uses its own directory, a higher inner budget and an additional offset correction when the one-body error needs it. Its continuous solver stopped early at 14,550 accepted steps. Differences from the first R0 reflect all these changes. The first 11,000 steps have the same polar initialization, generated topology, flatness coefficient and step budget in the two R0 runs.

```powershell
& $python -B -u .\train_council4_apex.py --run R0 --suffix _centered_fresh --centered --inner 175 --tail 125
```

The machine was shared and elapsed times may change. Floating-point trajectories can also vary across devices, BLAS versions and CUDA builds. The original source for the primary ladder is retained under `provenance/primary.py`. R0 ran in one Python process using the six sections in `provenance/source_receipt.json`. Concatenating their intact bytes in numeric order with one extra LF between them reproduces that primary file byte for byte. R1 through R3 ran the assembled file. To replay that precise source revision, copy it to a new filename in the trainer directory and use the explicit budgets above. The delivered trainer adds the centered experiment and applies the measured per-layout defaults.

## Interpretation

- Each spatial orbital projector is represented by its lower triangle, with off-diagonal entries scaled by the square root of two. Input rounding and the original one-body contraction are delegated to the official package.
- Every tied row is shared from iteration zero. The gradient sums its copies before computing the carrier norm. Expanded physical rows are written for the checker. The 26-group shear has 3,378 physical addresses and 1,024 distinct labels including the one-body rows.
- The concave price law pools the current polar carriers and leading raw spectral eigen-rays. Subtree regrafts are screened on the GPU and accepted by a full FP64 recomputation. The selected tree remains fixed through quantization and the finish.
- The optimization uses a rank-one tilt from the gap dual. The continuous gate and every final error use the original target. The L-BFGS weight metric has Tikhonov damping on the products of the two group Gram eigenvalues. The Armijo rule uses the FP64 sum of squares of an FP64 residual anchor plus FP32 increment products. Ambiguous comparisons receive a full FP64 replay. Finite-difference checks use a direct FP64 reconstruction.
- The default copy penalty uses the smooth absolute value `sqrt(w² + 10⁻⁸)` and the full derivative. The centering experiment subtracts `127 × 10⁻⁴` from each smoothed column norm and clips the squared-norm difference below zero. Its derivative is zero on the inactive branch. The realized absolute-value tax is logged separately for both conventions.
- `e_c` is the continuous error. `e_out` is the residual of the unrestricted projector span using FP64 pivoted QR. Early hard probes use nearest words. After SHL, only the one-body rows remain provisional until the finish. The official receipt is the authority for the full integer table.
- The trainer keeps the better of the two hard schedules and the soft-tail attempt. The selective pair search examines all 75 coordinates on sampled rows and verifies proposed edits against the full tensor. A failed gate does not establish that the shape is impossible.
- A numerical pass writes `submission.npz`. Failed numerical trials keep `candidate.npz`. Only a passing buffered table can trigger a 10% water-filled low-bit branch. That branch stores concrete residues and would require fresh verification if a compiler changed them.

## Readback

```powershell
& $python -B .\audit.py
& $python -B .\stage_ledger.py
```

The audit process reconstructs the official reference and checks the archive dtypes, exact expanded tied rows, locked tree, hashes and the independent official metrics. A readback is never a training initialization. The ledger includes event timings, sampled VRAM, raw error, lower bounds and provisional metrics. The audit and ledger commands regenerate evidence files. Recompute the manifest after new experiments.

