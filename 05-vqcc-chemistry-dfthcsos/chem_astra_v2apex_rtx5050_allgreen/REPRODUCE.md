# Reproducing V2-APEX

Run in native Windows PowerShell from this directory. The RTX 5050 Laptop GPU must be device 0. The official package is separate from this Apache-2.0 numerical trainer. The raw input, fixed shifts, reference reader and numerical checker have pinned hashes in [readback.py](readback.py). The three private primary runs and the tied diagnostic start from the official Hamiltonian. No historical factorization, numerical tree, or external seed is used.

## Running the ladder

```powershell
$python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:DFTHCSOS = 'D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
& $python -B -u .\campaign.py --suffix _fresh
nvidia-smi --query-gpu=name,memory.used --format=csv
```

The measured software was Python 3.13, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.11.0+cu128. The trainer compiles its kernels in memory with NVRTC from PyTorch. The driver, packages and data are separate dependencies.

The launcher runs R11, R10, R9, conditional R9B and T14 sequentially, with one GPU interpreter at a time. A run directory is never overwritten. For R11 and R10, a miss of the tighter gate with e₂ at most 21.5 mHa also tests a wider relock within that shape. R9B requires R9 to land in the inclusive 20–21.5 mHa interval. The tied layout uses the high address bit times 1920 as an XOR mask. A nominal 590-second deadline limits its signed fit. Only a value at or below 14.5 mHa starts its integer stages. Process start, reference I/O, reporting and GPU teardown can affect elapsed time.

A single shape can be run with `& $python -B -u .\train_v2apex.py --run R11 --suffix _single`. The process disables TF32 and limits the PyTorch allocator to 3,072 MiB for driver headroom. It samples total device memory at stage boundaries and empties the CUDA cache on exit. The current launcher uses a V2-only process mutex on Windows. Device-wide samples include other jobs. Live graph allocations can remain reserved until the interpreter exits.

## Replaying the measured source versions

The measured R11 primary was launched separately. Its exact source revisions for the launcher, solver, initializer and quantizer are in [provenance/R11](provenance/R11). To replay that run, use a fresh copy of the source tree, copy all four files over the corresponding top-level modules and run the single-shape command with no suffix. Keep the official package path set explicitly. The current launcher retains the original R11 schedule and its more conservative direct FP64 replay threshold.

For the measured continuation use the current launcher with `--after-r11` in a fresh tree with the completed R11 directory. [provenance/R11_wide](provenance/R11_wide) and [provenance/R11_free](provenance/R11_free) preserve the quantizer version these two experiments imported. Restore the main quantizer for R10, R9, T14 and the 400-wave follow-up. The event logs record hashes for the actual modules used. Floating-point trajectories can vary with CUDA, BLAS and driver changes.

## Numerical method

- The primary starts use pivoted Cholesky on the packed reference, spatial clustering, PSD Procrustes and 600 projection steps. T14 and the optional independent R9B use a polar Quartimax rotation and support covariances. Column orientation and projection produce an initial nonnegative tensor for the 7,600-step squared-weight warmup.
- The signed penalty is one half of the sum of squared smoothed column norms minus squared column sums. The smooth absolute value is `sqrt(w*w+1e-8)`. The coefficient stays at 1e-5 through signed fits and weight refits. The Givens flatness coefficient starts at 8.0319e-6 and decreases to 2.4096e-6, then 4e-7 and 4e-8 on the private shapes. Signed updates use a coupled carrier Gram for the orbital preconditioner and damped Kronecker eigenvalues for the copy block.
- The solver forms an approximate residual using FP64 reference anchors and increment products. Large increments get a direct FP64 objective and immediate re-anchoring. Ambiguous comparisons receive an FP64 line search check. Recorded discrepancies compare the value used by the solver with the exact residual at refresh. A discrepancy above 0.0001 mHa terminates a run. Continuous error is always recomputed against the untilted matrix.
- The three SHL 40 probes share one continuous fit. Official two-body error selects the pooled price-law tree, response-weighted Huffman tree or balanced orbital-cluster tree. One additional test on the winner selects whether a weak periodic pull on the next angles improves the same 40-wave budget. This test cannot change the tree. The 2,000-step flatness polish runs on that tree. For R10 and R9, the polish also refreshes per-orbital coefficients from the marginal price every 250 steps.
- The 320-wave lock gives the first 12% of the angles 246 waves. Stiffness is discounted near half-grid choices. The two relocks reopen the softest 50% and 35% in the incumbent's integer gauge. The selective rank-two search tests both directions on all 75 entries of sampled rows, accounts for pair interactions across disjoint groups, and re-evaluates shortlisted changes in FP64. The weight refit keeps the smooth penalty.
- The full finish computes dual offsets, solves the integer one-body assignment on 76 rows, and refines the copy rotation. A separate CPU worker without PyTorch reconstructs the official Hamiltonian and checks every saved integer grid, including probes with provisional one-body words. The winner's file is copied byte for byte from the verified finalist.

## Follow-up experiments on the local R11 output

The following commands use only the unsuffixed R11 output generated locally. Run each once in a fresh reproduction tree. The wide run is already handled by the campaign launcher.

```powershell
& $python -B -X utf8 -u .\feasible.py --run R11
& $python -B -X utf8 -u .\free_test.py
& $python -B -X utf8 -u .\reprice.py
```

- [wide.py](wide.py) reopens 98.5% of the angles from the best verified two-body grid for the same shape. [compensate.py](compensate.py) evaluates whole-row and paired edits with rank-two updates, a priced Sherman–Morrison compensation and FP64 acceptance.
- [feasible.py](feasible.py) uses the null space of the fitted offsets to preserve the one-body Hamiltonian and gap. [free_test.py](free_test.py) relaxes this restriction and recomputes offsets and one-body words. Both are CPU experiments with the same smooth term and an extra penalty on violations of an explicit two-body constraint. This increases the relative importance of two-body error while the constraint is violated.
- [reprice.py](reprice.py) validates the original R11 continuous fit against its logged error and checks the winning tree against the verified table. It fits per-orbital prices for 8,000 steps, applies response-weighted periodic guidance during 400 lock waves and repeats both soft-tail passes and paired edits.

## Independent readback

```powershell
& $python -B -X utf8 .\readback.py .\runs\R11\candidate.npz
& $python -B -X utf8 -u .\audit.py
& $python -B -X utf8 .\summary.py
& $python -B -X utf8 -c "from summary import manifest; manifest()"
```

The audit regenerates [stages.csv](stages.csv), [monitors.csv](monitors.csv), [waves.csv](waves.csv) and [readback.json](readback.json) from completed run directories. The table receipts contain exact values in Ha. The report uses mHa. The official numerical acceptance, common V2 target and tighter shape targets are separate fields. No circuit is built or uploaded.
