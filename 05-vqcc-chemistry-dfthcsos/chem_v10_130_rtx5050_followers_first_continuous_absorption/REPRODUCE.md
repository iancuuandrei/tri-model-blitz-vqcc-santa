<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo #130 reproduction

Run from the experiment folder with the same native Windows toolchain. Python 3.13, NumPy, SciPy, psutil, the CUDA torch environment, the packaged dfthcsos evaluator and the Windows Kickmix runtime were used. All optimization and circuit sources in the folder are Apache-2.0. The official data and verifier remain external. All GPU workers are serial. The host limit uses the Windows hard maximum working set before numerical imports. Do not use optimized Python.

## Inputs

* #111 is actually under `chem_v9_111_gpu_15x95_deepfollowers_and_24x63/runs/push24_4.npz`. #105 is `chem_v9_105_gpu_lm_shape_strike/checkpoints/15_95_29.npz`. The two originals and the #106 tree layouts are copied into inputs. Continuous H2_I stores the internal offset. A complete angle table uses the offset plus the sum of W.
* `chem_v9_106_gpu_v9_locking_strike/M.npy` remains in place. The GPU optimizer verifies its digest and opens a read-only NumPy mapping. The independent replays never load it.
* The compiler also resolves Apache-licensed #103 and #108 modules and #112 planes112.dll in the original research layout. These and the official evaluator are read-only dependencies. CUDA uses direct NVRTC driver launches.

## Windows sequence

To validate this archive in place, run `python -B manifest.py --verify` before producing any new files. Use a fresh run directory with the same relative sibling paths for a new campaign. Copy only the sources, input files, DLLs and notices and create empty waves, runs, exports, receipts, compiled, compiled_best and checkpoints directories there. Completed checkpoints in an existing run resume automatically.

~~~powershell
. .\env.ps1
& $py -B -u absorb.py anchors
& $py -B -u deeper.py
& $py -B -u absorb.py full
python -B -u replay130.py
& $py -B -u endgame.py C5b_k3 C5a_k3
python -B -u verify_raw_fcidump.py receipts/raw_final.json runs/C5a_k3_pre.npz exports/C5a_k3.npz runs/C5b_k3_pre.npz exports/C5b_k3.npz
python -B -u physical.py C5b_k3 C5a_k3
& $py -B -u rephase.py
python -B -u replay_ab.py --rephase
python -B chart130.py
# Complete the A100 driver smoke test below before rendering the report.
python -B render.py
python -B manifest.py
python -B manifest.py --verify
~~~

For a second replay after rephasing use `python -B replay_ab.py` without `--rephase` for the main curves. The original replay130.py was run before the R5 trials. The initial compilation priced the immutable B10–B14 suffix in advance and later compared the #121 variant on those same words with extend_prices.py. Running physical.py on a fresh output directory performs all comparisons directly. Each comparison tests one deterministic shear. The four CPU subprocesses each use single-threaded BLAS. The verifier splits 64 shots across four native calls and separately injects one bit flip per loader. The only score-like numbers for controls are counterfactual.

## A100 driver

The generated job_04_followers_first_a100.py runs without the local research Python modules. Put this single file in the queue or in the extracted kit. It locates the kit in the current folder or a parent, accepts an explicit `--root`, and reads the job_02 continuous checkpoints under `runs/V10_cold_deep/<shape>/continuous`. Override with `--seeds <local folder>` containing 24_63_22.npz and 26_63_20.npz. The runtime must have PyTorch, NVRTC, NumPy, SciPy, the official dfthcsos package, context.npz and M.npy. The worker writes to local runtime storage, with no transfer or upload. It treats the compatibility --backup argument as a no-op. Use --check to preflight and --smoke for abbreviated GPU steps. Full runs use the same stopping rule and only enter the automated endgame at seven or more followers below or equal to 17.5 mHa.

Rebuild the driver with `python -B build_portable.py`. The Windows smoke run used the #113 kit for the packaged evaluator, #106 for the matrix, the #113 26/63/20 seed and a local shape fixture for 24/63/22 made by smoke_seed.py. It did not evaluate a production job_02 seed or run in Colab.

~~~powershell
. .\env.ps1
$kit=Join-Path (Split-Path $PWD) 'chem_v9_113_brot6_jointgroup_and_colab\colab_v9_sub200m'
$matrix=Join-Path (Split-Path $PWD) 'chem_v9_106_gpu_v9_locking_strike'
python -B smoke_seed.py
& $py -B -u job_04_followers_first_a100.py --smoke --root $kit --matrix-dir $matrix --seeds "$PWD\smoke_inputs" --out "$PWD\smoke_run"
~~~

The first smoke run retained a cuBLAS workspace until process teardown. Aggregate device memory returned to 0 MiB after exit. The final script explicitly clears that workspace and the repeated smoke test recorded zero allocated and reserved bytes before process exit.

