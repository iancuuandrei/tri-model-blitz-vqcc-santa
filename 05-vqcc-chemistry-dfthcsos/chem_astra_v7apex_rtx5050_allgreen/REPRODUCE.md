# Reproducing V7-APEX on native Windows

## Setup and evidence check

Extract source.zip into a fresh child of the competition's sota_strike directory. Place the official dfthcsos package at ../../data/official/verifiers/dfthcsos relative to the extraction. The source includes the fixed #79 tree as topology data, all five #77 mask constants, and no trained factors or angle tables. The solver checks hashes for the FCIDUMP, shifts, reference module and evaluator. The measured environment used Python 3.13.7, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128, native MinGW g++ and an RTX 5050 Laptop GPU.

For the evidence check, also extract proof_best.zip here and keep that archive beside the extracted files. From the extraction directory use PowerShell 7. Check each exit status before advancing.

~~~powershell
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:PYTHONPATH = $PWD.Path
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = $PWD.Path
$env:TMP = $PWD.Path
$env:TORCH_HOME = $PWD.Path
$env:CUDA_CACHE_PATH = Join-Path $PWD.Path '.cudacache'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $PWD.Path '.inductor'
$env:TRITON_CACHE_DIR = Join-Path $PWD.Path '.triton'
$env:CUDA_VISIBLE_DEVICES = ''
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:V7_FAST = '0'
New-Item -ItemType Directory -Force -Path results,proof
& $py -B build.py
& $py -B fastbuild.py
& $py -B test_fast.py
~~~

Run the next command with the evidence package.

~~~powershell
& $py -B -u verify83.py
~~~

This command checks both tables with the unmodified evaluator, reconstructs the physical orbitals, checks the M16 controls and parity maps, and replays all 15 traces on every address in both directions. The loader verification checks the symbolic phase associated with each HMR bit, the scratch bits and the address register. It rejects six deliberate corruptions per loader. The separate chemistry subprocess uses no Torch. The official preparation model supplies Q and the non-loader cost. No salted assessment is part of this procedure.

## Regenerating the best result from scratch

Extract only source.zip into another fresh directory with the same relative package layout. Run the setup block above, then the following commands on an idle GPU. The flags in each preparation job give the stage name, follower count, m, L, seed, ordering choice, assignment iterations, restarts and discrete polishing iterations.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '0'
& $py -B -u serial.py D/continuous D/probe/protected/native/refined D/lockR/probe/refined/2 D/focusR/focus/lockR
$env:CUDA_VISIBLE_DEVICES = ''
& $py -B -u endgame.py D --stage focusR
$env:V7_FAST = '1'
& $py -B -u prepare83.py D pairA/6/20/15/696/9/10/3/24
& $py -B -u duo.py D pairA/fitA/3/3/0
$env:V7_FAST = '0'
& $py -B -u opt83.py submission_11_127_37_f06_fitA.npz all
& $py -B -u audit83.py
& $py -B -u assemble83.py
& $py -B -u verify83.py
~~~

This run uses the cold 11/127/37 fit, the refined probe, two 320-wave passes, the focused schedule, independent offset recovery and the six-pair m = 20 fit. Each run has its own states and evidence. The trainer rejects a busy GPU, samples device memory during the run, limits the Torch allocator to 2,688 MiB and checks for zero between jobs. The CPU helpers set BLAS and OpenMP thread counts to one and enforce Windows working-set caps. Allow host commit headroom for the reference integrals. During the search an earlier trial lost an allocation under system-wide memory pressure. The final pair search uses local disk-backed prices, an in-place residual and saved payload progress.

The score and hashes in RESULTS.md are the measured run. A second full end-to-end cold regeneration of the winning branch was not performed. GPU and BLAS changes can alter the optimizer's selected grid. The pass compiler caches traces by the hash of the batch index and both physical endpoint tables. Every cached trace is replayed. Each wide search retains only strictly cheaper verified alternatives.

## Other experiments

See EXPERIMENTS.md for additional commands. D and Ds denote the 11/127/37 focused and first-lock grids. B is 10/127/43 and A is 11/127/42. The masks use address >> 4. A list called gauge is the exact duplicated form accepted by the leader emitter. The A, B and D cold states come from separate fits.

The original A optimization reached the normalization boundary in its third augmented step. The next line search had no sign change. The saved third step was reopened with resume83.py A. The current sharp.py stops at that boundary. Three early Ds pilots had restored one-body rows crossing bank index 4. The corrected projector retains the joint quartet. The archived results for these pilots used repair83.py to restore only the one-body half of the affected check without modifying the two-body objective. A rerun with the corrected projector can therefore differ for these failed pilots.

