# FeMoCo76o113e reproduction

This source builds the nine-bit chemistry control for the 9 × 127 × 48 factorization. It contains no numerical start, angle table, circuit, or precalculated solver plan. The seven-bit research results are separate. No submission is uploaded.

## Prerequisites

* Use native Windows Python 3.13, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128, an RTX 5050 Laptop GPU and Strawberry MinGW-w64 g++ 13.2 on PATH. The GPU optimizer uses CUDA graphs. Use PowerShell 7 with assertions enabled in Python.
* WSL Ubuntu needs an AVX-512 CPU, g++ with C++20, user mount namespaces, a Python 3.13 environment with NumPy and SciPy, and Google's original kickmix.so. The default Linux environment is the local opus55_venv or the project's .venv.
* Pass the project containing data/official/verifiers/dfthcsos and data/official/kickmix. The checked benchmark must contain the original verifier, FeMoCo76o113e.fcidump and FeMoCo76o113e.fixed_shifts.npz. The verifier's own reference module checks both inputs by SHA-256. No sample tree or model is loaded.

## Run

Extract to a fresh folder visible from Windows and WSL. In that folder run

~~~powershell
.\rebuild.ps1 -Bits 9 -Python 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe' -Project 'D:\tri-model-blitz\04-google-quantum-vqcc'
~~~

The script runs the full training and certification. The optional -ReplayOnly switch skips the three official calls after rebuilding the factor and all fifteen KMBs. -TrainOnly stops at the continuous fit. -FinalizeOnly continues a run from that locally generated state.

## Numerical and circuit methods

The packed symmetric basis scales off-diagonals by sqrt(2). The target includes the mandatory verifier shifts. A pivoted Cholesky decomposition, spatial grouping and alternating positive projection initialize 9 × 220 × 60. Adam initializes the shared projectors. CUDA L-BFGS fits the Gram matrix with squared nonnegative coordinates. A deterministic schedule attenuates and removes weak vectors and copies until 9 × 127 × 45. Positive residual eigenmodes initialize three additional copies per group, followed by another 9,000 steps. The saved training residual is only the continuous two-body error.

The offset search minimizes a smoothed spectral gap objective with a normalization penalty. Per-group scaling along the identity direction changes the gap while preserving the absorbed one-body matrix. The balanced Givens chart is progressively frozen on the angle grid and jointly refitted. A separate coordinate solver optimizes the one-body rows with fresh spectral assignments. The float64 checks use the decoded words. The saved native H2_I equals the offset plus the column sum of W.

The nine-bit implementation uses two windows over a 4+7 address split. The compiler constructs each plan from the XOR difference of successive five-word batches and applies fast_meet to the smaller window. A clean fan-out temporary and HMR phase corrections ensure that word bits are never controls. The proof reads the serialized KMBs, tracks independent incoming word symbols and every measurement sign, and tries sixteen mutations per loader. An independent C++ AVX-512 pass checks the forward and reverse compositions on all 1,219 addresses. The WSL official calls run serially with two CPU cores and thread caps, a virtual-memory ceiling of 2,936,012 KiB and a 160 MiB private mount. The original verifier has no threads argument. The three seeds are derived by the official code from the submission and three different salts.

The output directory raw_b9 contains exactly the chemistry submission. The .proof.json, .avx512.json, .compile.json and .receipt.json files are written alongside it. Byte identity depends on the platform and numerical stack. Use the independent verification receipts for acceptance on other systems. This is a local benchmark and provides no assurance of prize eligibility.

## Credits

The code is licensed under Apache-2.0. Preserve LICENSE, NOTICE and NOTICE.astra. This experiment adapts Moonshot Research Lab #3's positive initialization, residual boost and local full-XOR synthesis, Astra's raw CUDA optimizer, the independent two-window compiler and the Walsh experiment's AVX-512 checker. It adds the reduced refit, constrained chain projection, gap calibration, variable word-width proof and reproduction scripts. Historical notices describe earlier projects. Their numerical inputs and circuits are absent from this build.
