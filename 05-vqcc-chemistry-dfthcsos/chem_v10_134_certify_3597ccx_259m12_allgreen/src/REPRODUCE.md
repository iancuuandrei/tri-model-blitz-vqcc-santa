<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing Astra 134 for FeMoCo76o113e

The Apache-2.0 source archive includes the fixed #129 numerical table and all CPU compiler sources. It regenerates the 15 Kickmix v2 loaders, the standalone tree and the deterministic 19-member ZIP. It contains no KMBs, prebuilt native libraries, reference integrals or scoring code. Numerical training and the original search campaigns precede this reproduction.

## Windows CPU build

Use a fresh folder visible in Ubuntu WSL with only source.zip in it. The tested x64 toolchain is CPython 3.13.7, NumPy 2.4.4, psutil 7.2.2, zlib 1.3.1 and MinGW-w64 g++ 13.2.0. Use the same compiler, platform and CPU features for byte comparison. Leave assertions enabled. Keep the unpacked sources unchanged.

~~~powershell
$ErrorActionPreference = 'Stop'
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
Expand-Archive -LiteralPath .\source.zip -DestinationPath .\code
python -I -B -u code/build.py --out release --log verify_logs/build.json
if ($LASTEXITCODE) { throw 'Build failed' }
python -I -B -u code/audit_zip134.py release/best.zip code/inputs/lower.npz verify_logs/independent_zip_audit.json
if ($LASTEXITCODE) { throw 'ZIP audit failed' }
python -I -B -u code/clean_rebuild.py --source source.zip --best release/best.zip --log verify_logs/clean_rebuild.json
if ($LASTEXITCODE) { throw 'Isolated rebuild failed' }
~~~

To package the same source again, add --package to the last command and give a new filename to --source. The rebuild checks the archive allowlist, regenerates source.zip, extracts to an empty temporary folder and compiles there with an isolated interpreter. It checks the 19 files individually and the full ZIP, including order and compression. The numerical source and submission.npz both hash to f53a4cf43085263557253bc787938ef3639f0c61352bcd819c3dccaaadbb03cc. The independent ZIP reader compares all eight NPY streams and checks the standalone tree.

## How synthesis works

- B0 uses #131's strict XOR schedule. The upstream packaging script selected a stored KMB. This build reconstructs that schedule from its published parameters and the winning witness. The source stores the winning Gray-code iteration numbers, shift choices and four quadratic coefficient masks. It re-solves the paired planes and control equations from the angle words. The 10-pair prefix starts at dimension 69 with five protected functions. At zero-based release 54 the four additional functions enter. Each is expressed over 14 linear functions and their 91 pairwise products. The compiler solves their current live representatives modulo the remaining requests at every release, following D-CHEM-0038. The result uses four low products, 179 high products and 96 paired writes with four initial stalls, zero bridges and no conditional CCZ.
- B1, B2, B3, B6, B9, B11 and B13 use #100's terminal extension of 184 full banks to address 1472. Each uses 4 + 170 + 96 CCX. B4, B5, B7 and B8 use its three rank-90 blocks with staged low-wire allocation and 11 + 79 + 135 CCX.
- B10, B12 and B14 use #125's block-triangular GL(11,2) selection map. The compiler verifies the affine map and its inverse on all 2,048 inputs, checks the legal range and fixes the last address. It uses 44 and 45 paired writes, eight low products and 79 high products. The affine brackets add only CX and X gates.
- The independent bit-sliced proof checks both directions from clean scratch for each adjacent pair of batches at every legal address. Every measurement bit has zero residual phase coefficient across these states. This establishes the involution on the specified reachable states. Negative tests cover 21 mutations per loader and two additional faults localized to address 1472.

## Native fault tests and official verification

These steps need external dependencies. The Windows test uses the Apache-2.0 Kickmix 1.0.0 CPython 3.13 x64 wheel directory and the original dfthcsos package. The wheel binary hash is checked by native_faults.py. Set the paths for your installation. The tested setup uses the following paths.

~~~powershell
$google = 'D:\tri-model-blitz\04-google-quantum-vqcc'
$km = 'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km'
$official = Join-Path $google 'data\official\verifiers\dfthcsos'
python -I -B -u code/native_faults.py release $official $km verify_logs/native_faults.json
if ($LASTEXITCODE) { throw 'Native simulator tests failed' }
wsl.exe -d Ubuntu --exec env CUDA_VISIBLE_DEVICES= bash code/run_wsl_certify134.sh --threads 2 /mnt/d/tri-model-blitz/04-google-quantum-vqcc release verify_logs
if ($LASTEXITCODE) { throw 'WSL verification failed' }
~~~

The native test first verifies an unmodified family and its official digest. For each loader it computes the 11-bit equality predicate for 1472 into scratch, applies one of two faults and uncomputes the predicate. The official recovery routine must reject the selection flip and phase flip with the correct loader and error.

Ubuntu needs the Google root's working .venv/bin/python with Linux Kickmix, NumPy and verifier dependencies, the nine files pinned in official.json, taskset, GNU time and systemd user scopes with cgroup v2 memory control and swap. The wrapper checks all package receipts before running unmodified verify.py against the unpacked ZIP contents. It uses an empty salt, allgreen134-A and allgreen134-B with no seed override. The official default is 64 shots at each of 1,473 addresses. Standard output, standard error and GNU time logs are separate. A successful series must return three identical PASS documents with different derived seeds. Use a fresh directory for another series.

The wrapper uses CPUs 0 and 1, one thread per numerical library and a 3,145,728 KiB virtual memory limit. Its private systemd scope sets memory.high to 904 MiB, memory.max to 912 MiB and memory.swap.max to 512 MiB. The process RSS check uses GNU time with a ceiling of 983,040 KiB. Cgroup counters are cumulative over the scope and can include file cache. They measure a different quantity from per-process peak RSS.

