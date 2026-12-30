# Rebuild and certify the FeMoCo76o113e B2close release

Astra 97 starts from the fixed, cold-start Astra 96 numerical table. The included compiler regenerates all 15 Kickmix v2 loaders on CPU. The official simulator, scoring code, reference FCIDUMP and fixed shifts are separate dependencies for the WSL step. Reproduction begins at the published table. It does not repeat the upstream numerical training.

## Rebuild on Windows x64

Use CPython 3.13.7 with NumPy 2.4.4, psutil 7.2.2, zlib 1.3.1 and MinGW-w64 g++ 13.2.0 on PATH. The build uses C++20 with native CPU targeting for three engines and x86-64-v2 for the staged follower engine. Use a matching machine and toolchain for byte equivalence. Keep Python assertions enabled. Use a fresh directory on a drive visible in WSL and place only source.zip there. From PowerShell, run these steps in order.

~~~powershell
$ErrorActionPreference = 'Stop'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Expand-Archive -LiteralPath .\source.zip -DestinationPath .\code
python -I -B -u code/build.py --out release --log verify_logs/build.json
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
python -I -B -u code/audit_zip97.py release/best.zip code/inputs/B2close.npz verify_logs/independent_zip_audit.json
if ($LASTEXITCODE -ne 0) { throw 'Independent audit failed' }
python -I -B -u code/clean_rebuild.py --source source.zip --best release/best.zip --log verify_logs/clean_rebuild.json
if ($LASTEXITCODE -ne 0) { throw 'Isolated rebuild failed' }
~~~

The build script checks the table hash, constructs four private native libraries in a temporary directory, emits the payloads and removes its intermediates. Each numerical library uses one thread. The clean rebuild extracts the original source archive into a second empty directory and invokes the isolated Python interpreter with a clean module search path. It checks all 15 KMB files, the NPZ, the standalone tree and the ZIP itself. The 18 required files must match by SHA-256 and direct byte comparison. The script also compares LICENSE and NOTICE, validates all 19 ZIP entries against both directories and regenerates the source ZIP byte for byte. Both temporary directories are removed on exit.

To create the original source ZIP from an unpacked, unchanged code directory, add --package to the last command and use a new --source destination. The source allowlist excludes compiled binaries, precomputed gates, coefficient matrices, chemistry caches and verifier code. The only numerical input is inputs/B2close.npz.

## Run the three official salts

In Ubuntu WSL, start from the same directory containing code, release and verify_logs. The Google competition root must have its working .venv/bin/python and its unmodified data/official/verifiers/dfthcsos directory. The harness requires /usr/bin/time and taskset. The archive pins all nine official files in official.json.

~~~bash
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
GOOGLE_ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
bash code/run_wsl_certify97.sh --threads 2 "$GOOGLE_ROOT" release verify_logs
~~~

The wrapper constrains the process to CPUs 0 and 1, sets RLIMIT_AS to 3,145,728 KiB and checks an inclusive peak RSS ceiling of 983,040 KiB (960 MiB). It checks available memory before each launch. The verifier runs serially with an empty salt, allgreen97-A and allgreen97-B. The original CLI has a --salt option. CPU affinity implements the wrapper's --threads setting. There is no seed override. Each invocation must return PASS, exit zero and report 94,272 verified shots. The wrapper validates resource and score fields, matches all JSON results, checks unchanged hashes and writes summary.json. Use a fresh log directory for a new series.

The 29 snapshot entries cover the nine official files, the 19 unpacked release members and best.zip. The unmodified verify.py must hash to 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d.

## Numerical identity and compiler

The input NPZ SHA-256 is 2de22fd7c36f589ce0089cb281d524e3748f84c6a102ab9ef8026119c13a98e6. The physical words are 1,473 rows by 75 angles in C-order uint8. Their SHA-256 is c1a6db1538ac29f8d702949f8a65482da3418a24686ea47f106f17680b836bd7. The tree and all eight NPY entries are preserved exactly. The outer NPZ uses fixed timestamps and sorted names. The driver reconstructs the normalized two-body orbital vectors using the same ordered Givens rotations and row normalization as Astra 96, and requires exact equality with U.

The loaders operate on five seven-bit words at a time. The five sign parities are constant within each sixteen-address bank. The compiler exposes and restores them using CX gates. The 3+8 leaders split the eleven address bits into three low bits and eight high bits. A retained space of quadratic products supplies erasure controls. The D-CHEM-0032 terminal construction extends high functions from complete banks to the last legal address, 1,472. For the selected noninitial terminal schedules the extension satisfies all residual output equations while keeping the high products in a space of dimension 184. The initial loader has no incoming sign controls and uses a separate erasure schedule.

Loaders 4, 5, 7 and 8 use the rank-22 staged 4+7 construction with 147 paired writes, 11 low products and 79 high products. Loaders 10, 12 and 14 use the disjoint two-block construction with 90 writes, 11 low products and 82 high products. The scalar settings in schedules.json include seeds, prefix iteration indices and occasional counts of skipped random draws. The native solver recomputes each paired decomposition and its selected products. Each generated KMB must match its recorded hash. No optimality claim is made.

A separate standard-library audit decodes the ZIP, NPY headers and binary gate streams. It checks each adjacent pair of word batches in both directions for every legal address, starting with clean scratch. The proof verifies selection, word outputs, workspace and the coefficient of each fresh measurement outcome. Mutation checks exercise gate deletions, rotations, output corruption, measurement misuse and dirty scratch. Two additional tests per loader isolate a single word or phase fault at address 1,472. These checks cover reachable boundary states.

## Attribution

See LICENSE and NOTICE. New code and adaptations are Apache-2.0. The official Google software and molecular reference data remain external. The full Apache License 2.0 SHA-256 is cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30.


## Check this certified directory in place

Run the following command at the root of the supplied evidence directory. It only reads the release, source, receipts and SHA-256 index.

~~~powershell
python -I -B check97.py --check
~~~

On the original machine, append --upstream to rehash the referenced input trees and all nine Google files as well. The in-place checks inspect the ZIP contents, physical payloads, starts and finishes of all three runs, seeds, exit statuses, resource logs, scores, file hashes and directory cleanup. The separate code in report97.py generates the readable report from the measured data.

The [search records](verify_logs/preflight.json) describe a bounded development search. The [archived search scripts](verify_logs/search_sources.zip) preserve the exploratory implementation separately from the deterministic build. Their timers are relative to individual Windows processes. The serial WSL ledger uses absolute UTC times. The development scripts require the original workspace layout and are unnecessary for release reproduction. The build always reads its selected schedule from the source archive.
