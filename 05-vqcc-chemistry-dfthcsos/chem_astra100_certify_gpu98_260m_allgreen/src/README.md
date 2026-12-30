# Rebuild and certify the FeMoCo76o113e N1final release

Astra 100 starts from the fixed N1final numerical table supplied by Astra 98. The included compiler regenerates all 15 Kickmix v2 loaders on CPU. The official simulator, scoring code, reference FCIDUMP and fixed shifts are separate dependencies for the WSL step. Reproduction begins at the published table. It does not repeat the upstream numerical training.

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
python -I -B -u code/audit_zip100.py release/best.zip code/inputs/N1final.npz verify_logs/independent_zip_audit.json
if ($LASTEXITCODE -ne 0) { throw 'Independent audit failed' }
python -I -B -u code/clean_rebuild.py --source source.zip --best release/best.zip --log verify_logs/clean_rebuild.json
if ($LASTEXITCODE -ne 0) { throw 'Isolated rebuild failed' }
~~~

The build script checks the table hash, constructs four private native libraries in a temporary directory, emits the payloads and removes its intermediates. The driver compiles one engine at a time, restricts affinity to at most two CPUs, sets one thread per numerical library and enforces a 460 MiB per-process commit ceiling. Peak working sets must stay below 512 MiB. The clean rebuild extracts the original source archive into a second empty directory and invokes the isolated Python interpreter with a clean module search path. It checks all 15 KMB files, the NPZ, the standalone tree and the ZIP itself. The 18 required files must match by SHA-256 and direct byte comparison. The script also compares LICENSE and NOTICE, validates all 19 ZIP entries against both directories and regenerates the source ZIP byte for byte. Both temporary directories are removed on exit.

To create the original source ZIP from an unpacked, unchanged code directory, add --package to the last command and use a new --source destination. The source allowlist excludes compiled binaries, precomputed gates, coefficient matrices, chemistry caches and verifier code. The only numerical input is inputs/N1final.npz.

## Run the three official salts

In Ubuntu WSL, start from the same directory containing code, release and verify_logs. The Google competition root must have its working .venv/bin/python and its unmodified data/official/verifiers/dfthcsos directory. The harness requires /usr/bin/time and taskset. The archive pins all nine official files in official.json.

~~~bash
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
GOOGLE_ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
bash code/run_wsl_certify100.sh --threads 2 "$GOOGLE_ROOT" release verify_logs
~~~

The wrapper saves a separate verify.py hash before and after each call. It constrains the process to CPUs 0 and 1, sets RLIMIT_AS to 3,145,728 KiB and checks an inclusive peak RSS ceiling of 983,040 KiB (960 MiB). It checks available memory before each launch. The verifier runs serially with an empty salt, allgreen100-A and allgreen100-B. The original CLI has a --salt option. CPU affinity implements the wrapper's --threads setting. There is no seed override. Each invocation must return PASS, exit zero and report 94,272 verified shots. The wrapper validates resource and score fields, matches all JSON results, checks unchanged hashes and writes summary.json. Use a fresh log directory for a new series.

The 29 snapshot entries cover the nine official files, the 19 unpacked release members and best.zip. The unmodified verify.py must hash to 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d.

## Fixed numerical input

The only model input is inputs/N1final.npz. Its SHA-256 is 2221ab4ab9bbf6bdb199cb825737fa24f282ba0f8ec577ac9c97224b6dc361b3. The 1,473 × 75 unsigned bytes of angle_words in row-major order hash to b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd. Submission packaging uses deterministic ZIP headers and sorted NPZ names. Each of the eight inner NPY files must match the source byte for byte. The standalone tree must equal the inner tree file.

The table contains 76 one-body rows and 11 × 127 two-body rows, with 37 copies and seven-bit angles. The build evaluates the ordered Givens rotations and row normalization, and requires exact equality with the stored two-body vectors. The independent standard-library audit checks the two sets of reconstructed vectors against each other, and separately bounds floating-point differences from scalar trigonometry before normalization.

## Reconstructing the 3,603 CCX pass

The compiler uses five seven-bit words per batch and exposes the five bank-invariant sign parities with CX gates. The 15 costs in batch order are 281, 270, 270, 270, 225, 225, 270, 225, 225, 270, 178, 270, 177, 270, 177. Each circuit uses at most 128 qubits.

- B0 has no incoming sign controls. The chosen suffix starts at pair 18, preserves eight controls and selects phase-repair trial 2. The emitted packet uses only quadratic measurement corrections. Its count is 4 low products, 181 high products and 96 paired writes.
- B1, B2, B3, B6, B9, B11 and B13 split the address into three low and eight high bits. A D-CHEM-0032 terminal functional extends the 184 complete banks to address 1,472. The solver satisfies the remaining equations using 4 low products, 170 high products and 96 writes. The recorded prefix iteration indices and retry offsets let it regenerate the chosen products without repeating earlier unsuccessful trials.
- B4, B5, B7 and B8 use a reversible CX basis change on the four low address bits. In this basis a linear shear into the last five monomials yields three rank-90 blocks. Each needs 45 writes. The solver exposes three, four and then five nonlinear low controls in the last block as it releases two high wires. The total is 11 + 79 + 135 = 225.
- B10, B12 and B14 omit the three zero coefficients at monomial masks 9, 11 and 13. Two blocks of six terms need only eight low products. The compiler prioritizes writes independent of the last two products. B10 uses 45 + 46 writes. B12 and B14 use a reversible low coordinate change and replace the cubic monomial at mask 7 with its XOR with mask 6. The corresponding HMR correction uses two quadratic terms. Both blocks then need 45 writes each. The 79 high products bring these costs to 178, 177 and 177.

All schedule parameters in schedules.json are specific to these fixed words. The compiler regenerates the coefficient matrices, the paired products, terminal extension and erasure operations. It checks each binary circuit against its SHA-256 and exact transition specification. The optimization search was bounded, with no global minimality claim.

## Independent checks

The audit reads the actual register and operand packets from the ZIP without importing the compiler or numerical libraries. It checks each adjacent batch transition in both directions from clean scratch for all 1,473 legal addresses. A zero coefficient for every fresh measurement bit proves the phase check for every outcome on these boundary states. The audit also tests 21 mutations per circuit and two individual faults localized to address 1,472. The expected totals are 44,190 exact directed transitions, 315 rejected mutations and 30 rejected point faults.

## Attribution

The source and release include LICENSE and NOTICE. New code and adaptations are Apache-2.0. The official verifier and molecular reference data remain external. The full Apache License 2.0 SHA-256 is cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30.
