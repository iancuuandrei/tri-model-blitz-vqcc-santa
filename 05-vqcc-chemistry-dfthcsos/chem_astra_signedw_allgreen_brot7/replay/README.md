# Cold signed FeMoCo fit · research artifact

**All three official runs failed the two-body gate.** The 7-bit table has e1 19.510468 mHa, e2 26.645233 mHa, effective normalization 46.898807076616 and gap 3.914901 Ha. Its loader archive must stay out of prize submissions. The unmodified CLI returns an accuracy failure and no finite score.

## Inputs and tools

Use a new empty extraction on D. The two official numerical inputs are the packaged FeMoCo76o113e FCIDUMP and fixed shift archive. The ten hashes in compiler/official.sha256 cover those inputs, the verifier and the native simulator. Run the scripts with assertions enabled. No trained arrays or compiler plans are packaged. Input selection only involves the two official data files, regardless of which numerical experiments upstream notices describe.

Tested on native Windows x64, CPython 3.13.7, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128, GeForce RTX 5050 Laptop GPU and MinGW g++ 13.2.0. Use the same versions and device for byte comparisons. The compiler builds native CPU instructions for the host. The original run used WSL Ubuntu with the project's Python 3.13.13 environment for verification.

## Clean build

From PowerShell in the extraction root, first check memory availability on the shared machine. Use one local build at a time.

```powershell
$python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:DFTHCSOS='D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:TEMP=$PWD.Path
$env:TMP=$PWD.Path
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
& $python -B -u rebuild.py cold rounded one compile measure
if ($LASTEXITCODE) {throw 'Build failed'}
```

The driver accepts the named steps separately and uses files generated within this extraction. The cold step verifies the hashes, parses the FCIDUMP, computes the density, generates and reduces the expanded signed basis, continues at 9 × 127 × 45 and builds the one-body helper. The rounded step constructs its own tree suite, runs the selected 120-stage quantizer and performs eight sweeps plus nine signed refits. It records local progress at eight-stage intervals so a Windows CUDA access violation can be retried from this same execution. A fresh extraction always starts with the official integrals. The one step fits the offsets, adjusts their normalization and canonicalizes zero-parent words. The compiler solves the 4+7 and 3+8 constructions for every loader. The measure step recomputes continuous and discrete errors with Google's original functions, checks the sign invariance and computes the two- and nine-group relaxations.

The output directory is compiler/research. The archive is compiler/research.zip, also provided as FAILED_CHEMISTRY/best.zip. The unmodified table is at compiler/research/submission.npz. The key hashes are

```text
75d949e571ebec1d7198899028c9814d15e254c575b3ba7b91744ab91b7606ed  research.zip
982f8156a3ddb2adcbd05e5a0ffed366a25a0b02cba57548ce60643caf307d4c  submission.npz
9a266573b7033dc7469d07eb45bc6a9e103c8ef72cba756ad5103286e7968595  long-continuous.npz
```

After a rebuild, compare all files with the independently supplied receipt. Substitute its local path if the evidence archive was extracted elsewhere.

```powershell
& $python -B -u rebuild.py 'compare=..\evidence\compiler\research.receipt.json'
if ($LASTEXITCODE) {throw 'Byte comparison failed'}
```

## Verification

Run the following WSL step after compilation. The optional checked memory mount holds an ephemeral byte-for-byte copy of the official files beneath the working directory. Setting CHECKED_RAM=0 reads the official directory directly. Every hash is checked on both sides of the three calls. The originals are never edited. All three invocations use the default 64 shots at each of 1,219 addresses, one at a time on CPUs 0 and 1. The CLI reports a failed accuracy test after the circuit recoveries and omits the verified shot count. The planned 234,048 shots do not constitute a passing certificate.

```powershell
wsl.exe -d Ubuntu -- taskset -c 0,1 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CHECKED_RAM=1 bash compiler/certify.sh research
$verificationExit=$LASTEXITCODE
& $python -B -u rebuild.py receipts
if ($LASTEXITCODE) {throw 'Missing or inconsistent receipt'}
if ($verificationExit -ne 1) {throw 'Unexpected verification outcome for this research archive'}
```

The receipts step checks the actual CLI JSON, exit statuses, peak RSS, before/after hashes, proof counts and file identity. Expected exit 1 reflects the accuracy rejection. The script makes no network requests.

## What the fit tested

The packed target uses the isometric lower triangle of symmetric 76 × 76 matrices with off-diagonal entries weighted by √2. The signed seed retains the positive and negative eigencomponents of each rotated pivot group. Its final regression uses actual real-valued W from the start. The objective includes a smooth mixed-sign price, a coefficient norm cost, an orbital L1 cost and a soft penalty on the largest coefficients. The exact error and normalization are recomputed after the gap correction. Orthogonal column mixing, independent sign changes and the exact offset rotation are distinct operations.

The chart uses 75 ordered rotations and a grid with step π/64. Seven paired uniform noise samples at ±π/128 precede locking, with common random numbers within a line search. The solution uses the absolute18 tree, a 0.55 rounding-confidence exponent and initial grid penalty 0.00005. The straight-through fraction is 0.012 during the middle of the schedule. The linear map used to precondition orbital updates includes correlations between rows, then transports the update back to unlocked angles. The final table has strictly integer words. The full rank-two cost and interactions are recomputed in float64 for screened discrete moves. The inner continuous solves are iterative.

For fixed W and orbitals, define s as a column sum, a as its absolute sum and o as its absorbed identity offset. The verifier uses H2_I = s + o. The convex offset penalty beyond the gap term is ((a + |s + o|)² − o²)/4. Its offset-dependent part is (s o + a |s + o|)/2. This enables an exact soft threshold in the density dual. After one-body assignment and refinement, the rank-one change along each offset direction rescales W and o inversely, keeping W o fixed. The final normalization search evaluates the exact scaled cost after each trial. The actual best table still fails the two-body condition.

For the nine-group numerical bound, QR provides an orthonormal basis V_r for each group of packed projectors. For unrestricted group matrices X_r, let A(X) = Σ V_r X_r V_rᵀ. With V the concatenated basis, the squared minimum singular value of V lower-bounds that of A because the block-diagonal matrix X obeys ‖X Vᵀ‖² = ‖X‖². The residual at every iteration gives an upper bound on the relaxed squared error. Subtracting ‖A*(residual)‖² divided by the Gram eigenvalue lower estimate gives the complementary lower estimate. The implementation uses half the estimated minimum eigenvalue and explicitly recomputes residuals. This is floating-point evidence at fixed words and group assignment. It says nothing about a new orbital chart or different grouping.

All source credits are in NOTICE and the two subdirectories. The source archive carries the selected reproduction path and exploratory math kernels. No alternate research trajectory is required to regenerate the reported table.
