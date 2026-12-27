# Six-word full-XOR FeMoCo submission

Run the following from a fresh extraction of this archive in PowerShell. Use the same Windows GPU environment and MinGW g++ on PATH as the measured build.

```powershell
$python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:DFTHCSOS='D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
& $python -B -u complete46.py
if ($LASTEXITCODE) {throw 'Build failed'}
wsl.exe -d Ubuntu -- bash official.sh --threads 2 strict46
if ($LASTEXITCODE) {throw 'Verification failed'}
```

The generated strict46.zip is the submission. It contains submission.npz and thirteen KMB loaders at archive root. The other files under the extraction are build products. Keep assertions enabled.

The entry point runs rebuild.py, which starts with the hash-pinned Hamiltonian and fixed shifts. It first generates the 48-copy chart and loaders from scratch. Then deflate.py constructs lower-rank models while preserving the offset direction, cpu_long.py refits signed weights, and compress46.py selects the smaller of two freshly generated cache schedules per loader. The old loader can be reused only after checking every angle, tree edge and orbital. The final archive is checked against expected46.json. The two expected-file manifests contain only hashes and are consulted after generating the corresponding files. No factor, plan, basis or compiled binary is an input.

The named phases are initial, refit, compile and check. The initial phase can itself be split using the stages in BUILD48.md. The refit can run after initial's rounded phase. The compile phase also requires the initial KMBs and compiler DLLs. The check phase requires both compiled archives and the initial replay report. Original verification used the official WSL Python and verifier at the absolute paths in official.sh. The wrapper consumes --threads 2 and sets the two-CPU affinity and thread environment. The original CLI has no worker argument. The 3 GiB virtual limit is inherited by the verifier. All three invocations use independent salts and default sampling.

The measured system used a GeForce RTX 5050 Laptop GPU on Windows, native CPython 3.13, PyTorch 2.11.0+cu128, NumPy, SciPy and MinGW g++ with AVX-512. See environment.json for versions. Bitwise reproduction is specific to the tested stack. The original task assets and scoring dependencies must be provided separately.

## Optional research

To reproduce the separate chemistry screens after the full build, verify the first 48-copy family, then run the requested diagnostics.

```powershell
wsl.exe -d Ubuntu -- bash official.sh --threads 2 h3strict
if ($LASTEXITCODE) {throw 'Verification failed'}
& $python -B -u research.py ten
& $python -B -u research.py seven
& $python -B -u research.py gauge
```

The ten-bit command includes a signed seven-group fit, a separate positive-cone path and both selector splits. The seven-bit command fits the 405-copy chart with a new quantization schedule and integer sweeps. These commands produce diagnostic files only. The gauge command tests equal top bits in every word. No network or competition upload is used.
