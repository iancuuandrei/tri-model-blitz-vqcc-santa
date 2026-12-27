# Wave 12 FeMoCo

Use a fresh extraction for each workflow. The tested host uses Windows
PowerShell, CPython 3.13.7, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128,
an RTX 5050 Laptop GPU and MinGW g++ 13.2 on PATH. The compiler uses native
AVX-512 instructions. Keep Python assertions enabled. Use a short extraction
path with no spaces. The scripts confine temporary files to their own work
directory. The SHA-256 input manifest is in src/official.sha256.

## Deterministic reconstruction

Run from the root of the extraction. The replay reads only the two numerical
archives in parameters/ and normal runtime dependencies. It compiles the
native solvers from source, emits both complete sets of KMB files, proves
the serialized operations and compares every ZIP, member and proof against
release12.json. It requires no GPU or WSL.

```powershell
$python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
& $python -B -u src\build12.py replay
if ($LASTEXITCODE) {throw 'Parameter replay failed'}
```

The two directories and archives in work have different contracts. Best
implements the reachable forward and reverse transitions on the full valid
address domain. Strict implements XOR on independent input word bits. They
are distinct submissions. The full phase and mutation results are in
work/best.proof.json and work/strict.proof.json. The two build commands use
neither saved instruction streams nor a circuit optimizer's cached choices.

## Cold optimization

This optional, much longer run reconstructs the model from the official
FCIDUMP and fixed shift file. It must start in a second clean extraction.
It uses one BLAS thread, deterministic PyTorch operations and a CUDA
allocator fraction of at most 0.52. Reproduction on a different numerical
stack may differ. The exact stages and parameters in release12.json are
also the executable recipe. The trials workflow, run separately in another
clean extraction, repeats the cold screen and additional ablations.

```powershell
$python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:DFTHCSOS='D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
& $python -B -u src\build12.py raw
if ($LASTEXITCODE) {throw 'Cold build failed'}
```

For the additional numerical experiments use `src\build12.py trials`
in place of `src\build12.py raw` in the same shell setup. The cold workflows
load no external weights. The parameters directory is used only for the
deterministic circuit replay.

## Official verification

Use the existing project environment in Ubuntu WSL. Run these commands
from the extraction root after replay or a cold build. Each invocation
runs all three salts serially with the unmodified verifier. The wrapper
consumes the thread flag, sets CPU affinity and the two-thread library
limits, and applies a 3 GiB virtual memory limit. The official CLI does
not accept its own thread switch. No upload is involved.

```powershell
Set-Location -LiteralPath work
wsl.exe -d Ubuntu -- bash ../src/official.sh --threads 2 best
if ($LASTEXITCODE) {throw 'Sequential verification failed'}
wsl.exe -d Ubuntu -- bash ../src/official.sh --threads 2 strict
if ($LASTEXITCODE) {throw 'Strict verification failed'}
& $python -B -u ..\src\audit12.py best strict
if ($LASTEXITCODE) {throw 'Audit failed'}
```

The selector pilot on the same quantized rows is available from the work
directory after the cold build. Use `& $python -B -u ..\compiler\compare12.py rx13b comp13`.
For the numerical control with 36 copies use the trials workflow. Run
`& $python -B -u ..\compiler\native.py` from its work directory, then run
`& $python -B -u ..\compiler\final12.py fit let12b lower12 seq`. Compare the
gate count with the fitted normalization in tight12.json. These models
share exactly the same tree and word table.

See the accompanying METHOD.md and evidence.zip for the measured results,
trial failures, resource assumptions and limitations.
