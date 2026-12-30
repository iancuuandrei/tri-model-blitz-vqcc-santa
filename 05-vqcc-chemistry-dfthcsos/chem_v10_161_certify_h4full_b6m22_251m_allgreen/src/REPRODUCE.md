<!-- SPDX-License-Identifier: Apache-2.0 -->
# Rebuilding the 161 FeMoCo submission

The inputs are a fixed 11/127/35 numerical table and 15 text schedules. Each schedule preserves one selected #159 circuit as affine maps, Boolean products and erasures. The builder compiles these schedules. It does not repeat the numerical optimization or heuristic search.

In each JSON line, an add maps one source into a bit mask of targets. The index 128 represents the constant one. A product describes two affine controls, one target mask and three pivot wires. The compiler constructs the basis change, computes the product and undoes the basis change. An erase describes one measured scratch wire, a measurement bit and the polynomial that cancels its phase. The independent ZIP audit decodes the final packet streams and checks both directions at every legal address.

## Windows

Use a fresh directory on a drive visible in WSL. The tested host is 64-bit Windows CPython 3.13 with NumPy and psutil. Keep assertions enabled. Supply the official reference checkout with its WSL .venv, Ubuntu with user systemd scopes, GNU time and the pinned external Windows Kickmix wheel. No external verifier source or binaries are included.

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($key in 'OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS') { Set-Item "Env:$key" 1 }
New-Item -ItemType Directory -Path logs,verify_logs | Out-Null
$env:PEAK161 = "$PWD\logs\peak.jsonl"
Expand-Archive -LiteralPath source.zip -DestinationPath src
python -I -B -u src/build.py --out release --log verify_logs/build.json
python -I -B -u src/audit_zip134.py release/best.zip src/inputs/lower.npz verify_logs/independent_zip_audit.json
python -I -B -u src/clean_rebuild.py --source source.zip --best release/best.zip --log verify_logs/clean_rebuild.json
$google = 'D:\tri-model-blitz\04-google-quantum-vqcc'
$km = 'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km'
python -I -B -u src/native_faults.py release "$google\data\official\verifiers\dfthcsos" $km verify_logs/native_faults.json
wsl.exe -d Ubuntu --exec env CUDA_VISIBLE_DEVICES= bash src/run_wsl_certify134.sh --threads 2 /mnt/d/tri-model-blitz/04-google-quantum-vqcc release verify_logs
~~~

Stop on a nonzero exit. The isolated rebuild extracts the source archive, starts a new Python interpreter, compiles all 15 schedules, and compares all 19 release members, both complete ZIP byte streams and the corresponding SHA-256 digests. The Linux harness checks the verifier and reference pins, enforces serial execution with one BLAS thread, and records the peak resident set for each official invocation under a 912 MiB systemd memory limit. Use an empty verification log directory for a new run.
