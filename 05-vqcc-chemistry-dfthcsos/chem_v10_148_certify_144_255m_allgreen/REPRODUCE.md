<!-- SPDX-License-Identifier: Apache-2.0 -->
# Rebuilding Astra 148

The fixed inputs are the numerical NPZ from #144 H1 11/127/35 and 15 text schedules. This is a deterministic build from the selected schedules. It does not repeat numerical training or heuristic schedule search. The source kit contains no prebuilt KMBs, native binaries or Google verifier code.

Each line of inputs/bN.jsonl describes one operation over GF(2). Bit i in a hexadecimal mask denotes wire i, with 128 denoting constant one. An add fans one source into the given target mask. A product contains three pivot indices and the two affine input masks and output mask. The compiler constructs a reversible basis change, applies the product and reverses the basis change. An erase contains a measured wire, a bit index and a quadratic phase correction polynomial given by its monomials. The independent ZIP audit recomputes every residual phase coefficient across both directions and checks all output registers against the table.

B0 uses the seed 1210 prefix from the #144 H1 winner. The search replayed the initial 78 high products, retained four anchors at cut 19 and protected six more quadratics from stream step 48 onward. Their live representatives are solved modulo pending requests. Only three initial stalls remained. The certified plan uses 4 low products, 178 high products, 96 paired writes and zero terminal bridges. The other fourteen circuits have their original #144 hashes in pins.json.

## Windows

Use a fresh directory on a drive visible in WSL. The tested environment is 64-bit Windows CPython 3.13 with NumPy and psutil. Keep assertions enabled. Start with source.zip and run these PowerShell commands. For the last two tests supply the external Windows Kickmix wheel directory and the complete Google checkout, with its Ubuntu .venv and unmodified official dependencies.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Expand-Archive -LiteralPath source.zip -DestinationPath src
python -I -B -u src/build.py --out release --log verify_logs/build.json
python -I -B -u src/audit_zip134.py release/best.zip src/inputs/lower.npz verify_logs/independent_zip_audit.json
python -I -B -u src/clean_rebuild.py --source source.zip --best release/best.zip --log verify_logs/clean_rebuild.json
$google = 'D:\tri-model-blitz\04-google-quantum-vqcc'
$km = 'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km'
python -I -B -u src/native_faults.py release "$google\data\official\verifiers\dfthcsos" $km verify_logs/native_faults.json
wsl.exe -d Ubuntu --exec env CUDA_VISIBLE_DEVICES= bash src/run_wsl_certify134.sh --threads 2 /mnt/d/tri-model-blitz/04-google-quantum-vqcc release verify_logs
~~~

Stop on a nonzero exit. The isolated rebuild also reserializes the source ZIP and checks it byte for byte. To package a fresh copy from a pristine src directory, supply --package and an unused --source path to clean_rebuild.py. The WSL harness requires systemd user scopes, GNU time and CPUs 0 and 1. It pins the reference package, checks that the ZIP matches the loose files, and runs the official verifier three times serially with one BLAS thread, a 912 MiB cgroup memory ceiling and a 960 MiB RSS limit. The directory must have no previous WSL receipts.
