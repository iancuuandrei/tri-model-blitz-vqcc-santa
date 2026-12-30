# Astra 89 | FeMoCo V7-APEX loader compiler

This is a CPU-only build kit for the 11 × 127 × 37 V7-APEX factorization. It emits a deterministic ZIP of 15 Kickmix v2 loaders, a canonical little-endian NPZ, the full Apache License 2.0 and NOTICE. Each pass uses 3,817 CCX. The official verifier and its reference data are external.

## Inputs and provenance

The two numerical inputs are the original cold-FCIDUMP tables from Astra 83. Compilation begins at these tables. Reproducing the upstream numerical training would be a separate experiment. The source archive includes both original tables, the C++ and Python compiler, and the final schedules. It contains no executable, precompiled library, KMB file, emitted submission, precomputed high-coefficient matrix or official verifier code.

| File | Original Astra 83 location | SHA-256 |
|---|---|---|
| inputs/A.npz | submission_best_v7.npz | cda47332e2645fd52aa3535556e71c6dc4cf5860c6a12d0f02ff1014d31e51d2 |
| inputs/B.npz | runs/D/sweep8/candidates/c0x1/candidate.npz | 5d23a150f0227276f2cee526d8b7ced96af1dba0bdf8ebcc1a242b6c7ae45945 |

The release uses B. Its original canonical angles require the published five sign masks. The 16-row sign transformation and Givens reconstruction in table.py produce the exact published physical word hash e2260c4e92c1f3a6a17d0c42bedb13d9bb57d9448caa393a86aaefabdcc82f99. The sign alignment covers all 1,473 orbitals. The W and H2_I arrays, fixed-shift fields and tree are retained byte for byte. No weight rescaling is applied.

## Build and independent audit

Use Windows x64, CPython 3.13.7, NumPy 2.4.4, psutil 7.2.2, and MinGW-w64 g++ 13.2.0. Use the same CPU features and zlib for byte equivalence. The native compiler uses -march=native for the leader engine and x86-64-v3 for the follower engine. All commands require assertions. The driver enforces a Windows job memory limit and at most two available CPUs. Each search or build worker uses a single computational thread.

In a fresh directory containing just source.zip, run the following in PowerShell. Stop on any nonzero exit status. The output and log directories must be fresh. No source download or network service is needed.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Expand-Archive -LiteralPath source.zip -DestinationPath code
python -I -B -u code/build.py --input code/inputs/B.npz --out release --log verify_logs/build.json
python -I -B -u code/audit_zip89.py release/best.zip code/inputs/B.npz verify_logs/independent_zip_audit.json
python -I -B -u code/clean_rebuild.py --source source.zip --input code/inputs/B.npz --best release/best.zip --log verify_logs/clean_rebuild.json
~~~

The extracted compiler checks the input pin and regenerates each decomposition. The rebuild starts in an empty directory with the extracted code and embedded data. It compares all 18 emitted files against the reference directory and both archives, then checks the exact ZIP byte stream. The external input argument to clean_rebuild.py cross-checks the pin. The isolated subprocess reads only the archive's embedded B table. The optional --package switch creates a missing source ZIP from an allowlist.

## How the compiler works

The physical angles use five lanes of seven bits and an 11-bit selection register. The address range is 0 through 1,472 inclusive. The five sign parities are constant within each 16-address bank. The compiler exposes them by CX gates. There is no eight-row to sixteen-row CCX conversion.

* Loaders 4, 5, 7, 8, 10, 11, 13 and 14 use the 5+5+5 algorithm from Astra 84. Each group uses 49 paired writes on 22 independent mixed outputs. The last group defers one monomial to preserve a high-register slot. Each loader uses 147 writes, 11 low products and 80 high products. The bounded attempt to combine odd covers did not yield a compatible solution on B. On A it reduced the write count to 137 across each set of three groups.
* Loader 0 uses the original 3+8 high-register schedule. Loaders 1, 2, 3, 6, 9 and 12 use the new schedule in cache89.py. The compiler generates a pool of quadratic products on public high signals. It keeps two linear combinations from the intersection with the later writes' span. This preserves the ability to erase scratch by phase correction while reducing the number of unrelated signals in the live cache. When a high direction must be replaced, the search also tries to distinguish the final partial bank.
* The selected schedules in schedules.json include Gray-code iteration numbers. Native replay jumps to each selected iteration, reconstructs the controls and solves the binary system from the input. The original search calls the same solver with positive iteration budgets. The emitter checks each regenerated KMB against the hash from the search. No candidate is claimed to be optimal.

The independent standard-library audit reads the raw ZIP with a separate KMB decoder and NPY parser. A Python integer carries both directions at every legal address. A separate coefficient for every fresh HMR outcome must vanish. The claim is restricted to the reachable adjacent word batches, legal selectors and initially clean scratch. The mutation suite exercises deleted gates, invalid operations, measurement use and output faults. Two additional faults per loader affect only address 1,472.

## Official verification

From the same fresh directory in Ubuntu WSL, set GOOGLE_ROOT to the competition directory containing the existing .venv and data/official/verifiers/dfthcsos. Run only after all three Windows steps have succeeded.

~~~bash
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
GOOGLE_ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
bash code/run_wsl_certify89.sh --threads 2 "$GOOGLE_ROOT" release verify_logs
~~~

The wrapper checks the release against the independent audit and rebuild, then starts the unmodified verify.py sequentially with the empty salt, allgreen89-A and allgreen89-B. The two-core wrapper uses taskset -c 0,1 and ulimit -v 3145728. The verifier takes 64 shots per address. The wrapper compares the reference, module and release hashes before and after the series and refuses to overwrite an existing run. Expected verify.py SHA-256 is 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d.

## Attribution

See LICENSE and NOTICE. The compiler builds on the Apache-2.0 work of Neon 77, Astra 84 and Astra 86. The full ASF license digest is cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30. The numerical inputs come from V7-APEX. The official Google software, reference integrals and fixed shifts remain separate.

