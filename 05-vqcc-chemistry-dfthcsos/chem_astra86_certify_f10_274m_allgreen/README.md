# Astra 86 | FeMoCo f10 loader compiler

This Apache-2.0 release starts with the published Astra 78 numerical table for FeMoCo76o113e with R = 11, B = 127 and C = 37. The compiler builds 15 Kickmix v2 loaders and a matching factorization. The expected total is 3,996 CCX per pass. The official score and run evidence belong in the accompanying RESULTS.md and verify_logs directory.

## Inputs and provenance

The only external build input is `submission_11_127_37_f10_sweep10.npz`. Its SHA-256 is `0d869f4a68629c08ce24c9b7c1344e21a84247ee8d009ad34cc25d3d09c1c75f`. The table came from the Astra 78 cold-FCIDUMP run. This package reproduces compilation starting at that table. It does not rerun chemistry training. Google supplies its own reference integrals and fixed shifts during certification.

The five hexadecimal masks in `table.py` are the published sign choices from that run’s widths receipt, one bit for each eight-row bank per lane. The sign rewrite preserves each orbital up to an overall sign. The expected SHA-256 of the rewritten uint8 words in row-major order is `a0fc1726047db5366204dde1733497146a7bc68922b3d85c1727bbc4964513ac`. The other schedule parameters are short seed and index tuples. Both native libraries are compiled into a fresh private directory and removed after emission. No precomputed plane solutions, coefficient arrays, circuit binaries or DLLs are distributed in the source ZIP.

## Windows build

The reference build uses 64-bit Windows, CPython 3.13.7, NumPy 2.4.4, psutil 7.2.2, and MinGW-w64 GCC 13.2.0 with C++20 and an x86-64-v3 capable CPU. For exact numerical and compressed bytes, use the same Python, NumPy, CPU features, toolchain and zlib. The compiler uses a single worker. Run with assertions enabled in a fresh output directory. In the commands below, the workspace contains the extracted source in `src` and the input in `inputs`.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$inputTable = 'inputs\submission_11_127_37_f10_sweep10.npz'
python -I -B -u src/build.py --input $inputTable --out release --log verify_logs/build.json
python -I -B -u src/audit_zip86.py release/best.zip $inputTable verify_logs/independent_zip_audit.json
python -I -B -u src/clean_rebuild.py --source source.zip --input $inputTable --best release/best.zip --log verify_logs/clean_rebuild.json
```

Add `--package` to the last command to create a missing source archive. The rebuild starts in an empty temporary directory under the log directory with just the extracted code and the pinned table. It recompiles both native libraries and checks every member, the extracted release files, and both ZIP byte streams. Passing `--polish` to the first command also runs a bounded diagnostic search. The frozen settings in `schedule.py` control the deterministic release.

## Construction and checks

The 3+8 leaders are B0, B1, B2, B3 and B9. They use the L = 7 paired-plane beam search and high-product cache from Neon 77. The followers split the low monomials into three groups of five. Two 107-dimensional spans share a singleton write. The last group defers one monomial to preserve a high cache slot. Five CCX expose the 16-row gauge and five restore the eight-row gauge. Each follower uses 161 writes, 11 low products, 80 high products and 10 gauge operations.

The ZIP contains `submission.npz`, `angle_k_0.kmb` through `angle_k_14.kmb`, `LICENSE` and `manifest.json`. The verifier discovers files using these lowercase names. The manifest hashes the other 17 files. The audit decodes the ZIP independently with the Python standard library. Each truth-table lane represents one address and direction. It tracks one phase coefficient per fresh HMR bit, so a zero vector certifies every outcome assignment on all reachable inputs. This guarantee covers the 1,473 valid addresses with the specified adjacent word batches. Arbitrary initial word registers and invalid addresses are outside that contract.

Each loader faces 21 mutations, including 15 deleted gates and six illegal operations or state faults. Two extra single-address fault tests per loader exercise the tail address 1,472.

## Official verification in Ubuntu WSL

From the workspace directory in WSL, set GOOGLE_ROOT to the competition root containing the existing Python virtual environment and official verifier. The wrapper accepts a two-core budget and runs each salt in sequence. The pinned Google CLI exposes `--salt` and has no thread-count argument. Each run uses CPUs 0 and 1, one math-library worker, the default 64 shots per address, a 3 GiB virtual-memory ceiling and an empty CUDA device list. The script refuses to reuse an existing certification log.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
GOOGLE_ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
bash src/run_wsl_certify86.sh --threads 2 "$GOOGLE_ROOT" release verify_logs
```

The expected SHA-256 of `verify.py` is `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`. The wrapper checks it before and after each run. It also compares hashes of all release files, verifier modules, raw reference data and fixed shifts before and after the series.

## License and modifications

The full [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0.txt) is in LICENSE. Its SHA-256 is `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`. The Python encoder is retained from Neon 77. The leader solver, steering routines, sign reconstruction and verifier wrapper are adapted from Neon 77. The follower search and assembly derive from Astra 84. Astra 86 specializes them for one compute worker, regenerates every decomposition from the input table, packages the deterministic release, and adds a standalone binary and state audit. Official verifier code, the published table and reference chemistry data remain external to the source license.

## Local certification evidence

[RESULTS.md](RESULTS.md) reports the score, thresholds and receipt links. The [machine-readable summary](verify_logs/summary.json) contains the final three serial runs and their peak memory values. The preliminary directory preserves the first series before the license correction. Both series used the same three salts and the same circuit and factorization bytes.

The separate workspace utility `check86.py` cross-checks the recorded output with the two delivered ZIPs. Its `preflight` command regenerates the reference mutation receipt and its `summary` command validates the final verification evidence. These commands refresh files in `verify_logs`. Use a working copy to retain the original dated receipts. To check the delivered files without changing them, run `sha256sum -c SHA256SUMS.txt` from the directory containing this README.
