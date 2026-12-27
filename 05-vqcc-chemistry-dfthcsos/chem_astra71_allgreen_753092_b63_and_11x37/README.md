# Astra 71 compiler

This is a numerical-table-to-circuit compiler for the FeMoCo76o113e DFTHC-SOS challenge. No GPU, network, pretrained circuit, Python pickle, or link to a sibling compiler is used. Numerical training is outside the scope of this compiler. The five authorized input archives are under `inputs/`. The released winner uses `submission_v3.npz`. The rank426 run uses `submission_28_63_24_j5_rank426.npz`.

## Build

Use an empty directory and extract the source archive there. Use CPython 3.13, NumPy 2.5.5 and GCC with C++20 and unsigned 128-bit integer support. The optimized filter runs on AVX-512 when available. It has a scalar fallback. The reference build used Windows x64, GCC 13.2 and CPython 3.13.7 with zlib 1.3.1.

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:TMP = (Get-Location).Path
$env:TEMP = $env:TMP
g++.exe -std=c++20 -O3 -march=native -fno-strict-aliasing -shared -static -o astra.dll kernel.cpp
python.exe -B -u build.py
python.exe -B audit.py release/best.zip inputs/submission_v3.npz
python.exe -B exact.py release/best.zip inputs/submission_v3.npz
python.exe -B -u b63.py
python.exe -B audit.py b63/best.zip inputs/submission_28_63_24_j5_rank426.npz
python.exe -B exact.py b63/best.zip inputs/submission_28_63_24_j5_rank426.npz
```

On Linux the equivalent build uses these commands.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
g++ -std=c++20 -O3 -march=native -fno-strict-aliasing -shared -fPIC -o astra.so kernel.cpp
python -B -u build.py
python -B -u b63.py
```

The two rebuilds use distinct output directories. Both write a deterministic ZIP and a loader ledger. The primary release retains only the best ZIP. To reproduce a single B=63 circuit compatible with the original input order, use `python -B b63.py --raw --out raw --loader 7`. Omit `--loader 7` for all 15. Omit `--raw` for the reordered version. Only mix loaders whose selection, registers, incoming and outgoing words agree at every address. The two shapes cannot share loaders. The V3 sign chart also makes its transition tables different from the original V3 words.

## Exact checks and official scoring

The packet reader in `audit.py` is independent of all synthesis modules. It checks every forward and reverse pair, workspace bit and measurement phase coefficient. Its negative suite performs twenty mutations per loader, including deletions of actual data writes and phase corrections. `exact.py` proves the sign equivalence by integer congruences, including values at exact quarter turns, and checks that every vertex sees its rotations in its original order. Use assertions-enabled Python throughout.

Set `VQCC_ROOT` to the directory containing the official environment and verifier. From the extracted source directory use the supplied wrapper in WSL.

```bash
bash certify.sh --threads 2 release/best.zip logs/verify
bash certify.sh --threads 2 b63/best.zip logs/verify_b63
```

The wrapper uses the untouched verifier, all 64 repetitions, three distinct nonempty salts, two-core affinity, and a 2,540,000 KiB virtual memory limit. Its thread switch belongs to the wrapper. The verifier has no such option. The verifier's local module header describes a general XOR oracle. This submission targets the bidirectional reachable-state convention of discussion 753092 as specified in the brief, without claiming arbitrary-input behavior.

## Reproduce the comparisons

Create a `logs` directory if needed. Run `tables.py` to recover all fixed-J ranks. Run `partition.py` to search commuting whole-block and within-block permutations. Run `bench.py` for the original-order comparisons and within-window optimization. Run `diagnose.py` for word invariants and mixed ranks. Run `validate.py /path/to/data/official/verifiers` inside the official environment with the verification RAM allowance for all five chemistry checks. `recipe.json` contains small integer search settings for the final V3 build. `search.py` runs the lower-effort preliminary screen. The final build increases follower effort and reruns the kernel, with no stored product masks or circuit data.

The V3 loader uses a reversible sign chart and a swap of commuting edges 2 and 3. The B=63 loader uses only an allowed rotation order, with exactly the original integer values. All runs keep the supplied U, W and shift-related arrays unchanged. Historical attributions in the notices describe earlier research, some on other tables. No guarded data is used here.
