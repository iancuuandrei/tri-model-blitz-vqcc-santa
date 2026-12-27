# Neon Chem Involution Compiler #59 (Apache-2.0 Clean-Room)

Clean-room Apache-2.0 zero-word-control reversible QROM / angle-loader compiler for
**FeMoCo76o113e `(R=11, B=127, C=37)`**, `A = 1,473` legal addresses, `brot = 7` bits per angle,
exploiting the `cos(theta) >= 0` gauge (`bit 6 == bit 5` on all 75 angles -> `450` active bits)
inside strict `<= 128`-qubit Kickmix v2 `.kmb` circuits with **ZERO word controls (`word_controls == 0`)**
and **ZERO `Z_POW` gates (`0`)**.

## Architecture (`J = 5`, `M = 8`, `K = 15` Loaders, `Q = 405`)

1. **Exact `cos(theta) >= 0` Free Bit-6 == Bit-5 Exploitation:**
   Synthesizes only the `6` independent bits per angle (`m = 30` active bits per 5-angle batch)
   and fans out bit 5 to both bit 5 and bit 6 via `0`-CCX `CNOT`s from a clean reusable scratch
   ancilla `tmp_q` (`HMR(tmp_q) + CZ` uncomputation, `word_controls == 0`).
2. **Optimal 575 Dead-Address Packing (`A = 1,473 = 184 * 8 + 1`):**
   Splits the 11-bit address `a = 8*h + l` (`l in 0..7`, `h in 0..184`). All `575` don't-care
   addresses (`1473..2047`) pack cleanly into empty slices `h = 185..255` and `(h=184, l=1..7)`,
   reducing mixed-term high dimension from `256` to `H_mix = 183` and steering dimension to `H = 184`
   (`a = 1472` at `(h=184, l=0)` has zero mixed terms and is absorbed into the 185-bit pure-high solve).
3. **Deterministic Full-Space FWHT Beam Search (`solve_pairs_beam_l7`):**
   Finds a `W = 96`-write paired-plane bilinear decomposition (`d_target = 18`, only `+1` above the
   `95`-write information-theoretic floor of a random `(183, 7, 30)` GF(2) tensor) in ~1-3 seconds.
4. **Cascaded Degree-2/4/8 Anchor Tower + Blocked-8x8 AVX-512 Steering (`steer_192_mt`):**
   Pre-builds cascaded base-quadratic anchors (maximizing full 185-bit quadratic span for 0-CCX
   terminal erasure), runs randomized greedy-suffix pair ordering (`order_greedy_suf_192`), and
   streams all `W = 96` writes directly inside `128` qubits (`cap_emit = 86`, `lo = 4`, zero low rebuilds).
5. **Independent Verification & Zero-Word-Control Enforcement (`kmb59.py`):**
   Every generated `.kmb` passes exhaustive bit-sliced symbolic simulation across all `1,473` legal
   addresses (FWD, REV, arbitrary-input Strict XOR, exact phase cancellation on every `HMR` bit,
   clean workspace, preserved address, `word_controls == 0`, `z_pow == 0`) plus 20 adversarial
   mutations per loader (`300 / 300` rejected).

## Clean Build & Reproduction

### 1. Build C++ AVX-512 Engine (`involution59.dll` on Windows / `involution59.so` on Linux)

Windows (MinGW `g++ 13+`):
```powershell
g++ -O3 -march=native -pthread -shared -static -static-libgcc -static-libstdc++ involution59.cpp -o involution59.dll
```

Linux / WSL (`g++`):
```bash
g++ -O3 -march=native -pthread -shared -fPIC involution59.cpp -o involution59.so
```

### 2. Compile Full 15-Loader Release from `submission.npz`

```powershell
python -u build_release59.py <path-to-submission.npz> <output-release-dir>
```

Outputs byte-deterministic `angle_k_0.kmb .. angle_k_14.kmb`, `submission.npz`, `manifest.json`, and `best.zip`.

### 3. Official Google Verifier Certification (WSL, 3 Independent Salts, <= 2 Threads, <= 3 GiB RAM)

```bash
bash run_wsl_certify59.sh <release-dir> <verify-logs-dir>
```
