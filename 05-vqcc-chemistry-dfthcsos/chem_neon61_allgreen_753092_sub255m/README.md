# Neon Chem 753092 Involution Compiler #61 (Apache-2.0 Clean-Room)

Clean-room Apache-2.0 `discussion/753092` Reachable-State Word-Controlled Involution compiler for the Google Quantum AI FeMoCo76o113e DF-THC QROM loader challenge (`QUBIT_CAP = 128`, `Z_POW == 0`, `max_id < 699,050`, zero external checkpoints or `guarded.npz`).

## Architecture Overview
Compiled on cold-FCIDUMP ALL-GREEN Target A `(R=11, B=127, C=37)` (`A = 1,473`, `brot = 7`, `J = 5`, `M = 8`, `K = 15`, `Q = 405`, `T_nonloader = 6,439`, `lambda_eff = 46.925204247`):

1. **5 Planted Pure-High Sign-Gauge Invariant Word Controls (`G_0..G_4(h)`):** Exploits the legal `discussion/753092` reachable-state involution `|a>|B_{k-1}(a)> <-> |a>|B_k(a)>` by planting 5 pure-high functions `G_0..G_4(h)` into `(word_j[6] ^ word_j[5])` (`0` on `{0} U Z_union`, `100%` live coverage outside `{0} U Z_union`, `quad185(base) = 91/185`), conjugated by `CX(word_j[5], word_j[6])` at entry/exit. Raises `|base|` from `9 -> 14` (`-5` high CCX/loader) and eliminates all `9` cascaded dummy anchors (`n_anc = 0`).
2. **Zero-`tmp_q` In-Place `CX`-Bracketed Word Fanout:** Eliminates the scratch fanout buffer qubit, raising `cap_emit` from `86 -> 92` (`2 * 92 = 184 == H_steer`) and cutting `HMR` measurements by `-34%`.
3. **Exact Commuting-DAG + Acyclic Bipartite Aligned Dead-Bank Subspace Contraction (`dead_bipartite61.py`):** Exploits Target A's `5,994` exact zero-norm dead angle cells (`5.43%`) via exact chemistry-preserving commuting-DAG `tree_edges` reordering (`max|du| == 0.0`) + block-preserving `(one_body, rho, b)` permutation + conflict-free acyclic bipartite dead-cell filling (`73` full dead banks across 15 batches, `|Z_union| = 13`), saving **`24` exact high CCX/pass** via subspace contraction `T_k^0 = {v : v[h] == 0 for h in {0} U Z_k}` (`|diff(error_2)| = 6.94e-18`).
4. **Subspace-Aware AVX-512 1-CCX Steering + Exact Zassenhaus `KEEP = span(q185) ∩ R` Zero-Waste Eviction (`involution61.cpp`, `compiler61.py`):** Shrinks quotient dimension by `-saving` inside `T_k^0` while preserving every live direction needed by remaining unemitted pairs and protecting `2` (or `9` on `k=0`) useful suffix-target anchors so `n_term = 0` across all 15 loaders.

## Clean-Room Build & Verification

### 1. Build Native C++ Library
On Windows (MinGW-w64):
```powershell
g++ -O3 -march=native -shared -pthread -static -o involution61.dll involution61.cpp
```
On Linux / WSL:
```bash
g++ -O3 -march=native -fPIC -shared -pthread -o involution61.so involution61.cpp
```

### 2. Deterministically Compile & Verify All 15 Loaders (315/315 Adversarial Mutations)
```powershell
$env:CUDA_VISIBLE_DEVICES=""
python build_release61.py --input <path/to/cold_fcidump_targetA_submission.npz> --out release --threads 8
```

### 3. Zero-Import Independent Raw Kickmix v2 ZIP Audit
```powershell
python audit_zip61.py release/best.zip <path/to/cold_fcidump_targetA_submission.npz> verify_logs/independent_zip_audit.json
```

### 4. Official Google Quantum AI Verifier (WSL Ubuntu, 3 Independent Salts, <=2 Threads, <=3 GiB RAM)
```bash
bash run_wsl_certify61.sh /mnt/d/.../release /mnt/d/.../verify_logs
```

## License
Apache License, Version 2.0 (see `LICENSE`).
