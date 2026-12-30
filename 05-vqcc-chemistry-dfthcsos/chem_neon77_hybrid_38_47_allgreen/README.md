# Neon Chem #77 Hybrid `3+8` + Asymmetrical `4+7` Involution Compiler (Apache-2.0 Clean-Room)

Clean-room Apache-2.0 hybrid `discussion/753092` Reachable-State Word-Controlled Involution compiler for the Google Quantum AI FeMoCo76o113e DF-THC QROM loader challenge (`QUBIT_CAP = 128`, `Z_POW == 0`, `max_id < 699,050`, 100% cold-FCIDUMP provenance, zero `guarded.npz`).

## Architecture Overview
Compiled on 100% cold-FCIDUMP `#74` V5-APEX `(R=11, B=127, C=37)` (`f2r7/candidates/incnull1/candidate.npz`, `A = 1,473`, `brot = 7`, `J = 5`, `K = 15`, `Q = 405`, `T_nonloader = 6,439`, `e1 = 18.2309 mHa`, `e2 = 19.9568 mHa`, `lambda_eff = 46.923571103`):

1. **Unified Pure-High `M = 16` Sign-Gauge Invariant Controls (`G_0..G_4(a >> 4)`):** Plants 5 pure-high `M = 16` sign-gauge invariant functions into `(word_j[6] ^ word_j[5])` (`table_prep77.py`), leaving DF-THC chemistry invariant (`|diff| < 1e-13`) and preserving the `m_16 = 23` follower active rank on batches `12` and `14`, while lifting seamlessly to `M = 8` for the `13` streaming leaders (`B0..B11, B13`). Gives `13` permanent free high vectors over `H = 93` (`quad93(base13) = 78/93`) and `14` over `H = 185` (`quad185(base14) = 91/185`), eliminating all terminal anchors (`n_term = 0` on all 15/15 loaders).
2. **Asymmetrical `4+7` 2-Half Low-Split Follower Engine (`compiler47_77.py`, `B12` & `B14` -> `253` CCX each, `95` HMR each):**
   - Solves the exact `128`-qubit conservation bottleneck (`H_16 = 92` needs `90` scratch qubits vs `82` available) by promoting the public split bit `a_s` (`0` scratch qubits) into Phase 1 alongside the `4` scratch monomials of the remaining 3 low bits:
     - **Phase 1 (`L_1 = 8` slices):** `4` low scratch + `78` high scratch (`cap1 = 91/92`, gap `g = 1`) -> global `L = 8` FWHT beam solver (`solve_pairs_beam_l8_gen`, `10,795` planes in `F_2^8`, `d_target = 14` -> `W_1 = 85`).
     - **Phase 2 (`L_2 = 7` slices, exact spill subtraction):** `7` low scratch + `75` high scratch (`cap2 = 88/92`, gap `g = 4`) -> global `L = 7` FWHT beam solver (`solve_pairs_beam_l7_gen`, `2,667` planes in `F_2^7`, `d_target = 15` -> `W_2 = 73`).
   - **Grassmann-Optimal 2-Phase High-Basis Schedule (`hi = 84` exact):** `79` (Phase 1) `+ 1` (Grassmann intersection `dim(91 ∩ 88) >= 87`) `+ 4` (Phase 2 completion) `= 84` high CCX, `lo = 11`, `W = 85 + 73 = 158` -> **`253` CCX/follower** (`-20` CCX and `-77` HMR per follower vs `3+8`).
3. **`3+8` Streaming Leader Engine (`compiler38_77.py`, `B0..B11, B13`):** Deploys zero-`tmp_q` in-place fanout (`cap_emit = 92`), AVX-512 blocked-8x8 1-CCX subspace steering (`hybrid77.cpp`), and Zassenhaus `KEEP = span(q185) ∩ R` zero-waste eviction (`B0 = 284`, `B1..B11, B13 = 273` each -> `3,560` CCX across 13 leaders).
4. **Total Result:** **`4,066` CCX/pass** (`T_walk = 14,571`, `Q = 405`, `2,502` HMR) -> **`276,907,958.59` (`276.91M`)**, beating `#61` (`277.68M`, `4,086` CCX/pass) by **`-769,826` (`-0.77M`)**.

## Clean-Room Build & Verification

### 1. Build Native C++ Library
On Windows (MinGW-w64):
```powershell
g++ -O3 -march=native -shared -std=c++17 -pthread -static -static-libgcc -static-libstdc++ -o hybrid77.dll hybrid77.cpp
```
On Linux / WSL:
```bash
g++ -O3 -march=native -fPIC -shared -std=c++17 -pthread -o hybrid77.so hybrid77.cpp
```

### 2. Deterministically Compile & Verify All 15 Loaders (315/315 Adversarial Mutations)
```powershell
$env:CUDA_VISIBLE_DEVICES=""
python build_release77.py --input <path/to/f2r7_incnull1_candidate.npz> --out release --threads 2
```

### 3. Zero-Import Independent Raw Kickmix v2 ZIP Audit
```powershell
python audit_zip77.py release/best.zip <path/to/f2r7_incnull1_candidate.npz> verify_logs/independent_zip_audit.json
```

### 4. Official Google Quantum AI Verifier (WSL Ubuntu, 3 Independent Salts, <=2 Threads, <=3 GiB RAM)
```bash
bash run_wsl_certify77.sh /mnt/d/.../release /mnt/d/.../verify_logs
```

## License
Apache License, Version 2.0 (see `LICENSE`).
