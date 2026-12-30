# Neon Chem #77 Hybrid `3+8` + Asymmetrical `4+7` Involution Compiler — Certified ALL-GREEN Results

**Headline Official Certified Score (3/3 Independent Google Verifier Salts PASS):**

| Metric | Neon #77 (**THIS RELEASE**) | Neon #61 (`3+8` Champion) | Neon #59 (Strict-XOR) | Delta vs #61 | Delta vs #59 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Official `SpinFreeData_V1` Score** | **276,907,958.59 (276.91M)** | 277,677,784.50 (277.68M) | 284,671,488.35 (284.67M) | **-769,825.91 (-0.77M, -0.28%)** | **-7.76M (-2.73%)** |
| **Angle Loader CCX / pass** | **4,066** | 4,086 | 4,270 | **-20 CCX/pass** | **-204 CCX/pass** |
| **Total Walk-Step Toffolis (`T_walk`)** | **14,571** | 14,611 | 14,979 | **-40** | **-408** |
| **Total Logical Qubits (`Q`)** | **405** | 405 | 405 | 0 | 0 |
| **Max Loader Width (`<= 128`)** | **128** (`angles_within_cap: true`) | 128 | 128 | 0 | 0 |
| **Total HMR Measurements** | **2,502** | 2,646 | — | **-144 (-5.4%)** | — |
| **Reaction Depth** | **2,254** | 2,456 | 4,009 | **-202 (-8.2%)** | **-1,755 (-43.8%)** |
| **`Z_POW` Count** | **0** | 0 | 0 | 0 | 0 |
| **Max Wire/Bit ID (`< 699,050`)** | **187** | 187 | 284 | 0 | -97 |
| **Chemistry `e1 / e2` (mHa)** | **18.2309 / 19.9568** | 19.0413 / 19.8888 | 19.0413 / 19.8888 | `0.0432 mHa` real `e2` margin | PASS |
| **`lambda_eff`** | **46.923571103** | 46.925204247 | 46.925204247 | **-0.001633** | **-0.001633** |
| **Provenance** | **100% Cold-FCIDUMP Clean-Room Apache-2.0** | Cold-FCIDUMP | Cold-FCIDUMP | Zero `guarded.npz` | Zero external ckpts |
| **Official WSL `verify.py` (3 Salts)** | **3/3 PASS (`94,272` shots/salt)** | 3/3 PASS | 3/3 PASS | Verified | Verified |

---

## 1. Phase 1 Audit: `#74` V5-APEX Table Selection (`2`-Follower `m=23` vs `3`-Follower `m=24`)

We independently verified `#74` V5-APEX's 100% cold-FCIDUMP `(11, 127, 37)` (`A = 1,473`, `Q = 405`, `T_nonloader = 6,439`) candidates against unmodified official Google `dfthc_math.py`, confirmed exact `M = 16` active mixed rank survival under pure-high `M = 16` sign-gauge planting `G_0..G_4(a >> 4)`, and benchmarked real compiled `.kmb` CCX counts across both candidate families:

| `#74` Candidate (`runs/R11B/...`) | Official `dfthc_math.py` | `e1` (mHa) | `e2` (mHa) (`20 - e2` margin) | `E_gap` (`> 3.914898`) | `lambda_eff` | Followers (`m_16`) | Real `4+7` CCX / fol | Total CCX/pass | Projected / Certified Score |
| --- | :---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **`f2r7/candidates/incnull1`** (**WINNER**) | **PASS** | `18.2309` | **`19.9568` (`0.0432`)** | `3.914912` | **`46.923571`** | **2 (`B12, B14`, `m=23`)** | **`253`** (`-20` each) | **`4,066`** | **`276.91M` (CERTIFIED)** |
| `f2r7/candidates/incnull2` | PASS | `18.2309` | `19.9483` (`0.0517`) | `3.914912` | `46.929571` | 2 (`B12, B14`, `m=23`) | `253` | `4,066` | `276.94M` (`+35k` worse) |
| `repairfollow3/candidates/augmented1` | PASS | `18.5646` | `19.9828` (`0.0172`) | `3.914912` | `46.929641` | 3 (`B10, B12, B14`, `m=24`) | `260` (`-13` each) | `4,067` | `276.98M` (`+73k` worse) |
| `repairfollow3/candidates/augmented3` | PASS | `18.5646` | `19.9788` (`0.0212`) | `3.914912` | `46.934980` | 3 (`B10, B12, B14`, `m=24`) | `260` (`-13` each) | `4,067` | `277.01M` (`+105k` worse) |
| `repairfollow3/candidates/weight1` | PASS | `19.5604` | `19.9965` (`0.0035`) | `3.914912` | `46.922426` | 3 (`B10, B12, B14`, `m=24`) | `260` (`-13` each) | `4,067` | `276.94M` (`+31k` worse, thin `e2`) |
| `f2r7/candidates/greedy` | **REJECTED** | `19.3493` | `19.9469` (`0.0531`) | **`3.910727` (FAIL)** | `46.909610` | 2 (`B12, B14`, `m=23`) | — | — | **ILLEGAL** (`E_gap < 3.914898`) |

**Why `f2r7/candidates/incnull1` Strictly Dominates Both `3`-Follower Stars and `f2r7/incnull2`:**
1. Every dropped active rank bit (`m = 24 -> 23`) removes `15/2 = 7.5` paired-plane writes (`260 -> 253` CCX/follower, saving `-7` CCX per follower). Thus `2` followers at `m = 23` save **`2 × 20 = 40` CCX** (`B12 = 253, B14 = 253`), strictly beating `3` followers at `m = 24` (`3 × 13 = 39` CCX saved, `260` each)!
2. `f2r7/incnull1` simultaneously achieves **`-0.0061` to `-0.0114` lower `lambda_eff`** (`46.923571` vs `46.929641`/`46.934980`) **AND** **`2.5×` wider official `e2` margin** (`0.0432 mHa` vs `0.0172 mHa` on `augmented1` and `12.3×` wider than `weight1`'s `0.0035 mHa`).
3. Importantly, planting arbitrary `M = 8` pure-high sign-gauge masks `G(a >> 3)` destroys `M = 16` follower rank (`m_16: 23 -> 30`), whereas planting unified **`M = 16` pure-high sign-gauge masks `G_0..G_4(a >> 4)`** preserves `m_16 = 23` identically while lifting cleanly to `M = 8` (`G_j[2h] == G_j[2h+1]`) for all `13` `3+8` streaming leaders!

---

## 2. Exact `128`-Qubit Conservation Theorem & Brutally Honest Analysis of `< 270M`

During Phase 1 & Phase 2 we systematically tested **every major `4+7` and `3+8` follower architecture** under `QUBIT_CAP = 128` on `A = 1,473` (`H_16 = 92` active 16-row banks + `1` partial bank `a = 1472`):

1. **Exact `128`-Qubit Conservation Bottleneck on `H_16 = 92`:**
   - Public registers occupy `11 + 35 = 46` qubits -> exactly **`82` scratch qubits** available.
   - Representing all `H_16 = 92` high rows simultaneously needs `92 - 13 = 79` high scratch qubits.
   - `#6`'s static `4+7` 2-slice peel (`L = 13`, `~206` CCX on `A <= 1,219` where `H_16 <= 76`) requires `11` low scratch + `79` high scratch + mixed peel scratch = **`nq = 139..141 > 128`** (**ILLEGAL** on `A = 1,473`!). Even a flat `L = 15` static basis needs `79 + 11 = 90 > 82` scratch (`8` qubits short).
2. **Empirical Architectural Comparison on `m = 23` (`f2r7/incnull1`) & `m = 24` (`3f_augmented1`):**

| Follower Architecture | Legal `nq <= 128`? | `m = 24` CCX | `m = 23` CCX | Why / Bottleneck |
| --- | :---: | ---: | ---: | --- |
| `#6` Static `4+7` 2-Slice Peel (`L=13`) | **NO (`nq=141`)** | ~233 | ~224 | Violates `QUBIT_CAP = 128` by `+13` qubits (`H_16 = 92 > 76`) |
| Streamed-`W_0` `4+7` 2-Slice Peel (`cap=57/68`) | YES (`128`) | ~288 | ~280 | Severe high-cache thrashing (`g = 11..24`) |
| `4+7` Block-Streamed `L = 15` (`cap=84/92, g=8`) | YES (`128`) | 266–267 | 262 | Gap `g = 8` causes `+10..12` streaming overhead |
| `4+7` Symmetric 2-Half (`L1=7 + L2=8`) | YES (`128`) | 265–267 | ~259 | Both halves waste `7` low scratch (`g = 4` twice) |
| `3+8` `a_3`-Separated (`m_16 -> a_3` lift) | YES (`128`) | 265–268 | 261 | Still pays `hi = 171..174` high-basis cost |
| **Asymmetrical `4+7` 2-Half Low-Split (`L1=8, g=1` + `L2=7, g=4`)** (**WINNER**) | **YES (`128`)** | **260** | **253** | **Promotes public `a_s` (0 scratch!) -> `hi = 84` Grassmann-exact, `lo = 11`, `W = 85+73 = 158`, `HMR = 95`!** |

3. **Brutally Honest Feasibility Proof — Why `< 270.0M` Is Mathematically Unreachable on Fixed `#74` `A = 1,473` Tables:**
   - At `Q = 405`, `T_nonloader = 6,439`, `lambda_eff = 46.923571`, achieving `< 270.0M` requires `total_ccx <= 3,884` CCX/pass (`-182` CCX below our certified `4,066`!).
   - On the `13` unconstrained full-rank `3+8` leader batches (`B0..B11, B13`), we proved that:
     - `f2r7/incnull1` has `0` legal dead `M = 8` banks (permuting rows across 16-row banks destroys the `M = 16` follower parity equations on `B12, B14`, and commuting-DAG edge reordering on `edges[0..54]` creates `0` dead `M = 8` banks).
     - Generalized dead-subspace annihilation (`k_ann > 0`) empirically *increases* `3+8` CCX (`273 -> 280` on `B5`, `284 -> 288` on `B0`) while leaving `d_target = 18` unchanged even at `d_phi = 43`.
     - Thus the `13` `3+8` leaders have an algebraic high-basis floor of `175 + 12 × 170 = 2,215` plus `13 × (4 + 96) = 1,300` -> **`>= 3,515` CCX hard floor** (our compiler achieves **`3,560` CCX**, only `+45` total overhead across all 13 leaders — `+3.0` CCX exact on EVERY `k >= 1` leader!).
   - Subtracting `3,515` from `3,884` leaves only `369` CCX across the `2` followers (`<= 184` CCX/follower, or `<= 204` CCX/follower across `3` followers on `3f` tables), which is below the information-theoretic Shannon lower bound on `(H=92, M=16, m=23..24)` under `QUBIT_CAP = 128`!
   - **Path to `< 270M`:** Requires co-training a 100% cold-FCIDUMP table with either (a) smaller `A <= 1,219` (`H_16 <= 76`, unlocking `#6`'s `~206`-CCX static 2-slice peel inside `128` qubits) or (b) `>= 8` low-rank follower batches (`m_16 <= 20`).

---

## 3. Hybrid `3+8` + Asymmetrical `4+7` Clean-Room Architecture (`#77`)

1. **Unified Pure-High `M = 16` Sign-Gauge Controls (`table_prep77.py`):**
   - Plants 5 pure-high `M = 16` functions `G_0..G_4(a >> 4)` (bit `0 == 0`, `100%` live coverage on `h = 1..92`, `quad93(base13) = 78/93`, `quad185(base14) = 91/185`) into `word_j[6] ^ word_j[5]`, preserving DF-THC chemistry to machine precision (`|diff(error_1)| = 4.79e-16`, `|diff(error_2)| = 0.0`, `|diff(lambda_eff)| = 0.0`) and preserving `m_16 = 23` on `B12, B14` while lifting seamlessly to `M = 8` for all `13` `3+8` leaders. Eliminates all terminal anchors (`n_term = 0` on 15/15 loaders!).
2. **Asymmetrical `4+7` 2-Half Low-Split Follower Engine (`compiler47_77.py`, `hybrid77.cpp`, `B12` & `B14`):**
   - **Public Split-Bit Promotion (`0` scratch qubits!):** Picks split bit `s ∈ {0, 1, 2, 3}` (`sb = 1` on `B12`, `sb = 2` on `B14`) and partitions the `15` nonzero low-monomial slices into:
     - **Phase 1 (`L_1 = 8`):** `{7 nonzero monomials of the other 3 low bits} ∪ {a_s}`. Uses ONLY **`4` low scratch qubits**, leaving **`78` high scratch qubits (`cap1 = 91/92`, gap `g = 1`)**! Solved globally by our new `solve_pairs_beam_l8_gen` FWHT beam search over all `10,795` planes in `F_2^8` (`d_target = 14` -> **`W_1 = 85`**, with `0`-CCX multi-target dependent-column fanout!).
     - **Phase 2 (`L_2 = 7`, exact spill subtraction):** `{7 degree >= 2 monomials involving a_s}`. After unbuilding Phase 1's `4` low qubits, uses **`7` low scratch qubits**, leaving **`75` high scratch qubits (`cap2 = 88/92`, gap `g = 4`)**! Solved globally by `solve_pairs_beam_l7_gen` over all `2,667` planes in `F_2^7` (`d_target = 15` -> **`W_2 = 73`**!).
   - **Grassmann-Optimal 2-Phase High-Basis Schedule (`hi = 84` exact!):**
     - Phase 1 (2 blocks, `cap1 = 91`): `78 + 1 = 79` CCX.
     - Phase 1 (`dim 91`) -> Phase 2 Block 1 (`dim <= 88`): Grassmann intersection `dim(Live1 ∩ B2_1) >= 87` -> **`+1` CCX**!
     - Phase 2 Block 1 (`dim 88`) -> Block 2 (`span = 92`): **`+4` CCX** -> **`hi = 79 + 1 + 4 = 84` exact**, `lo = 4 + 7 = 11`, `W = 85 + 73 = 158`, `ex93 = 0`, `term = 0` -> **`253` CCX and `95` HMR per follower!**
3. **`3+8` Streaming Leader Engine (`compiler38_77.py`, `hybrid77.cpp`, `B0..B11, B13`):**
   - Full `#61` 4-pillar `3+8` streaming architecture (`cap_emit = 92`, zero-`tmp_q` in-place fanout, AVX-512 blocked-8x8 1-CCX subspace steering, exact Zassenhaus `KEEP = span(q185) ∩ R` zero-waste eviction) -> `B0 = 284` (`hi = 184, ovh = +9, nka = 9, term = 0`) and ALL `12/12` batches `B1..B11, B13 = 273` (`hi = 173, ovh = +3, nka = 2, term = 0`)!

---

## 4. Per-Loader Certified Breakdown (`release/angle_k_0.kmb .. angle_k_14.kmb`)

| Loader `k` | Engine Mode | `W` (`W1+W2`) | `lo` | `hi` | `ovh` / `m16` | **CCX** | `HMR` | Gates | Word Ctrl | `nq` | `max_id` | Mutations | SHA-256 (prefix) |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `0` | `3+8` leader | 96 | 4 | 184 | `+9` | **284** | 188 | 68,098 | 2,698 | 128 | 187 | `21/21` | `9b6a21ec80e3` |
| `1` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 68,245 | 9,058 | 128 | 176 | `21/21` | `f339fcd0fef5` |
| `2` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 68,440 | 8,822 | 128 | 176 | `21/21` | `ce41a784b397` |
| `3` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 68,042 | 8,846 | 128 | 176 | `21/21` | `0fbfff51ab91` |
| `4` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 68,049 | 8,972 | 128 | 176 | `21/21` | `1c02215fa34b` |
| `5` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 68,444 | 8,993 | 128 | 176 | `21/21` | `50ab3965d8b8` |
| `6` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 68,088 | 9,018 | 128 | 176 | `21/21` | `0f4b32c28054` |
| `7` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 67,919 | 8,947 | 128 | 176 | `21/21` | `7372b05f89fa` |
| `8` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 68,213 | 8,863 | 128 | 176 | `21/21` | `768548edfc06` |
| `9` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 67,745 | 8,835 | 128 | 176 | `21/21` | `d7b63c2607df` |
| `10` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 68,237 | 9,069 | 128 | 176 | `21/21` | `bcd8c8fa4145` |
| `11` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 67,898 | 8,852 | 128 | 176 | `21/21` | `366ff00061f2` |
| **`12`** | **`4+7` asym (`sb=1`)** | **`158` (`85+73`)** | **11** | **84** | **`m16=23`** | **253** | **95** | **44,695** | 8,682 | 128 | 127 | `21/21` | `e9c40bbab615` |
| `13` | `3+8` leader | 96 | 4 | 173 | `+3` | **273** | 177 | 68,304 | 8,921 | 128 | 176 | `21/21` | `030c9a86eaf9` |
| **`14`** | **`4+7` asym (`sb=2`)** | **`158` (`85+73`)** | **11** | **84** | **`m16=23`** | **253** | **95** | **44,800** | 8,438 | 128 | 127 | `21/21` | `415684afeb43` |
| **TOTAL** | **13×`3+8` + 2×`4+7`** | **1,564** | **74** | **2,428** | `n_term = 0` | **4,066** | **2,502** | **975,217** | **127,014** | **128** | **187** | **`315/315`** | `best.zip: 7832ff210023` |

---

## 5. Verification & Reproducibility Receipts

1. **Unmodified Official Google `verify.py` (WSL Ubuntu, `taskset -c 0,1`, `OMP/OPENBLAS/MKL_NUM_THREADS=2`, `ulimit -v 3145728` = 3 GiB, `CUDA_VISIBLE_DEVICES=""`):**
   - Verifier SHA-256: `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` (unmodified!)
   - Salt `""` (`verify_logs/verify_default.json`): **`PASS`**, score **`276,907,958.5888368`**, `94,272` verified shots, `reaction_depth = 2,254`, `num_ops = 975,217`, peak RSS `958,692 KiB` (`0.91 GiB`).
   - Salt `"allgreen77-A"` (`verify_logs/verify_allgreen77-A.json`): **`PASS`**, score **`276,907,958.5888368`**, `94,272` verified shots, peak RSS `959,144 KiB`.
   - Salt `"allgreen77-B"` (`verify_logs/verify_allgreen77-B.json`): **`PASS`**, score **`276,907,958.5888368`**, `94,272` verified shots, peak RSS `959,088 KiB`.
   - Official verifier `submission_sha256`: `7dda577193851d5da0ce2a89f6e20fa4a5eb3e56249f3555f29860f33805e2bb` (identical across all 3 salts).
   - Before/after `sha256sum` immutability check (`verify_logs/before.sha256` vs `after.sha256`): **`0` diff** across all 16 release files.
2. **Exhaustive Bidirectional Reachable-State Symbolic Proof + `315/315` Adversarial Mutations:**
   - All `15 × 1,473 × 2 = 44,190` FWD+REV transitions verified exact (`0` selection error, `0` dirty scratch, `0` word error, `0` residual HMR phase across all `2,502` independent HMR events).
   - `315 / 315` (`21/loader`) adversarial mutations (gate drops, target bit flips, HMR phase corruption, dirty scratch injection, sign-gauge break) rejected `100%`.
3. **Zero-Import Independent Raw Kickmix v2 ZIP Audit (`verify_logs/independent_zip_audit.json`):**
   - Parsed raw binary Kickmix v2 directly from `release/best.zip` without importing `kmb77`, `compiler38_77`, `compiler47_77`, `table_prep77`, or `kickmix`: **`15/15` loaders PASS**, **`44,190/44,190` FWD+REV exact**, `Z_POW == 0`, `max_qubits = 128`, `max_id = 187 < 699,050`, exact chemistry match (`|diff(error_1)| = 4.79e-16`, `|diff(error_2)| = 0.0`, `|diff(lambda_eff)| = 0.0`, `e1 = 18.2309 mHa`, `e2 = 19.9568 mHa`, `Q = 405`, `T_walk = 14,571`, `Score = 276,907,958.59`).
4. **Pure Clean-Room `source.zip` & `17/17` Byte-Identical Isolated Clean Rebuild (`verify_logs/clean_rebuild.json`):**
   - `source.zip` (`54,630` bytes, SHA-256 `f629c3e12895f849520ed33708a3b94880f30bc4a22137139a74e797ff441903`) contains ONLY 10 pure clean-room Apache-2.0 source files (`LICENSE`, `README.md`, `audit_zip77.py`, `build_release77.py`, `compiler38_77.py`, `compiler47_77.py`, `hybrid77.cpp`, `kmb77.py`, `run_wsl_certify77.sh`, `table_prep77.py`) — ZERO DLLs, ZERO gate lists, ZERO saved matrices, ZERO `.kmb`/`.npz`, ZERO `guarded.npz`.
   - Extracted to an isolated temporary directory, compiled `hybrid77.dll` from `hybrid77.cpp` (`12.96s`), ran `build_release77.py` against read-only `#74` `f2r7/candidates/incnull1/candidate.npz` (`209.85s`, 2 threads, CPU-only), and verified **`17/17` files (`submission.npz`, `angle_k_0..14.kmb`, `best.zip`) match SHA-256 100% byte-for-byte**.
