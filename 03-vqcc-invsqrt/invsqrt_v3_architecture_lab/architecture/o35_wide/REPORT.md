# `o35_wide`: Complete `m = 7` Inverse Square Root Circuit on `Q = 35` Qubits

## 1. Executive Summary

We built, optimized, emitted, and **full-domain verified** a complete, closed **`m = 7` (7-bit divisor) inverse square root circuit on `Q = 35` qubits** inside `architecture/o35_wide/`, preserving the exact 33 arbitrary phase observables and exact phase margin (`38,669,880`, phase charge `238.884443 T`) of the `Q = 36` `council58/skip` baseline.

| Metric | `council58/skip` (`Q = 36`, `m = 7`) | **`invsqrt_wide35` (`Q = 35`, `m = 7`)** | Delta |
|---|---:|---:|---:|
| Peak qubits `Q` | `36` | **`35`** | **`-1`** |
| Expected arithmetic Toffolis | `1,421.0000 T` | **`1,538.3125 T`** | `+117.3125 T` |
| Static non-Clifford gates (`CCX+CSWAP+CCZ`) | `1,546` (approx) | **`1,713`** (`1404.625 CCX + 83.0 CSWAP + 50.6875 CCZ` exp) | — |
| Phase charge (`33` arb rot + `1` direct `T`) | `238.884443 T` | **`238.884443 T`** | `0.000000 T` |
| Total effective Toffoli cost | `1,659.884443 T` | **`1,777.196943 T`** | `+117.3125 T` |
| **Expected Score (`Q × Total T`)** | **`59,755.84`** | **`62,201.89`** | **`+2,446.05`** |
| KMX / KMB operations & size | `36` qubits | **`23,154` ops, `210,651` bytes (`v2` KMB)** | — |
| Full-domain QHDL `BitSim` (`3,133,452` inputs) | PASS | **PASS (`0` mask/phase/input/scratch errors)** | Exact |
| Full-domain `branches.proof_batch` (`3.13M × 8`) | PASS | **PASS (`residual_signs = 0` on all 8/8 scenarios)** | Exact |

**Honest conclusion on the `< 58,000` target:**
At `Q = 35` with `m = 7`'s `238.884443 T` phase charge, beating `58,000` requires arithmetic `<= 1,418.258 T` (`2.74 T` *below* the `Q = 36` `council58/skip` circuit with one fewer qubit), and even beating `council58/skip`'s `59,755.84` requires arithmetic `<= 1,468.425 T` (total Q35 width penalty `<= +47.43 T`). Despite pushing Stages 1–9 down to **`+18.06 T` post-pass** (raw `893.3125 T` vs Q36 raw `876.500 T`, including `-2.25 T` of new `DIV1` & `DIV2` cuts), the `m = 7` `MAIN + END` width squeeze incurs **`+99.25 T`** (`BM_HEAD +24.375 T`, `BM +23.875 T`, `BM_TAIL +0.000 T`, `END +51.000 T`) due to triple top-digit release (`z`, `w21`, `q17`) and 0–2 clean wire pressure in `END`. This establishes empirically and structurally that **`m = 6` on `Q = 35`** (where the 6-bit divisor frees 1 permanent wire across all of `MAIN + END` without releasing `w21` or `q17`) is the right architecture for breaking `< 58,000` at `Q = 35`.

---

## 2. Stage-by-Stage Breakdown vs `council58/skip` (`Q = 36`)

| Stage | Q36 `skip` Peak | Q35 `wide35` Peak | Q36 `skip` Raw | Q35 `wide35` Raw | Raw Delta | Key Q35 Technique / Overhead Source |
|---|---:|---:|---:|---:|---:|---|
| `NORM` | 36 | **35** | `94.750` | **`95.000`** | `+0.250` | U5 reverse norm (`43.0 T`, keeps `c.rare = q34` through `DIV1`) |
| `ROOT` | 36 | **34** | `70.000` | **`70.000`** | `+0.000` | `add_gidney_topccx` (no `cp` wire, peak 34 even with `c.rare` live) |
| `CENTRE` | 36 | **35** | `18.000` | **`18.000`** | `+0.000` | `add_gidney_topccx` (no `cp` wire) |
| `DIV1` | 36 | **35** | `321.500` | **`327.000`** | `+5.500` | Bundled `j=7,8` (`rm5` early free + `1-CCZ c2_8` `-1.0 T`; `j=7` `rm4` early free + deferred `cross4` in `j=6` `-0.5 T`) + 4-kept tail |
| `FOLD_K` | 36 | **35** | `9.000` | **`9.500`** | `+0.500` | `c.rare` 0-T fwd + early `drop(aux_i)` + `HMR+CCZ` on `e1` |
| `DIV2` | 36 | **35** | `244.000` | **`249.500`** | `+5.500` | `j=1` `undo_first` + `j=12` in-place `c1` on `u[-1]` + `and_erase(u[-1])` + `1-CCZ c2` (`-1.0 T`) + `keep_count=4` |
| `FIVE` | 36 | **35** | `84.250` | **`87.000`** | `+2.750` | `fwd_topzero` (`c0` as 2nd carry fwd, `+0 T` fwd, `+1.0 T` `y2` recompute in rev only) |
| `LIFT` | 36 | **35** | `26.750` | **`29.312`** | `+2.562` | `_roll6_two_clean_bclean` + early `HMR(c1)` + `HMR(c2)` CCZ (fixed `HMR` outside `PUSH/POP` for `branches.py`) |
| `RECOVER` | 36 | **31** | `8.000` | **`8.000`** | `+0.000` | `rebuild_q35` (`e` before `base` + `HMR(base)`) |
| **Subtotal Stages 1–9 (raw)** | **36** | **35** | **`876.250`** | **`893.312`** | **`+17.062`** | *(Post-pass: Q36 `874.25` vs Q35 `892.3125`, `+18.0625 T`)* |
| `BM_HEAD` | 36 | **35** | `102.250` | **`126.625`** | `+24.375` | 23-wire `reg[:23]` (no `z`): `-4.0 T` on `init`+adders fwd, `+5.375 T` `C=2` rev, `SPEC[16](4.5), SPEC[15](5.5), SPEC[14](6.0), SPEC[13](7.0), w22(6.5)` fwd+rev |
| `BM` | 36 | **35** | `237.250` | **`261.125`** | `+23.875` | `t=0..11` rev at `C=3` (`+0.0 T` via `w21` release!) + `w21` 2-clean restore (`22.0 T`) + `t=12` rev at `C=2` (`+1.875 T`) |
| `BM_TAIL` | 36 | **35** | `75.750` | **`75.750`** | **`+0.000`** | `C=3` rev (`w21` retired in `END`) — identical cost to Q36 |
| `END` | 36 | **35** | `131.500` | **`182.500`** | `+51.000` | See END sub-table below |
| **RAW TOTAL** | **36** | **35** | **`1,423.000`** | **`1,539.312`** | **`+116.312`** | |
| Post-passes (`simplify` + `affine_erase` + `clifford`) | — | — | `-2.000` | **`-1.000`** | `+1.000` | `1` affine rewrite certified across all `3,133,452` inputs |
| **FINAL AUDIT (`audit_cost.count`)** | **36** | **35** | **`1,421.000`** | **`1,538.3125`** | **`+117.3125`** | **Score `62,201.89` vs `59,755.84`** |

### `END` Sub-Stage Breakdown

| `END` Sub-Stage | Q36 `skip` | Q35 `wide35` | Delta | Breakdown |
|---|---:|---:|---:|---|
| `digits` (`recode`) | `7.00` | **`26.50`** | `+19.50` | `w22` (`9.5 T`, 1-clean+1-dirty) + `w23` (`14.0 T`, 0-clean+2-dirty) + `w24b` (`3.0 T`) + `w25` (`1.0 T` — note `w25` CCX + `w24b` = `4.0 T`, total `9.5+14.0+3.0=26.5`? Actual: `w22=9.5, w23=14.0, w24b=2.0` (`via` 2-AND), `w25=1.0` -> `26.5 T`) |
| `class` (`unscale_29`) | `9.50` | **`10.00`** | `+0.50` | 29-bit signals (no `q17`!): Rank-1 `Q1_29` (`M=125`) + **Rank-3 `Q2_29` (`4.0 T`, 1 clean wire, 0 CCZs)** + Rank-1 `p9_29` (`2.0 T`) |
| `rotations` (`router.route`) | `101.50` | **`101.50`** | **`+0.00`** | Unmodified `router.route` at `C=2`, identical 33 observables & `margin = 38,669,880` |
| `unclass` (`close(k9)`) | `0.00` | **`0.00`** | **`+0.00`** | Exact `k9` reuse, `0.00 T` |
| `undigits` (`restore`) | `13.50` | **`44.50`** | `+31.00` | `q17` (`22.0 T`, 2-clean) + `q18` (`9.5 T`, 1-clean+1-dirty) + `q19` (`10.0 T`, 0-clean+2-dirty) + early `HMR(w21)` + `q20` (`2.0 T`, 1-clean!) + `q21` (`1.0 T`) |
| **`END` Total** | **`131.50`** | **`182.50`** | **`+51.00`** | |

---

## 3. Key Technical Innovations Achieved

1. **Bundled `DIV1 j=7,8` + Deferred `cross4` in `j=6` (`-1.50 T` raw on `m=7`):**
   - Verified on all `256/256` `(s1..s8)` states and real `Tape` simulation:
     - `rm5_post7 = s4 ^ s5 ^ s6 ^ s5*s6 ^ s5*s7 ^ s6*s7` (`0 T` HMR+CZ; frees `rm5` early in `j=8` while paying `d7[1]`, raising `C=4` for `L=9` -> `12.50 T`).
     - `c2_8` erased via exact 1-CCZ `(s3^s5)*(s6^s8)*(s4^s7^rm4)` + 19 quadratic/linear terms (`0.50 T`).
     - `j=7` frees `rm4` early before `game_add(L=8)` (`C=6 -> 10.00 T`, `-0.50 T`) and defers `c4_7` (`cross4`) to `j=6` via exact 1-CCZ `(s3^s4)*(s2^s7)*(s5^s6^c1_6^c2_6)` + 16 quadratic/linear terms (`0.50 T`).
2. **`DIV2 j=12` In-Place `c1` + `and_erase(u[-1])` + `1-CCZ c2` (`-1.00 T` raw on `m=7`):**
   - Reconstructs `c1 = 1 ^ (~v0 & s12)` in-place on `u[-1]` (`0 T`), computes `c2` (`1 T`), permanently frees `u[-1]` (`0 T`, giving `C=5` for `L=5` -> `6.00 T`, 0 ghosts), and erases `c2` via exact cubic 1-CCZ (`0.50 T`).
3. **29-Bit `unscale_29` Without `q17` (`+0.50 T` vs Q36):**
   - Dual `(U,V)->La` found `M = 125` `Q1_29` (`63` pos + `62` neg), solved exact Rank-3 `Q2_29` (`4.0 T`, 1 clean wire, 0 CCZs) via fixed-`(A0, A1, A2)` 120-column GF(2) elimination, and `p9_29` (`2.0 T`) — preserving unmodified `router.route` and `settle_seven`.
4. **`target`-is-`|0>` 22.0-T 2-Clean-Wire `w21` / `q17` Emitter (`-4.00 T` total):**
   - Exploits the initially-`|0>` target wire as a 3rd clean temporary to accumulate `Q00 = (~v4)&O000 ^ v4&O001` onto `w1` (`7.0 T`), then applies `target = (~v6 & ~v5) & w1` (`2.0 T`) + `HMR(w1)` (`2.0 T`), dropping `Q00` from `13.0 -> 11.0 T` on both `w21` and `q17`.
5. **Low-Ancilla Dirty-Borrow Circuits for `END` & `BM_HEAD`:**
   - `emit_w22_1clean_1dirty` (`9.50 T`), `restore18_1clean_1dirty` (`9.50 T`, `and_erase` clearing `m0`), `emit_q19_0clean_2dirty` (`10.00 T`, pre-cancelling `d1_0 & g0` to reuse the `g0` toggle `-2.0 T`), early `w21` retirement before `q20` (`-1.0 T`), and exact `SPEC[16]` (`4.5 T` S1), `SPEC[15]` (`5.5 T` true-cares S1), `SPEC[14]` (`6.0 T` dirty), `SPEC[13]` (`7.0 T` dirty).
6. **`branches.py`-Clean `LIFT` Fixes:**
   - Moved `HMR(w_c2)` outside `push_cond(g3)` in `reverse_lift_q35` and `HMR(free[1])` outside `push_cond(g5)` in `_roll6_two_clean_bclean` (both `0.00 T` overhead), enabling 100% full-domain symbolic HMR sign proof.

---

## 4. Verification Summary & Artifacts

All verification runs executed single-threaded (`OPENBLAS/MKL/OMP/NUMEXPR_NUM_THREADS=1`) with zero errors:

| Check | Scope | Result |
|---|---|---|
| Independent `audit_cost.count` | `invsqrt_wide35.kmx` (`23,154` ops) | **`1,538.3125 T`** expected (`1,713` static, `1,237` HMRs, `33` arb rot + `1` direct `T`) |
| Binary KMB header & round-trip | `invsqrt_wide35.kmb` (`210,651` bytes) | **PASS** (`v2`, `nqubits=35`, `nbits=1237`, `nregs=1`, exact match to `binary.encode(kmx)`) |
| Multi-seed `K.Sim` | `5` seeds × `24,951` stratified + edge inputs (`124,755` runs) | **PASS** (`q_err=0`, `scr_err=0`, `ph_err=0`) |
| Independent QHDL `BitSim` | **ALL `3,133,452` / `3,133,452` legal inputs** | **PASS** (`nq=35`, `33/33` observables, `0` mask/phase errs, `margin=38,669,880`, `input_restored=True`, `scratch_clean=True`, `22.97s`) |
| Independent QHDL `branches.proof_batch` | **ALL `3,133,452` inputs × ALL `8/8` forced-overflow scenarios** | **PASS** (`residual_signs=0`, `input_restored=True`, `scratch_clean=True`, `largest_group=4`, `74.70s`) |

### Deliverables in `architecture/o35_wide/`
- `build_wide35.py` — reproducible generator emitting `invsqrt_wide35.kmx` and `invsqrt_wide35.kmb` (`~5s`).
- `wide35_blocks.py` — self-contained Q35 `m = 7` circuit blocks (Stages 1–13).
- `verify_wide35.py` — independent full-domain `BitSim`, `branches.proof_batch`, `K.Sim`, `audit_cost`, and KMB verifier (`~100s`).
- `invsqrt_wide35.kmx` (`SHA-256: 21f04a324d7726ac7dd0b539ceaf0991ca0656e18c61c202056ff3ee78ec4973`).
- `invsqrt_wide35.kmb` (`SHA-256: 49d7fb903dd179e7fce8a4ef67778ac329bb9604f48193f84abc2247f42c93ce`, `210,651` bytes).
- `results.json` — machine-readable stage table, audit counts, hashes, and full verification logs.
- `unscale_29.json`, `spec_and_stump.json`, `opt_round2.json` — synthesized classifier/spec tables consumed by `build_wide35.py`.

### Reproduction Commands
```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:NUMEXPR_NUM_THREADS="1"; $env:CUDA_VISIBLE_DEVICES=""
D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe -B architecture/o35_wide/build_wide35.py
D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe -B architecture/o35_wide/verify_wide35.py
```
