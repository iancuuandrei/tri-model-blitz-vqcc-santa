<!-- SPDX-License-Identifier: Apache-2.0 -->
# Grand Council #5 · Seat 1 (`#125`): `GL(11, 2)` Per-Batch Selection-Basis Rotations (`0` CCX) — Multi-Batch `L12`/`M16` Wall & Real-Table Compiler

## Explicit Verdict: **REVISE** (`KILL` for Chemistry Wall / `GO` for Real-Table Compiler)

1. **Question 1 (Chemistry Co-Design — Multi-Batch `L12`/`M16` Collision Wall): `KILL`.**
   - **Per-batch orthogonal `M_k ∈ GL(11, 2)` DOES NOT smash `#114`'s multi-batch `L12` or `L12+M16` collision wall — it makes deep locking (`k = 8, 12, 15`) dramatically *WORSE* (`+72 to +92 mHa` worse at `k = 15` on `15/95/29` and `+63 to +196 mHa` worse at `k = 15` on `24/63/24`).**
   - **No locked `L12` configuration at `k >= 2` passed the `20 mHa` chemistry gate** (`e1 < 20 mHa` and `e2 < 20 mHa`). At `k = 15`, `e2` remains `151.25–243.11 mHa` on `15/95/29` and `186.33–382.25 mHa` on `24/63/24` (`L12+M16` at `k = 15`: `711.54–932.77 mHa`).
   - **Why (Exact Algebraic Root Cause — The `Δ_k`-Coupling Theorem):** `L12(M_k)` constrains the *transition* `Δ_k = W_k ⊕ W_{k-1}`, not `W_k` directly. When all locked batches **share** one basis `M` (`Q_k = Q`), the constraints telescope (`⊕_Q W_k = ⊕_Q W_{k-1} = g(Q)`), **decoupling** all `W_k` into independent 4-row quads and keeping a single 25% high-curvature free coset simultaneously unconstrained across all `k` batches. When consecutive batches use **orthogonal** bases `M_k ≠ M_{k-1}` (`Q_k ⊥ Q_{k-1}`), the `W_k` decouple is destroyed (perturbing `W_k` alone requires a 16-row support in `ker(Q_k) ∩ ker(Q_{k+1})`, while moving `Δ_k` drags `W_k .. W_{14}` together), and the intersection of free cosets collapses exponentially as `(1/4)^k → 0`.
   - **Single global cross-bank `M_cross`** (`shield_q4567`, `H_eff = 96` on `15/95/29`; `shield_q3456`, `H_eff = 104` on `24/63/24`) preserves telescoping decoupling and achieves local improvements over unrotated `M = I` at intermediate depths on `24/63/24` (`k = 8`: `39.10` vs `41.37 mHa`; `k = 12`: `53.46` vs `57.13 mHa` and `-10.6 mHa` vs `#114`'s `64.02 mHa`; `k = 15`: `186.33` vs `221.38 mHa`, still `> 9×` above `20 mHa`) and on `15/95/29` `L12+M16` (`k = 8`: `99.80` vs `106.99 mHa`), but incurs a `+5 to +6 CCX` verified loader penalty (`197 → 202 CCX` at `m = 16`, `274 → 280 CCX` at `m = 30`) from `+2` high banks (`H_eff = 96` vs `94`).

2. **Question 2 (Immediate Real-Table Compiler Gain): `GO` — NEW VERIFIED WORLD RECORD ON UNCHANGED `#100` (`3,599 CCX/pass`)!**
   - **Unchanged `#100` (`11/127/37`, `A = 1,473`, `0.000 mHa` chemistry change):** Using `0`-CCX `L12`-preserving `GL(11, 2)` block-triangular rotations `l' = B_4 l ⊕ (a_0 · (h ⊕ 92), 0, 0, a_3 · (h ⊕ 92))` (`h' = h`, fixing `a = 1472`), exhaustive bit-packed GF(2) search found **`rank(Q) = 90` (`45` writes) AND `rank(P) = 88` (`dt = 8 → 44` writes!)** on **ALL THREE** L12 followers **`B10`, `B12`, and `B14`**, dropping every single one to **`176 CCX`** (`79 high + 8 low + 89 writes`, `Q = 128`, `0` errors)!
   - **Full 15-batch `#100` official 64-shot verification PASSED** via unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` (4 salts × 16 shots/address = 64 shots/address both directions, `Q = 405`, `0` word/phase/selection/scratch errors, `0` Z_POW, peak RSS `161.27 MB`):
     - **`3,599 CCX/pass`** (`[281, 270, 270, 270, 225, 225, 270, 225, 225, 270, 176, 270, 176, 270, 176]`), beating `#100` (`3,603`, **`-4 CCX`**) and `#121`/`#122` (`3,602`, **`-3 CCX`**) — breaking the 3,600 barrier!
     - Projected official score at `#100` `λ_eff = 46.94576866177339`: **`259,280,776.13`** (**`-152,104.29` pts vs `#100`**, **`-114,078.22` pts vs `#122`**).
   - **Unchanged `#106` `15_95_29_margin` (`A = 1,501`):** `0`-CCX `GL(11, 2)` 3+8 block-triangular shears (`H_8 = 188` exact) dropped verified CCX on all three tested high-cost dense loaders, beating BOTH `#122` AND matched 3-seed `M = I` controls: `B4: 299 → 295` (`-4` vs `#122`, `-2` net vs 3-seed `M=I`), `B5: 299 → 296` (`-3` vs `#122`, `-2` net), `B14: 297 → 293` (`-4` vs `#122`, `-4` net) — **`-11 CCX` vs `#122` (`-8 CCX` net)** on just 3 batches, all 64-shot officially verified!
   - **Unchanged `A = 1,219` (`#121 hybrid1219`):** No gain over `#121`'s already zero-`two_ands` tuned loaders (`B0: None`, `B1: 257` vs `256`, `B11: 258` vs `254`).
   - **45-batch `GL(11, 2)` mixed-rank scan (`1473`, `1501`, `1219` × 32 maps):** **`0 / 45` mixed-rank drops** — `GL(11, 2)` cannot collapse intrinsic rank-30 tables into rank-16/20 followers; its real compiler power lies in harvesting paired-plane nullity (`dt = 8`) and high-product steering cuts (`two_ands`).

---

## 1. Mathematical Clarifications: Block-Triangular vs Cross-Bank `GL(11, 2)`

For any invertible `M_k ∈ GL(11, 2)` and affine shift `c_k ∈ GF(2)^{11}`, Gaussian elimination synthesizes `π_k(a) = M_k a ⊕ c_k` using pure `CX` and `X` gates (`0` CCX, `0` extra qubits). Conjugating an involution `V_k` (`V_k² = I`) yields `U_k = C_k V_k C_k^{-1}`, which satisfies `U_k² = I` and `CCX(U_k) = CCX(V_k)` identically.

1. **Block-Triangular `h' = h, l' = B_k l ⊕ C_k h ⊕ c_k` (`H_eff = H16` exact):**
   - Preserves every 16-row bank `h` intact (`H_eff = 93` on `1473`, `94` on `1501`, `100` on `1588`, `77` on `1219`).
   - **Refinement of `#116`:** Although a bank-constant shift `l ↦ l ⊕ c_h` preserves `⊕_{l ∈ Q} f(l)` on any *fixed* 2D affine quad `Q`, `L12` only locks **3 of the 4 cosets** (`{0,1,8,9}, {2,3,10,11}, {4,5,12,13}`) and leaves `{6,7,14,15}` **free**. Thus `C_k h` *does* nontrivially select which coset is free per bank `h` (and `B_k ∈ GL(4, 2)` chooses among 35 2D subspaces), while keeping all 1-body rows trapped inside banks `h = 0..4`.
2. **Cross-Bank `GL(8, 2) × I_3` / `GL(7, 2) × I_4` (Small `H_eff` Overhead):**
   - Fixing top bits `q_8..q_{10}` (`A <= 1,536`) guarantees `H_eff <= 96` (`<= 80` on `A = 1,219`).
   - Our 1-body-shielded rotation **`shield_q4567`** (`l' = (q_4, q_6 ⊕ 1, q_7 ⊕ 1, q_5)`, `h' = (q_0..q_3, q_8..q_{10})`, `20` `CX`/`X` gates, `0` CCX) achieves **`H_eff = 96` (contiguous `0..95`)** on `A = 1,501`, places **64 / 76 one-body rows in the free coset `{6,7,14,15}`**, pairs the remaining 12 one-body rows 1-to-3 with two-body rows (**`0` multi-one-body quads** vs `15` in `M = I`), and frees **16 quads** via don't-care addresses `1501..1535` (`272` full quads vs `281` in `M = I`).
   - On `A = 1,588` (`24/63/24`), fixing `q_7..q_{10}` via **`shield_q3456`** (`l' = (q_3, q_5 ⊕ 1, q_6 ⊕ 1, q_4)`, `14` `CX`/`X` gates) keeps **`H_eff = 104` (contiguous `0..103`)** vs `H16 = 100`.
3. **Why Non-Shared `M_k` Hurts Multi-Batch `L12` (Verified Empirically Across All 61 Runs):**
   - To ensure a fair, non-strawman comparison against `#114`, non-shared regimes (`block_tri`, `ortho_2axis`, `ortho_2cross`, `perbatch_gl11`) used: (i) multi-batch sector-local row shuffling (`17,000` swaps minimizing total `Δ_k` quad mismatch), (ii) joint smooth `Δ_k`-parity relaxation with exact FP64 `M.npy` gradients coupling `W_k` and `W_{k-1}`, and (iii) exact zero-cascade bidirectional `Δ`-space min-plus XOR DP sweeps (`ortho_l12.dll::delta_quad_sweep`) that span the entire feasible manifold `ℳ(M_0..M_{14})` without `#116`'s sequential cascade failure.
   - Despite eliminating optimization cascade, non-shared `M_k` lost decisively at `k = 8, 12, 15` on both shapes because orthogonal transitions lock `W_0 .. W_{14}` into a coupled multi-batch lattice with zero globally-free high-curvature rows.

---

## 2. Track 1 Results: Orthogonal-Axis `GL(11, 2)` `L12` & `M16` vs `#114`

All entries are exact **`e1 / e2` in mHa** evaluated against FP64 `M.npy` (`mmap_mode='r'`) + exact Givens decoding (`brot = 7`). Every state passed exact algebraic `L12` (ANF masks `9, 11, 13 == 0` in rotated `M_k` coordinates on all occupied banks) and mixed-rank audit.

### 2A. `15/95/29_margin` (`A = 1,501`, baseline `19.879 / 19.256 mHa`) — `L12` (`m = 30`)

| `k` | `#114` Published (`M=I`, `H=94`) | `baseline_114` (`M=I`, `H=94`) | `block_tri` (`B_k l ⊕ C_k h`, `H=94`) | `shared_cross` (`shield_q4567`, `H=96`) | `ortho_2axis` (`q0..3`/`q4..7`, `H=94–96`) | `perbatch_gl11` (distinct `M_k`, `H=96`) |
|---:|---:|---:|---:|---:|---:|---:|
| **2** | `32.00 / 20.50` | `34.33 / 20.60` | `50.29 / 22.86` | **`32.20 / 20.61`** | `44.65 / 22.31` | `43.22 / 21.63` |
| **4** | `57.07 / 25.31` | `60.90 / 25.79` | `92.73 / 32.78` | `64.71 / 26.37` | `85.98 / 31.03` | **`60.58 / 25.01`** |
| **8** | `84.27 / 33.56` | **`82.30 / 32.63`** | `209.12 / 57.15` | `80.80 / 33.32` | `198.61 / 55.64` | `133.82 / 43.45` |
| **12** | `152.33 / 53.86` | **`126.68 / 51.42`** | `310.94 / 87.97` | `177.17 / 54.87` | `284.99 / 81.67` | `235.59 / 72.97` |
| **15** | `346.39 / 152.44` | **`342.48 / 151.25`** | `885.04 / 229.25` | `485.21 / 159.82` | `884.06 / 223.88` | `810.34 / 224.11` |

*(Additional `k = 15` controls on `15/95/29`: `ortho_2cross` alternating `shield_q4567`/`q1357` gave `912.37 / 243.11 mHa`; `shared_cross` with hard-frozen 1-body rows gave `980.90 / 255.16 mHa` because forcing 12 mixed quads to absorb root `W_0` parity purely on 2-body rows inflated `Y` and rotated `H_1` eigenvectors.)*

### 2B. `24/63/24` Calibrated 7-Bit Control (`b2joint_3.npz`, `A = 1,588`, baseline `19.908 / 22.663 mHa`) — `L12` (`m = 30`)

| `k` | `#114` Control (`M=I`, `H=100`) | `baseline_114` (`M=I`, `H=100`) | `block_tri` (`B_k l ⊕ C_k h`, `H=100`) | `shared_cross` (`shield_q3456`, `H=104`) | `ortho_2axis` (`q0..3`/`q3..6`, `H=100–104`) | `perbatch_gl11` (distinct `M_k`, `H=104`) |
|---:|---:|---:|---:|---:|---:|---:|
| **2** | **`26.87 / 23.88`** | `30.90 / 24.17` | `41.16 / 25.51` | `28.99 / 24.27` | `39.67 / 25.10` | `108.00 / 42.79` |
| **4** | **`44.26 / 26.75`** | `50.27 / 27.60` | `78.22 / 34.54` | `53.09 / 27.76` | `71.45 / 32.77` | `213.57 / 73.04` |
| **8** | **`83.99 / 36.87`** | `128.00 / 41.37` | `156.73 / 57.51` | `110.06 / 39.10` | `156.90 / 57.93` | `357.17 / 164.33` |
| **12** | `241.16 / 64.02` | `121.14 / 57.13` | `315.31 / 107.24` | **`113.09 / 53.46`** | `264.90 / 91.57` | `540.34 / 237.37` |
| **15** | **`303.42 / 171.18`** | `786.44 / 221.38` | `961.04 / 280.96` | `371.96 / 186.33` | `779.36 / 249.82` | `1044.63 / 382.25` |

### 2C. `15/95/29_margin` (`A = 1,501`) — `L12 + M16` Rank-16 Product Code (`m = 16`)

| `k` | `#114` Published (`M=I`, `H=94`) | `baseline_114` (`M=I`, `H=94`) | `shared_cross` (`shield_q4567`, `H=96`) | `ortho_2axis` (`q0..3`/`q4..7`, `H=94–96`) |
|---:|---:|---:|---:|---:|
| **2** | **`84.49 / 28.69`** | `103.90 / 31.72` | `100.54 / 30.17` | `196.07 / 48.33` |
| **8** | `305.19 / 103.00` | `330.03 / 106.99` | **`356.25 / 99.80`** | `709.28 / 178.27` |
| **15** | `2934.47 / 714.53` | **`2894.66 / 711.54`** | `3128.24 / 749.86` | `4099.52 / 932.77` |

### 2D. Official Raw FCIDUMP Verification (`dfthcsos.scoreinfra.dfthc_math`)

Verified baselines and **every** Track 1 state with `e2 < 22 mHa` directly against raw `FeMoCo76o113e.fcidump` (`diff_e2` vs cached `M.npy` is `<= 7.11e-15 mHa` unrounded, `<= 4.2e-7 mHa` vs 6-decimal JSON logs):

| State | Raw FCIDUMP `e1` (mHa) | Raw FCIDUMP `e2` (mHa) | Raw `λ_eff` | Pass (`<20 / <20`)? |
|---|---:|---:|---:|:---:|
| `baseline_15_95_29` | `19.879315` | `19.256476` | `46.957474` | **PASS** |
| `baseline_24_63_24_7b` | `19.908398` | `22.663115` | `46.958253` | FAIL (`e2`) |
| `15_95_29 baseline_114 k=2` | `34.325001` | `20.604031` | `59.728150` | FAIL |
| `15_95_29 shared_cross k=2` | `32.200907` | `20.605247` | `59.651005` | FAIL |
| `15_95_29 perbatch_gl11 k=2` | `43.220357` | `21.628951` | `60.120200` | FAIL |

---

## 3. Track 2 Results: Real-Table `GL(11, 2)` Compiler Gains & 64-Shot Verified Loaders

Every `.kmb` circuit below was verified with unmodified Windows Kickmix at **64 shots/address in BOTH directions**, `Q <= 128`, `0` `Z_POW`, `0` word/phase/selection/scratch errors, and **100% mutation rejection**. Strict XOR circuits additionally passed `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` (4 salts × 16 shots/address), and the complete 15-batch `#100` family passed full 15-loader `recover_words_from_circuits` at 64 shots/address.

### 3A. New Verified World Record on Unchanged `#100` (`11/127/37`, `A = 1,473`)

Why `#122` stopped at `177` (`3,602 CCX/pass`): `#122` searched only `B_4 = I` and stopped at `rank(P) <= 90` (`dt = 6 → 45` writes). Searching `L12`-preserving `GL(4, 2)` low rotations `B_4` combined with `(a_0, a_3)` high-controlled shears (`h' = h`, fixing `a = 1472`) unlocked **`rank(P) = 88` (`dt = 8 → 44` writes)** on all three L12 batches (`79 high + 8 low + 44 + 45 writes = 176 CCX`):

| Batch | `#100` | `#122` | **`#125` (`GL(11,2)`)** | `Δ` vs `#122` | `H_eff` | `(b_idx, a0, a3, flip7, s1, s2)` | `CX+X` Bracket | `Q` | Mutations | `.kmb` SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **B10** | `178` | `177` | **`176`** | **`-1`** | `93` | `(0, 32, 24, False, 53, 46)` | `3` | `128` | `6/6` | `c3d31a1cb69d...` |
| **B12** | `177` | `177` | **`176`** | **`-1`** | `93` | `(1, 79, 120, False, 55, 30)` | `12` | `128` | `6/6` | `d5ebf81410ea...` |
| **B14** | `177` | `177` | **`176`** | **`-1`** | `93` | `(2, 66, 95, True, 54, 19)` | `10` | `128` | `6/6` | `73eb8136c503...` |
| **15-Batch Pass** | **`3,603`** | **`3,602`** | **`3,599`** | **`-3`** | `93` | Official 64-shot family recovery PASS | `0 CCX` | **`405`** | All PASS | Digest `cb92fae75ff9...` |

- **Official 15-batch `#100` family receipt (`champ100_family_verified.json`):** `ccx_per_loader = [281, 270, 270, 270, 225, 225, 270, 225, 225, 270, 176, 270, 176, 270, 176]`, `ccx_pass = 3,599`, `total_toffoli_two_pass = 13,637`, `qubits = 405`, projected score = **`259,280,776.132445`** (**`-152,104.29` vs `#100`**, **`-114,078.22` vs `#122`**), `peak_rss = 161.27 MB`. Zero chemistry edits (`submission.npz` and `tree_edges.npy` byte-identical to `#100`).

### 3B. Unchanged `#106` `15_95_29_margin` (`A = 1,501`), Unchanged `A = 1,219`, and Rotated Cross-Bank `L12` Loaders

| Table / Loader | Split / Map | `H_eff` | Published Baseline | Matched 3-Seed `M=I` | **`#125` Rotated `M_k`** | Net `Δ` vs `M=I` | `CX+X` Bracket | 64-Shot Official | `.kmb` SHA-256 (prefix) |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| `#106` `1501` **B4** (unchanged) | 3+8 `GL(11,2)` shear | `188` (`H8`) | `299` | `297` | **`295`** | **`-2`** (`-4` vs `#122`) | `12` | **PASS** (`11/11` mut) | `be637fa76e0e...` |
| `#106` `1501` **B5** (unchanged) | 3+8 `GL(11,2)` shear | `188` (`H8`) | `299` | `298` | **`296`** | **`-2`** (`-3` vs `#122`) | `14` | **PASS** (`11/11` mut) | `b14f548a2b09...` |
| `#106` `1501` **B14** (unchanged) | 3+8 `GL(11,2)` shear | `188` (`H8`) | `297` | `297` | **`293`** | **`-4`** (`-4` vs `#122`) | `14` | **PASS** (`11/11` mut) | `44f61299ec9b...` |
| `#121` `1219` **B0** (unchanged) | 3+8 `GL(11,2)` shear | `153` (`H8`) | `256` | `258` | `err (C long)` | — | — | — | — |
| `#121` `1219` **B1** (unchanged) | 3+8 `GL(11,2)` shear | `153` (`H8`) | `256` | `257` | `257` | `0` (`+1` vs `#121`) | `11` | **PASS** (`11/11` mut) | `8dec8ea4a073...` |
| `#121` `1219` **B11** (unchanged) | 3+8 `GL(11,2)` shear | `153` (`H8`) | `254` | `256` | `258` | `+2` (`+4` vs `#121`) | `13` | **PASS** (`11/11` mut) | `9284032e0337...` |
| `1501` `L12 m=30` **B14** (control) | 4+7 `M = I` | `94` (`H16`) | — | — | **`274`** | ref | `0` | **PASS** (`11/11` mut) | `f96281672953...` |
| `1501` `L12 m=30` **B14** (rotated) | 4+7 `shield_q4567` | **`96`** (`H16`) | — | — | **`280`** | `+6` vs `M=I` | `20` | **PASS** (`11/11` mut) | `bf811c3b20af...` |
| `1501` `L12+M16 m=16` **B14** (control) | 4+7 `M = I` | `94` (`H16`) | `197` | — | **`197`** | ref | `0` | **PASS** (`11/11` mut) | `19bc2bcf436e...` |
| `1501` `L12+M16 m=16` **B14** (rotated) | 4+7 `shield_q4567` | **`96`** (`H16`) | — | — | **`202`** | `+5` vs `M=I` | `20` | **PASS** (`11/11` mut) | `5484cdb5c090...` |

- **45-Batch Structural Scan (`track2b_results.json`):** Across all 15 batches × 32 diverse `GL(11, 2)` maps (identity + `shield_q4567` + 15 block-triangular + 15 cross-bank `GL(8, 2)` with `H_eff <= 96/80`) on `1473`, `1501`, and `1219`, **0 / 45 batches** exhibited any `mixed_rank_16` reduction.

---

## 4. Clean-Room Provenance, Hardware Safety & Reproduction

- **100% Clean-Room Apache-2.0:** Zero non-Apache code or `guarded.npz` accessed. Zero Kaggle uploads. All artifacts live exclusively under `chem_v10_125_neon_gl11_orthogonal_l12/`.
- **Hardware Safety:** Native Windows CPU only (`CUDA_VISIBLE_DEVICES=""`), zero WSL, single-threaded BLAS/OpenMP (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), hard Windows working-set limit `255,000,000` bytes (`guard125.py`), read-only `mmap_mode='r'` on `chem_v9_105_gpu_lm_shape_strike\M.npy`.
- **Peak RSS Telemetry:** Track 1 chemistry matrix: `205.16–219.46 MB` (raw FCIDUMP replay: `255.21 MB` max across all processes, strictly `<= 260 MB`); Track 2A/2B `#100` 176-CCX hunt + 15-batch official 64-shot family recovery: `161.27 MB`; Track 2C/2D rotated loader verification: `122.31 MB`.
- **Machine-Readable Receipts:** Full per-run telemetry, input/output SHA-256 digests, verified `.kmb` files (`kmb_verified/`, `champ100_new_family/`), and raw FCIDUMP checks are saved in [`results.json`](results.json).
