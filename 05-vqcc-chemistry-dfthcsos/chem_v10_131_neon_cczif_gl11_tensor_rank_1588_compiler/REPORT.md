<!-- SPDX-License-Identifier: Apache-2.0 -->
# Grand Council #6 Seat 2 (V10-TITAN #131 · Neon CPU) · Compiler Breakthrough Report

**Clean-Room & Safety Receipt:** 100% Apache-2.0 FeMoCo `dfthcsos` scope. CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU use, zero WSL, zero inspection of `guarded.npz` or non-Apache code, zero external uploads. Single-threaded BLAS/OpenMP (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`). Hard Windows working-set cap `248,000,000` bytes; **maximum observed worker peak RSS across all runs: `203.70 MB <= 250 MB`**.

**Strict Claim Discipline:**
- **`CERTIFIED`** — Prior official WSL chemistry+circuit receipt only (`#100`: `259,432,880.42` at `3,603 CCX/pass`). No new WSL chemistry run was executed here.
- **`VERIFIED`** — Verified on unmodified Windows `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` at **64 shots/address in both directions** (4 deterministic salts × 16 shots, `Q <= 128`, `Z_POW = 0`, `0` word/phase/selection/scratch errors) PLUS independent all-branch symbolic `U^2 = I` proof and `11–12` mutation rejections (`CCX`/`HMR`/`CZ`/`CCZ` deletion, dirty scratch, phase fault, address fault, `Z_POW`).
- **`PROJECTED`** — Arithmetic walk-score models `lambda_eff * Q * (fixed_T + 2 * CCX_pass)` using official `dfthcsos.verify.heuristic_costs` and fixed reference `lambda`.

---

## Executive Verdicts

| Track / Attack | Verdict | Headline Result (`VERIFIED` / `PROJECTED`) |
|---|---|---|
| **Track 1A · Multi-`CCZ_IF` + `0`-CCX Scratch-Swap HMR `sign_restore` + `GL(11,2)` Shears** | **GO** | **`A=1,588 r=30` sign = `301.0` CCX** (`-19.0` vs `#121` `320`, `-38.0` vs `#124` `339`, pure CCX, `0` two-ANDs, `0` bridges, `+8.0` above absolute `293` zero-recompute LB!); **`A=1,588 r=30` strict = `341.5` CCX** (`-17.5` vs `#124` `359`!). Followers smashed across `A=1,588` & `A=1,714` (`r16 L12`: `205/200` and `221/216`; `r16 L10`: `175/172` and `186.5/180`). |
| **Track 1A · First-Ever `A=1,714` `3\|8` Dense Compiler** | **KILL** (use `4\|7` hybrid!) | First-ever `A=1,714` `3\|8` circuits verified (`401.0` sign / `451.5` strict), proving a **dual algebraic wall at `H_8 = 215`**: (1) `R = 214 > 7×30 = 210 => nullity = 0` (`writes = 105`), and (2) `2 * d_max = 188 < 215` forces `64–113` 2-AND steps. Meanwhile our **`4\|7` Hybrid (`Window131` + 201-write `555`/`cubic` + stage perm `201` + `GL(11,2)`)** beats `#124` on `A=1,714 r=30`: **`397.5` strict (`-1.5`) / `376.0` sign (`-3.0`)**! |
| **Track 1B · Unchanged `#129` (`A=1,473`) Upgrade (`champ129_upgraded/`)** | **GO (ALL-TIME RECORD!)** | **`VERIFIED` `3,597.0` CCX/pass** (`B0 = 279.0` pure CCX strict XOR via `nl=10, ps=69, anc=5` + rolling late anchors, cutting initial stalls `5 -> 4`, `0` `CCZ_IF`, `0.0` shot std, `Q=128`, `140.59 MB` RSS). **Beats `#129` (`3,599`) by `-2.0` CCX/pass (`PROJECTED 259,119,820.10`, `-76,027.23` pts) AND beats `D-CHEM-0038`/`#120` (`3,598`) by `-1.0` CCX/pass!** |
| **Track 2 · Multi-Output Shared `GF(2)` Rank-2 Bilinear Products (`tensor_rank_gf2.dll`)** | **REVISE** | **Pairwise/triple CSE = KILL** (`0` shared `h`-vectors across all `C(m,2)` output pairs on all 12 real tables; pigeonhole threshold `k = floor(R/L)+1 = 7` in `4\|7`, `27` in `3\|8`). **Global random-`W` = sharp phase transition** `dt_sharp ≈ L - 2 + (m - log2(Lm/2))/2` proved (`dt=16` on `L=12, m=16` impossible over random `W`). **Disjoint Output-Column Partitioning (`out_part`) = CONSTRUCTIVE WRITE BREAKTHROUGH**: beats `555` writes (`202`) with **`198` writes (`-4`) on `A=1,473 B1`** (verified `.kmb`, `obs=351.0`) and **`200` writes (`-2`) on `A=1,501 B1`**, though global `11`-low concurrency adds `+25` high CCX vs staged `555`. |
| **Track 3 · Unified Morning Compiler CLI (`mega_compile.py`)** | **GO** | Clean CLI supporting `A in [1025..2048]` (`1473/1501/1588/1714`), auto-racing `stream38_cczif`, `stream47_staged_cczif`, and `stream47_hybrid_cczif` with 64-shot official verification. Smoke-tested on `A=1,588 B1` (`304.5` CCX, `158.7 MB`) and `A=1,501 B14 L12` (`188.0` CCX, `126.7 MB`). |

---

## Track 1A · `VERIFIED` 64-Shot Compiler Matrix (`A=1,588` & `A=1,714`, `J=5`)

All entries verified on unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` (4 salts × 16 shots = 64 shots/address/direction, `Q = 128`, `Z_POW = 0`, `0` errors).

| Case (`A`, `r`, `L`, Mode) | Baseline (`#124` / `#121`) | **#131 `VERIFIED` Exp** | Observed 64-Shot Mean | Delta | CCX + `CCZ_IF` | Engine / Strategy | SHA-256 (prefix) | RSS (MB) |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **`A1588 r30 L15` sign** | 339 / 320 | **301.0** | `301.00000` | **-38.0 / -19.0** | `301 + 0` | `stream38_cczif` (`sign_high` + `0`-CCX HMR restore + `GL(11,2)`) | `db43ea6f98a2` | 158.36 |
| `A1588 r30 L15` sign (id ctrl) | 339 / 320 | **302.5** | `302.49950` | **-36.5 / -17.5** | `302 + 1` | `stream38_cczif` (`sign_high` + `0`-CCX HMR restore + `CCZ_IF`, `M=I`) | `affd0192fc8e` | 158.21 |
| **`A1588 r30 L15` strict** | 359 | **341.5** | `341.49874` | **-17.5** | `341 + 1` | `stream38_cczif` (`3\|8` strict + Multi-`CCZ_IF`) | `b81069155b08` | 189.77 |
| **`A1588 r16 L12` strict** | 207 | **205.0** | `205.00000` | **-2.0** | `205 + 0` | `stream47_staged_cczif` (`4+8_closed`, `w=90, hi=107`) | `55915da94753` | 165.20 |
| **`A1588 r16 L12` sign** | 202 | **200.0** | `200.00000` | **-2.0** | `200 + 0` | `stream47_staged_cczif` (`8+4_closed`, `w=90, hi=102`) | `df0cc18d78c0` | 172.17 |
| `A1588 r16 L10` strict | 175 | **175.0** | `175.00000` | `0.0` | `175 + 0` | `stream47_staged_cczif` (`10_global`) | `a6f8f73b9432` | 172.17 |
| **`A1588 r16 L10` sign** | 173 | **172.0** | `172.00000` | **-1.0** | `172 + 0` | `stream47_staged_cczif` (`10_global`, exact `hi=92` min!) | `167d55c79b6a` | 172.17 |
| `A1588 r12 L12` sign | 166 | **166.0** | `166.00000` | `0.0` | `166 + 0` | `stream47_staged_cczif` (`12_global`, exact `hi=92` min!) | `25211dafc240` | 178.18 |
| `A1588 r20 L12` strict / sign | 223 / 218 | **223.0 / 218.0** | `223.0 / 218.0` | `0.0 / 0.0` | `223+0 / 218+0` | `stream47_hybrid_cczif` (`66_p10`) | `ed6e9f / e3d2eb` | 148.54 |
| **`A1714 r30 L15` strict (`4\|7`)** | 399 | **397.5** | `397.50070` | **-1.5** | `397 + 1` | `stream47_hybrid_cczif` (`s1_cubic_p102`, `w=201` + `GL(11,2)` + `CCZ_IF`) | `dfdf573f2409` | 159.56 |
| **`A1714 r30 L15` sign (`4\|7`)** | 379 | **376.0** | `376.00000` | **-3.0** | `376 + 0` | `stream47_hybrid_cczif` (`s0_555_p201`, heavy-low-first, `ev: 107->80`) | `3a534c5cf107` | 159.56 |
| `A1714 r30 L15` sign (`3\|8`, 1st) | 379 | **401.0** | `401.00025` | `+22.0` | `400 + 2` | `stream38_cczif` (`twos=64`, proves `H_8=215` wall) | `972d66f242a2` | 164.03 |
| `A1714 r30 L15` strict (`3\|8`, 1st) | 399 | **451.5** | `451.50096` | `+52.5` | `451 + 1` | `stream38_cczif` (`twos=113`, proves `H_8=215` wall) | `bacbcb55d719` | 169.00 |
| **`A1714 r16 L12` strict** | 225 | **221.0** | `221.00000` | **-4.0** | `221 + 0` | `stream47_hybrid_cczif` (`8+4_closed_p01`, `w=90, hi=123`) | `7a2b620dc210` | 148.54 |
| **`A1714 r16 L12` sign** | 218 | **216.0** | `216.00000` | **-2.0** | `216 + 0` | `stream47_staged_cczif` (`8+4_closed`, `w=90, hi=118`) | `354ce157779c` | 203.70 |
| **`A1714 r16 L10` strict** | 191 | **186.5** | `186.50004` | **-4.5** | `186 + 1` | `stream47_staged_cczif` (`10_global` + `CCZ_IF`) | `a87661159f32` | 203.70 |
| **`A1714 r16 L10` sign** | 181 | **180.0** | `180.00000` | **-1.0** | `180 + 0` | `stream47_staged_cczif` (`10_global`, exact `hi=100` min!) | `d31f5dd44d2a` | 203.70 |
| `A1714 r12 L12` sign | 175 | **175.0** | `175.00000` | `0.0` | `175 + 0` | `stream47_staged_cczif` (`12_global`, exact `hi=100` min!) | `fd28bbc03bfd` | 203.70 |

### Why `3|8` Smashes `A=1,588` (`301.0` CCX) Yet Hits an Exact Algebraic Wall on `A=1,714` (`401.0` CCX)
1. **Breakthrough on `A=1,588` (`H_8 = 199`):** Placing 5 quadratic high anchors directly in the 5 borrowed sign qubits (`sign_high`, raising live high dimension `d` from `87 -> 94`) drops the quadratic steering codimension `H_8 + 2 - 2d` from `27 -> 13`, eliminating **all** 2-AND fallbacks (`twos = 0`) and terminal bridges (`br = 0`). Uncomputing those 5 sign-anchored qubits via **0-CCX scratch-swap + `HMR` + `CZ_IF`** (`CX(qt, q_tmp); CX(q_tmp, qt); undo(q_tmp, qa, qb)`, keeping `HMR` strictly on scratch qubits `>= 46`) saves `-5.0` CCX (`307.5 -> 302.5`), and a single `0`-CCX `GL(11,2)` 3+8 block-triangular shear drops `high` `194 -> 193` and `CCZ_IF` `1 -> 0`, yielding **`301.0` pure CCX** (`99 writes + 4 low + 198 high`, only `+8.0` CCX above the absolute zero-recomputation lower bound `99 + 4 + 190 = 293`!).
2. **Exact Dual Algebraic Wall on `A=1,714` (`H_8 = 215`):**
   - *Nullspace Exhaustion:* `R = H_8 - 1 = 214 > L × m = 7 × 30 = 210`, so `ker(M) = {0}` (`dt = 0`, `writes = 105`).
   - *Quadratic Steering Deficit:* Even with 5 `sign_high` anchors (`d_max = 94`), `2 d_max = 188 < H_8 = 215` leaves a 27-dimensional steering deficit (`gap = 29 - k`), forcing `64` 2-AND steps (`401.0` sign) and `113` 2-AND steps (`451.5` strict). On `A=1,714`, `4|7` (`H_7 = 108 << 2×85 = 170`) strictly dominates (`376.0` sign / `397.5` strict).

---

## Track 1B · `VERIFIED` All-Time World Record on Unchanged `#129` (`champ129_upgraded/`)

- **Input:** Unchanged `#129` `exports/lower.npz` (`A=1,473`, `e1=19.9465 mHa`, `e2=19.9998 mHa`, `lam_eff=46.93039132458625`, `Q=405`, `fixed_T=6439`, words SHA-256 `b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd`).
- **Root-Cause Stall Discovery on `B0`:** Diagnosing `D-CHEM-0038`/`#120`'s `B0 = 280` (`96 writes + 4 low + 180 high`) revealed all `5` extra high CCX came from **five consecutive initial stalls `steps [0, 1, 2, 3, 4]`** because `n_pref_lock = 12` (`24` directions) did not finish inside the `87 - 69 = 18` prefix slots, leaving `unemitted = 96` (`Rdim = 184`, `keep_basis = 87`) at step 0. Reducing the prefix lock target to **`n_pref_lock = 10` (`20` directions, `prefix_start = 69`, `anc = 5` early + `4` rolling late anchors)** drops stalls strictly from `5 -> 4` (`[0, 1, 2, 3]`) with **`0` terminal bridges and `0` `CCZ_IF`**, achieving **`B0 = 279.0` pure-CCX strict XOR** (`179 + 4 + 96 = 279`, `Q = 128`, `mut = 11`, `rss = 129.87 MB`).
- **Full 15-Loader 64-Shot Official Verification ([champ129_upgraded/audit.json](champ129_upgraded/audit.json)):**
  - Per-batch CCX: **`279, 270, 270, 270, 225, 225, 270, 225, 225, 270, 176, 270, 176, 270, 176`**
  - **`VERIFIED` Pass Total:** **`3,597.0 CCX/pass`** (`observed_mean = 3597.00000`, `salt_std = 0.0`, `total_ccz_if = 0`, `max_qubits = 128`, `0` errors across 4 official salts × 16 shots = 64 shots/address/dir, `peak_rss = 140.59 MB`).
  - **Official `submission_sha256`:** `2fe5b14cc22b2f6f7e7dc8afe2dd04cf268dbe0411bd48c641077aef5303eaa0`.
  - **`PROJECTED` Walk Score (fixed `#129` chemistry):** **`259,119,820.10`** vs `#129` `259,195,847.33` (**`-76,027.23` pts**, `-2.0` CCX/pass vs `#129` and `-1.0` CCX/pass below `D-CHEM-0038`/`#120` `3,598`).

---

## Track 2 · Shared `GF(2)` Rank-2 Tensor-Rank Probe (`REVISE`)

Implemented bit-packed C++17 solver (`tensor_rank_gf2.cpp` -> `tensor_rank_gf2.dll`, peak RSS `35.66 MB` across 12 real tables in `121.55s`):
1. **Exact Dual Equivalence & Info-Theoretic LB:** `T = sum_{t=1}^n (U_t ⊗ A_t ^ V_t ⊗ B_t) ⊗ s_t` exists iff `rowspace(M) <= span{A_t ⊗ s_t, B_t ⊗ s_t}`, giving LB `n >= R L m / (2R + 2L + m - 2)` (`170.6` for `1473 r30`, `174.0` for `1588 r30`, `79.4` for `1473 r16 L12`).
2. **Pairwise/Triple CSE = `KILL`:** Across all 12 real tables (`A=1473/1501/1588/1714`), `dim(colspan(M_i) cap colspan(M_j)) = 0` for **100%** of output pairs `(i, j)`. By pigeonhole, shared `h`-vectors require `k >= floor(R/L) + 1 = 7` outputs in `4|7` (`27–29` in `3|8`).
3. **Sharp Phase Transition of Global Random-`W` Covers:** Empirically matched within `±0.5` across all 12 tables: `dt_sharp ≈ L - 2 + (m - log2(Lm/2)) / 2`. For `#129 B10/B12/B14` (`L=12, m=16`), `dt_sharp = 14.71`, explaining why `dt=14` (`89` writes) hits routinely while `dt=16` (`88` writes) failed all `1,200` random subspaces in `0.35s` (only ~16 `s`-vectors have kernel dim `z >= 2`).
4. **Disjoint Output-Column Partitioning (`out_part`) = Constructive Write Breakthrough (`REVISE`):**
   - `A1473_129_B1` (`R=91, L=15, m=30`): **`out_part([7,7,8,8])` = `198` writes** (`-4` vs `#124` `555` `202` writes, zero shears!). Emitted & 64-shot **`VERIFIED`** `.kmb` (`T2_A1473_B1_outpart_w198_exp351.0.kmb`, `obs=351.00000`, `mut=11`, `0` errors).
   - `A1501_comp_B1` (`R=93, L=15, m=30`): **`out_part([7,7,8,8])` = `200` writes** (`-2` vs `202` writes).
   - `A1473_129_B4` (`m=20`): `out_part([7,13])` = `135` writes (ties heavily sheared `#100` `555` at `M=I`; 500 `GL(20,2)` 7-col projections stayed at `rank = 91/91`).
   - **Honest Total-CCX Trade-Off:** Because `out_part` requires all `11` nonlinear low qubits live concurrently, `high` increases `+25` CCX (`351.0` total vs `555_smart47`'s `329.5` on `A=1,473 B1`), so `out_part` wins pure bilinear write count (`-4` writes) but does not beat staged `4|7` or `3|8` on total CCX at `Q <= 128`.

---

## `PROJECTED` Morning A100 Walk Scores (Official `dfthcsos.verify.heuristic_costs`, `lambda = 46.95`)

| Shape (`R/B/C`) | `A` | `Q` | `Fixed T` | Recipe (`sign`) | `#124` CCX/pass (`Score`) | **#131 CCX/pass** | **#131 `PROJECTED` Score** | Score Gain | Max `lambda` for `< 200M` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`24/63/24`** | 1588 | 390 | 5462 | `1×301 + 14×166` (`r12 L12`) | `2,663` (`197.53M`) | **2,625** | **196,142,076.00** | **-1.39M** | `47.873` |
| **`24/63/24`** | 1588 | 390 | 5462 | `1×301 + 14×172` (`r16 L10`) | `2,761` (`201.12M`) | **2,709** | **199,218,240.00** | **-1.90M** | **`47.134` (`< 200M`!)** |
| **`24/63/24`** | 1588 | 390 | 5462 | `1×301 + 14×200` (`r16 L12`) | `3,167` (`215.99M`) | **3,101** | **213,573,672.00** | **-2.42M** | `43.966` |
| **`24/63/24`** | 1588 | 390 | 5462 | `5×301 + 10×200` (`5L+10F`) | `3,715` (`236.06M`) | **3,505** | **228,368,556.00** | **-7.69M** | `41.118` |
| **`24/63/22`** | 1588 | 390 | 5245 | `1×301 + 14×172` (`r16 L10`) | `2,761` (`197.15M`) | **2,709** | **195,244,861.50** | **-1.90M** | **`48.093`** |
| **`24/63/22`** | 1588 | 390 | 5245 | `1×301 + 14×200` (`r16 L12`) | `3,167` (`212.02M`) | **3,101** | **209,600,293.50** | **-2.42M** | `44.800` |
| **`24/63/20`** | 1588 | 389 | 5020 | `1×301 + 14×200` (`r16 L12`) | `3,167` (`207.36M`) | **3,101** | **204,953,558.10** | **-2.41M** | `45.815` |
| **`26/63/20`** | 1714 | 390 | 5209 | `1×376 + 14×175` (`r12 L12`) | `2,829` (`198.98M`) | **2,826** | **198,870,340.50** | **-0.11M** | **`47.217`** |
| **`26/63/20`** | 1714 | 390 | 5209 | `1×376 + 14×180` (`r16 L10`) | `2,913` (`202.06M`) | **2,896** | **201,433,810.50** | **-0.62M** | `46.616` |
| **`26/63/20`** | 1714 | 390 | 5209 | `1×376 + 14×216` (`r16 L12`) | `3,431` (`221.03M`) | **3,400** | **219,890,794.50** | **-1.14M** | `42.703` |

---

## Track 3 · Unified Morning Compiler CLI (`mega_compile.py`) & Artifacts

- **CLI Usage:**
  ```powershell
  python mega_compile.py --npz <export.npz> --out <out_dir> --mode auto --gl11-shears 2 --verify-shots 64
  ```
- **64-Shot Smoke Tests (`VERIFIED`):**
  - `A=1,588` dense `B1` (`b2joint_3.npz`): auto-selected `stream38_cczif`, **`304.5` CCX** (`obs=304.49963`, `mut=12`, `47.6s`, `158.71 MB` RSS).
  - `A=1,501` `L12` follower `B14` (`15_95_29_F02_L12_fit_one20_2_1.npz`): auto-selected `stream47_staged_cczif`, **`188.0` CCX** (`obs=188.00000`, `mut=11`, `16.0s`, `126.73 MB` RSS).
- **Key Deliverables in `chem_v10_131_neon_cczif_gl11_tensor_rank_1588_compiler\`:**
  - `REPORT.md`, `results.json`
  - `mega_compile.py`, `stream38_cczif.py`, `stream47_staged_cczif.py`, `stream47_hybrid_cczif.py`, `stream47_cczif.py`, `gl11_shears.py`, `verify131.py`, `guard131.py`
  - `tensor_rank_gf2.cpp`, `tensor_rank_gf2.dll`, `probe_tensor_rank.py`
  - `champ129_upgraded/` (complete 15-loader 64-shot verified `3,597.0 CCX/pass` package + `audit.json`)
  - `kmb_track1a/`, `kmb_track1a_47hyb/`, `kmb_track2_and_1714/`, `kmb_champ129/`
