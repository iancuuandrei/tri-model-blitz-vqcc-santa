<!-- SPDX-License-Identifier: Apache-2.0 -->
# Q = 36, `m = 7` (20-Bit `U`) Stacked Zero-`affine_erase` Champion (`59,693.53`), `MAIN`/`END`/`DIV1`/`DIV2` Audit & Tightness Proofs (`architecture/q35_m7_div12/`)

**Date:** 30 December 2026  
**Disjoint Ownership:** `architecture/q35_m7_div12/` ONLY (read-only imports from `council58/skip/`, `q36_front_mid/`, `q36_back_end/`, `router_opt/`, `q35_q36_u19/`, `q36_lin_sub58/`, `q36_hybrid_div1/`).  
**Baselines:**
- `architecture/council58/skip/output/invsqrt.kmb`: `Q = 36, m = 7`, `1,421.00 T` arith *(2 `affine_erase` hits from `1,423.00 T` raw)* + `0.25 T` direct T + `238.634443 T` phase (`m = 38,669,880`) = `1,659.884443 T` -> **`59,755.84`**.
- `architecture/q36_front_mid/` + `q36_back_end/`: `1,420.50 T` arith *(0 `affine_erase`)* + `0.25 T` + `238.403569 T` (`m = 40,032,813`) = `1,659.153569 T` -> **`59,729.53`**.

---

## 1. Executive Summary & Verified End-to-End Result

1. **New Exhaustively Certified Q = 36, `m = 7` Zero-`affine_erase` Champion (`59,693.53`, `-62.31 pts` vs `council58/skip`, `-36.00 pts` vs `q36_front_mid`):**
   - Stacked `q36_front_mid`'s exact zero-`affine_erase` middle (`DIV1 = 320.00 T`, `DIV2 = 243.00 T`, `FIVE+LIFT+RECOVER = 119.00 T`), our parameterized `main_opt_q36.py` (`q36_back_end` certified `r160` 0-T taps, `m = 40,032,813`), and our `end_opt_q36.py` integrating `router_opt.route_opt(keep_alias=True)` (**`END.rotations = 100.50 T`**, `-1.00 T` vs `101.50 T` at `len(c.free) == 2`, `<= 4` arbitrary phase wires).
   - Emitted closed `Q = 36` artifacts [`invsqrt.kmx`](invsqrt.kmx) (`247,638` B) and [`invsqrt.kmb`](invsqrt.kmb) (`199,285` B), **100% exhaustively verified** via exact `simplify` + `clifford.reduce_circuit` ONLY (**`0` `affine_erase`**):
     - **Independent `audit_cost.count`:** **`1,419.50 T`** expected (`1,550` static: `1,332×1 + 137×½ + 71×¼ + 10×⅛`; `CCX = 1,298.25`, `CSWAP = 82.00`, `CCZ = 39.25`; `1,199` HMRs; `33` arbitrary phases on `[18, 20, 24, 28]`; `1` direct T = `0.25 T`; `2` Clifford; `21,876` ops).
     - **Phase (33 arb. rot.):** **`238.403569 T`** (`m = 40,032,813`, `worst_x = 3171`, `max_ratio = 0.9990149192`).
     - **Total Expected Toffolis:** **`1,658.153569 T`** (`-1.730875 T` vs `skip`) -> **Expected Score (`36 × T`) = `59,693.53`** (**`-62.31 pts`** vs `skip`, **`-36.00 pts`** vs `q36_front_mid`).
     - **Full-Domain Certification:** `6`-seed randomized-HMR `K.Sim` (`6 × 6,175`, `0` errors), exhaustive ALL `3,133,452`-input QHDL `BitSim` (`6.39s`, `failures = 0`, `x_restored = True`, `scratch_clean = True`) + `6`-seed random-HMR `BitSim`, ALL `2^3 = 8` `BIT_INVERT` branches × ALL `3,133,452` inputs via `branches.proof_batch` (`65.24s`, **`residual_signs = 0`**), and KMB v2 deterministic binary round-trip.

2. **Critical Cross-Track Unitarity Catch (`DIV2_D19` in `q36_hybrid_div1/probe_d19_f22.py`):**
   - Proved across all `3,133,452` inputs that `DIV2_D19` (`19`-bit `D19` -> `19`-bit `P19`) has `D19_in ∈ [-262,126, +262,143]` and **`V1_d19 = D19_in - (1 - 2*z1)*d*2^9 ∈ [-261,569, +261,631]`**, exceeding 18 signed bits (`±131,072`). Therefore `DIV2_D19` **cannot run without a 20th `sign` copy wire** (`20` wires in -> `19`-bit `P19` out, leaving `u[0]` non-unitarily dangling, and `P19 = D19 * 256 / d` is 2-to-1 at `d = 511`).
   - Further proved that `20`-bit `P20` cannot replace `P19` under `L = 7` `FIVE + LIFT` (`folded.py`), because `FIVE` already expands `19 -> 20` wires via `slot = carry[0] ^ T[0]`, and `carry[0]` requires `L_new < H_low(T_old) mod 128` (`~25 T`). Hence any 100%-unitary `Q = 36, m = 7` `FIVE + LIFT` pipeline **must produce `18`-bit `D18` (`rows = 17`) -> `19`-bit `P19` -> `20`-bit `U`**.

3. **Decisive Audit & Module Delivery Across Pivot Tracks (a), (b), and (c) (ALL Verified on Exact `3,133,452`-Input `exact_lp_3m.py`):**
   - **Track (a) (`MAIN C = 4` & `END.router free = 3`):**
     - Proved **`reg[22]` (`w21 = y[20]`)** is the **unique** deterministic low-width borrow wire in `MAIN` (`-11.25 T` gross verified in `main_opt_q36.py`: `229.25 -> 218.00 T` and `226.75 -> 215.50 T`, `0` `r160` tap conflicts; `reg[0]` `HMR` trick `-11.25 T` is obstructed under `FIVE+LIFT` by `carry[0]`, while `F[0..2]` has independent entropy).
     - Proved `w21(v[0..6], w20)` has identical `191` care states across `skip`, `HYB_K5`, and `|U - U_ideal| <= 48 U`, is affine in `w20`, and solved all 4 quadrants via CaDiCaL195 (`q10=1, q11=2, f1=4, q01=3, oct000=2, oct001=2, q00=5, v5=1: 6`). Exact parameter counting (`m=3`: `54` bits vs `125`-dim quadratic syndrome; `k=8`: `186 < 191` bits -> `MC(w21) >= 9`) + exhaustive Shear-SAT / Shannon-split SAT (`6..11 T`) establish `w21` cannot currently break the `11.25 T` break-even (though `main_opt_q36.py` exports a clean, verified `w21_restore_fn` hook).
     - Proved **`v[2]` (`q17`)** is isomorphic to `w21` (`d * y ≈ 2^26` duality, `191` care states, `q17(w25=1) = 5` ANDs, `q17(0,0)` `k=2 UNSAT / k<=4 budget`), establishing `MC(q17) >= 8 >> 5.00 T` break-even vs `route_opt (100.00 T) -> route_opt_free3 (95.00 T)`, and joint `(q17, q18)` (`382` target bits) requires `>= 13–14` ANDs > `11.50 T` break-even. At `free = 2`, `router_opt.route_opt(keep_alias=True)` (`100.50 T`, `-1.00 T`) is proved optimal for pre-DIV2 `D18` across all `6` nonzero codes `(0, c8, c9)` (all fail `obs_lin` at `x = 4` or `x = 16` with `max |e|/tol >= 1.506`).
   - **Track (b) (`BM_TAIL` & `Forward MAIN` Micro-Architecture):**
     - Implemented and 6-seed `K.Sim`-verified ALL 4 `BM_TAIL` variants on `Tape(36)` in [`main_opt_q36.py`](main_opt_q36.py): `j3=dm1` (`-2.50 T`: `Forward MAIN = 185.00 T`, `BM_TAIL rev = 39.25 T @ C=3 / 37.00 T @ C=4`), `j6=low1` (`-2.00 T`), and **`j3=dm1 + j6=low1` (`-4.50 T`: `Forward MAIN = 184.00 T`, `BM_TAIL rev = 38.25 T @ C=3 / 36.00 T @ C=4`)**.
     - On high-headroom `REL33 = +123.6M` upstream, physical `r160` taps verify **`j3=dm1` = `-2.13 T` (`-76.7 pts`) net win** (`PHYS33 = +98.65M`), **`j6=low1` = `-1.41 T` (`-50.8 pts`) net win** (`+95.46M`), and **`j3+j6` = `-2.57 T` (`-92.5 pts`) net win** (`+78.06M`), while `j5=low1` (`-3.62B`) and `j7=drop` (`-787.6M`) are obstructed.
   - **Track (c) (`DIV1 j=1..4` & 100%-Unitary `18-bit D18` `DIV1_hyb + DIV2_18`):**
     - Proved `DIV1 j = 1..4` (`20 + 22 + 20 + 20 = 82.00 T`) is tight at `C_f = 9, C_r = 10` (`0.00 T` pebbling ghosts, exact Gidney `fwd == rev == L_carries` bound).
     - Proved exact algebraic identity: `DIV1_hyb(K = 6, F1 = 6, bias = -1, virtual r[-6] dm1, rows = 17)` is **bit-for-bit identical (`max|diff| = 0`) to `CR_a17`** (`REL33 = +80.61M`, `PHYS33 = +46.27M / 237.44 T`, `+6.00 T` in `DIV1` vs `-0.96 T` phase -> strictly dominated by `CR_a15`).
     - Exhaustively screened `K ∈ {4, 5, 6}`, `p_min ∈ {-4, -5, -6}`, tapered `F1 = 6 -> 5` (`d12, d13, d14`), and `DIV2_18` (`mux, m17, m16, dm1, f0`) across all `3,133,452` inputs: on 100%-unitary `18-bit D18`, `p_min = -4/-5 (dm1)`, `d14` tapering (`+18.49M / -64.13M`), `DIV2_18_m17` (`-144.8M / -169.5M`), `DIV2_18_dm1` (`-28.5B`), and true `32`-rot (`-27.76M`) are all obstructed — sealing `59,693.53` as the structural floor of 100%-unitary `Q = 36, m = 7` continued-root `20`-bit `U`.

---

## 2. Stage-by-Stage Cost Breakdown (`Q = 36, m = 7`, Zero `affine_erase`)

| Stage | Source / Module | `council58/skip` (Fwd / Rev / Tot) | **`q35_m7_div12` Stacked Champion** | Delta T | Notes |
|---|---|---:|---:|---:|---|
| `NORM` | `front_start_opt` | `52.00 + 42.75 = 94.75` | `52.00 + 42.75 = 94.75` | `0.00` | Read-only drop-in |
| `ROOT` | `front_start_opt` | `35.00 + 35.00 = 70.00` | `35.00 + 35.00 = 70.00` | `0.00` | Read-only drop-in |
| `CENTRE` | `front_start_opt` | `9.00 + 9.00 = 18.00` | `9.00 + 9.00 = 18.00` | `0.00` | Read-only drop-in |
| `DIV1` | `q36_front_mid/div1_m7_opt` | `149.00 + 171.50 = 320.50` *(raw `321.50`)* | **`149.00 + 171.00 = 320.00`** | **`-0.50`** *(`-1.50` raw)* | `j=1..4` proved tight (`82 T`); `0` `affine_erase` |
| `FOLD_K` | `scale.saturate` | `0.00 + 9.00 = 9.00` | `0.00 + 9.00 = 9.00` | `0.00` | `CODE=(0,1,2)` |
| `DIV2` | `q36_front_mid/div2_m7_opt` | `122.00 + 121.00 = 243.00` *(raw `244.00`)* | **`122.00 + 121.00 = 243.00`** | `0.00` *(`-1.00` raw)* | `0` `affine_erase` |
| `FIVE + LIFT + RECOVER` | `q36_front_mid/five_lift_m7_opt` | `84.25 + 26.75 + 8.00 = 119.00` | `84.25 + 26.75 + 8.00 = 119.00` | `0.00` | Exact `L = 7` curve |
| `BM_HEAD + BM + BM_TAIL` | **`main_opt_q36.py`** (`r160`) | `102.25 + 237.25 + 75.75 = 415.25` | `102.25 + 237.25 + 75.75 = 415.25` | `0.00` | Exports `j3=dm1`/`j6=low1`/`w21 C=4` hooks |
| **`END`** (`digits/class/rot/undigits`) | **`end_opt_q36.py`** (`router_opt`) | `7.0 + 9.5 + 101.5 + 0 + 13.5 = 131.50` | **`7.0 + 9.5 + 100.5 + 0 + 13.5 = 130.50`** | **`-1.00`** | **`router_opt.route_opt(keep_alias=True)`** |
| **Arithmetic (`audit_cost`)** | All | `1,421.00 T` *(2 `affine_erase`)* | **`1,419.50 T`** *(**`0` `affine_erase`**)* | **`-1.50 T`** *(`-3.50` raw)* | `1,332×1 + 137×½ + 71×¼ + 10×⅛` (`1,550` static, `1,199` HMRs) |
| **Direct T (`1` gate)** | `NORM` | `0.250000 T` | `0.250000 T` | `0.00` | Paired `1/8`-turn exception shift |
| **Phase (`33` arb. rot.)** | `q36_back_end` `r160` | `238.634443 T` (`m = 38,669,880`) | **`238.403569 T`** (**`m = 40,032,813`**) | **`-0.230875 T`** | `4` arb. wires `[18, 20, 24, 28]`, `worst_x = 3171` |
| **Total Expected Toffolis** | All | `1,659.884443 T` | **`1,658.153569 T`** | **`-1.730875 T`** | — |
| **Expected Score (`36 × T`)** | All | `59,755.84` | **`59,693.53`** | **`-62.31 pts`** | **`-36.00 pts` vs `q36_front_mid 59,729.53`** |

---

## 3. Detailed Technical Receipts Across Pivot Tracks (a), (b), and (c)

### 3.1 Track (a): `MAIN C = 4` & `END.router free = 3` Wire-Borrow Audit
1. **Verified `Tape(36)` `NW.game_add` (`pay2 + CREDIT`) Reverse Pebbling Table:**
   - `L = 4`: `C=3: 5.50 | C=4: 5.00 | C=5: 5.00`
   - `L = 5`: `C=3: 7.00 | C=4: 6.50 | C=5: 6.00`
   - `L = 6`: `C=3: 8.50 | C=4: 8.00 | C=5: 7.50`
   - `L = 7`: `C=3: 10.25 | C=4: 9.50 | C=5: 9.00` (`9.50` exact floor at `C=4`)
   - Block totals: `BM_TAIL` (`40.75 -> 38.50`, `-2.25 T`), `BM` (`133.25 -> 123.50`, `-9.75 T`; `t=0..11`: `-9.00 T`), `BM_HEAD` (`31.25 -> 29.00`, `-2.25 T`).
2. **Exact Completeness Audit of All `33` Live Wires in `MAIN`:**
   - `F[0..2]`: Independent entropy (`x` vs `4x, 16x, 256x`).
   - `reg[0]` (`U[0] = slot`): Zero collisions on `(U[1..19], v[0..6])` across all 3.13M inputs, and `reciprocal/main_block.py`'s `HMR(reg[0]) + CX/X -> Z/NEG` gives `-11.25 T` exact when `U[0] == 0`, **but is obstructed under `FIVE + LIFT`** because `slot = carry[0] ^ T[0]` requires `L_new < H_low(T_old) mod 128` (`~25 T > 11.25 T`).
   - **`reg[22]` (`w21 = y[20]`):** Verified `-11.25 T` gross in `main_opt_q36.py` (`229.25 -> 218.00 T` @ `exact`, `226.75 -> 215.50 T` @ `j3+j6`, `0` `r160` tap conflicts). Identical `191` care states across `skip`, `HYB_K5`, and `|U - U_ideal| <= 48 U`; `w21 = A(v) ^ B(v)*w20`; exact CaDiCaL195 SAT bounds:
     - `q10 (M=44) = 1`, `q11 (M=41) = 2`, `w21(v6=1, M=85) = 4 (SAT)`, `q01 (M=49) = 3 (SAT)`, `oct000 (M=30) = 2 (SAT)`, `oct001 (M=27) = 2 (SAT)`, `q00 (M=57) = 5 (SAT at 600k; k=4 budget; v4-split kf=2,kg=2 UNSAT)`, `w21(v5=1, M=90) = 6 (SAT; kf=2,kg=2 UNSAT)`.
     - Counting & Shear-SAT barrier: `(m=3, r)` has `54` internal bits vs `125`-dim syndrome (`2^-71`); `(m=4, r)` has `76` vs `113`; general DAG `k = 8` has `186 < 191` bits (`MC(w21) >= 9`); direct `(m, r)` shear SAT (`7..10 T`), joint `(A, B)` SAT (`6..9 T`), and `v2`/`v6`-split Shannon SAT (`9..11 T`) all hit budget.
3. **`END.router free = 3` (`v[2] = q17` & joint `(q17, q18)`):**
   - `r_end[0]` (`15` conflicts), `r_end[1]` (`17` conflicts), `v[1]` (`q16`, `11` vars / `639` care states) disqualified.
   - `v[2] = q17` on `(q16, w19..w25)` (`191` care states, `min_anf_deg = 5`) is dual-isomorphic to `w21`: `q17(1,0)=1, q17(1,1)=2, q17(0,1)=3, q17(w25=1)=5 (SAT), q17(0,0) k=2 UNSAT / k<=4 budget` -> `MC(q17) >= 8 >> 5.00 T` break-even (`route_opt 100.00 -> route_opt_free3 95.00 T`), and joint `(q17, q18)` (`382` bits) requires `>= 13–14` ANDs > `11.50 T` break-even.
   - All `6` pre-DIV2 `FOLD_K` codes `(0, c8, c9)` fail `obs_lin` (`keep_alias=False`) at `x = 4` (`1.5063..2.1333 × tol`) or `x = 16` (`1.5068..2.0088 × tol`), certifying `router_opt.route_opt(keep_alias=True) = 100.50 T` as optimal for pre-DIV2 `D18`.

### 3.2 Track (b): Verified `Tape(36)` `BM_TAIL` & `Forward MAIN` Module (`main_opt_q36.py`)

| `BM_TAIL` Variant | `MAIN` Fwd / Rev / Tot (T) | `BM_TAIL` Fwd + Rev @ `C=3` (`C=4`) | `6`-Seed `K.Sim` | High-Headroom Upstream `PHYS33` (`+123.6M` base) | Net Delta T (vs exact) |
|---|---:|---:|---|---:|---:|
| `j3=mux, j6_low=0` (base) | `186.00 + 229.25 = 415.25` | `35.00 + 40.75 (38.50)` | **PASS (0 err)** | `+104,387,325 (232.02 T)` | `0.00 T` |
| **`j3=dm1, j6_low=0` (`-2.50 T`)** | **`185.00 + 227.75 = 412.75`** | **`34.00 + 39.25 (37.00)`** | **PASS (0 err)** | **`+98,650,289 (232.39 T)`** | **`-2.13 T` (`-76.7 pts`)** |
| **`j3=mux, j6_low=1` (`-2.00 T`)** | **`185.00 + 228.25 = 413.25`** | **`34.00 + 39.75 (37.50)`** | **PASS (0 err)** | **`+95,461,274 (232.61 T)`** | **`-1.41 T` (`-50.8 pts`)** |
| **`j3=dm1, j6_low=1` (`-4.50 T`)** | **`184.00 + 226.75 = 410.75`** | **`33.00 + 38.25 (36.00)`** | **PASS (0 err)** | **`+78,064,400 (233.95 T)`** | **`-2.57 T` (`-92.5 pts`)** |
| `j5_low=1` / `j7=drop` | `-2.00 T` / `-2.00 T` | — | — | **FAIL** (`-3.62B` / `-787.6M`) | Obstructed |

### 3.3 Track (c): Exact `3,133,452`-Input Screen of 100%-Unitary `18-bit D18` `DIV1_hyb + DIV2_18`

| 100%-Unitary `D18 (17-row) + DIV2_18 (18-row)` Config | `spanU (k<=7)` | Exact `3.13M REL33` | `mand(<=0)` | Physical `r160 PHYS33` | Verdict |
|---|---:|---:|---:|---:|---|
| **`CR_a15 (div1_m7_opt 320T) + D2_mux (243T)` (champion)** | `15.25 U` | `+56,622,989` | `~115` | **`+40,032,813 (238.40 T)`** | **Global Pareto Winner (`59,693.53`)** |
| `H6_F6_1ms_b-1_d0 + D2_mux` *(proved `== CR_a17`, `+6 T`)* | `14.28 U` | `+80,610,554` | `109` | `+46,268,101 (237.44 T)` | `+6.0 T` arith > `-0.96 T` phase (dominated) |
| `H6_F6_1ms_b-1_d0 + D2_mux + BM j6=low1 (-2.0 T)` | `14.28 U` | `+63,945,098` | `141` | `+32,418,084 (239.81 T)` | `+2.37 T` phase > `-2.00 T` arith |
| `H6_F6_1ms_b-1_d0 + D2_mux + BM j3+j6 (-4.5 T)` | `14.28 U` | `+48,757,920` | `205` | `+20,901,642 (242.74 T)` | `+5.30 T` phase > `-4.50 T` arith |
| `H5_F6_1ms_b+0_d0 + D2_mux` (`skip_obs`, ALL 3.13M) | `14.41 U` | `+62,720,988` | `114` | `+40,166,637 (238.38 T)` | Same width/cost as `CR_a17` (`+4..6 T`) |
| `H5_F6_1ms_b+0_d0 + D2_mux` (`x>=4, obs_lin` + `BM j3=dm1`) | `14.41 U` | `+52,466,295` | `163` | `+32,097,365 (239.88 T)` | `-2.50 T` arith vs `+1.51 T` phase |
| `H5_F6 / H6_F6` + `D2_m17` (`-2 T`) / `D2_dm1` (`-14 T`) | `14.28–14.41 U` | **`-144.8M / -169.5M / -28.5B`** | `4,083..3.0M` | **FAIL** | `±1 P19 = ±2 U` exceeds `D18` headroom |
| `H6_F6_d14` / `H5_F6_d14` (tapered `F1=6->5`) + `D2_mux` | `15.07–15.44 U` | `+18.49M / -64.13M` | `280 / 916` | **FAIL** (`mand0 >> 160`) | Tapered `F1` breaks physical tap rank |
| `H5_p5_mux_1ms` (`p_min=-5`, `dm1` all `>16.5 U`) + `D2_mux` | `15.18 U` | `+2,915,617` | `358` | **FAIL** (`mand0 >> 160`) | `p_min = -5` loses too much headroom |
| `H5_F6_1ms_b+0 + D2_mux` TRUE `32`-rot (`w & ~1`) | `14.41 U` | **`REL32 = -27,762,927`** | — | **FAIL** | True `32`-rot obstructed on `D18` |

---

## 4. Exhaustive Verification Receipts & SHA-256 Hashes

All verification executed single-threaded (`OPENBLAS/MKL/OMP/NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`) via [`build_q36_champion.py`](build_q36_champion.py) (`73.41s` end-to-end) and recorded in [`results.json`](results.json) & [`champion_results.json`](champion_results.json):

| Check | Scope | Result |
|---|---|---|
| **Independent `audit_cost.count`** | [`invsqrt.kmx`](invsqrt.kmx) | **PASS:** `1,419.50 T` expected (`1,550` static, `1,199` HMRs), `33` arb. rot. on `[18, 20, 24, 28]`, `1` direct T (`0.25 T`), `2` Clifford, **`0` `affine_erase`** |
| **Multi-Seed Randomized-HMR `K.Sim`** | `6` seeds `(42..505)` × `6,175` inputs | **PASS:** `0` qubit, scratch, or phase mismatches |
| **Exhaustive QHDL `BitSim` (Full Domain)** | ALL `3,133,452` inputs (`Q = 36`) | **PASS (`6.39s`):** `failures = 0`, `margin = 40,032,813` (`worst_x = 3171`), `max_ratio = 0.9990149192`, `x_restored = True`, `scratch_clean = True` |
| **Multi-Seed Random-HMR QHDL `BitSim`** | `6` seeds `(42..505)` × `8,192` inputs | **PASS:** `x_restored = True`, `scratch_clean = True` |
| **Exhaustive Symbolic `branches.proof_batch`** | ALL `2^3 = 8` `BIT_INVERT` branches (`{288, 289, 290}`) × ALL `3,133,452` inputs | **PASS (`65.24s`):** **`residual_signs = 0`**, `input_restored = True`, `scratch_clean = True` |
| **KMB v2 Binary Round-Trip (`binary.encode`)** | [`invsqrt.kmb`](invsqrt.kmb) | **PASS:** `199,285` B, `ver = 2`, `Q = 36`, `nbits = 1,199`, `nregs = 1`, byte-exact match |
| **Isolated `main_opt_q36.py` Verification** | All 4 `BM_TAIL` modes (`exact, j3=dm1, j6=low1, j3+j6`) + `w21 C=4` gross delta | **PASS:** `6`-seed `K.Sim` `0` errors across all 4 modes; exact `-11.25 T` gross `C=4` delta verified |

### Deliverable SHA-256 Hashes (`architecture/q35_m7_div12/`)

| File | Size (B) | SHA-256 |
|---|---:|---|
| [`main_opt_q36.py`](main_opt_q36.py) | `13,037` | `b622a98ab0edae8fc3f9a39186c3ad22c4654b66ce714fd0764547e5787c6ad5` |
| [`end_opt_q36.py`](end_opt_q36.py) | `2,602` | `80b87e813b106d79fc1d4ff4723d213e2587b195aa876ccfde0012da681f6a0b` |
| [`build_q36_champion.py`](build_q36_champion.py) | `10,888` | `5d14a76c19e75ca7e323e2a3347f23089d463e13599611fd658eab4dfdd0b0c9` |
| [`invsqrt.kmx`](invsqrt.kmx) | `247,638` | `e1baf16af54adeb7b6c4479159d04f6ab01dffcfffe20c5dc2cfbca9f50ec296` |
| [`invsqrt.kmb`](invsqrt.kmb) | `199,285` | `4e6d901aec7bbfbf2685bdb9dd44e29fd10fd3daa416da7e0780af1307c130fb` |
