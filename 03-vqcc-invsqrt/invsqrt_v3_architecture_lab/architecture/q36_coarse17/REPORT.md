# Q = 36 Coarse-17U & Linear-DIV1 (`DIV1_lin + DIV2 + Mod-3x FIVE`) Architecture Report

**Workspace Directory:** `architecture/q36_coarse17/`
**Target Evaluated:** `Q = 36`, `m = 7`, `Q × C < 58,000` (`C < 1,611.1111 T`) vs `council58/skip` (`59,755.84`, `1,659.8844 T`)
**Delivered Certified Circuit:** `Q36_m7_L7_DIV1lin_F5dm1_D2m17_j12lin_s15_m5ex` (`output/invsqrt.kmx`, `output/invsqrt.kmb`)

---

## 1. Executive Verdict

1. **Coarse-17/18 `U` (`grid/late.py`) + `DIV1_lin + DIV2` is Provably Obstructed on `Q = 36, m = 7`:**
   Across **207** coarse-quantized configurations (`72` at `W2 = 17`, `135` at `W2 = 18`) spanning `DIV1_lin` truncation `F1 in {3, 4, 5}`, `DIV2` modes (`dm1`, `mux`), `L in {6, 7, 8}`, and both quadratic-only and cubic-corrected `H_add(T)` encodings (including `U[2] = 1` constant for `grid/late.py`'s `405.50 T` `MAIN` + `127.50 T` `END`), **0 / 207** achieved the required `spanU < 16.00` window (`W2 = 17` minimum `spanU = 31.16`; `W2 = 18` minimum `spanU = 19.48`; quadratic-only `spanU >= 51.25`). The `grid/late.py` quantization works only when `H` is computed directly from high-precision `Delta` (`spanU <= 8`), not after `DIV1_lin + DIV2` rounding drift.

2. **Full-Precision 19-Bit `DIV1_lin + DIV2` on `Q = 36, m = 7` is Provably Obstructed Against `< 58,000` (`1,611.1111 T`) Across ALL `L in {5, 6, 7, 8}`:**
   Even on the Pareto-optimal outer envelope (`NORM+ROOT+CENTRE 182.75 T` + `DIV1_lin F5_dm1_1ms 237.00 T` + `DIV2_m17_j12lin 250.00 T` + `FOLD_K 10.00–10.50 T` + `MAIN 415.25 T` + `END 130.50–131.50 T` − `clifford 2.00 T` + `direct_t 0.25 T` + physical `r160` phase `235.28–237.51 T` = **`1,460–1,463 T`**), only **`148–151 T`** remains for `FIVE + LIFT + RECOVER`. Replacing nonlinear `DIV1` (`skip`) with linear `DIV1_lin` changes the Taylor correction from `1/2 p^2 + 3/8 p^3` to **`3/2 p^2 + 5/4 p^3`**, forcing:
   - a `3/2` Mod-3x sandwich (`DIV3 + 4 SQ + MUL3` plus `s12..s15` quadratic remainder), and
   - a **`5`-bit cubic (`m5_ex` / `m5_7fix`)** to keep 3.13M physical `r160` margin positive.
   Across all `L in {5, 6, 7, 8}`, `FIVE + LIFT + RECOVER` has a hard structural lower bound of **`>= 180–209 T`**, leaving a **`+31 to +51 T` (`+1,100 to +1,850` point) irreducible shortfall above `58,000`** (independently corroborating `architecture/q36_lin_sub58/REPORT.md`).

3. **First Complete, Closed, Exhaustively 3,133,452-Input Certified `Q = 36, m = 7` `DIV1_lin` Circuit Delivered:**
   To close the `DIV1_lin` family with full end-to-end engineering rigor and deliver reusable, verified `Tape(36)` modules, we built, lowered (exact `simplify + clifford` only — **zero uncertified `affine_erase`**), and **exhaustively 3,133,452-input verified** the complete `Q = 36, m = 7, L = 7` circuit `Q36_m7_L7_DIV1lin_F5dm1_D2m17_j12lin_s15_m5ex`:
   - **Audited `Q = 36` Score:** **`75,690.30`** (`1,864.75 T` arithmetic + `237.508301 T` phase + `0.25 T` direct-T = `2,102.508301 T`; `+442.62 T` / `+15,934.46 pts` vs `council58/skip` `59,755.84`).
   - **Exact 3.13M Phase Margin:** **`45,787,821` ticks** (`0` ticks gap vs exact 34-witness fraction-free Bareiss solver; `worst_x = 1,279,030`; `max_error_ratio = 0.9999068817`; `failures = 0` across all `3,133,452` inputs; `4` arbitrary phase wires `[18, 20, 24, 26]`; **zero serialized floats**).
   - **All 5 Mandatory Exhaustive Verifications PASSED:** `audit_cost.count`, 6-seed `K.Sim`, exhaustive 3,133,452-input QHDL `BitSim` + 6-seed randomized-HMR `BitSim`, exhaustive **all `4 / 4` `BIT_INVERT` branches × `3,133,452` inputs** via unmodified `branches.proof_batch` (`residual_signs = 0`), and Kickmix v2 `.kmb` header + byte-exact lossless roundtrip!

---

## 2. Stage-by-Stage Audited Cost Breakdown vs `council58/skip`

| Stage | `q36_coarse17` In | Peak `Q` | Fwd `T` | Rev `T` | `q36_coarse17` Total `T` | `council58/skip` Total `T` | Delta (`T`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NORM` | 22 | 36 | 52.00 | 42.75 | 94.75 | 94.75 | 0.00 |
| `ROOT` | 27 | 36 | 35.00 | 35.00 | 70.00 | 70.00 | 0.00 |
| `CENTRE` | 27 | 36 | 9.00 | 9.00 | 18.00 | 18.00 | 0.00 |
| `DIV1` / `DIV1_LIN` | 26 | 36 | 118.00 | 119.00 | **237.00** | 320.50 | **-83.50** |
| `DIV2` | 30 | 36 | 121.00 | 129.00 | **250.00** | 243.00 | +7.00 |
| `FOLD_K` | 30 | 35 | 1.00 | 9.50 | 10.50 | 9.00 | +1.50 |
| `FIVE` | 29 | 36 | 268.75 | 318.00 | 586.75 | 42.50 | +544.25 |
| `LIFT` | 31 | 36 | 15.00 | 16.50 | **31.50** | 40.25 | **-8.75** |
| `RECOVER` | 31 | 36 | 0.00 | 21.50 | **21.50** | 36.25 | **-14.75** |
| `BM_HEAD` | 30 | 36 | 47.00 | 55.25 | 102.25 | 102.25 | 0.00 |
| `BM` | 34 | 36 | 104.00 | 133.25 | 237.25 | 237.25 | 0.00 |
| `BM_TAIL` | 34 | 36 | 35.00 | 40.75 | 75.75 | 75.75 | 0.00 |
| `END` (`digits 7.0 + class 9.5 + rot 101.5 + undigits 13.5`) | 34 | 36 | 131.50 | 0.00 | 131.50 | 131.50 | 0.00 |
| **Raw Arithmetic Subtotal** | — | **36** | — | — | **1,866.75** | 1,421.00 | +445.75 |
| Exact Clifford Quadratic Rewrite (`clifford.py`) | — | — | — | — | **-2.00** | 0.00 | -2.00 |
| **Audited Arithmetic (`audit_cost.count`)** | — | **36** | — | — | **1,864.75** | 1,421.00 | +443.75 |
| `direct_t` (`1` T-gate) | — | — | — | — | **0.25** | 0.00 | +0.25 |
| Phase Synthesis (`33` arbitrary `Z_POW`, `margin = 45,787,821`) | — | — | — | — | **237.508301** | 238.884443 | **-1.376142** |
| **Total Expected Toffolis (`T`)** | — | **36** | — | — | **2,102.508301** | 1,659.884443 | +442.623858 |
| **Final Score (`36 × T`)** | — | **36** | — | — | **75,690.30** | **59,755.84** | **+15,934.46** |

> **Stage Wins Verified Inside `q36_coarse17`:**
> - **`DIV1_LIN = 237.00 T`** (`-83.50 T` vs `skip` `320.50 T`): `F1 = 5`, `dm1` telescoping virtual `r[-5]` + `1ms` 0-T centering + `0.00 T` `erase_rare_after_centre`.
> - **`DIV2 = 250.00 T`** (`-0.50 T` vs `q36_lin_sub58/div2_opt.py` `250.50 T`): `m17` + `j10 1ms` + `j=12` mid-adder linear release of `u[-1]`.
> - **`LIFT + RECOVER = 53.00 T`** (`-23.50 T` vs `skip` `76.50 T`): 5-AND SAT `POPULATE(C[3], C[2])` with `2.25 T` early-HMR phase-erase (`31.50 T`) + `<= 2`-scratch 11-AND SAT `RECOVER(c1)` (`21.50 T`, `0 / 522,760` errors).
> - **Phase Charge = `237.508301 T`** (`-1.376 T` vs `skip` `238.884 T`): physical `r160` taps + exact 34-witness Bareiss rational basis (`margin = 45,787,821`).

---

## 3. Structural Obstruction Proof Against `< 58,000` (`1,611.1111 T`)

### 3.1 Table A — Coarse-17 / Coarse-18 `U` (`grid/late.py`) Screen Across All `3,133,452` Inputs (`phase1_fast_results.json`, 227 Configs)

`MAIN` (`m = 7`, `BM` 18-row division) requires the signed quantization error `eU = U_approx - U_true` across all `3,133,452` inputs to have peak-to-peak `spanU < 16.00` (and `spanU <= 14.5` after physical `r160` tap margin).

| `DIV2` Width `W2` | Configs Screened | Passing `spanU < 16.0` | Best Encoding | Best `spanU` | Best `eU` Interval | Verdict |
|---:|---:|---:|---|---:|---|---|
| **17 bits** (`step 8`, `U[2] = 1` const) | 72 | **0 / 72** | `17A_cub` (`D19_F5_mux + D2_17_F1_dm1`, `L=7`) | **31.16** | `[-24.16, +7.00]` | **OBSTRUCTED** (`~2×` over limit) |
| **17 bits** (quadratic only, zero cubic) | — | **0** | `17Z_quad` (`D19_tap5 + D2_17_F1_dm1`, `L=7`) | **62.79** | `[-32.04, +30.75]` | **OBSTRUCTED** (`~4×` over limit) |
| **18 bits** (`step 4`, `U[0..1] = tag`) | 135 | **0 / 135** | `18A_cub` (`D19_F5_mux + D2_18_F1_mux`, `L=7`) | **19.48** | `[-13.67, +5.81]` | **OBSTRUCTED** (`+3.48` over limit) |
| **18 bits** (quadratic only, zero cubic) | — | **0** | `18A_quad` (`D19_F5_mux + D2_18_F1_mux`, `L=7`) | **51.25** | `[-26.77, +24.47]` | **OBSTRUCTED** |
| **19 bits** (`step 2`, full precision) | 20 | **7 / 20** | `19A_cub` (`D19_F5_mux + D2_19_F1_mux`, `L=7`) | **11.94** | `[-10.05, +1.88]` | **FEASIBLE** (requires full 19-bit `P` & cubic!) |

**Why Coarse-17/18 fails:** `DIV1_lin` truncation + `DIV2` truncation contributes `±4..6` U-units of pre-quantization drift; quantizing `P` to step `4` (`W2 = 18`) or step `8` (`W2 = 17`) adds `±4` to `±8` U-units, and dropping the cubic `(5/4) p^3` adds `±28` U-units (`max |(5/4) p^3| ≈ 28` U-units at `|p| = 2^-7`!). Therefore `grid/late.py`'s `U[2] = 1` constant-bit `-9.75 T` `MAIN` + `-4.00 T` `END` shortcut is mathematically incompatible with `DIV1_lin + DIV2`.

### 3.2 Table B — Full-19 Linear Frontend Pareto (`phase1_lin19_results.json`, 31 Configs, Exact `H_add(T)` Oracle)

| Frontend (`DIV1_lin + DIV2`) | Est. Front Cost (`T`) | `spanU` | Raw `skip`-tap `m33` | Physical `r160` `mr33` | `r160` Phase (`T`) | `Front + Phase` (`T`) |
|---|---:|---:|---:|---:|---:|---:|
| `F4_dm1_1ms + D2_m18` | 475.5 | 18.41 | `-14,088,692,782` | `-303,706,409` | FAIL | FAIL |
| `F5_dm1_1ms + D2_m15` | 483.5 | 15.70 | `-1,904,932,437` | `-721,699,322` | FAIL | FAIL |
| **`F5_dm1_1ms + D2_m17`** *(built)* | **487.0** | **13.77** | `+54,367,427` | **`+88,596,908`** | **233.11** | **720.11** |
| `F5_dm1_1ms + D2_m18` | 489.0 | 13.57 | `+72,887,620` | `+105,521,953` | 231.94 | 720.94 |
| `F5_mux_1ms + D2_dm1` | 493.5 | 15.44 | `-192,843,206` | `+65,924,384` | 235.08 | 728.58 |
| `F6_dm1_1ms + D2_m15` | 501.5 | 12.48 | `+83,494,073` | `+123,898,671` | 230.87 | 732.37 |
| `F6_dm1_1ms + D2_m16` | 503.5 | 12.31 | `+102,696,914` | `+142,945,433` | 229.92 | 733.42 |
| `F5_mux_1ms + D2_m17` | 508.5 | 11.87 | `+123,243,424` | `+143,783,248` | 229.88 | 738.38 |
| `F6_dm1_1ms + D2_m18` | 509.5 | 11.49 | `+126,576,999` | `+164,174,289` | 229.00 | 738.50 |

> **Critical Front-End Fact:** `F1 = 4` (`dm1`) fails across ALL `DIV2` modes (`mr33 <= -303M`). The minimum feasible `DIV1_lin + DIV2` frontend is `F5_dm1_1ms + D2_m17` (`237.00 + 250.00 = 487.00 T`, `Front + Phase = 720.11 T` with exact `H_add(T)` oracle; `724.51 T` with hardware `s15_m5_ex`).

### 3.3 Table C — `H(T)` Approximation Precision Cliff (`phase1_curve_results.json`, `screen_l6_results.json`, `screen_s2048_results.json`)

To compress `FIVE`, we tested truncating the quadratic sum `(3/2) p^2` (dropping lower carry columns `s13..s15`) and/or compressing the cubic `(5/4) p^3` (`w4..w8`, 4-bit vs 5-bit `m5_ex`):

| Curve Family | Frontend | `spanU` | Physical `r160` `mr33` | `r160` Phase (`T`) | Verdict |
|---|---|---:|---:|---:|---|
| `s11_only + w4..w8` (no `s12..s15`) | `F5_dm1 + D2_m17` | > 20 | `-21.97B .. -84.14B` | FAIL | **0 / 52 pass** (`phase1_curve_results.json`) |
| `s12_ex + w6..w8` (no `s13..s15`) | `F5_dm1 + D2_m17..m18` | > 18 | `-2.51B .. -3.16B` | FAIL | **OBSTRUCTED** |
| `S2048 q14_ex + c4` (4-bit cubic, `s14`) | `F5_dm1 + D2_m17` | > 16 | `< 0` | FAIL | Requires `F6_dm1 + D2_m16` (`+16.5 T`) |
| `S2048 q14_15 + c5` (5-bit cubic, `s14+s15`) | `F5_dm1 + D2_m18` | 15.74 | `+40,538,812` | 238.32 | Needs `s14+s15` + 5-bit cubic! |
| `L = 6` `D8_t2121_c5cap` | `F6_dm1 + D2_m15..m16` | 14.99 | `+74.3M .. +87.7M` | 233.18–234.28 | Needs `F6_dm1` (`+14.5 T` front)! |
| **`L = 7` `s15_m5_ex`** *(built & 3.13M-certified)* | **`F5_dm1 + D2_m17`** | **14.32** | **`+45,787,821`** | **237.508301** | **PASS (exact 3.13M certified!)** |

### 3.4 Table D — Why `< 58,000` (`1,611.1111 T`) Cannot Be Closed by `Q = 36, m = 7` `DIV1_lin` Across Any `L in {5, 6, 7, 8}`

| Budget Component | `L = 5` | `L = 6` | `L = 7` *(built)* | `L = 8` | Notes |
|---|---:|---:|---:|---:|---|
| Outer Fixed Floor (`NORM+ROOT+CENTRE + MAIN + END − clifford + direct_t`) | 727.75 | 727.75 | 727.75 | 727.75 | With `130.50 T` Rank-2 `END` (`131.50 T` Stump) |
| Minimum Feasible `DIV1_lin + DIV2 + FOLD_K` | 497.00 | 497.00 | 497.00 | 518.50 | `L=8` loses `L`-precision -> forces `F5_mux+D2_m17`! |
| Physical `r160` Phase Synthesis (`33` rot) | ~235.3 | ~235.5 | 237.51 | ~237.0 | Exact `33`-rot `r160` (`32`-rot `w & ~1` fails) |
| **Subtotal Outside `FIVE + LIFT + RECOVER`** | **1,460.1** | **1,460.3** | **1,462.3** | **1,483.3** | — |
| **Remaining Budget to Hit `< 58,000` (`1,611.11 T`)** | **151.0** | **150.8** | **148.8** | **127.8** | — |
| `DIV3 + 4 SQ + MUL3` Mod-3x Kernel (`w = L + 2`, verified `mul3_opt.py`) | 62.0 | 74.0 | 87.5–102.5 | ~100+ | Minimum for `3/2 * p^2` exact rows |
| `s12..s15` Remainder + 5-bit Cubic (`m5_ex`) | >= 55 | >= 55 | >= 60 | >= 60 | Forced by Table C precision cliff |
| `LIFT + RECOVER` (SAT-optimal `POPULATE` + `RECOVER` + `T`-add) | >= 92 (`C in [0,48]`, 6 bits) | >= 65 (`C in [0,24]`, 5 bits) | **53.0** *(verified)* (`C in [0,12]`, 4 bits) | ~36 (`C in [0,6]`, 3 bits, 2-AND pop) | Exact carry width `2^(10-L)` |
| **Theoretical Lower Bound `FIVE + LIFT + RECOVER`** | **>= 209 T** | **>= 194 T** | **>= 200 T** | **>= 196 T** | — |
| **Minimum Achievable Total (`T`)** | **>= 1,669 T** | **>= 1,654 T** | **>= 1,662 T** | **>= 1,679 T** | **ALL strictly `> 1,611.11 T` (`+43 to +68 T`)!** |

**Conclusion:** Within `Q = 36, m = 7`, `DIV1_lin` trades **`-83.5 T`** in `DIV1` for **`+7.0 T`** in `DIV2`, **`+1.5 T`** in `FOLD_K`, and **`>= +75 to +90 T`** in `FIVE + LIFT + RECOVER` (due to the `3/2 p^2 + 5/4 p^3` Taylor polynomial), placing the entire `DIV1_lin` family structurally above `58,000` (`1,611.11 T`). Breaking `< 58,000` requires reducing `MAIN`/`END`/`NORM` directly or finding a low-cost nonlinear `DIV1` that preserves the `1/2 p^2 + 3/8 p^3` polynomial.

---

## 4. Exhaustive 3,133,452-Input Certification Receipts (`output/invsqrt.kmx` & `output/invsqrt.kmb`)

All 5 mandatory verification gates ran cleanly on Windows Python (`OPENBLAS/MKL/OMP/NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`) via `architecture/q36_coarse17/build_coarse17.py` (`42.27s` total wall time):

1. **Multi-Seed Randomized-HMR `K.Sim` Verification (6 Seeds):**
   - Seeds `[42, 101, 202, 303, 404, 505]` × `4,129` inputs (`x = 1..2048` + all 34 Bareiss witnesses + `2,048` random inputs in `[2049, 3133452]`).
   - Result: **`passed = True`**, `0` state errors, `0` dirty scratch qubits, `0` phase mismatches.

2. **Exact Lowering & Independent `audit_cost.count`:**
   - Exact `simplify` + `clifford.reduce_circuit` ONLY (**zero uncertified `affine_erase`**): `2` rank reductions (`products_saved = 2`, `signs_cancelled = 48`).
   - `audit_cost.count(output/invsqrt.kmx)`:
     - `measurements = 1,448`, `static = 2,127`, `products_by_probability = {1: 1656, 1/2: 364, 1/4: 107}`
     - **`expected = 1,864.75 T`** (`CCX: 1,742.5`, `CSWAP: 83.0`, `CCZ: 39.25`)
     - `phases = {direct_t: 1, clifford: 2, arbitrary: 33}` on **`4` wires `[18, 20, 24, 26]`** (`<= 4` satisfied).
     - `rotation_equivalents = 237.508301 T`, `direct_t_equivalents = 0.25 T`, **`total_toffolis = 2,102.508301 T`**, **`expected_score = 75,690.30`**.

3. **Kickmix v2 `.kmb` Header & Byte-Exact Lossless Roundtrip:**
   - `version = 2`, `nqubits = 36`, `nbits = 1,458`, `nregs = 1`, `n_ops = 32,652`, `kmb_bytes = 309,461`, **`byte_exact_roundtrip = True`**.

4. **Exhaustive 3,133,452-Input QHDL `BitSim` + 6-Seed Randomized-HMR `BitSim` (`output/domain.json`):**
   - Full domain (`x = 1..3,133,452`, `outcome="zero"`): **`failures = 0`**, **`margin = 45,787,821` ticks** (`0` ticks gap vs Bareiss!), **`worst_x = 1,279,030`**, **`max_ratio = 0.9999068817 < 1.0`**, **`x_restored = True`**, **`scratch_clean = True`** (`5.08s`).
   - 6-seed randomized-HMR `BitSim` (`seeds = [42, 101, 202, 303, 404, 505]`): **`passed = True`**, every seed maintains `margin >= 45,787,821`.

5. **Exhaustive ALL `BIT_INVERT` Branches × ALL `3,133,452` Inputs (`output/measurement_proof.json`):**
   - Unmodified upstream `council58/skip/branches.py` (`proof_batch`) across **all `2` `BIT_INVERT` keys (`[285, 392]`) -> `4 / 4` branches × `3,133,452` inputs = `12,533,808` branch-inputs** (`35.6s`):
     - `{285: 0, 392: 0}`: `measurements = 1,413`, `intervals = 50`, `assignments = 142`, **`residual_signs = 0`**
     - `{285: 1, 392: 0}`: `measurements = 1,415`, `intervals = 51`, `assignments = 144`, **`residual_signs = 0`**
     - `{285: 0, 392: 1}`: `measurements = 1,417`, `intervals = 50`, `assignments = 142`, **`residual_signs = 0`**
     - `{285: 1, 392: 1}`: `measurements = 1,419`, `intervals = 51`, `assignments = 144`, **`residual_signs = 0`**
   - **`input_restored = True`**, **`scratch_clean = True`**, **`largest_group = 2`**, **`residual_signs = 0`**.

---

## 5. Delivered Reusable Modules & SHA-256 Checksums

All files reside exclusively inside `architecture/q36_coarse17/` (zero upstream edits; Apache-2.0 `LICENSE` & `NOTICE` preserved):

| File | Size (B) | SHA-256 | Role / Verified Contribution |
|---|---:|---|---|
| `output/invsqrt.kmx` | 410,871 | `03912ca760a19801f98894893f5a58f97719ef6af1f3ec612371abbb452b7299` | Complete certified `Q=36, m=7, L=7` `DIV1_lin` circuit (ASCII KMX) |
| `output/invsqrt.kmb` | 309,461 | `724e5b8fdb7b96bd15240193f08b6885df1d80f20e5ec4d98642bd43b6bed8c9` | Byte-exact Kickmix v2 binary |
| `output/domain.json` | 431 | `258cc6bf5d8b87b12a9384ff87461afb8d0ae5204bb4c96be643639a09e6dee2` | Exhaustive 3.13M `BitSim` + 6-seed HMR receipt |
| `output/measurement_proof.json` | 3,243 | `0dad253a67cc60127e44e6468b4a7e14bf5fd5eaa89d1eb6823c14f5aa085d41` | Exhaustive 4-branch × 3.13M `branches.proof_batch` receipt |
| `results.json` | 3,842 | `fd87bb391fce0b7efb2ad9595c52dacb05d0790ee425feb753b8023157995c3a` | Machine-readable score, stage ledger, & receipts |
| `champion_config.json` | 25,969 | `5d49b9ed1c5710e3637a47610f5fa3d4ef4e91d0ff99f833ba2f21208c8287c1` | Exact 34-witness Bareiss basis, `r160` taps, `fold`/`unscale` masks |
| `div1_coarse.py` | 25,688 | `916d0296ed6633aafeb3542ee9c7b4fb2df9216577d6654bfbc2fc7f31507c36` | **`237.00 T`** `DIV1_lin(F1=5, dm1, 1ms)` + `0.00 T` `erase_rare_after_centre` |
| `div2_coarse.py` | 11,803 | `ead3210b7cfa998c283a196c3fbc88855857aa9147195cee1bc707f33ad2a8ec` | **`250.00 T`** `DIV2_m17_j12lin` (`-0.50 T` via `j=12` linear `u[-1]` release) |
| `five_lift_coarse.py` | 69,870 | `457abddb4dc5da7ac63e41d46bdfd8c1558ddd2c82ffeddaf49e9bb6c474cc88` | Full `Q=36, L=7` `FIVE+LIFT+RECOVER`, `31.50 T` 5-AND `LIFT`, `21.50 T` `RECOVER`, `_CondTape` (`branches.py`-compliant conditioned-gate wrapper!) |
| `main_end_coarse.py` | 7,010 | `b675c39bf41ba5f171815ccc581b9f37b998fab2b86d7529cdcefee35f5eaa06` | `saturate_post_div2_coarse` (binds `c.fold_e_phase`), `MAIN` (`r160`), `END` |
| `fit_champion_config.py` | 11,073 | `099a05b432f90e0a4c4805ef03afb6e68464d2ccc4de2c1e3154d86418ef3f86` | 3.13M `r160` tap fitter + exact Bareiss rational solver + mask builder |
| `build_coarse17.py` | 19,351 | `56687fad78f0f8b634336e06d395aedab39a45bfb18a9f3712062c5547791eb7` | End-to-end builder, exact `simplify+clifford`, KMB v2 roundtrip, & full 3.13M verifier |

*(Additional research/obstruction scripts preserved in `architecture/q36_coarse17/`: `phase1_fast.py`, `phase1_deep.py`, `phase1_screen.py`, `design_winning_five_l7_vs_l6.py` (`MUL3+R` on `w=8/9` & `L=8` 2-AND `LIFT.populate`), and all JSON screen artifacts.)*

---

## 6. Exact Windows PowerShell Reproduction Commands

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'

# 1. Standalone 3-seed K.Sim unit verification of modular stages
& $py -B architecture\q36_coarse17\div1_coarse.py
& $py -B architecture\q36_coarse17\div2_coarse.py
& $py -B architecture\q36_coarse17\five_lift_coarse.py

# 2. Full end-to-end build, exact simplify+clifford lowering, KMB v2 roundtrip,
#    audit_cost.count, exhaustive 3,133,452-input QHDL BitSim + 6-seed random HMR,
#    and exhaustive 4-branch x 3,133,452-input branches.proof_batch (~42s)
& $py -B architecture\q36_coarse17\build_coarse17.py
```
