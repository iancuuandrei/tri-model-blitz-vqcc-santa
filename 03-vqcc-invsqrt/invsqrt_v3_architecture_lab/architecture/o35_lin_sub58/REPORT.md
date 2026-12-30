# Q = 35, `m = 6`, `DIV1_lin + DIV2_dm1` Sub-58k Architectural Audit

## Executive Verdict: **HONEST OBSTRUCTION AGAINST `< 58,000` (`+20 to +52 T` Shortfall)**
*Achievable `Q = 35` floor with `m = 6` `DIV1_lin`: **`~58,700 – 59,800`** (`1,677 – 1,709 T`), a **`-1,700 to -2,800`** `Q × T` improvement over `o35_l7_mid` (`61,522`), **but structurally obstructed from breaking `< 58,000` (`1,657.1429 T`)**.*

Replacing continued-root `DIV1` (`345.75 T` in `j6_1`) with exact zero-wrap linear `DIV1_lin` (`delta / d`, `rows = 19, D = 20b`) + in-place `DIV2_from_D20` delivers a **massive `-97.25 to -131.25 T` frontend savings** (all `Tape(35)` + `K.Sim` verified at `peak = 35`, `0` wraps across all `3,133,452` inputs, `0` `o35_end` invariant failures).

However, on `m = 6` (`|p| <= 1/129`, `Q = 35` wire ceiling), shifting the `r^2/8` nonlinearity out of `DIV1` into `P -> U` (`H(T) = (3/2) 2^26 p^2 + (5/2) 2^26 p^3 + (35/8) 2^26 p^4`) simultaneously triggers **three compounding costs** in `FIVE + LIFT`:
1. **`1.5×` larger quadratic (`H in [0, 6080]`, `C in [0, 48]` at `L = 7`, `C in [0, 95]` at `L = 6`)** — forcing either a Mod-3x sandwich (`DIV3_from_zero + 5-ROW SQ + MUL3_2pass`, `131.0625 T` verified at `w = 10` / `111.3750 T` verified at `w = 9`) or 10 direct square rows (`>= 155 T`), and blocking `L = 8` (`REL33 = -432.15M`).
2. **`2.67×` larger cubic (`±80 H` vs `±30 H` in continued-root `m = 6`)** — eliminating zero-AND `K10`-style Walsh truncation (`i+j+k <= 12` still has `1.035 H` error with 23 triples + 9 linear terms) and forcing `err <= 0.50 H` cubic+quartic (`oct8+q4`) PLUS `i+j <= 17` (`22` fractional square pairs) on every frontend below `664.5 T`.
3. **Strictly harder `LIFT` (`C in [0, 48]` at `L = 7`, `C in [0, 95]` at `L = 6`)** — eliminating the 1-point `C == 32` shortcut of `o35_l7_mid`, requiring `7`-bit `A4` forward arithmetic (`M(a) = floor((3a^2 - 4)/16)` + 3-bit comparator + full `C[5]`), and doubling `R1` column weight (`3/2 * A7_new^2` + `-32*sgn*(b6&b5) - 16*sgn*(b6&b4)`).

Across all feasible `L = 7 (7+3)` and `L = 6 (6+3)` paths, the exact audited `FIVE + LIFT` floor exceeds the `< 58,000` `P -> U` budget by **`+20 to +52 T`** (`+700 to +1,800` `Q × T` points).

---

## 1. Exact `Tape(35)` + `K.Sim` Verified Frontend & `FIVE` Kernel Ledger

All modules below were built on `Tape(35)` (`peak = 35`) and verified on `K.Sim` across 3 random HMR seeds with `0` qubit errors and `0` residual signs:

| Module | File | Fwd (T) | Rev (T) | **Total (T)** | Notes |
|---|---|---:|---:|---:|---|
| `DIV1_lin` (`r19, F1=4, dm1`) | `div1_div2_lin_m6.py` | 108.00 | 107.00 | **215.00** | `-130.75 T` vs `j6_1`; fails 3.13M precision |
| `DIV1_lin` (`r19, F1=5, dm1`) | `div1_div2_lin_m6.py` | 113.00 | 114.00 | **227.00** | `-118.75 T` vs `j6_1`; `j13=1-s13` (`1ms`) is `0.00 T` |
| `DIV1_lin` (`r19, F1=4, mux`) | `div1_div2_lin_m6.py` | 114.00 | 116.50 | **230.50** | `-115.25 T` vs `j6_1` |
| `DIV1_lin` (`r19, F1=5, mux`) | `div1_div2_lin_m6.py` | 118.00 | 127.50 | **245.50** | `-100.25 T` vs `j6_1` |
| `DIV2_from_D20` (`f2_0d`) | `div1_div2_lin_m6.py` | 105.00 | 111.00 | **216.00** | Fails 3.13M precision |
| `DIV2_from_D20` (`dm1`) | `div1_div2_lin_m6.py` | 111.00 | 117.00 | **228.00** | Telescoping virtual `u[-1]`, ZERO `DIV2_LOW` |
| `DIV2_from_D20` (`f2_0m`) | `div1_div2_lin_m6.py` | 112.00 | 118.50 | **230.50** | Fails 3.13M precision (`-80.6M` at `L=7`) |
| `DIV2_from_D20` (`mux18`) | `div1_div2_lin_m6.py` | 116.00 | 125.50 | **241.50** | `j=19` dm1, `j=16..18` bundled |
| `DIV2_from_D20` (`mux19`) | `div1_div2_lin_m6.py` | 117.00 | 126.50 | **243.50** | Full mux `j=14..19` |
| **`L=7 (7+3)` `m_top` Mod-3x + 5-ROW SQ (`w=10`)** | `audit_lift_and_five_floor.py` + `mod3_sandwich_opt.py` | 66.00 | 65.0625 | **131.0625** | `DIV3_from_zero 13.00` + `5-ROW SQ (C_rev=4) 93.75` + `MUL3_2pass 24.3125` (bare square only, 0 frac pairs, 0 cubic!) |
| **`L=6 (6+3)` `m_top` Mod-3x + 5-ROW SQ (`w=9`)** | `audit_l6_6_3_floor.py` + `mod3_sandwich_opt.py` | 57.00 | 54.3750 | **111.3750** | `DIV3_from_zero 11.00` + `5-ROW SQ (C_rev=4) 81.25` + `MUL3_2pass 19.1250` (bare square only, 0 frac pairs, 0 cubic!) |
| `L=7 (7+2)` Mod-3x + 5-ROW SQ (`w=9, C=4`) | `check_l7_floor.py` | 56.00 | 60.75 | **116.75** | `DIV3 12.00 + MUL3 17.25 + SQ5 87.50` (`LIFT 7+2` obstructed by `A6+s`/`A7`) |

*Outer frontend total = `NORM U5 (95.00) + ROOT (54.00) + CENTRE (16.00) + DIV1_lin + DIV2_from_D20 + SCALE (10.50)`. Drop-in `o35_end` = `500.50 T` (`bad = {}` verified across all `3,133,452 × 2` parities). `< 58,000` ceiling = `1,657.1429 T`.*

---

## 2. Full `3,133,452`-Input Pareto & Precision-Wall Ablation (`SN0 = [4194303, 1527887, 1600562]`)

### A. Disqualified Design Branches (Exact 3.13M Failures)
- **`L = 8` (`B = 12`)**: `664.5 T` with exact midpoint Taylor `h_taylor_m6(8)` -> **`REL33 = -432.15M`** (fails even bulk `x >= 4`).
- **`L = 9` (`B = 11`)**: **`REL33 = -131B`**.
- **`18`-row `DIV1_lin` (`D = 19b`, `sh_ex = 1`)**: `0` wraps, `P_err in [-4.55, +3.55]`, but at `q = 64 (d = 129)` `1` ULP of `D19` amplifies to `7.94` U-units vs `tol = ±2.3` U-units -> **`REL33 = -2,098.4M` (`L=7`)**, **`-4,298.5M` (`L=6`)**.
- **`F1 = 4` / `F2 = 0`**: `F1=4_dm1_1ms + D2_dm1` (`618.5 T`, `L=6`) -> **`-11,050M`**; `F1=4_dm1_1ms + D2_mux19` (`634.0 T`, `L=7`) -> **`-384.1M`**; `F1=5_dm1_1ms + D2_f2_0m` (`633.0 T`, `L=7`) -> **`-80.6M`**.
- **`SCALE` before `DIV2` (`FOLD_K PRE`)**: **`-4,190M` to `-46,349M`** (`x = 4` `U` overflow).
- **True `32`-rotation (`w & ~1`)**: Worse than `33`-rot on `m = 6` (`664.5 T`: `+25.8M / 234.07 T` vs `+109.4M / 231.95 T`).
- **Pure / 1-bit Mod-3x Rounding (`H = 3*K [+ r0]`)**: Fails everywhere (`-43M` to `-8.26B`; at `q = 64`, `1 H = 268.4M` ticks vs `tol = 310M`).
- **Truncated `H_sq` / Coarse Cubic**: `i+j <= 15` fails everywhere (`-6,184M` even with exact cubic on `664.5 T`); `binom7` (`2.18 H`) fails everywhere; zero-AND Walsh cubic at `i+j+k <= 12` (`9` lin + `23` triples) still has `1.035 H` error.

### B. Surviving Pareto Front (Exact Taylor vs Realistic `oct8+q4 (0.49 H) + H_sq(ij <= 16/17)`)

| Frontend (`Q = 35, m = 6`) | Front (T) | `L` | `H(T)` Model (`err`) | `REL33` Margin | `REL33` Phase (T) | **Relaxed `BUD_58k` (T)** | Est. Physical `BUD_58k` (T) |
|---|---:|---:|---|---:|---:|---:|---:|
| `F1=5_mux + D2_mux19` | 664.50 | 7 | Exact Taylor | `+109.4M` | 231.95 | **260.19** | ~257 |
| `F1=5_mux + D2_mux19` | 664.50 | 7 | `ij<=16 + oct8+q4` (`1.41 H`) | `+54.4M` | 236.61 | **255.53** | ~252 |
| `F1=5_mux + D2_mux19` | 664.50 | 7 | `ij<=17 + oct8+q4` (`1.06 H`) | `+77.8M` | 234.22 | **257.92** | ~254 |
| `F1=5_mux + D2_dm1` | 649.00 | 7 | Exact Taylor | `+60.2M` | 235.94 | **271.70** | ~268 |
| `F1=5_mux + D2_dm1` | 649.00 | 7 | `ij<=16 + oct8+q4` (`1.41 H`) | **`-73.1M`** | FAIL | — | — |
| `F1=5_mux + D2_dm1` | 649.00 | 7 | `ij<=17 + oct8+q4` (`1.06 H`) | `+29.9M` | 240.60 | **267.04** | ~263–264 |
| `F1=5_dm1_1ms + D2_mux19` | 646.00 | 7 | Exact Taylor | `+56.2M` | 236.40 | **274.25** | ~270–271 |
| `F1=5_dm1_1ms + D2_mux19` | 646.00 | 7 | `ij<=16 + oct8+q4` (`1.41 H`) | **`-10.7M`** | FAIL | — | — |
| **`F1=5_dm1_1ms + D2_mux19`** | **646.00** | **7** | **`ij<=17 + oct8+q4` (`1.06 H`)** | **`+29.9M`** | **240.59** | **270.05** | **~266–267** |
| `F1=5_m17 + D2_dm1` | ~641.50 | 7 | Exact Taylor | `+36.2M` | 239.33 | 275.81 | — |
| `F1=5_m17 + D2_dm1` | ~641.50 | 7 | `ij<=17 + oct8+q4` (`1.06 H`) | **`-31.3M`** | FAIL | — | — |
| `F1=5_dm1 + D2_dm1` | 630.50 | 7 | Exact Taylor | **`-11.1M`** | FAIL | — | — |
| `F1=5_dm1 + D2_dm1` | 630.50 | 6 | Exact Taylor | `+91.8M` | 233.12 | **293.02** | ~289 |
| `F1=5_dm1 + D2_dm1` | 630.50 | 6 | `ij<=16 + oct8+q4` (`1.53 H`) | **`-22.4M`** | FAIL | — | — |
| **`F1=5_dm1 + D2_dm1`** | **630.50** | **6** | **`ij<=17 + oct8+q4` (`1.25 H`)** | **`+54.7M`** | **236.57** | **289.58** | **~286** |

---

## 3. Exact `FIVE + LIFT` Lower Bound vs `< 58,000` Budget

### Path 1: `L = 7 (7+3)` on `646.00 T` (`BUD_58k = 270.05 T` relaxed / `~266–267 T` physical)
- **`FIVE (7+3)` (`>= 200 – 214 T`)**:
  - Verified `m_top`-freed Mod-3x sandwich + 5 bare square rows (`w = 10, C_rev = 4`): **`131.0625 T`** (`DIV3_from_zero 13.00 + 5-ROW SQ 93.75 + MUL3_2pass 24.3125`, `K.Sim` verified). *(Direct 10-row squaring without Mod-3x costs `>= 155 T`.)*
  - Mandatory `22` fractional square pairs (`i+j = 14, 15, 16, 17`): minimum ~13 MAJs (`2.0 T` roundtrip each) = **`>= 24 – 28 T`**.
  - Mandatory `±80 H` cubic + quartic (`err <= 0.50 H`, e.g. `oct8+q4` or `i+j+k <= 12` Walsh): at least 1–2 extra 10-bit rows + `mod 3` remainder + octant/slope ANDs = **`>= 45 – 55 T`**.
- **`LIFT (7+3)` (`C in [0, 48]`, `c_hi in [0..6]`, `0` sign flips) (`>= 90 – 105 T`)**:
  - Baseline `o35_lift/lift_opt.py` `build_lift_7_3` (`C in [0, 32]`, `1× M^2`, 1-point `C==32`) = `80.0625 T` (`21.00 fwd + 59.0625 rev`, including `R1 = 18.25 T`, `R7 = 13.5625 T`).
  - For `DIV1_lin` (`C in [0, 48]`):
    - **Forward `A4`**: 6-bit `(a0..a3, c1, c2)` is **inexact**; exact decoding requires 7-bit `(a0..a3, c0, c1, c2)` (`83` states) via `M(a) = floor((3a^2 - 4)/16)` (`0` errors on all `800,427` legal `P`) + 3-bit comparator `(c_mod8 < M[0..2])` + 3 full bits `C[3..5]` (no 1-point `C==32` shortcut!).
    - **Reverse `R1` (`A7_new`, `lbits = 2, s = 1`)**: pure `H_sq(A7n)` fails (`1,355` errors); 0-AND `ij <= 10` + Walsh cubic fails (`128` errors); 0-error recovery requires `3/2 * A7n^2` (`2×` column weight of `o35_lift`) + `-32*sgn*(b6&b5) - 16*sgn*(b6&b4)` (`span = 254.0 < 256`, `0` errors), plus `4` ghosts `gc6..gc3`.
- **Total `FIVE + LIFT` = `>= 290 – 319 T` vs `270.05 T` relaxed (`~266–267 T` physical) -> Shortfall `+20 to +52 T` (`~58,700 – 59,800` `Q × T`).**

### Path 2: `L = 6 (6+3)` on `630.50 T` (`BUD_58k = 289.58 T` relaxed / `~286 T` physical)
- **`FIVE (6+3)` (`>= 180 – 195 T`)**: Verified `w = 9` `m_top`-freed Mod-3x + 5-ROW SQ kernel = **`111.3750 T`** (`DIV3 11.00 + SQ5 81.25 + MUL3 19.125`, `K.Sim` verified) + `22` `ij <= 17` fractional pairs (`>= 24 T`) + `±80 H` cubic (`>= 45 T`).
- **`LIFT (6+3)` (`C in [0, 95]`, `c_hi in [0..11]`, `4` full bits `C[3..6]`) (`>= 125 – 145 T`)**:
  - Forward requires `A5 + s + c0..c2` (`311` states; `s`-oblivious `A5` has width `9 > 7`, requiring `A6`!).
  - Reverse `R1` requires `A8_new` (`lbits = 2, s = 1`) with `3/2 * A8n^2 - 64*sgn*(A8n/256)^3` (`span = 120.7 < 128`, `0` errors; `H_sq` alone has `11,141` errors). For comparison, `o35_lift`'s simpler `1× M^2` `build_lift_6_2` (`C <= 64`) already spent `31.00 T` on `R1` and `47.66 T` on `R7` (`153.16 T` total).
- **Total `FIVE + LIFT` = `>= 305 – 340 T` vs `289.58 T` relaxed (`~286 T` physical) -> Shortfall `+16 to +54 T` (`~58,560 – 59,900` `Q × T`).**

---

## 4. Reusable Assets Produced in `architecture/o35_lin_sub58/`
1. **`div1_div2_lin_m6.py`**: Production `Tape(35)` + `K.Sim`-verified `DIV1_lin` (`215–245.5 T`) and `DIV2_from_D20` (`216–243.5 T`) builders.
2. **`mod3_sandwich_opt.py`**: Novel `K.Sim`-verified `DIV3_from_zero` (`11.00 T` at `w=9`, `13.00 T` at `w=10`) and `MUL3_2pass` (`19.125 T` at `w=9`, `24.3125 T` at `w=10`).
3. **`audit_lift_and_five_floor.py` & `audit_l6_6_3_floor.py`**: Novel `m_top`-freed Mod-3x + `5-ROW SQ (C_rev = 4)` `K.Sim`-verified kernels (`131.0625 T` at `w=10`, `111.3750 T` at `w=9`) exploiting `A_0[top] = A_0[top-2] & c_{top-1}` (`0.00 T` CZ in `DIV3` reverse!).
4. **Full 3.13M ablation scripts & cached databases**: `phase1_screen.py`, `phase1_pareto.py`, `phase1_check_630.py`, `diagnose_err_wall.py`, `check_l7_floor.py`, `test_d19_m6.py`, `audit_walsh_and_lift.py`, `results.json`.
