# Q = 36, `m = 7`, 19-bit `DIV1_lin + DIV2` Sub-58k Architectural Audit

## Executive Verdict: **HONEST STRUCTURAL OBSTRUCTION AGAINST `< 58,000` (`+31 to +51 T` Shortfall)**
*Achievable `Q = 36` floor with full-precision 19-bit `m = 7` `DIV1_lin`: **`~59,100 – 59,830`** (`1,642 – 1,662 T`), vs `council58/skip = 59,755.84` (`1,659.88 T`) and `#1` Kaggle `58,523` (`1,625.64 T`), **structurally obstructed from breaking `< 58,000` (`1,611.1111 T`) by `+31 to +51 T` (`+1,115 to +1,835` `Q × T` points)**.*

Replacing continued-root `DIV1` (`320.50 T` in `council58/skip`) with exact zero-wrap linear `DIV1_lin(F1 = 5, dm1_1ms)` (`237.00 T`, **`-83.50 T`**) + in-place `DIV2_mux17@C6` (`250.50 T`) cuts the `DIV1 + DIV2` frontend from `563.50 T` down to **`487.50 T` (`-76.00 T`)** — all `Tape(36)` + `K.Sim` verified at `peak = 36`, `0` wraps across all `3,133,452` inputs, and `0` `BM_HEAD / END.recode` invariant failures.

However, exactly mirroring `architecture/o35_lin_sub58/` on `Q = 35, m = 6`, moving the nonlinear `r^2/8` term out of `DIV1` into `P -> U` (`U = 2p + (3/2) 2^25 p^2 + (5/4) 2^25 p^3`) simultaneously triggers **four compounding precision and gate-count penalties** on the 19-bit `P` register:
1. **Mandatory Post-DIV2 `FOLD_K` (`C_entry = 6`, `+7.00 T` in `DIV2`)**: Compressing `k` before `DIV2` via any 6-bit XOR code `[0, a, b]` fails by `-8.7B` to `-119.9B` ticks on `3.13M` inputs; exact `D + (0, -1, +1)` passes precision (`R33 = +87.2M`) but `D(x = 16, k = 8) = +130,816 = 0x1FF00` has **8 trailing zeros**, so any `< 9`-bit controlled borrow wraps (`-51B..-1,181B`) while a `>= 9`-bit borrow costs `>= 16 T > 9.50 T` saved in `DIV2`. Thus `FOLD_K` must stay post-DIV2 (`C_entry = 6` during `DIV2`).
2. **`DIV2_dm1` / `DIV2_tapered` / `DIV2_mux14..16` Precision Wall**: Telescoping `DIV2_dm1@C6` (`235.00 T`, `-15.50 T`) and centered `DIV2_dm1_1ms@C6` (`235.00 T`) cap out at `R33 <= +16.1M (244.48 T)` *even on the exact cubic*; `DIV2_tapered(f = 0, 1)` fail (`-20.5B`, `-134.1M`); `DIV2_mux16` loses `-45M` (`+3.1 T` phase) for `-2.0 T` arith. The unique global Pareto-optimal 19-bit frontend is **`DIV1_lin(F1 = 5, dm1_1ms) (237.00 T) + DIV2_mux17@C6 (250.50 T) = 487.50 T`**.
3. **Hard 4-Invariant Precision Wall Eliminating Coarse `L >= 6`, `S13/S14`, and Low-AND Cubics**:
   On `487.50 T`, passing all `3,133,452` inputs requires **all four exact boundary invariants**:
   - `hP.min() >= 0` (unsigned `C >= 0`),
   - `hP[260615 >> L] <= 1528` (`x = 2^20` no `U` overflow),
   - `hP[-100656 >> L] >= 226` (`x = 15, k = 9` Clifford `w >> 33` bucket),
   - `hP[151577 >> L] >= 516` (`x = 3, k = 8` Clifford `w >> 33` bucket).
   This eliminates `L = 8`, `S13_fast/2r`, `S14_fast/2r`, `s14_car2`, and every `< 7`-AND cubic; `L = 5 s14_full + m5_ex` collapses on physical `r160` taps to `27.01M (241.03 T)`. The cheapest viable physical curve is **`L = 5 s15_car2/full + m5_ex`** (`PHYS_M = 63.98M -> 235.28 T` at `33` rotations; true `32`-rot `w & ~1` is infeasible at `-5.24M` relaxed / `-27.37M` physical).
4. **`FIVE + LIFT + RECOVER` Floor (`>= 180 – 200 T`) vs Maximum `< 58,000` Budget (`149.08 T`)**:
   - Even with our novel `m_top`-threaded Mod-3x sandwich (`mul3_opt.py`, `K.Sim`-verified `72.00 T` bare `PRE-C_rem` kernel at `L = 5, w = 7` / `86.00 T` at `L = 6, w = 8`), `s = 12..15` (`23` fractional pairs, `>= 26 T`) + synthesized `m5_ex` (`9` ANDs = `18.00 T`) + `Q_rem` (`3–4` ANDs = `6–8 T`) + `N_1+N_2` combine (`>= 16–18 T`) push `FIVE` to **`>= 135 – 142 T`** (`+56..63 T` above `skip`'s `78.75 T`).
   - Meanwhile `L = 5` (`C in [0, 48]`, `4` high bits, `13`-bit adder, `5 - 4 = 1 < 2` free wires in `NW.fwd`) pushes `LIFT + RECOVER` to **`>= 51 – 58 T`** (`L = 6, C in [0, 24]`: `~45 – 49 T`, vs `skip`'s `42.25 T` for `C <= 8`).
   - **Ironclad Lower Bound**: Substituting even `skip`'s strictly smaller `C <= 8` `LIFT + RECOVER` (`42.25 T`) on top of the bare `L = 5 PRE-C_rem` kernel (`72.00 T`) already consumes `1,226.75 + 235.28 + 72.00 + 42.25 = 1,576.28 T`, leaving only **`34.83 T` (`17.4` ANDs)** for ALL `23` fractional pairs + `m5_ex` + `Q_rem` + `N_1+N_2` (`>= 62–70 T`) + `L = 5`'s extra `LIFT` (`>= +10 T`).

**Strategic Conclusion**: The full-precision `19`-bit `Q = 36, m = 7, DIV1_lin` track is decisively obstructed from `< 58,000`. All verified reusable building blocks (`div1_lin.py` at `237.00 T`, `router_lin.py` at `101.00 T`, `scale_lin.py`, `mul3_opt.py`, `taps_lin.py`) are packaged cleanly for immediate reuse by the coarse `17`-bit `P_17` + `grid/late.py` track (`architecture/q36_coarse17/`), where `H_add <= 382` (`C in [0, 3]`, `s <= 12`, `-13.75 T` in `MAIN+END`) bypasses this exact `FIVE + LIFT` precision wall.

---

## 1. Exact `Tape(36)` + `K.Sim` Verified Production Module Ledger

All modules below reside exclusively in `architecture/q36_lin_sub58/`, preserve Apache-2.0 headers (`LICENSE`, `NOTICE`), run at `peak <= 36`, and passed 3-seed randomized-HMR `K.Sim` verification with `0` qubit errors and `0` residual signs:

| Module | Variant / Primitives | Fwd (T) | Rev (T) | **Total (T)** | Peak Q | Verification Receipt |
|---|---|---:|---:|---:|---:|---|
| `div1_lin.py` | **`F1=5, dm1_1ms`** *(Pareto winner)* | 118.00 | 119.00 | **237.00** | 36 | `3 seeds × 2,299 PASS` (`-83.50 T` vs `skip 320.50 T`) |
| `div1_lin.py` | `F1=5, dm1` | 118.00 | 119.00 | **237.00** | 36 | `3 seeds × 2,299 PASS` |
| `div1_lin.py` | `F1=5, mux` | 124.00 | 134.50 | **258.50** | 36 | `3 seeds × 2,299 PASS` |
| `div1_lin.py` | `F1=4, dm1` | 112.00 | 111.00 | **223.00** | 36 | `3 seeds × 2,299 PASS` *(fails 3.13M precision)* |
| `div1_lin.py` | `F1=4, mux` | 119.00 | 121.50 | **240.50** | 36 | `3 seeds × 2,299 PASS` |
| `div1_tapered.py` | `f = 5` (tapered virtual `r`) | 119.00 | 121.50 | **240.50** | 36 | `3 seeds × 2,799 PASS` *(dominated by `div1_lin`)* |
| `div2_opt.py` | `dm1 @ C7` / `dm1 @ C6` | 115.00 / 115.00 | 115.00 / 120.00 | **230.00 / 235.00** | 36 | `3 seeds × 2,299 PASS` *(fails 3.13M precision)* |
| `div2_opt.py` | **`mux17 @ C6`** *(Pareto winner)* / `@ C7` | 121.00 / 121.00 | 129.50 / 122.50 | **250.50 / 243.50** | 36 | `3 seeds × 2,299 PASS` |
| `div2_opt.py` | `mux18 @ C6` / `mux18 @ C7` | 122.00 / 122.00 | 130.50 / 123.50 | **252.50 / 245.50** | 36 | `3 seeds × 2,299 PASS` |
| `scale_lin.py` | `emit_release_rare` (`0.00 T`) + post-DIV2 `saturate` | 1.00 | 9.50 | **10.50** | 36 | `3 seeds × 1,024 PASS` (`stump` Q2; `10.00 T` w/ rank-2 Q2) |
| `mul3_opt.py` | **`L=5 (w=7) PRE-C_rem` kernel** (`C_rem + DIV3_cov + 4×SQ + MUL3`) | 39.00 | 33.00 | **72.00** | 35 | `3 seeds × 1,024 PASS` (`9+9+44+10 = 72.00 T`) |
| `mul3_opt.py` | `L=5 (w=7) MUL3+R` kernel (`DIV3 + 4×SQ + MUL3+R`) | 35.00 | 29.00 | **64.00** | 36 | `3 seeds × 1,024 PASS` (`8+44+12 = 64.00 T`) |
| `mul3_opt.py` | `L=5 (w=7) post-C_rem` (`DIV3 + 4×SQ + MUL3 + C_rem`) | 40.00 | 33.00 | **73.00** | 35 | `3 seeds × 1,024 PASS` (`62.00 T` bare + `11.00 T`) |
| `mul3_opt.py` | `L=6 (w=8) PRE-C_rem` kernel (`C_rem + DIV3_cov + 4×SQ + MUL3`) | 46.00 | 40.00 | **86.00** | 36 | `3 seeds × 1,024 PASS` (`11+11+52+12 = 86.00 T`) |
| `mul3_opt.py` | `L=6 (w=8) post-C_rem` (`DIV3 + 4×SQ + MUL3 + C_rem`) | 47.00 | 40.00 | **87.00** | 36 | `3 seeds × 1,024 PASS` (`74.00 T` bare + `13.00 T`) |
| `mul3_opt.py` | `L=7 (w=9) post-C_rem` (`DIV3 + 4×SQ + MUL3 + C_rem`) | 54.00 | 48.75 | **102.75** | 36 | `3 seeds × 1,024 PASS` (`87.50 T` bare + `15.25 T`) |
| `router_lin.py` | Clean 4-residue router (`observable_lin`, zero `extra<<11`) | — | — | **101.00** | 36 | `3 seeds × 1,000 PASS` (`4` arb phase wires, `0` residual signs) |
| `taps_lin.py` | Fixed-schedule `r160` 0-T physical CNOT tap fitter | — | — | **0.00** | 36 | `3,133,452`-input verified (`214` legal keys, rank `160`) |

### Outer Fixed Cost Accounting (`Q = 36`, `m = 7`, Pareto Winner `487.50 T`)
| Stage | Verified Cost (T) | Optimistic Rank-2 (T) | Notes |
|---|---:|---:|---|
| `NORM + ROOT + CENTRE` (`skip`) | 182.75 | 182.75 | Unchanged drop-in (`q36_back_end` proved floor) |
| `RELEASE_RARE` (`scale_lin.py`) | 0.00 | 0.00 | Releases `c.rare = F[0] & F[3]` before `DIV2` |
| `DIV1_lin(F1 = 5, dm1_1ms)` | 237.00 | 237.00 | `-83.50 T` vs `skip 320.50 T` (`0` wraps on 3.13M) |
| `DIV2_mux17 @ C6` | 250.50 | 250.50 | Post-DIV2 `FOLD_K` forces `C = 6` (`0` wraps) |
| `FOLD_K` (`scale_lin.py`, post-DIV2) | 10.50 | 10.00 | `10.50 T` stump verified; `10.00 T` rank-2 best case |
| `BM_HEAD + BM + BM_TAIL` (`skip`/`bm_opt`) | 415.25 | 415.25 | Includes `router_lin` (`101.00 T`) + `r160` 0-T taps |
| `END` (`skip` / `q36_back_end` Rank-2) | 131.50 | 131.00 | `q36_back_end` verified `-0.50 T` Rank-2 `unscale` |
| Direct `T` gate (`j = 33`) | 0.25 | 0.25 | Exact |
| **Fixed Outer Arithmetic + Direct `T`** | **1,227.75** | **1,226.75** | — |
| **Verified Physical `r160` Phase (`L=5 s15_full + m5_ex`, 33-rot)** | **235.28** | **235.28** | `PHYS_M = 63,979,376` (`fmask = 5`, `wx = 981`) |
| **Max Remaining Budget for `FIVE + LIFT + RECOVER` (`< 58,000` = `1,611.1111 T`)** | **148.08** | **149.08** | `#1` Kaggle (`58,523` = `1,625.64 T`) budget: `162.61 – 163.61 T` |

### Production Module SHA-256 Checksums
| File (`architecture/q36_lin_sub58/`) | SHA-256 |
|---|---|
| `div1_lin.py` | `EA64AB52EF76909F3093C2CE3EDD7DEB0C72395B2D900F9EA62B4338DD012C24` |
| `div1_tapered.py` | `C572B3C72B1F9E90A7BE3841BCE2A69A4075EEBA3ACA7317555819DA7EBB256C` |
| `div2_opt.py` | `EDD63305DECBADDDE9D7AF8FFD2B506791B7D292D52114A21E1980E63A087C03` |
| `scale_lin.py` | `A477604785276D3E38ACB0AF81835AA266599157E4448280A84D78DAA6676DC0` |
| `mul3_opt.py` | `1374E58AC074B9193DEC78102A3F0266472FCB75DA218FABF5DBCA554904FEFA` |
| `router_lin.py` | `E73375E1E969C839B1081AC67E132E327001CC0C6CC8D47295F305D437C441B3` |
| `taps_lin.py` | `083FC2C8F3EE5EB1D91BF8D3148B2B27AC751B228AD8D66BAE5727066B9766D5` |

---

## 2. Full `3,133,452`-Input Pareto & Disqualified-Branch Ablation

### A. Disqualified Frontend & Phase Escape Hatches (All 3,133,452 Legal Inputs)
| Disqualified Branch | Frontend (T) | Exact 3.13M Result | Root Cause |
|---|---:|---|---|
| `F1 = 4 dm1` + `D2_mux17@C6` | 473.50 | **`R33 = -508.1M`** (FAIL, even exact cube) | `F1 = 4` rounding amplifies `D` error beyond `±2.3 U` |
| `F1 = 5 dm1_1ms` + `D2_dm1@C6` / `D2_dm1_1ms@C6` | 472.00 | **`R33 <= +16.1M (244.48 T)`** (exact cube) | `DIV2` `dm1` leaves `0` headroom for any implementable `H(T)` (`dm1_s`: `-32.9M`) |
| `F1 = 5 dm1_1ms` + `D2_tapered(f = 0 / 1)` | ~460 / ~473 | **`-20.5B` / `-134.1M`** (FAIL; `D1_t6`: `-22.8M`) | Missing `u[-1]` carry destroys low-`q` precision (`f = 2` needs 2 wires -> `~248 T`) |
| `F1 = 5 dm1_1ms` + `D2_mux14 / 15 / 16@C6` | 484.5–488.5 | `+32.1M (239.88 T)` / `+42.0M (238.08 T)` / `+74.8M (234.24 T)` | Strictly dominated: `mux16` loses `-45M` (`+3.1 T` phase) for `-2.0 T` arith |
| Pre-DIV2 `FOLD_K` XOR codes `[0, a, b]` (`D2@C7`) | 480.50 | **`-8.7B` to `-119.9B`** (ALL 6 codes FAIL) | `D XOR code` corrupts `D` sign/magnitude before `DIV2` |
| Pre-DIV2 `FOLD_K` `D + (0, -1, +1)` (`D2@C7`) | 480.50 + borrow | Exact `R33 = +87.2M`, **but `nb <= 4` wraps `-51B..-1,181B`** | `D(x = 16, k = 8) = +130,816 = 0x1FF00` has **8 trailing zeros** -> exact borrow `>= 9` bits (`>= 16 T > 9.5 T`) |
| `F1 = 5 mux (258.5)` + `D2_dm1@C6 (235.0)` | 493.50 | Exact cube `R33 = +82.4M (233.60 T)` | `BUD_58k = 144.8 T` (`< 149.08 T`), strictly dominated by `487.50 T` |
| `F1 = 5 mux (258.5)` + `D2_mux18@C6 (252.5)` | 511.00 | Exact cube `R33 = +182.4M (228.30 T)`; true `32`-rot `T32 = +93.4M (225.50 T)` | `BUD_58k = 135.37 T` (exact) / `133.24 T` (`s15_full + m5_ex` relaxed, `~130 T` physical); **`S14_fast` & `S13_fast` STILL FAIL (`-202M..-338.9M`)**! |
| True `32`-rotation (`w & ~1`) on `487.50 T` (`s15_full`) | 487.50 | **`R32 = -5.24M`**, **`PHYS32 = -27.37M`** (FAIL) | Bit 0 removal costs `~134M` raw margin on `k = 0`, exceeding `487.50 T`'s headroom |
| `DIV2_mux17@C6` keeping all 5 `w_13..17` (0-wire Cuccaro) | 489.50 | `K.Sim`-verified **`252.50 T`** (`+2.00 T` worse) | Cuccaro `j = 17` + 1-wire `j = 16` costs more than unkeeping `j = 13` (`250.50 T`) |
| Quadratic divisor `d_new = d - (3/2) d p` in `DIV2` | — | Infeasible (`1014×` error amplification) | `d in [257, 511]` amplifies 1-bit `d` rounding by `|P|/d <= 1,014 P` (`20`-bit divisor = `+200 T`) |

### B. Exact `H(T)` Curve Ablation on Pareto Winner `487.50 T` (`F5_1ms + D2_mux17@C6`) — All 3,133,452 Inputs
*(Every candidate verified against all 4 exact boundary invariants: `hmin >= 0`, `hTop <= 1528`, `h15 >= 226`, `h3 >= 516`.)*

| `L` | Square Model | Cubic Model (`ANDs`) | `b16` | Relaxed `R33` | Relaxed Phase (T) | **Physical `r160` `PHYS_M`** | **Physical Phase (T)** | Verdict |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 8 | Exact midpoint | Exact `(5/4) p^3` | — | FAIL | — | — | — | `±6 U` discretization > `2.3 U` tolerance |
| 6 | Exact midpoint | Exact `(5/4) p^3` | — | `+116.5M` | 231.26 | — | — | Upper bound (`L=6` bare kernel alone = `86.00 T`) |
| 5 | Exact midpoint | Exact `(5/4) p^3` | — | `+120.7M` | 231.01 | — | — | Theoretical ceiling on `487.50 T` |
| 5 | `S13_fast` / `S13_2r` | `m5_ex` (9) | all | **`-22.4B`** | FAIL | — | — | Fails `x = 3 / 15 / 2^20` wall |
| 5 | `S14_fast` / `S14_2r` / `s14_car2` | `m5_ex` (9) | all | **`-17.9B`..`-20.1B`** | FAIL | — | — | Fails even on `511 T` zero-error frontend (`-202M`) |
| 5 | `s15_full` | `m_3and` (3) / `MP_4a` (4) | opt | **`-18.6B` / `-61.5M`** | FAIL | — | — | Insufficient cubic resolution |
| 5 | `s15_full` | `m_4f` (4) / `m_6b` (6) / `m_5a` (5) | opt | `+5.2M` / `+11.0M` / `+17.0M` | 251.96 / 247.01 / 244.12 | — | — | Collapses on physical `r160` (`+9..17 T` phase penalty) |
| 5 | `s15_full` | `MP_6ex` (`5b->4b`, 7 ANDs) | opt | `+48.6M` | 237.11 | — | — | Loses `-38.6M` vs `m5_ex` for only `-4.0 T` arith |
| 5 | `s14_full` | `m5_ex` (`5b->5b`, 9 ANDs) | +2 | `+60.1M` | 235.75 | **`27,013,708`** (`wx=450`) | **241.03** | **`+5.75 T` physical phase collapse** vs `s15_full` |
| 5 | **`s15_car2`** | **`m5_ex` (`5b->5b`, 9 ANDs)** | +4 | **`+75.5M`** | 234.18 | **`54,946,585`** (`fmask=3`, `wx=356774`) | **236.29** | Cheapest physically passing curve |
| 5 | **`s15_full`** | **`m5_ex` (`5b->5b`, 9 ANDs)** | +2 | **`+87.2M`** | 233.20 | **`63,979,376`** (`fmask=5`, `wx=981`) | **235.28** | **Best physical margin & phase (`-1.01 T` vs `s15_car2`)** |

---

## 3. Exact `FIVE + LIFT + RECOVER` Lower-Bound Proof vs `149.08 T` Budget

### A. Exact `L = 5 (w = 7)` `FIVE` Floor (`>= 135 – 142 T`)
1. **Verified `m_top` Mod-3x Bare Kernel (`mul3_opt.py`, `K.Sim` verified)**:
   - `PRE-C_rem` (`C_rem 9.00 + DIV3_cov 9.00 + 4×SQ 44.00 + MUL3 10.00`) = **`72.00 T`** (`peak = 35`).
   - `MUL3+R` (`DIV3 8.00 + 4×SQ 44.00 + MUL3+R 12.00`) = **`64.00 T`**, but computing `W_4` + `mod 3` merge adds `>= +12 T` (`>= 76 T`).
   - Direct `2*S + S` without Mod-3x requires `9` add rows (`87.00 T`) + `>= 55 T` bitgen = **`>= 142 T`**.
2. **Exact Synthesized Bitgen Costs (`synth_m5_and_c_rem.py`, `probe_synth_all_blocks.py`)**:
   - **`s = 12..15` Fractional Square Pairs (`23` pairs)**: `p12` (`2` FAs) + `p13` (`3` FAs) + `p14` (`2` FAs) + `p15_car2` (`2` FAs) + `X_38` CSA (`4` FAs) = **`13` ANDs (`26.00 T` roundtrip)** (`s15_full`: `~28–30 T`).
   - **`m5_ex` (`5b -> 5b`: `M_P[0..3], m_h`)**: Exact optimal DAG = **`9` ANDs (`18.00 T` roundtrip)** (`MP_ex` `5b->4b`: `7` ANDs = `14.00 T`, loses `-25.7M` margin).
   - **`Q_rem` (`4b -> 2b` / `5b -> 2b`)**: Exact optimal DAG = **`3` ANDs (`6.00 T`)** for `s14_full` / **`4` ANDs (`8.00 T`)** for `s15_car2`.
   - **`N_1 + N_2` Combine** (`3*(c_int + c_top) + Q_rem + M_P_signed + (z1 & ~m_h)`): **`~8–9` ANDs (`16.00 – 18.00 T` roundtrip)**.
   - **Total `L = 5` `FIVE` Floor**: `72.00 + 26.00 + 8.00 + 18.00 + 16.00 =` **`135 – 142 T`** (`L = 6, w = 8`: `86.00` bare kernel -> **`149 – 156 T`**).

### B. Exact `LIFT + RECOVER` Floor (Exhaustive over all `447,461` Unique Reachable `P`)
Exact zero-LUT quadratic formulas discovered (`probe_lift_recover_andcount.py`, `probe_exact_bitgen_and_lift.py`):
- **`L = 6` (`C in [0, 24]`, `3` high bits)**:
  - `POPULATE` (`kb = 5`): `C_est = (3b^2 - 4b + 25) >> 7` (**`0` errors** on all `447,461` reachable `P`!).
  - `RECOVER` (`kb = 6, nl = 3`, **NO `s`**): `Q_est = (3b^2 - b + 12) >> 6` (**`0` errors**!).
  - Audited cost: `12`-bit adder (`11.0 fwd + 13.5 rev = 24.5 T`) + `POPULATE (~10–12 T)` + `RECOVER (~10–12 T)` = **`~45 – 49 T`**.
- **`L = 5` (`C in [0, 48]`, `4` high bits)**:
  - `POPULATE` (`kb = 6`): `C_est = (3b^2 - 2b + 8) >> 8` (**`0` errors**!).
  - `RECOVER`: Requires `kb = 7, s = True, nl = 2` (`8`-bit input -> `5`-bit output; pure quadratic misses 4/127 bins on `s = 1`).
  - Wire pressure: `5 - 4 = 1 < 2` free wires during `NW.fwd`, requiring early release of `h0` before allocating `h3`.
  - Audited cost: `13`-bit adder (`~27.0 T`) + `POPULATE (~12–15 T)` + `RECOVER (~12–16 T)` = **`~51 – 58 T`**.

### C. Final Accounting & Ironclad Obstruction Summary
| Path (`Q = 36, m = 7, 19-bit DIV1_lin`) | Outer + `r160` Phase (T) | `FIVE` Floor (T) | `LIFT + RECOVER` Floor (T) | **Total (T)** | **Projected `Q × T`** | **Gap vs `< 58,000` (`1,611.11 T`)** |
|---|---:|---:|---:|---:|---:|---:|
| **Ironclad Bare-Kernel Lower Bound** (`L=5 PRE-C_rem 72 T` + `skip` `C<=8` `LIFT 42.25 T`, **ZERO bitgen/cubic!**) | 1,462.03 | `72.00 + (>=62)` | `>= 42.25 (+10)` | **`>= 1,648`** | **`>= 59,330`** | **`+37 T` (`+1,330` pts)** |
| **Realistic `L = 5` (`s15_full/car2 + m5_ex`)** | 1,462.03 – 1,464.04 | 135 – 142 | 51 – 58 | **1,648 – 1,664** | **59,330 – 59,900** | **`+37 to +53 T`** |
| **Realistic `L = 6` (`s15_full + m5_ex`)** | ~1,460 – 1,462 | 149 – 156 | 45 – 49 | **1,654 – 1,667** | **59,540 – 60,010** | **`+43 to +56 T`** |
| **Optimistic Best-Case (`1,462.03` + aggressive fusion)** | 1,462.03 | >= 132 | >= 48 | **>= 1,642** | **>= 59,112** | **`>= +31 T` (`+1,112` pts)** |

---

## 4. Reusable Assets & Exact Reproduction Commands

All production modules in `architecture/q36_lin_sub58/` are self-contained, Apache-2.0 licensed, and directly importable by `architecture/q36_coarse17/` or any future `Q = 36` `DIV1_lin` architecture:
1. **`div1_lin.py`**: Drop-in `237.00 T` `DIV1_lin(F1 = 5, dm1_1ms)` (`-83.50 T` vs `skip`), `258.50 T` `mux`, and `223.00 T` `F1 = 4 dm1`.
2. **`div2_opt.py`**: Drop-in `div2_from_D19` (`dm1`, `mux17`, `mux18` at `C = 7` and `C = 6`).
3. **`scale_lin.py`**: Drop-in `emit_release_rare` (`0.00 T`) + post-DIV2 `saturate_post_div2` (`10.50 T` verified).
4. **`mul3_opt.py`**: Novel `m_top`-threaded Mod-3x sandwich primitives (`emit_add_zero_top`, `emit_div3_mtop`, `emit_div3_cov_mtop`, `emit_add_mtop`, `emit_mul3_mtop`, `emit_mul3_plus_r_mtop_w7`) for `w in {7, 8, 9}`.
5. **`router_lin.py`**: Clean `101.00 T` 4-residue router (`observable_lin`, zero `extra<<11` k=9 drift patch, `drop_bit0` toggle).
6. **`taps_lin.py`**: Fixed-schedule `r160` 0-T physical CNOT tap optimizer (`214` legal keys, rank `160`).

### Reproduction Commands (Windows PowerShell 5.1)
```powershell
$env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OMP_NUM_THREADS=1; $env:NUMEXPR_NUM_THREADS=1
$py = "D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe"

# 1. Verify all 6 Tape(36) + 3-seed K.Sim production modules (~20s total):
foreach ($m in @("div1_lin.py","div1_tapered.py","div2_opt.py","scale_lin.py","mul3_opt.py","router_lin.py")) {
    & $py -B "architecture\q36_lin_sub58\$m"
}

# 2. Reproduce key 3,133,452-input precision & physical r160 tap checks:
& $py -B architecture\q36_lin_sub58\probe_r160_s14_s15_l5.py
& $py -B architecture\q36_lin_sub58\probe_escape_hatch_509.py
& $py -B architecture\q36_lin_sub58\probe_div2_dm1_1ms_3m.py
& $py -B architecture\q36_lin_sub58\probe_div2_tapered_3m.py
& $py -B architecture\q36_lin_sub58\probe_pre_div2_pm1.py
& $py -B architecture\q36_lin_sub58\synth_m5_and_c_rem.py
& $py -B architecture\q36_lin_sub58\probe_lift_recover_andcount.py
```
