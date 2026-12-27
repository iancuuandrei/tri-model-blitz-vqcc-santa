# Grand-Fusion #56 (`Q = 36`, `invsqrt`, $n_p = 10$) — Clean-Room Method & Stage Ledger

## Executive Summary

Grand-Fusion #56 delivers a **100% standalone Apache-2.0, zero-binary-patch** 36-qubit Kickmix phase oracle for inverse square root ($n_p = 10$, exact domain $x \in [1, 3{,}133{,}452]$) combining four orthogonal verified clean-room optimizations directly in source:

| Metric | Wave 11 `#44` | Lane 2 (`HO`) | Lane 1 (`END`) | Astra `#57` | **Grand-Fusion #56** | Delta vs Lane 1 |
|---|---:|---:|---:|---:|---:|---:|
| Qubits (`Q`) | 36 | 36 | 36 | 36 | **36** | `0` |
| Expected Toffolis | `1,501.50` | `1,475.00` | `1,471.75` | `1,470.75` | **`1,469.00`** | **`-2.75` T** |
| Static Products | `1,594` | `1,562` | `1,556` | `1,555` | **`1,559`** | `+3` (lower prob) |
| Arbitrary Rotations (`33`) | `234.4914` T-eq | `234.4914` T-eq | `234.4914` T-eq | `234.4914` T-eq | **`234.4914` T-eq** | `0.0000` |
| Direct `T` Gates | `2` (`0.50` T-eq) | `2` (`0.50` T-eq) | `2` (`0.50` T-eq) | `2` (`0.50` T-eq) | **`1` (`0.25` T-eq)** | **`-0.25` T-eq** |
| Total T-eq | `1,736.4914` | `1,709.9914` | `1,706.7414` | `1,705.7414` | **`1,703.7414`** | **`-3.00` T-eq** |
| **Analytical Score** | `62,513.6901` | `61,559.6901` | `61,442.6901` | `61,406.6901` | **`61,334.6901`** | **`-108.00` pts** |
| Min Margin (`2^-64` turn) | `71,998,893` | `71,998,893` | `71,998,893` | `71,998,893` | **`71,998,893`** | `0` (exact) |
| Residual HMR Signs / Failures | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | **`0 / 0`** | ALL-GREEN |

---

## Stage-by-Stage Expected Toffoli Breakdown

| Stage | Peak `Q` | Fwd | Rev | Affine Removed | **Final Total** | Key Cut Source |
|---|---:|---:|---:|---:|---:|---|
| `NORM` | 35 | `52.00` | `45.00` | `0` | **`97.00`** | Zero-supported `NET11`/`NET10` + `SMALL_N` |
| `ROOT` | 35 | `35.00` | `35.00` | `0` | **`70.00`** | Absolute-position continued root |
| `CENTRE` | 36 | `9.00` | `9.00` | `0` | **`18.00`** | Centered correction |
| `DIV1` | 36 | `150.00` | `177.50` | `-5` | **`327.50`** | Bundled `DIV1_LOW` + 5 affine rewrites |
| `FOLD_K` | 35 | `2.00` | `11.00` | `0` | **`13.00`** | Lane 1 asymmetric `PRE_FI` + 6-T dual rank-1 stump; Fusion #56 zero-direct-T `special_x4` |
| `DIV2` | 36 | `122.00` | `121.50` | `-1` | **`243.50`** | Bundled `DIV2_LOW` + 1 affine rewrite |
| `FIVE` | 36 | `46.00` | `49.50` | `0` | **`95.50`** | Carry-compressed No-Slot `FIVE` |
| `LIFT` | 36 | `13.00` | `17.00` | `0` | **`30.00`** | Lane 2 early-release `high[0]` (`-0.75` T) |
| `RECOVER` | 36 | `0.00` | `8.00` | `0` | **`8.00`** | Lane 2 shared base+diff `carry_pair` (`-0.50` T) |
| `BM_HEAD` | 36 | `39.00` | `44.375` | `0` | **`83.375`** | Astra `partial7` cubic `CCZ` (`-0.125` T) |
| `BM` | 36 | `112.00` | `151.875` | `0` | **`263.875`** | Astra `partial7` cubic `CCZ` (`-0.375` T) |
| `BM_TAIL` | 36 | `37.00` | `43.75` | `0` | **`80.75`** | 7 tapered final rows (`C = 3` MDP floor) |
| `END` | 36 | `138.50` | `0.00` | `0` | **`138.50`** | Lane 1 (`-3.50` T) + Astra #57 `settle_seven` (`-1.00` T) |
| **Total Arithmetic** | **36** | **`755.50`** | **`713.50`** | **`-6`** | **`1,469.00`** | **`1,393 @ 1`, `140 @ 1/2`, `22 @ 1/4`, `4 @ 1/8`** |

- **`END` Sub-Stages:** `digits = 8.0`, `class = 10.0`, `rotations = 104.5`, `unclass = 1.0`, `undigits = 15.0` (`138.50` T).
- **Phase Gates:** `33` arbitrary rotations (`234.491391` T-eq on wires `[18, 19, 24, 28]`), `1` Clifford `S` (`k == 9`), `1` direct `T` (`NORM` `1/8` turn = `0.25` T-eq).

---

## Key Clean-Room Contributions in Grand-Fusion #56

1. **Additive Clean-Source Fusion (`Lane 1 + Lane 2 + Astra partial7 + Astra #57 settle_seven`):**
   - Integrated Lane 2's `residue.py` (`carry_pair`, `-0.50` T) and `folded.py` (early-release `high[0]` in `LIFT`, `-0.75` T) directly into Lane 1's clean Apache-2.0 tree.
   - Implemented Astra Council #6's `partial7` (`_roll5_two_clean`: 5-bit `C = 2` carry bank with cubic `CCZ` `pay2` schedule + `BIT_STORE0` / `IF` block gating, `8.125` vs `8.25` T across 4 `MAIN` partial banks = `-0.50` T) directly inside `core.py` and `vendor/invsqrt_fc_kit.py`, with exact local Boolean guard-tree probability accounting in `core.py`, `ledger.py`, and `audit_cost.py`, and full `C_CCZ` verification in `branches.py`.
   - Implemented Astra #57's `settle_seven` (`-1.00` T net across `scale.py` + `router.py`): frees `e` early into `c.sat_phase`, computes `g = e1 & Q2`, measures `e1` directly, and defers the `[k == 7] & Q1` phase debt across `first(True)` into residue `r = 3`'s `tl = and_compute(t, l)` boundary via a single conditioned `CCZ` (`c.ccz(t, a, b, cond=m)`).
2. **New Cut — Zero-Direct-T `special_x4` (`exception.py` + `scale.py`: `-0.25` T-eq = `-9.00` pts):**
   - Previously, `x = 4` (`k = 9`, target `1/2` turn) was patched to `(q4, D4) = (170, -43690)` giving `y4 = 3*2^24 + 1 = 50,331,649` (`w33 ≈ 0`), forcing `special_x4` to emit a non-Clifford direct `T` gate (`Z_POW 1/8` = `0.25` T-eq) on top of `NORM`'s `+1/8` (`4 <= x <= 7`) and `FOLD_K`'s `+1/4` (`k == 9`).
   - Retargeting `x = 4` by 2 ULPs to `(q4, D4) = (170, -43692)` gives `y4 = 3*2^24 - 2 = 50,331,646` (within all `verify_logic.py` and `h1` care sets; exact phase slack `+411.8B`, `5,720x` above global margin `71,998,893`), so `w33 = 1/8 - 2 ULPs` supplies the missing eighth-turn automatically with **zero** `Z_POW` in `special_x4`.
   - Re-solved `PRE_STUMP_H0 = (8978335, 19674862)` (preserving `PRE_FI` and `PRE_STUMP_H1` unchanged) and `(POST_Q1, POST_Q2_L)` (`131` survivors, rank-3 `POST_Q2`, identical Toffoli count) in `scale.py`, eliminating the second direct `T` gate cleanly from source.

---

## Scientific Closures Investigated in Phase 2

- **Exact `CCZ` (`pay2`) Carry-Pebbling MDP:** Exact Bellman DP over `(L, C)` proved `V*_ccz(L, C) == V*(L, C) == current` (`0.000` gap) for all `C >= 3, L <= 8` (`(6,3)=8.5`, `(7,3)=10.25`, `(8,3)=12.0`). Only `C = 2, L = 5` (`8.125`, captured by `partial7`) and `(9,3)=13.75` (already beaten by Lane 2's early-release `LIFT` `14.00` vs `13.75 + 0.50`) gain from cubic `CCZ`.
- **`HO`-Tight `R = 32` Full-Domain Ablation (all `3,133,452` inputs):** Exact 4-way Y-ULP decomposition (`DIV1` span `3.91`, `DIV2` span `2.21`, `HO` span `4.31`, `BM_TAIL` span `2.22`) proved that even infinite-precision `HO` (holding `DIV1`, `DIV2`, `BM_TAIL` fixed) achieves at best `230.80` T-eq at `R = 33` (`-4.19` T-eq gross) and `231.27` T-eq at `R = 32` (strictly worse than `R = 33`), smaller than the `+6..+15` T required to tighten `HO`; `R = 32` at `~218.5` T-eq requires simultaneously tightening `DIV1 + DIV2 + HO`.
- **`CODE = (0, c8, c9)` Without `special_x4`:** Only `D_in in {131071, 131070}` stay within the 4-ULP tolerance of `x in {4, 16, 64}` (`D_raw = 131071`), so by pigeonhole at least one of the three requires a transvection (`special_x4` at `2.0` T + `0` direct T).
- **`router.py` GF(2) Bilinear Rank Floors:** Proved exact rank floors for `run_lane` (`7` T), `run_lane + term` (`10` T), 4-wire `first`/`restore` groups (`3` T/group), and `r = 0` `5-CSWAP(l)` `(g6, g7, g8)` (`5` T).
