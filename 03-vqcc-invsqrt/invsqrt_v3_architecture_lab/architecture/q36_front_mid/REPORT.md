<!-- SPDX-License-Identifier: Apache-2.0 -->
# Q36 (`m = 7`) Continued-Root Frontend/Mid (`DIV1 + FOLD_K + DIV2 + FIVE + LIFT + RECOVER`) Optimization, Tightness Proofs, and Stacked Champion (`architecture/q36_front_mid/`)

**Date:** 30 December 2026  
**Disjoint Ownership:** `architecture/q36_front_mid/` (`DIV1`, `FOLD_K`, `DIV2`, `FIVE`, `LIFT`, `RECOVER`; `architecture/council58/skip/` and `architecture/q36_back_end/` kept 100% read-only)  
**Baseline:** `architecture/council58/skip/output/invsqrt.kmb` (`Q = 36, m = 7`, `1,421.00 T` arith [via 2 `affine_erase` hits from `1,423.00 T` raw] + `0.25 T` direct T + `238.634443 T` phase [`m = 38,669,880`] = `1,659.884443 T` -> **`59,755.84`**)

---

## 1. Executive Summary & Verified End-to-End Result

1. **Verified Stacked Q = 36 Continued-Root Champion (`59,729.53`, `-26.31 pts` / `-0.7309 T` vs `council58/skip`, ZERO `affine_erase`):**
   - Replaced `council58/skip`'s middle stages with exact algebraic, zero-`affine_erase` drop-in builders (`div1_m7_opt.py`, `div2_m7_opt.py`, `five_lift_m7_opt.py`, `build_q36_front_mid.py`), reducing raw arithmetic from **`1,423.00 T` -> `1,420.50 T`** (**`-2.50 T` vs raw, `-0.50 T` vs `council58/skip`'s `1,421.00 T`**, with **0 `affine_erase` rewrites**, `-1` static product `1,552 -> 1,551`, and `-2` HMRs `1,202 -> 1,200`).
   - Because our optimized middle preserves **100% bit-exact `(U, v, F)`** compatibility with `council58/skip`, it composes with **zero friction** onto `q36_back_end`'s certified `r160` 0-T idle-tap backend (`m = 40,032,813`, `238.403569 T`, `-0.230875 T`):
     - **Standalone (`q36_front_mid` + unmodified `skip` backend, `m = 38,669,880`):** `1,420.50 + 0.25 + 238.634443 = 1,659.384443 T` -> **`59,737.84`** (**`-18.00 pts`** vs `skip`, ZERO `affine_erase`).
     - **Stacked Champion (`q36_front_mid` + `q36_back_end` `r160`, `m = 40,032,813`):** `1,420.50 + 0.25 + 238.403569 = 1,659.153569 T` -> **`59,729.53`** (**`-26.31 pts`** vs `council58/skip`, **`-18.00 pts`** vs `q36_back_end`, ZERO `affine_erase`).
   - Emitted complete, closed `Q = 36` artifacts [`invsqrt.kmx`](invsqrt.kmx) (`247,594` B) and [`invsqrt.kmb`](invsqrt.kmb) (`199,244` B), **100% exhaustively verified** across all `3,133,452` inputs in QHDL `BitSim` (`failures = 0`, `margin = 40,032,813`, `worst_x = 3171`, `x_restored = True`, `scratch_clean = True`), 6-seed randomized-HMR `K.Sim` & `BitSim`, independent `audit_cost.count`, KMB v2 binary round-trip, and **all `2^3 = 8` `BIT_INVERT` branches × all `3,133,452` inputs via `branches.proof_batch` (`residual_signs = 0`)**.

2. **Exact Algebraic Gate-Level Breakthroughs Implemented (Zero `affine_erase`):**
   - **`DIV1 j = 5` reverse (`-1.00 T` vs raw, `11.00 -> 10.00 T`, exact replacement for `skip` `affine_erase` hit #1):** Proved `c1(j=5)` is identically affine in post-addition `r[-1]` (`~post_1 = 1 ^ bits[1] ^ bits[0] ^ cin ^ a ^ c1`), computing `c1` in-place on `r[-1]` (`0 T`), computing `w_c2` via 1 `AND_C`, running `NW.game_add` on `L = 8` in `C >= 8` (`9.00 T`, 0 ghosts), and erasing `c1` via `0-T` `HMR + CZ`.
   - **`DIV1 j = 7 + j = 8` bundled reverse (`-0.50 T` vs `skip`, `26.50 -> 26.00 T`, `DIV1` total `320.50 -> 320.00 T`):** Extracted exact verified ANFs over all `2^8 = 256` states of `s1..s8`:
     - `rm5_post7 = s4 ^ s5 ^ s6 ^ s5*s6 ^ s5*s7 ^ s6*s7` (degree 2 -> `0.00 T` `HMR + Z/CZ` early release of `r[-5]` inside `j = 8`, lifting `C_rev = 5` for `L = 9` -> `12.00 T`).
     - `c2(j=8) = (s3^s5)*(s6^s8)*(s4^s7^rm4) ^ Q_2(s1..s8, rm4, rm3, rm2)` (1 conditioned `CCZ` = `0.50 T` on disjoint pivots `s3, s6, rm4` + 0-T quadratic repayment; net `j = 8` rev drops `15.00 -> 14.50 T`).
   - **`DIV2 j = 12` reverse (`-1.00 T` vs raw, `8.00 -> 7.00 T`, exact replacement for `skip` `affine_erase` hit #2):** Proved `c1(j=12) = 1 ^ (~b_pre & ~s_in)` is identically affine in post-addition `u[-1]` (`c1 = (~um1_post) ^ (~b_pre) ^ s_in ^ u[8] ^ v[1]`), transforming `u[-1]` in-place to `c1` (`0 T`), running `L = 7` (`6` carries) in `C = 5` (`6.00 T`, 0 ghosts), and erasing `c1` via `0-T` `HMR + CZ`.

3. **Honest Structural Floor Verdict for Continued-Root `Q = 36, m = 7`:**
   - Exhaustive 3.13M precision/curve sweeps, GF(2) nullspace searches, Grassmannian `Gr(4, 6)` + complementary 2-subspace elimination, and 2-AND Boolean synthesis proofs establish that **continued-root `Q = 36, m = 7` (`DIV1 + FOLD_K + DIV2 + FIVE + LIFT + RECOVER`) is mathematically locked at `59,729.53` (`1,420.50 T` arith)** — proving that breaking `< 58,000` at `Q = 36` requires replacing continued-root `DIV1` with exact linear-dividend `DIV1_lin` (the separate `architecture/q36_lin_sub58/` track).

---

## 2. Stage-by-Stage Breakdown vs `council58/skip` (`Q = 36, m = 7`)

| Stage | Scope | `council58/skip` (Fwd / Rev / Tot) | `q36_front_mid` (Fwd / Rev / Tot) | Delta T | Notes / Optimality Certificate |
|---|---|---:|---:|---:|---|
| `NORM` | Read-only (`q36_back_end`) | `52.00 + 42.75 = 94.75` | `52.00 + 42.75 = 94.75` | `0.00` | Drop-in `front_start_opt` |
| `ROOT` | Read-only (`q36_back_end`) | `35.00 + 35.00 = 70.00` | `35.00 + 35.00 = 70.00` | `0.00` | Drop-in `front_start_opt` |
| `CENTRE` | Read-only (`q36_back_end`) | `9.00 + 9.00 = 18.00` | `9.00 + 9.00 = 18.00` | `0.00` | Drop-in `front_start_opt` |
| **`DIV1`** | **Ours (`div1_m7_opt.py`)** | **`149.00 + 171.50 = 320.50`** *(raw `321.50`)* | **`149.00 + 171.00 = 320.00`** *(raw `320.00`)* | **`-0.50`** *(`-1.50` vs raw)* | Exact `j=5` in-place `c1` + bundled `j=7+8` early `r[-5]` & 1-CCZ `c2_8`; **0 `affine_erase`** |
| **`FOLD_K`** | **Ours (audited)** | **`0.00 + 9.00 = 9.00`** | **`0.00 + 9.00 = 9.00`** | `0.00` | Exhaustive `2^15/2^16/2^17` `PRE_FI` proof: `0` affine `PRE_NINE` hits even w/ `c5, c6` |
| **`DIV2`** | **Ours (`div2_m7_opt.py`)** | **`122.00 + 121.00 = 243.00`** *(raw `244.00`)* | **`122.00 + 121.00 = 243.00`** *(raw `243.00`)* | **`0.00`** *(`-1.00` vs raw)* | Exact `j=12` in-place `c1` on `u[-1]` + 0-T `HMR+CZ`; **0 `affine_erase`** |
| **`FIVE`** | **Ours (`five_lift_m7_opt.py`)** | **`43.00 + 41.25 = 84.25`** | **`43.00 + 41.25 = 84.25`** | `0.00` | `nh < 5`, `L = 9`, `du = -4` all 3.13M-obstructed; `last_word` `C = 3` (`7.25 T`) tight |
| **`LIFT`** | **Ours (`five_lift_m7_opt.py`)** | **`13.00 + 13.75 = 26.75`** | **`13.00 + 13.75 = 26.75`** | `0.00` | Exhaustive 2-AND search on 24/32 care set proves `MC(h0, h1) == 3` exact |
| **`RECOVER`** | **Ours (`five_lift_m7_opt.py`)** | **`0.00 + 8.00 = 8.00`** | **`0.00 + 8.00 = 8.00`** | `0.00` | Exact `Gr(4,6)` × `280` `(U,V)` elimination proves `MC(c1(s=0)) >= 4`, `MC(c1(s=1)) >= 4` |
| `BM_HEAD + BM + BM_TAIL + END` | Read-only (`q36_back_end`) | `546.75` | `546.75` | `0.00` | Drop-in `bm_opt` (`r160`) + `endpoint_opt` |
| **Arithmetic Subtotal (`audit_cost`)** | All | `1,421.00 T` *(2 `affine_erase`)* | **`1,420.50 T`** *(**0 `affine_erase`**)* | **`-0.50 T`** *(`-2.50 T` vs raw)* | `1,333×1 + 137×½ + 71×¼ + 10×⅛` (`1,551` static, `1,200` HMRs) |
| **Direct T (`1` gate)** | `NORM` | `0.250000 T` | `0.250000 T` | `0.00` | Exact paired `1/8`-turn exception shift |
| **Phase (`33` arb. rot.)** | `q36_back_end` `r160` | `238.634443 T` (`m = 38,669,880`) | **`238.403569 T`** (**`m = 40,032,813`**) | **`-0.230875 T`** | Stacked with `q36_back_end` certified `r160` taps (`worst_x = 3171`) |
| **Total Expected Toffolis** | All | `1,659.884443 T` | **`1,659.153569 T`** | **`-0.730875 T`** | Standalone w/ `skip` backend: `1,659.384443 T` (`59,737.84`, `-18.00 pts`) |
| **Expected Score (`36 × Total T`)** | All | `59,755.84` | **`59,729.53`** | **`-26.31 pts`** | **100% 3.13M BitSim + 8-branch `proof_batch` certified** |

---

## 3. Proven Continued-Root `Q = 36, m = 7` Obstruction & Tightness Theorems

Every candidate attack from our architectural mandate was systematically tested across all `3,133,452` inputs (fast 3×11-bit L1-LUT LP + 12-round greedy GF(2) physical taps) and exact Boolean/algebraic solvers:

### 3.1 `DIV1` & `DIV2` Precision / Truncation / Rounding Obstructions
1. **`F1 = 4` `DIV1`:** Fails 3.13M LP (`-288M`).
2. **`F2 = 0` `DIV2`:** Fails small inputs `x = 3, 7, 9, 14` (`-22B`) and `x >= 16`.
3. **Telescoping `DIV2_dm1` (`mux_upto = 11`, eliminating `u[-1]` & `DIV2_LOW`):** Fails all 3.13M even restricted to `x >= 16` across all `48` `(j10, j11, ext)` centering choices (`-66.38M` on `a15`, `-51.76M` on `a16`, `-26.93M` on `a17`).
4. **`DIV2_m17` (`j = 18 dm1 = v[6]`):** Fails on `a15 / a16 / a17` (`-172M / -170M / -154M`); passes on `a14_m17` (`+19.65M`) and `a13_m17` (`+7.75M`) but with insufficient physical-tap margin.
5. **`DIV1` tail truncation (`a14_m18`, `-4.5 T`):** Physical 33-rot margin collapses to `15.24M` (`+5.94 T` phase loss > `4.5 T` arithmetic gain); `a13_m18` fails physical taps (`-5.55M`).
6. **`DIV1` extended adapt (`a16` `+3.0 T`, `a17` `+6.0 T`):** Even with exact cubic `[00011346]` (`+2.0 T`), `a17` reaches `PHYS33 = 59.63M` (`-3.14 T` phase vs `+8.0 T` arithmetic -> strictly worse net score).
7. **Delayed `r[-5]` (`j5 = 8..11`) and delayed `u[-1]` (`jm1 = 13..18`):** Wrap or fail 3.13M LP (`-12.11M` best at `j5=8, p4=dm1, au=17`).
8. **Non-`s6` `(j6_mode, j7_mode)` rules:** All fail 3.13M LP (`-59.8M` to `-139B`).
9. **Freeing `g = [k >= 8]` at `CENTRE -> DIV1` boundary:** Obstructed by `48` exact `(dr, v)` collisions between `k = 7` and `k = 8` (`4x` vs `16x` share normalized `n = x << 2k`).
10. **`DIV1 j = 8..13` `C_rev = 5` pebbling:** Verified `NW.game_add` in `council58/skip` already implements `pay2 + CREDIT` and matches `o35_div1.game_add_opt` identically (`7.50, 9.00, 10.50, 12.00, 13.50, 15.00 T` for `L = 6..11, C = 5`).
11. **`DIV1 restore_bundle` (`31.00 T`):** `rm5_post8` has symplectic rank `2` (needs `2` ANDs) and `rm4_post8` has degree `4` (`j = 7..13` tight at `14.00 T`); `len(c.free) == 5` after reclaiming `[r[-5], r[-4]]` locks `j = 14..17` at `17.00 T` (`5` kept wires + `0` free at `j = 17` vs `4` kept wires + `1` free with `no_upd_j17` both give `17.00 T`).

### 3.2 `FOLD_K` (`9.00 T`) Exhaustive Tightness Proofs
12. **Path A (`Q1 & Q2`, `n_c = 7`, `32` feats):** `min surv = 45`, `best L0 err = 19`.
13. **Path B (Rank-1 `PRE_EIGHT`):** `min |y7 & fi| = 47`.
14. **Path B (Affine `PRE_NINE` via exhaustive `PRE_FI = 1 ^ (A & B)` search):** Exhaustively enumerated all `2^15` (`X26`), `2^16` (`X27`), and `2^17` (`X28`) vectors `A` with exact `2^db` enumeration of `B` — even when keeping extra `DIV2 j = 1` carries `c5, c6` (`X29, X30`): `best |surv7| = 19` (`X26`), `18` (`X27`), `18` (`X28`), yielding **`0` affine `PRE_NINE` solutions** because `A(x) = B(x) = 1` consumes `2` affine degrees of freedom on `k9 U k7[surv7]`.

### 3.3 `FIVE + LIFT + RECOVER` (`119.00 T`) & Curve Tightness Proofs
15. **Curve & `L = 8 / 9` Sweep (`task-478`, 12-round greedy taps + exact mask on 3.13M):**
    - `L = 9`: sign-flip & 3.13M LP obstructed (`-603M`).
    - Half-bit pruning (`nh < 5`): fails 3.13M (`-959M` to `-3,954M` from `2 U = 537M` jump).
    - `L = 8 (8+1)` `[00011246]` `H >= 0`: requires `adapt_upto >= 16` (`+3.0 T` in `DIV1`), achieves `PHYS33 = 27.48M` (`+2.03 T` phase loss at `a16`) and `41.60M` (`-0.74 T` phase vs `+6.0 T` `a17` arithmetic), with `7` fwd + `8` rev ANDs for `(c1, c2)` (`deg(c2) = 5`, `deg(c1^c2) = 4`), strictly worse net score than `a15 + L = 7 (skip_linlow)`.
    - `FIVE` negated-`L` double-stash: shifts exact constant to `382 = 384 - 2` (`du = -4` fails 3.13M at `-349B` due to `2^7` `BM` scaling -> `134M` per unit of `u`). `last_word` reverse `C = 3` (`7.25 T = (7.50 + 7.00)/2`) hits the exact `L = 6/5, C = 3` pebbling floor.
16. **`LIFT (h0, h1)` (`26.75 T`):** Exhaustive 2-AND search over all `683` distinct 1-AND gates on the `24/32` care set × all `8,128` pairs `(u, v)` in `span(1, x0..x4, g1)` found **`0` 2-AND circuits** (for both `h1 = g1` and `h0 ^ h1 = g1`) -> **proves exact `MC(h0, h1) == 3`**.
17. **`RECOVER` (`8.00 T`):** Exact Grassmannian `Gr(4, 6)` (`651` 4-dim subspaces) × all `280` complementary `(U, V)` 2-subspace splits + full nullspace enumeration proves **`0` exact 3-AND circuits** for both `c1(L6=0)` (`58/64` care) and `c1(L6=1)` (`55/64` care) -> **proves `MC(c1(L6=0)) >= 4` and `MC(c1(L6=1)) >= 4`**. Span checks confirm `h0, h1, h0^h1` are non-affine over `(z0..z4, s, c0, a, b, z, base, e_out, c1)`.
18. **True 32 Rotations (`w & ~1`, dropping `angles[0]`):** Obstructed on all continued-root `m = 7` frontends because `2^28 / 2 = 134.2M > max_REL33 = 94.14M` (`M32 <= -39.88M` on `skip`).

---

## 4. Exhaustive Verification Receipts & Deliverable Hashes

All verification executed single-threaded (`OPENBLAS/MKL/OMP/NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`) via [`build_q36_front_mid.py`](build_q36_front_mid.py) (`79.77s` end-to-end) and recorded in [`results.json`](results.json):

| Check | Scope / Config | Result |
|---|---|---|
| **Independent Cost Audit (`audit_cost.count`)** | [`invsqrt.kmx`](invsqrt.kmx) | **PASS:** `1,420.50 T` expected (`1,551` static: `1,333×1 + 137×½ + 71×¼ + 10×⅛`; `CCX=1,298.25, CSWAP=83.0, CCZ=39.25`), `1,200` HMRs, `33` arbitrary phases on `[18, 20, 24, 28]`, `1` direct T (`0.25 T`), `2` Clifford, `21,871` ops |
| **`affine_erase` Usage** | Exact algebraic post-passes only (`simplify` + `clifford`) | **`0` `affine_erase` rewrites** (`affine_erase_used = False`) |
| **Multi-Seed Randomized-HMR `K.Sim`** | `6` seeds `(42..505)` × `6,175` inputs (all `1..2048` + `WITNESS` + random) | **PASS:** `0` qubit, scratch, or phase mismatches |
| **Exhaustive QHDL `BitSim` (Full Domain)** | All `3,133,452` inputs (`Q = 36`, `outcome="zero"`) | **PASS (`6.65s`):** `failures = 0`, `margin = 40,032,813` (`worst_x = 3171`), `max_ratio = 0.9990149192`, `x_restored = True`, `scratch_clean = True` |
| **Multi-Seed Randomized-HMR QHDL `BitSim`** | `6` seeds `(42..505)` × `8,192` inputs (all `1..2048` + random) | **PASS:** `x_restored = True`, `scratch_clean = True`, `min_margin >= 40,032,813` |
| **Exhaustive Symbolic Branch Proof (`branches.proof_batch`)** | All `2^3 = 8` `BIT_INVERT` branches (`{288, 289, 290}`) × all `3,133,452` inputs | **PASS (`69.91s`):** `residual_signs = 0`, `input_restored = True`, `scratch_clean = True` (`27–28` conditional intervals, `88–90` assignments per branch) |
| **KMB Binary Round-Trip (`binary.encode`)** | [`invsqrt.kmb`](invsqrt.kmb) | **PASS:** `199,244` bytes, `version = 2`, `qubits = 36`, `nbits = 1,200`, `nregs = 1`, deterministic byte-exact match |

### File SHA-256 Hashes (`architecture/q36_front_mid/`)

| File | Size (B) | SHA-256 |
|---|---:|---|
| [`div1_m7_opt.py`](div1_m7_opt.py) | `22,430` | `b5e15c54bc14ad4d466abd7e37bb9fe305394cd70af832226392fc9360178c76` |
| [`div2_m7_opt.py`](div2_m7_opt.py) | `8,677` | `1ea843c61716a545ade41bde9a764a78b011b4401ba0fa5cd7b92d2e47bdf8a7` |
| [`five_lift_m7_opt.py`](five_lift_m7_opt.py) | `1,883` | `146cc66587698bd8b8ed4cdc4f370ac213619f8dde1939cc130417218166ee1f` |
| [`build_q36_front_mid.py`](build_q36_front_mid.py) | `13,454` | `dfe590d548f0d8d5c5e952e9c644eb0aefb88b3d36bf0d1ee0a568befad9a195` |
| [`invsqrt.kmx`](invsqrt.kmx) | `247,594` | `35d3835fafc3e2e7ad6892faa7aff07be2087bb013e268ec28d74add9ff6dd69` |
| [`invsqrt.kmb`](invsqrt.kmb) | `199,244` | `a33807a309cbc3ea72a89161115cfc71357b8cedb0645bcd1f10c250dbf606bb` |

---

## 5. Exact Integration Contract for Stacking with `q36_back_end`

Our middle builder `build_q36_front_mid.mid_builder_opt` implements the exact `mid_builder(c, F, d, v) -> (U, F_sat)` hook exported by `architecture/q36_back_end/build_q36_back_end.py`:

```python
import build_q36_back_end as bq
from build_q36_front_mid import mid_builder_opt

cfg = bq.load_config("architecture/q36_back_end/champion_config.json")
c, coeff, meta = bq.build_circuit(cfg, mid_builder=mid_builder_opt)
# Produces exact 1,420.50 T arith (ZERO affine_erase!) + 238.403569 T phase (m=40,032,813) + 0.25 T direct_t
# => 1,659.153569 T -> 59,729.53 (verified 0 errors across all 3,133,452 inputs & all 8 BIT_INVERT branches).
```

- **Entry contract (`front_start_opt.front_start` -> `mid_builder_opt`):** `(F[4], d[15], v[7])`, `9` clean free wires + `c.rare` live (`peak Q = 36`).
- **Exit contract (`mid_builder_opt` -> `bm_opt.mainstage`):** `(U[20], F_sat[3])`, `6` clean free wires, bit-exact match to `council58/skip`'s `(U, F)` on all `3,133,452` inputs (no changes to `TAPS`, `angles`, `WITNESS`, `BOUNDARY`, or `unscale_masks`).
- **Zero `affine_erase` requirement:** Both `council58/skip` `affine_erase` hits (`DIV1 j = 5` and `DIV2 j = 12`) are replaced inside `div1_opt` and `div2_opt` by exact algebraic in-place carries + `0-T` `HMR + CZ`, so downstream pipelines only run exact `simplify` + `clifford.reduce_circuit`.
