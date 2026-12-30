<!-- SPDX-License-Identifier: Apache-2.0 -->
# Q35 Frontend v2 (`architecture/o35_front_v2/`): Track A / Track B / Track C Final Report

**Target:** Google VQCC Benchmark I (`invsqrt`, $x \in [1, 3{,}133{,}452]$, $Q = 35$, strict `< 58,000` budget $C < 1{,}657.142857\text{ T}$).  
**Baseline:** `architecture/o35_curve/j61_front_opt.kmx` (`761.75 T`) + `o35_end` (`500.50 T`):
- `#1 L=6` baseline (`j61_L6_h6_4q2and_Hge0_cap60`): `761.75 + 500.50 + 236.065 = 1,498.315 T` (`P -> U` budget `158.828 T`, $M = 59.03\text{M}$).
- `#1 L=7` baseline (`j61_L7_h5_4q2and_Hge0_cap60`): `761.75 + 500.50 + 238.932 = 1,501.182 T` (`P -> U` budget `155.961 T`, $M = 38.40\text{M}$).

---

## 1. Executive Summary & Exhaustively Verified Champions (All 3,133,452 Inputs)

Every number below is **gate-level audited** (`audit_cost.count`), **5-seed random-HMR `K.Sim`-verified**, and **exhaustively verified over all 3,133,452 legal inputs** via QHDL `BitSim` + `branches.proof_batch` (`front_residual_signs == 0`, `back_residual_signs == 0`, `input_restored == True`, `scratch_clean == True`), with **100% wire-compatible drop-in Q35 interface** (`peak = 35`, `6` clean wires on exit, `H in [0, 4064]`, `C in [0, 64]`, unchanged `SCALE_fwd`).

| Champion | `L` | Frontend KMX (`audit_cost`) | Backend KMX (`audit_cost`) | Phase Charge (`M`) | **Outer Total** | **Strict `P->U` Budget** | Delta vs `j6_1` |
|---|---|---|---|---|---|---|---|
| **`a14_d2m18_L6_ub2` (#1 ALL-TIME `L=6`)** | **6** | **`753.25 T`** (`-8.50 T`) | **`500.50 T`** | `240.6867 T` (`29,508,132`) | **`1,494.4367 T`** | **`162.7062 T`** | **`-3.878 T`** (`+3.878 T` budget!) |
| **`a14_d2base_L6_ub1` (#2 `L=6`, zero `DIV2` change)** | **6** | **`755.25 T`** (`-6.50 T`) | **`500.50 T`** | `239.1363 T` (`37,235,887`) | **`1,494.8863 T`** | **`162.2565 T`** | **`-3.429 T`** (`+3.429 T` budget!) |
| `a14_d2m18_L6_h5_ub2` (`nh_keep=5` bonus) | 6 | `753.25 T` (`-8.50 T`) | `500.50 T` | `241.332 T` (`26.78M`) | `1,495.082 T` | `162.060 T` | `-3.233 T` (+1 fewer `FIVE` half-product!) |
| `j6_1_L6` (prior baseline) | 6 | `761.75 T` | `500.50 T` | `236.065 T` (`59.03M`) | `1,498.315 T` | `158.828 T` | `0.000 T` |
| `j6_1_L7` (still `#1 L=7` at exact gate cost) | 7 | `761.75 T` | `500.50 T` | `238.932 T` (`38.40M`) | `1,501.182 T` | `155.961 T` | `0.000 T` |
| `a15_d2base_L7_ub1` (best Track A `L=7`) | 7 | `758.75 T` (`-3.00 T`) | `500.50 T` | `242.631 T` (`22.04M`) | `1,501.881 T` | `155.262 T` | `+0.699 T` |

### Audited Gate-Level Stage Breakdown (`front_a14_d2m18_L6_ub2.kmx`, `753.25 T` vs `809.50 T` council58 -> `-56.25 T`!)
| Stage | `council58` | `j61_front_opt` | **`front_a14_d2m18`** | Delta vs `j6_1` | Mechanism |
|---|---:|---:|---:|---:|---|
| `NORM (U5)` | `95.00` | `95.00` | `95.00` (`52+43`) | `0.00` | Peak 35 |
| `ROOT` | `54.00` | `54.00` | `54.00` (`27+27`) | `0.00` | Peak 34 (`1 T/carry`, 0 ghosts) |
| `CENTRE` | `16.00` | `16.00` | `16.00` (`8+8`) | `0.00` | Peak 34 (`1 T/carry`, 0 ghosts) |
| `DIV1` | `381.00` | `345.75` | **`339.25`** (`156+183.25`) | **`-6.50`** | **`DIV1_a14`**: `j=15..18` all `dm1`, bundled `j=15..18 + retire` (`w_c1_15, w_c1_16, w_c1_17` live on 3 of 4 free wires, 0 ghosts on `j=15,16,17`!) |
| `DIV2 + D2_LOW` | `246.50` | `240.50` | **`238.50`** (`116+122.50`) | **`-2.00`** | **`DIV2_mux18`**: `j=19` drops `h19 = s19 ? v5 : v4` mux -> `cin = v5` (`1.0+1.0 = 2.00 T` vs `4.00 T`, **strictly improves accuracy too**!) |
| `SCALE` | `17.00` | `10.50` | **`10.50`** (`1+9.5`) | `0.00` | Compressed `Q1(rank-1) & Q2(2.5-T stump) + LO_PAIR` re-synthesized for `a14_d2m18` |
| **TOTAL** | **`809.50`** | **`761.75`** | **`753.25`** | **`-8.50 T`** | **Peak 35, 6 clean wires, `residual_signs = 0` on all 3,133,452 inputs** |

### Audited Standalone Gate-Level Primitives Built in `front_v2_opt.py`
- **`div1_a14.kmx`**: `156.00 + 183.25 = 339.25 T` (`-6.50 T` vs `j6_1`, peak 35, 6 clean wires, `residual_signs = 0`).
- **`div1_a15.kmx`**: `157.00 + 185.75 = 342.75 T` (`-3.00 T` vs `j6_1`, peak 35, 6 clean wires, `residual_signs = 0`).
- **`div2_dm1_s_v0.kmx`**: **`111.00 + 115.50 = 226.50 T`** (**`-14.00 T` vs `o35_div2` `240.50 T`!**, peak 35, 5 free wires pre-`SCALE`, `residual_signs = 0`). Implements our **Telescoping Wire-Elimination Theorem**: when `j=14..19` all use `cin = d_m1`, `u[-1]` telescopes to pure 2-bit affine `ext_const ^ u[7] ^ v[j-14]`, eliminating the `u[-1]` physical wire completely (`0.00 T` `D2_LOW`, `j=14..19 = 12+10+8+6+4+2 = 42.00 T` with `0` ghosts!).
- **`front_j61_d2m17.kmx`**: `361.00 + 396.75 = 757.75 T` (`-4.00 T` vs `j6_1`, `DIV2_mux17 = 236.50 T`, `residual_signs = 0`).
- **`front_a15_d2base.kmx`**: `362.00 + 396.75 = 758.75 T` (`-3.00 T` vs `j6_1`, `residual_signs = 0`).

---

## 2. Track A Findings: `(F1, F2)` Precision & `DIV1/DIV2` Rounding Obstructions & Wins

Exhaustive full-3,133,452-input wrap checks (`scan_exact_3m_span.py`, `scan_exact_3m_subsets.py`, `verify_3m_real_winners.py`, `sweep_d2m18_d2m17_ub_and_l8.py`) established:

1. **`F1 = 4` (`DIV1`) is mathematically obstructed across all 3,133,452 inputs:** Best zero-wrap `F1=4` (`j6=s, j7=sym_s, tail=sym_s`) has exact 3.13M `2*(P - P_ex) in [-9.31, +6.97]` (`span = 16.28`, `rspan = 2.040`), failing relaxed LP (`-349.4M` at `L=6`, `-499.6M` at `L=7`). Even paired with `F2=2`, `rspan = 1.881` still fails.
2. **`F2 = 0` (`DIV2`) is mathematically obstructed across all 3,133,452 inputs:** `j6_1 + F2=0` has `rspan = 1.930`; `D1_adapt_all + F2=0` has `rspan = 1.759` and fails relaxed LP even with `x<=63` excluded (`-22.05M` at `L=6`, `-290.0M` at `L=7`).
3. **Exhaustive 64-mask `DIV2 (j=14..19)` wrap theorem:** Out of all 64 subsets of `j=14..19` (mux vs `dm1`), **only the 7 prefix masks** (`mux_upto in {13, 14, 15, 16, 17, 18, 19}`) have `w2 = 0` across all 3,133,452 inputs; all 57 non-prefix masks wrap.
4. **Why `DIV2_mux18` (`j=19 dm1`) is strictly superior to `o35_div2`:** At `j=19`, `T_val = d >> 7 = 1` and `d_m1 = v[5]` is the exact $1/2$ bit (nearest-integer rounding), whereas `mux(s19, v5, v4)` used the $1/4$ bit `v[4]` half the time. Dropping `h19` saves **exact `-2.00 T`** AND raises relaxed margin dramatically (`aall_d2m18 L=6 ub=+2` reaches **`rel = 116.41M`, `fin = 68.09M`**; `a17_d2m18 L=6 ub=+2` reaches **`fin = 68.73M`, `ph = 235.051 T`**, beating `j6_1`'s `59.03M` by `+9.70M`!).
5. **Why `DIV2_dm1` (`226.50 T`, `-14.00 T`) did not beat `a14_d2m18` net on `L=6`:**
   - Paired with `DIV1_aall` (`351.75 T` exact wire-counted cost, `+6.00 T` vs `j6_1` because `j=18 adapt` requires 2 clean wires in `restore_tail_bundle`!), `aall_dm1_s_1ms_n13v0_e13` (`753.75 T` front) passes all 3.13M inputs (`M = 23.60M`, `OUT = 1,496.426 T`), and `aall_d2dm1` + 1-AND `SWAP_12_21(p[19])` (`755.75 T` front) reaches `rel = 69.18M`, `fin = 22.68M` (`OUT = 1,498.69 T`).
   - Paired with cheaper `DIV1_j61` (`345.75 T`, front `747.75 T`), `j61_dm1` has `rel = 40.77M` but `mand0 = 192` saturates the `~145`-dim GF(2) linear CNOT tap space of `short_body.inputs`, collapsing `fin` to `6.36M` (`OUT = 1,501.165 T` with `SWAP_12_21`).
6. **Why `j6_1` remains `#1` for `L=7` (`1,501.182 T`):** Exact wire-counting revealed `DIV1_a17` (`j=17 adapt`) costs `+3.00 T` (`348.75 T`, NOT `+1.00 T`, due to the 4-clean-wire bottleneck in `restore_tail_bundle`), making `a17_d2base L=7` cost `764.75 + 500.50 + 237.309 = 1,502.56 T`. The cheapest verified Track A `L=7` challenger is `a15_d2base L=7` (`758.75 + 500.50 + 242.631 = 1,501.881 T`, `M = 22.04M`, `+0.70 T` behind `j6_1 L=7`).

---

## 3. Track B Findings: `L = 8` (`B = 12`, `C in [0, 16]`) Full-Domain Feasibility Proof

Exhaustive 3,133,452-input per-bin oracle + smooth-curve + physical-tap analysis (`hunt_d2dm1_and_l8.py`, `solve_l8_cubic.py`, `diag_l8_worst_bins.py`, `probe_f22_l8_taps.py`) settled `L = 8` definitively:

| Frontend | Exact Full-3.13M Per-Bin Oracle | Best Smooth `f_ex(T8)` (`rel`) | Physical CNOT Tap Result (`L=8`) | Verdict |
|---|---|---|---|---|
| `j6_1` (`F2=1`) | `-9.53M` (`44` neg) | Infeasible | Infeasible | **Mathematically obstructed** |
| `f5_aall` (`F2=1`) | **`+28.01M`** (`0` neg, `min_gap=+1.193 U`) | `-1.87M` (`ub=+2`) | Infeasible (intra-bin drift `256*2t = 3.40 U` separates adjacent bins `T8=1741` vs `1440` by `2.58 U`) | Smooth curve obstructed |
| `f5_aall_f22` (`F2=2`) | **`+43.19M`** (`0` neg, `min_gap=+1.802 U`) | **`+48.13M`** (`ub=+4`) / `+37.30M` (`ub=+1.5`) | **`f_ex + 1.5` PASSES ALL 3.13M!** (`M = +0.26M`, `ph = 272.233 T`, `C in [0, 16]`, `sc = 9`) | **Feasible, but net worse** (`+33.3 T` phase + `+12..15 T` `F2=2` > `-35 T` `LIFT+RECOVER` saving; `mand0 = 265..315` saturates 145-dim linear taps!) |
| `f5_aall + p7` (`1-AND`) | — | `+40.69M` | Non-bijective at bin boundary `T8 -> T8+1` (`bij=False`) | Non-bijective |

---

## 4. Track C Audit: Pure Drop-In Compression on `761.75 T`

- **`ROOT` (`54.00 T`) & `CENTRE` (`16.00 T`):** Already achieve the 1-T-per-carry, 0-ghost lower bound (`C = 9` free wires; `j=5` has degree-3 `MC >= 2` even restricting to reachable `(X[20], X[21]) != (0, 0)`).
- **`NORM_fwd` (`52.00 T`) & `U5_rev` (`43.00 T`):** `MC(P[9]) >= 16` is proved tight; SAT peeling search for `NET10 <= 14` / `NET11 <= 16` timed out without solutions; `U5_rev` `P8/P6/P4/P2` erasure (`5.00 T`) matches degree-5 `C^4Z` (`1.5 T` each) + `CCZ` (`0.5 T`).
- **`DIV2 j=1..13` (`184.50 T`):** `j=1` (`13.00 T`) and `j=13` (`12.00 T`) have `0` ghosts; `j=2..12` (`14.50 T` each) have `L = 6, C = 5` (`30` live wires: `19 D + 6 v + 4 k + 1 sign`), hitting the exact `L + 1 + 0.5 = 7.50 T` pebbling lower bound.
- **`SCALE_rev` (`9.50 T`):** Tested all 13 winning DBs — none admit 1-hyperplane `k==9` (`lin_Q1_dim = 0`), and all 5 synthesized DBs hit `Q1(rank-1) & Q2(2.5-T stump) + 2-hyperplane LO_PAIR` (`10.50 T` total `SCALE`).

---

## 5. Delivered Artifacts (`architecture/o35_front_v2/`)

| File | Description |
|---|---|
| `front_v2_opt.py` | Clean modular Q35 frontend library (`build_div1_v2`, `_emit_div2_tail_mux18/17`, `emit_div2_dm1_clean`, `build_u5_front_a14_d2m18`, `build_u5_front_a14_d2base`, `build_u5_front_j61_d2m17`, `build_u5_front_a15_d2base`). |
| `front_a14_d2m18_L6_ub2.kmx` | **#1 Champion Frontend (`753.25 T`, peak 35, 6 clean wires, exhaustive 3.13M `residual_signs = 0`).** |
| `o35_end_a14_d2m18_L6_ub2.kmx` | **#1 Champion Backend (`500.50 T`, peak 35, exhaustive 3.13M bridge `residual_signs = 0`, `OUT = 1,494.4367 T`, `BUD = 162.7062 T`).** |
| `p_a14_d2m18.npy`, `H_a14_d2m18_L6_ub2.npy`, `fpar_a14_d2m18_L6_ub2.npy` | Exact 3,133,452-input `P` table and 16,384-entry `H(T)`, `f_par(T)` tables (`H in [0, 4064]`, `C in [0, 64]`) for `#1` champion! |
| `front_a14_d2base_L6_ub1.kmx` | **#2 Champion Frontend (`755.25 T`, peak 35, 6 clean wires, zero `DIV2` changes, exhaustive 3.13M `residual_signs = 0`).** |
| `o35_end_a14_d2base_L6_ub1.kmx` | **#2 Champion Backend (`500.50 T`, exhaustive 3.13M bridge `residual_signs = 0`, `OUT = 1,494.8863 T`, `BUD = 162.2565 T`, `M = 37.24M`).** |
| `p_f5_a14_d2base.npy`, `H_a14_d2base_L6_ub1.npy`, `fpar_a14_d2base_L6_ub1.npy` | Exact `P`, `H(T)`, `f_par(T)` tables for `#2` champion! |
| `div1_a14.kmx`, `div1_a15.kmx`, `div2_dm1_s_v0.kmx`, `front_j61_d2m17.kmx`, `front_a15_d2base.kmx` | Audited standalone reversible KMX blocks (`339.25 T`, `342.75 T`, `226.50 T`, `757.75 T`, `758.75 T`). |
| `build_and_verify_champions_3m.py`, `results.json` | Complete reproducible exhaustive 3,133,452-input verification script and machine-readable audit/proof ledger. |
