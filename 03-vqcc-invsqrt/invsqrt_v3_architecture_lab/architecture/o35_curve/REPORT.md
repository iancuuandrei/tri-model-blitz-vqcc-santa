# `o35_curve`: Q35 `j6_1` Optimized Frontend (`761.75 T`), `o35_end` (`500.50 T`) Integration & Verified Zero-LUT Algebraic Curves

## 1. Executive Summary

By combining `j6_1` `DIV1` rounding (`cin = 1` at `j = 6`, `cin = s7` at `j = 7`) with `o35_div1`'s `S5b` techniques, `o35_div2`'s `DIV2 + SCALE` compression, and `o35_end`'s `500.50 T` backend, we push the **complete outer Q = 35 inverse-square-root cost strictly below `1,500 T` (`1,498.315 T`)**, expanding the strict `< 58,000` budget for the `P -> U` middle conversion from **`95.33 T`** (`council58`) and **`146.08 T`** (`o35` on unchanged `p0.npy`) to **`158.828 T`** (**`+63.50 T` over `council58`**, **`+12.75 T` over `o35` on `p0.npy`**).

| Configuration (Peak `Q = 35`) | Frontend | Backend (`high_t=False`) | Phase Charge | **Outer Total** | **Strict `P -> U` Budget (`< 58,000`)** | Margin (`M`) |
|---|---:|---:|---:|---:|---:|---:|
| `council58` baseline (`p0.npy`, 7-bit LUT cubic) | `809.50` | `511.50` | `240.812` | `1561.812` | `95.331 T` | `28,958,391` |
| `o35_div1 + o35_div2 + o35_end` (`p0.npy`, 7-bit LUT) | `769.75` | `500.50` | `240.812` | `1511.062` | `146.081 T` | `28,958,391` |
| **`j6_1` + `L=6` `4q2and` `H>=0` (`j61_L6_h6_4q2and_Hge0_cap60`)** | **`761.75`** | **`500.50`** | **`236.065`** | **`1498.315`** | **`158.828 T`** | **`59,028,451`** |
| **`j6_1` + `L=6` `4q2and` zero-cap (`j61_L6_h6_4q2and_nocap_ubm1`)** | **`761.75`** | **`500.50`** | **`236.943`** | **`1499.193`** | **`157.950 T`** | **`51,744,994`** |
| **`j6_1` + `L=6` `4q1and` zero-cap (`j61_L6_h6_4q1and_nocap_ubm1`)** | **`761.75`** | **`500.50`** | **`237.436`** | **`1499.686`** | **`157.457 T`** | **`48,056,450`** |
| **`j6_1` + `L=6` `nh=3` (1 MAJ!) zero-cap (`j61_L6_h3_i7_4q2and_nocap`)** | **`761.75`** | **`500.50`** | **`238.444`** | **`1500.694`** | **`156.449 T`** | **`41,312,498`** |
| **`j6_1` + `L=7` `H>=0` 5-bit A5 (`j61_L7_h5_4q2and_Hge0_cap60`)** | **`761.75`** | **`500.50`** | **`238.932`** | **`1501.182`** | **`155.961 T`** | **`38,396,124`** |
| **`j6_1` + `L=6` 0-inner-AND zero-cap (`j61_L6_h6_4qlin_nocap_ubm1`)** | **`761.75`** | **`500.50`** | **`243.287`** | **`1505.537`** | **`151.605 T`** | **`19,974,803`** |

Every frontend KMX (`j61_front_opt.kmx`), all **9** synthesized `o35_end` (`500.50 T`) backend KMX circuits, and all **9** two-block Q35 bridges were verified **exhaustively across all 3,133,452 legal inputs** via independent `audit_cost.count`, 5-seed random-HMR `K.Sim`, QHDL `BitSim`, and **exhaustive 3,133,452-input symbolic all-outcome HMR sign proofs (`branches.proof_batch`, `residual_signs = 0`)**.

---

## 2. Gate-Level `j6_1` Optimized Frontend (`761.75 T`, `-47.75 T` vs `council58`)

Delivered in [j61_front_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/j61_front_opt.py) and emitted as [j61_front_opt.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/j61_front_opt.kmx) (`SHA-256: bae5068518a62aaf54091245f9c05039f2fbac50cb76a5c5fb9bfce90fa7fa79`), with zero modifications to any file outside `architecture/o35_curve/`.

### 2.1 `DIV1_j61_S5b`: `345.75 T` (`retire=True`) / `329.75 T` (`retire=False`)

Under `j6_1` rounding (`cin = ~s5` at `j = 6`, `cin = s7` at `j = 7`), the low residues simplify dramatically into pure affine expressions that eliminate forward ANDs, free clean wires earlier in reverse, and cut `DIV1` by **`-8.00 T` below `o35_div1` (`353.75 T`)** and **`-35.25 T` below `council58` (`381.00 T`)**:

| DIV1 Block | `council58` | `o35_div1` (`S5b`, `p0`) | **`DIV1_j61_S5b`** | Delta vs `S5b` | Algebraic Mechanism |
|---|---:|---:|---:|---:|---|
| `j = 1..5` | `50.0 + 50.5 = 100.50` | `50.0 + 50.5 = 100.50` | **`50.0 + 50.5 = 100.50`** | `0.00` | Unchanged (`plus_opt` + `pay2`). |
| `j = 6` | `12.0 + 14.0 = 26.00` | `12.0 + 11.0 = 23.00` | **`11.0 + 10.5 = 21.50`** | **`-1.50`** | `cin = ~s5` (0 ANDs); `r[-2]_a6 = 1^s4^s5` (affine, freed in 0 T before rev -> `C=7`, `L=8` -> `9.50 T`); `c1(j=6) = MAJ(~s4, s6, ~s5)` computed directly on `r[-1]`. |
| `j = 7` | `13.0 + 21.0 = 34.00` | `13.0 + 13.0 = 26.00` | **`11.0 + 11.0 = 22.00`** | **`-4.00`** | `cin = s7` gives `c1(j=7) = MAJ(s7, ~s5, s7) = s7` (0 ANDs!); BOTH `r[-4]_a7 = s5^s7` and `r[-3]_a7 = s4^s5^s6^s7` are pure affine (0 ANDs!); `c2(j=7) = s7 ^ ((1^s4^s7)&(s5^s6))` written directly onto `r[-2]`; rev `L=8, C=6` -> `10.00 T`. |
| `j = 8` | `13.0 + 22.0 = 35.00` | `13.0 + 15.0 = 28.00` | **`13.0 + 12.5 = 25.50`** | **`-2.50`** | Pure affine pre-`j=8` `r[-4], r[-3]` let forward write `c1(j=8) = (1^s5)^((s5^s6)&(s5^s8^w1))` onto `r[-4]` and `c2(j=8)` onto `r[-3]`. Bundled `j=7+8` rev erases `r[-4]` before upper adder (`L=8, C=4` -> `11.00 T`), erases `w_c3` via live `r[-3]` (`0 T`), and erases `r[-3]=c2(j=8)` via 1 `CCZ(s4^s5, s4^s6, s4^s8^w1)` (`0.50 T`) using live `r[-5]=w1`. |
| `j = 9` | `12.0 + 20.0 = 32.00` | `12.0 + 15.75 = 27.75` | **`12.0 + 15.75 = 27.75`** | `0.00` | `S5b` optimal `(L=11, C=4)` schedule (`15.75 T`). |
| `j = 10..15` | `51.0 + 61.5 = 112.50` | `51.0 + 61.5 = 112.50` | **`51.0 + 61.5 = 112.50`** | `0.00` | `plus_opt` (`C=4`). |
| `j = 16..18 + retire` | `10.0 + 31.0 = 41.00` | `10.0 + 26.0 = 36.00` | **`10.0 + 26.0 = 36.00`** | `0.00` | `S5b` bundled tail + no-update `j=18` + exact 2-AND `j6_1` `R^(9)`: `w1=(s6^s7)&(s7^s8)`, `r[-4]=(s4^s7)^((s5^s6)&(s5^s8^w1))`, `r[-5]=s5^s6^w1`. |
| **TOTAL `DIV1`** | **`381.00 T`** | **`353.75 T`** | **`345.75 T`** | **`-8.00 T`** | **`-35.25 T` vs `council58` (`static=365, HMRs=296, residual_signs=0`)** |

### 2.2 Compressed `DIV2 + SCALE` for `j6_1` (`251.00 T`) & Full Frontend Ledger (`761.75 T`)

Importing `o35_div2`'s `DIV2 + bundled D2_LOW` (`240.50 T`) and synthesizing exact 255-row compressed `SCALE_rev` masks on `p_j6_1.npy` via [synth_j61_front_scale.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/synth_j61_front_scale.py) (`7.0 s`):
- `J61_SCALE_Q1 = (40650918, 130752624, 9440689)` (rank 1: `63/63` `k>=8`, `50/192` `k=7` survivors)
- `J61_SCALE_Q2_STUMP = (22114342, 44362991, 79147249, 93628168, 11303807)` (`Q1 & Q2_stump == [k >= 8]` on all 255 rows)
- `J61_SCALE_LO_PAIR = (40489650, 57804076)` (`L1 & L2 == [k == 9]` on all 63 `k >= 8` rows)

Full `j61_front_opt.kmx` stage breakdown (`peak = 35`, `6` clean wires `[32, 31, 34, 33, 25, 30]`, `split_op = 5193`):
- `NORM (U5)`: `52.00 + 43.00 = 95.00 T`
- `ROOT`: `27.00 + 27.00 = 54.00 T`
- `CENTRE`: `8.00 + 8.00 = 16.00 T`
- `D1 (DIV1_j61_S5b)`: `158.00 + 187.75 = 345.75 T`
- `DIV2 (+ bundled D2_LOW)`: `117.00 + 123.50 = 240.50 T`
- `SCALE (compressed)`: `1.00 + 9.50 = 10.50 T`
- **Total Frontend**: **`363.00 + 398.75 = 761.75 T`** (`audit_cost.count = 761.75 T`, `static = 793`, `HMRs = 605`, `direct_t = 1`).
- **Exhaustive 3,133,452-input QHDL `BitSim` + `branches.proof_batch`**: PASS in `11.7 s`, **`residual_signs = 0`**, `conditional_intervals = 12`, `assignments_checked = 26`, `input_restored = True`, `scratch_clean = True`, exact match to `p_j6_1.npy` and small-x + high-T phase; plus 5-seed random-HMR `K.Sim` round-trip PASS (`0` errors).

---

## 3. Exhaustively Verified Zero-LUT Algebraic Curves + `o35_end` (`500.50 T`) Bridges

Using our nested Stern ISD synthesizer ([synth_and_verify_o35_end.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/synth_and_verify_o35_end.py)), we synthesized exact 255-row `o35_end` scale masks (`Q1`, `Q2_stump`, `P8`), exported exact `H(T)` / `f_par(T)` `.npy` arrays, emitted `o35_end_{name}.kmx` (all audited at **exact `500.50 T`**, `static = 534`, `HMRs = 371`, `33` arbitrary phases on `[2, 3, 25, 27]`, `0` direct T, `1` Clifford), and ran **exhaustive 3,133,452-input two-block Q35 bridges** (`j61_front_opt.kmx` `761.75 T` + `P -> U(H(T))` + `o35_end_{name}.kmx` `500.50 T`, **all `residual_signs = 0`**) for **9 diverse zero-LUT `j6_1` curves**:

| Curve Name (in `j61_backend_masks.json`) | `L, B` | `nh` | Cubic (inner ANDs) | Cap (`ncap`) | `H` real | `C` real | Margin (`M`) | Phase (`T`) | **Outer (`T`)** | **`P -> U` Budget** | `CX` | Backend KMX SHA-256 (12 hex) |
|---|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---|
| **`j61_L6_h6_4q2and_Hge0_cap60`** | `6, 14` | `6` | `4q_2and` (2) | `60` (`65`) | **`[0, 4064]`** | **`[0, 64]`** | **`59,028,451`** | **`236.065`** | **`1498.315`** | **`158.828 T`** | `53` | `20476685e7b7` |
| **`j61_L6_h6_4q2and_nocap_ubm1`** | `6, 14` | `6` | `4q_2and` (2) | **NONE (`0`)** | `[-1, 4064]` | `[-1, 64]` | `51,744,994` | `236.943` | **`1499.193`** | **`157.950 T`** | `55` | `82909498ccc2` |
| **`j61_L6_h6_4q1and_nocap_ubm1`** | `6, 14` | `6` | `4q_1and` (1) | **NONE (`0`)** | `[-1, 4064]` | `[-1, 64]` | `48,056,450` | `237.436` | **`1499.686`** | **`157.457 T`** | `55` | `d6e720c02bb2` |
| **`j61_L6_h3_i7_4q2and_nocap`** | `6, 14` | **`3`** | `4q_2and` (2) | **NONE (`0`)** | `[-2, 4064]` | `[-1, 64]` | `41,312,498` | `238.444` | `1500.694` | **`156.449 T`** | `67` | `1d64186f679f` |
| **`j61_L7_h5_4q2and_Hge0_cap60`** | **`7, 13`** | `5` | `4q_2and` (2) | `60` (`33`) | **`[0, 4064]`** | **`[0, 32]`** | **`38,396,124`** | `238.932` | `1501.182` | **`155.961 T`** | `51` | `b977c64e6b18` |
| **`j61_L7_h5_4q2and_nocap_ubm1`** | **`7, 13`** | `5` | `4q_2and` (2) | **NONE (`0`)** | `[-1, 4064]` | `[-1, 32]` | `32,905,317` | `239.960` | `1502.210` | **`154.932 T`** | `48` | `00a60945f6ed` |
| **`j61_L6_h6_4qlin_nocap_ubm1`** | `6, 14` | `6` | **`4q_lin` (0!)** | **NONE (`0`)** | `[-1, 4064]` | `[-1, 64]` | `19,974,803` | `243.287` | `1505.537` | **`151.605 T`** | `56` | `19cf452d269e` |
| **`j61_L7_h4_i7_4q2and_Hge0_cap60`** | **`7, 13`** | **`4`** | `4q_2and` (2) | `60` (`33`) | **`[0, 4064]`** | **`[0, 32]`** | `19,121,450` | `243.578` | `1505.828` | **`151.314 T`** | `55` | `2a3f3970fd74` |
| **`j61_L6_h6_4qP2_nocap62_ubm1`** | `6, 14` | `6` | **`4qP_2and` (even-U!)** | **NONE (`0`)** | `[-1, 4064]` | `[-1, 64]` | `12,429,404` | `246.449` | `1508.699` | **`148.443 T`** | `57` | `aeb09acea3ee` |

*(Additional 10 full-domain verified curves—including `j61_L6_h4_i7_4q2and_nocap` at `BUD = 157.53 T`, `j61_L7_h5_4q1and_nocap_ubm1` at `BUD = 154.28 T`, and `j61_L6_h6_4q2and_Hge0_nocap` at `BUD = 149.29 T`—are recorded in [verified_sweet_spots_v2.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/verified_sweet_spots_v2.json) and [verified_3133452_curves.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/verified_3133452_curves.json).)*

### 3.1 Key Engineering Findings

1. **Zero-Cap Automatic Fit (`ncap = 0`)**: On `j6_1` at `ub = -1`, `sq(T_max) = 8068` so `sq + 62 - 1 = 8129 -> &~1 = 8128`, keeping `U_max = 1,048,574 <= 2^20 - 2` **with zero positive edge-cap circuit** for `4q_2and` (`BUD = 157.95 T`), `4q_1and` (`BUD = 157.46 T`), `4q_lin` (`BUD = 151.61 T`), `L=7 4q_2and` (`BUD = 154.93 T`), and `4qP_2and` (`BUD = 148.44 T`).
2. **Partial-`h` `FIVE` Compression (`nh = 3` = 1 single MAJ gate!)**: Dropping 3 of the 6 half-bits (`i + j = 16`) on `L = 6` (`j61_L6_h3_i7_4q2and_nocap`, keeping only `(2,14), (3,13), (4,12)`) replaces the entire 6-bit half-bit popcount with **1 MAJ gate**, retains `M = 41.31M` (`BUD = 156.45 T`), and needs zero cap circuit.
3. **`L = 7` (`B = 13`, 5-bit `A5` LIFT) with `H >= 0` & Exact `C <= 31` Analysis**:
   - Setting `ub = +1` (`j61_L7_h5_4q2and_Hge0_cap60`) **completely eliminates all negative `H = -1` and `C = -1`** (`H in [0, 4064]`, `H >> 7` strictly 5-bit unsigned in `0..31`, `C in [0, 32]`) while **increasing margin** from `36.17M` to **`38.40M`** (`BUD = 155.961 T`, `phase = 238.932 T`).
   - **Why `C <= 31` is mathematically obstructed on `L = 7`**: `C = ((P & 127) + H(T)) >> 7` hits `32` on 75 legal inputs near `T = -4065` (`H = 4004`) and `T = +4063` (`H = 4061`). Forcing `C <= 31` requires `H <= 3968` (`f_even <= 7936`), introducing `186` U-units of error (vs `~4` U-unit legal tolerance). Since `C` spans all 33 values `[0, 32]`, `ub = +1` (`H in [0, 4064]`, `C in [0, 32]`, `H_hi in [0, 31]`) is the exact clean optimum for `L = 7`.
4. **Track 0 (`p0.npy`) Obstruction & Full `j6_1` Synergy**:
   - Unchanged `council58/p0.npy` (`j6_mode='s'`) has asymmetric `2*(P - P_ex)` skew `[-7.0, +4.0]` (margin `28.96M` with the 7-bit `binom7_cap60` LUT). Every 4-quarter zero-LUT cubic (`4q_2and`, `4q_3and`, `4q_1and`, `4qP_2and`, `L=7`) failed physical CNOT tap fitting on `p0.npy` (best relaxed margin `+3.75M` -> `tap_fail -9.49M` on `4q_2and_cap60`).
   - Switching to `j6_1` centers `2*(P - P_ex)` to `[-4.8, +4.8]`, delivering a **triple win**: `-8.00 T` directly in `DIV1`, `-4.75 T` in phase charge (`28.96M -> 59.03M`), AND unlocking all 9 ultra-cheap zero-LUT algebraic curves.

---

## 4. Integration Guide for `o35_lift` / `o35_fused` / Coordinator

### 4.1 Frontend Drop-In (`j61_front_opt.py`)

```python
import sys
sys.path.insert(0, "architecture/o35_curve")
from j61_front_opt import build_u5_front_j61, build_div1_j61, div2_scale_j61_clean

# Full Q=35 j6_1 frontend (761.75 T, peak 35, 6 clean wires):
c, p_wires, v_wires, k_sat_wires = build_u5_front_j61()
# Wire layout at split_op=5193:
#   P     = [26, 27, 29, 0..15, 28] (20-bit signed, matches p_j6_1.npy)
#   v     = [16..21]                (6-bit unsigned q - 64)
#   k_sat = [22, 23, 24]            (3-bit min(k, 7))
#   free  = [32, 31, 34, 33, 25, 30] (6 clean |0> wires)
```

### 4.2 Backend Masks & Exact `H(T)` Tables (`j61_backend_masks.json`)

```python
import json, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, "architecture/o35_curve")
from synth_and_verify_o35_end import make_o35_end_with_masks

entry = json.loads(Path("architecture/o35_curve/j61_backend_masks.json").read_text())["j61_L7_h5_4q2and_Hge0_cap60"]
H = np.load(entry["H_npy"])        # length 2^B int64, H(T) = f_even(T) >> 1, H in [0, 4064]
f_par = np.load(entry["f_par_npy"]) # length 2^B int64, U = 2*P + f_par[(P >> L) + 2^(B-1)]
m = entry["o35_end_masks"]
c_back, doc = make_o35_end_with_masks(entry["cfg"], tuple(m["Q1"]), tuple(m["Q2_stump"]), tuple(m["P8"]), high_t=False)
# Exact 500.50 T, peak Q=35, residual_signs=0 across all 3,133,452 legal inputs!
```

---

## 5. Deliverable Inventory (`architecture/o35_curve/`)

- **Drop-in `j6_1` Frontend & Verification**: [j61_front_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/j61_front_opt.py), [j61_front_opt.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/j61_front_opt.kmx) (`761.75 T`), [verify_j61_front_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/verify_j61_front_opt.py), [j61_front_verify.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/j61_front_verify.json), [div1_j61_s5b_retire.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/div1_j61_s5b_retire.kmx) (`345.75 T`), [div1_j61_s5b_keep.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/div1_j61_s5b_keep.kmx) (`329.75 T`).
- **Backend Masks, `H(T)` Tables & Verified `500.50 T` KMXs**: [j61_backend_masks.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/j61_backend_masks.json), [synth_and_verify_o35_end.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/synth_and_verify_o35_end.py), `H_<curve>.npy`, `fpar_<curve>.npy`, and `o35_end_<curve>.kmx` for all 9 exhaustively bridge-verified `j6_1` curves.
- **Full-Domain Curve Search & Synthesis Scripts**: [verify_sweet_spots_v2.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/verify_sweet_spots_v2.py), [verify_t0_and_l7h4.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/verify_t0_and_l7h4.py), [synth_j61_front_scale.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/synth_j61_front_scale.py), [probe_j61_algebra.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/probe_j61_algebra.py), [verified_sweet_spots_v2.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/verified_sweet_spots_v2.json), [verified_3133452_curves.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/verified_3133452_curves.json).
- **Consolidated Machine-Readable Summary**: [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/results.json), [REPORT.md](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_curve/REPORT.md).
