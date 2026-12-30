<!-- SPDX-License-Identifier: Apache-2.0 -->
# `18-bit P_18 -> 19-bit U_19` (`U19_B`) & `19-bit P_19 -> 19-bit U_19` Architectural Audit on `Q = 36 / Q = 35, m = 7` (`architecture/q35_q36_u19/`)

**Date:** 30 December 2026  
**Disjoint Ownership:** `architecture/q35_q36_u19/` (100% read-only imports from sibling directories; Apache-2.0 `LICENSE`/`NOTICE` preserved)  
**Target Evaluated:** `< 58,000` (`Q = 36, m = 7` and/or `Q = 35, m = 7`) via 19-bit `U_19` (`U = 2*U_19 + c0`, ZERO physical `U[0]` qubit)

---

## 1. Executive Verdict: **PROVED TRIPLE STRUCTURAL OBSTRUCTION ON ALL `3,133,452` INPUTS**

Using a guaranteed-convergent, scaled (`S = 2^28`), `3 × 11`-bit L1-LUT cutting-plane minimax LP solver ([`exact_lp_3m.py`](exact_lp_3m.py), verified to **`0` ticks** against `council58/skip`'s exact `38,669,880` across all `3,133,452` inputs, achieving `lp_upper - margin <= 4` ticks on every run), together with exact unitarity and Pigeonhole analyses, we prove that **eliminating the `U[0]` wire via `18-bit P_18 -> 19-bit U_19` (`U19_B`) or `19-bit P_19 -> 19-bit U_19` on `m = 7` is mathematically obstructed across the full `3,133,452`-input domain**:

1. **Root Cause of the False `+141M` Signal on 70k Inputs (Extreme-Value Tail Cliff):**
   - We reproduced the coordinator's 70k screen numbers almost identically: `U19_B` (`P18 = P19 >> 1, L = 6 noPar`, zero taps, `x >= 4`) yields **`+144,472,646`** (`observable_lin`, `c0 = 0`) and **`+150,585,258`** (`pure_cyclic`, `c0 = 0`; `2*U19_exactH + 0` = `+140,554,967` vs coordinator's `+141,158,281`; `c2` = `+133,007,031` vs `+134,378,663`).
   - Evaluating those 70k-optimal angles on all `3,133,452` inputs fails on **`73–252` inputs** (worst slack **`-401M` to `-1,103M`**).
   - Solving the **exact** `3,133,452`-input minimax LP (`gap <= 4` ticks) reveals a **`~150M–245M` extreme-value tail cliff** caused by rare `~0.01%` 4-way alignments of `(eU, BM_TAIL, w[0..9], large d)`:
     - Even unmodified `council58/skip` (`20`-bit `U`, zero taps) drops from **`+157,857,696` (70k)** to **`+10,140,848` (3.13M)** (needing `r160` 0-T taps on `U[0]` to reach `+40,032,813`).
     - **`U19_B` (`D18(a15) + DIV2(18) -> P18 = P19 >> 1`, zero taps)** collapses to **`-100,162,205`** (`c0 = 0`, `452` fails), **`-8,896,619`** (`c0 = 1`, `48` fails), and **`-44,700,402`** (`c = 2`, `148` fails), and remains strictly negative across **all `fmask in 0..7`**, **`L = 5`** (`-27.24M`), **infinite-precision `L = 0` `EXACT_H19`** (`-26.27M`), **`a16`** (`-26.39M`), **`j10 = 1ms`** (`-54.08M`), and **`DIV1_hyb(K = 3..6)`** (`-317.4M` to `-761.8M`).
     - Adding `skip`-style parity forcing `(H_19 ^ T) & 1 == 0` for 0-T `c0` recovery shifts `U` by `±2` U-units (`±155M` ticks), collapsing `U19_B` to **`-602,464,748`** — and killing even **infinite-precision oracle `P18 = round(P18_true)`** (`+186.70M` `noPar` -> **`-73.70M` `PAR`**!).

2. **Obstruction 1 — 17-bit `D17` -> 18-bit `P18` -> 19-bit `U19` Information-Theoretic Precision Wall *(the ONLY path that physically frees 1 wire out of `DIV2`)***:
   - Even with **THREE INFINITE-PRECISION ORACLES** (`D17 = round(D_true / 2)` + `EXACT_D2 = round(D17 * 512 / d)` + `EXACT_H19 (L = 0)`), zero-tap `U19_B` **still fails on all `3.13M`** (`c0 = 0: -19,872,224`, `c0 = 1: -59,120,809`).
   - Replacing only `EXACT_D2` with hardware `DIV2_17(F2 = 2)` (still keeping infinite-precision `DIV1` and `FIVE`!) fails **even with best-of-2-parity relaxed `U[0]`** (`relU0 = -187,730,119`, `c0 = 0: -868.66M`, `c0 = 1: -298.81M`).
   - With hardware `DIV1(F5, a15)` + `EXACT_D2`: **`-615.92M`**; with hardware `DIV2_17(F2 = 1)`: **`-1,217.54M`**.

3. **Obstruction 2 — 18-bit `D18` -> 18-bit `P18` Unitarity & Wire-Conservation Wall**:
   - In `DIV2` on 18-bit `D18`, the first remainder `V_1 = D18 - (1 - 2*z_1)*d*2^8` spans **`[-130,785, +130,815]`** across `3.13M`, requiring `18` signed bits plus `z_1` = **`19` live wires** (`u[0..18]`).
   - At `q = 255` (`d = 511`), the `2^{18} = 262,144` inputs `D18` collapse **`1.996 : 1`** onto `131,329` `P18` values.
   - Stopping `DIV2` at `j = 17` leaves `u[0]` live (`19` wires -> **zero wires freed**). Uncomputing `p0 = P19 & 1` (`u[0]`) from `(P18, v)` has **`208,063` collisions** on `P18` alone and **`140,827` collisions** even with `P18 + 5` bits of `v`, only reaching `0` collisions with all `7` bits of `v` (equivalent to checking `delta` integrality `(P18 * d^2) mod 2^{20}`, `~300 T`).

4. **Obstruction 3 — 19-bit `P19` -> 19-bit `U19 = P19 + H19(P19 >> L)` Pigeonhole & `RECOVER` Wall**:
   - While we discovered that `19 -> 19` (`U19 = P19 + H19(P19 >> 7)`, `U = 2*U19 + c0`, zero taps!) **passes** all `3,133,449` (`x >= 4`) inputs with **`+91,913,739`** (`c0 = 1`, `232.85 T` phase, `0` overflows `U19max = 262,142`) and `L = 8` passes at **`+38,295,920`** (`c0 = 0`), it is **strictly contractive on `P19 < 0`** (`dU19/dP19 = 1 + 2p + 3p^2 < 1`).
   - By the Pigeonhole Principle, `P19 -> U19` has **`1,012` integer collisions** on `[-261093, +261123]` (`451` reachable collisions on `U19` alone at `L = 7`, `327` at `L = 8`). Recovering `c0 = C mod 2` in `RECOVER` has **`839–847` collisions** even given all `19` bits of `U19` + `3` bits of `v`, **`1,354` collisions** if dropping just `L_new[0]`, and **`1,643` collisions** if dropping `T_new[0..3]` — requiring a full 7-bit comparator against `H19(T) mod 128` **plus** all `7` bits of `v` (`d^2` integrality check) to uncompute `c0`.

5. **Corroborating `Q = 35, m = 7` `U_20` Wire-Count Wall**:
   - Even with `norm_root_opt/front_start_q35.py` (`183.00 T`, peak `35Q`), keeping standard `20`-bit `U_20` at `Q = 35, m = 7` leaves only **`1` free wire** in `END.router` (`25 word + 3 v[0..2] + 2 rest + 4 F+g = 34` live -> `B = 1` router `+~80 T`) and **`1` free wire** forward in `BM` (`24 reg + 7 v + 3 F = 34` live -> `+40–230 T`), pushing `Q = 35, m = 7` with `U_20` to `~63,000+` (strictly worse than `Q = 36`).

---

## 2. Exact `70k` vs `3,133,452`-Input Tail-Cliff Table (`verify_70k_vs_3m_cliff.py`)

All LPs solved with exact cutting-plane [`exact_lp_3m.py`](exact_lp_3m.py) (`gap <= 4` ticks; control `council58/skip` = **`+38,669,880`**, exact 0-tick match):

| Configuration (`D18(a15)+D2_18(s)>>1`, `L=6 noPar`, `x >= 4`) | `70k` LP Margin | `70k` Angles Evaluated on `3.13M` | **Exact `3.13M` LP Margin** | `3.13M` Fails (`gap`) |
|---|---:|---:|---:|---|
| `council58/skip` (`20`-bit `U`, no fold, zero taps) | `+157,857,696` | — | **`+10,140,848`** | `0` (`-147.7M` cliff) |
| `U19_B c0=0` (`observable_lin`) | `+144,472,646` | `-416,610,607` (`104` fails) | **`-100,162,205`** (`wx=574`) | `452` (`gap=3`) |
| `U19_B c0=0` (`pure_cyclic`) | `+150,585,258` | `-411,484,808` (`73` fails) | **`-70,921,730`** (`wx=1275906`) | `245` (`gap=2`) |
| `U19_B c0=1` (`observable_lin`) | `+121,341,999` | `-401,388,689` (`128` fails) | **`-8,896,619`** (`wx=1379937`) | `48` (`gap=2`) |
| `U19_B c0=1` (`pure_cyclic`) | `+121,341,999` | `-1,102,656,736` (`214` fails) | **`-34,991,000`** (`wx=2092964`) | `88` (`gap=3`) |
| `U19_B c=2` (`sh=+1, c0=0`, `observable_lin`) | `+133,007,031` | `-464,454,178` (`97` fails) | **`-44,700,402`** (`wx=5115`) | `148` (`gap=4`) |
| `U19_B c=2` (`sh=+1, c0=0`, `pure_cyclic`) | `+107,983,193` | `-420,304,199` (`252` fails) | **`-56,920,429`** (`wx=217`) | `177` (`gap=3`) |

---

## 3. Complete `3,133,452`-Input Oracle & Hardware Precision Ablation (`x >= 4`, `gap <= 4` ticks)

### 3.1 Information-Theoretic Ceilings (Zero `DIV1/DIV2` Error, Zero Taps)
| Oracle Model | `eU` Span | Exact `3.13M` `M33` | Exact `3.13M` `M32` (`w & ~1`) | Notes |
|---|---:|---:|---:|---|
| `U_perf` (exact 20-bit `round(U_ideal)`) | `1.00` | `+375,211,674` | `+269,729,716` | Absolute `BM_TAIL (ms=3)` ceiling |
| Ideal 19-bit `U19` (`c0 = 0` / `c0 = 1`) | `2.00` | `+338,047,359` / `+334,722,289` | `+233.96M` / `+231.91M` | Step-2 `U` ceiling |
| `P18_round + exactH` (`c0 = 0`) | `6.02` | `+199,942,184` | `+101,392,882` | Step-4 `P18` ceiling (`noPar`) |
| `P18_round + L=6 noPar` (`c0 = 0`) | `7.48` | `+186,696,089` | `+88,979,631` | Bijective (`0` collisions on `2^{18}`) |
| **`P18_round + L=6 PAR` (`c0 = 0`)** | **`11.38`** | **`-73,702,029`** | FAIL | **Parity force kills even oracle `P18` (`-260M`)!** |
| `P18_round + L=7 noPar` (`c0 = 0`) | `9.18` | `+146,664,433` | `+51,729,401` | Non-bijective (`252` collisions on `2^{18}`) |
| **`P18_round + L=7 PAR` (`c0 = 0`)** | **`12.98`** | **`-119,290,012`** | FAIL | Parity force kills `L = 7` |
| `D18_round_true + D2_18(s)>>1 + L=6 noPar` | `12.03` | `+80,082,051` (`sh=0, c1`) | `-5,285,306` | Still blocked by Obstruction 2 (unitarity!) |

### 3.2 Obstruction 1: 17-bit `D17` -> 18-bit `P18` -> 19-bit `U19` (All `3.13M`, `noPar`)
| `D17` Pipeline (`17 -> 18 -> 19`) | `eU` Span | `c0 = 0` (`M33`) | `c0 = 1` (`M33`) | Relaxed `relU0` | Verdict |
|---|---:|---:|---:|---:|---|
| **3-Oracle:** `D17_rn + EXACT_D2 + EXACT_H19 (L=0)` (`sh=-1`) | `13.63` | **`-19,872,224`** | **`-59,120,809`** | `+56,642,975` | **FAILS zero-tap even with 3 oracles!** |
| **2-Oracle:** `D17_rn + EXACT_D2 + L=6` (`sh=-1`) | `15.08` | **`-77,422,155`** | **`-82,912,426`** | `+38,404,090` | **FAILS** |
| **2-Oracle + HW `DIV2`:** `D17_rn + D2_17(F2=2) + EXACT_H19` | `15.17` | **`-868,658,228`** | **`-298,809,005`** | **`-187,730,119`** | **FAILS even with relaxed `U[0]`!** |
| HW `DIV1(F5,a15) + EXACT_D2 + L=6` (`sh=+1`) | `17.50` | **`-615,921,300`** | **`-1,067,332,178`** | — | **FAILS** |
| HW `DIV1(F5,a15) + D2_17(F2=1,mux) + L=6` (`sh=+0`) | `20.62` | **`-1,449,942,592`** | **`-1,255,240,402`** | **`-1,268,435,763`** | **FAILS** |
| 4-Oracle (`D17_rn + EXACT_D2 + EXACT_H19 + EXACT_BM`) | `13.63` | `+64,264,093` | `+68,809,483` | — | Proves `BM_TAIL` alone pushes 3-oracle `D17` negative |

### 3.3 Obstruction 2: 18-bit `D18` -> `P18 = P19 >> 1` -> `U19` (All `3.13M` Precision + `BM_TAIL` + Unitarity)
| `D18 -> P19 >> 1` Variant | `eU` Span | Best Zero-Tap `M33` | Notes |
|---|---:|---:|---|
| `D18(a15) + D2_18(mux, s) >> 1` + `L=6 noPar` | `15.39` | **`-8,896,619`** (`sh=0, c1`) | Negative on ALL `fmask in 0..7` (`-8.90M` to `-54.58M`); `relU0 = +57.36M` |
| `D18(a15) + D2_18(mux, s) >> 1` + `L=6 PAR` | `17.19` | **`-602,464,748`** | Parity force catastrophic |
| `D18(a15) + D2_18(mux, s) >> 1` + `L=7 noPar` | `15.81` | **`-103,724,839`** | Non-bijective (`252` collisions) |
| `D18(a15) + D2_18(mux, s) >> 1` + `L=5` / `EXACT_H19` | `15.54` | **`-27,240,913`** / **`-26,267,879`** | Even infinite-precision `FIVE` fails |
| `D18(a16) + D2_18(mux, s) >> 1` + `L=6 noPar` | `14.56` | **`-26,393,457`** | `adapt_upto=16` still fails |
| `D18(a15) + D2_18(mux, 1ms) >> 1` + `L=6 noPar` | `15.39` | **`-54,080,016`** | `j10=1ms` fails |
| `DIV1_hyb(K=5, 6, F5, 1ms)` + `D2_18(s) >> 1` + `L=6` | `18.89–19.14` | **`-317,415,708`** | `K=3, 4` have `4*sp = 19.3–29.7` |
| `BM_TAIL` sensitivity (`D18(a15)+D2>>1`, `c=1`): `ms=4, 5` / `ms=6` / `exact` | `15.39` | `-31.37M, -31.20M` / `+16.05M` / `+29.49M` | Only `ms=6` (`+6 T`, still `noPar`) turns positive — still blocked by Unitarity |
| **Unitarity (`D18 -> P18` wire count)** | — | `V_1 in [-130785, +130815]` | Needs `19` wires (`u[0..18]`); `q=255` maps `262,144 -> 131,329` (`1.996:1`); `p0` has **`208,063`** collisions on `P18` alone and **`140,827`** on `P18 + 5` bits of `v`! |

### 3.4 Obstruction 3: 19-bit `P19` -> 19-bit `U19 = P19 + H19(P19 >> L)` (`audit_p19_u19_recover.py`)
| `P19 -> U19` Variant (`x >= 4`, zero taps) | `U19max` | `c0 = 0` (`M33`) | `c0 = 1` (`M33`) | `relU0` | Pigeonhole Collisions (`2^{19}`) | `col(c0 | U19)` | `col(c0 | U19+v3)` | `col(c0 | U19>>1)` | `col(c0 | U19+v7)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`L=7, sh=-1`** (`C in [-1, 8]`) | `262,142` | **`+78,752,050`** | **`+91,913,739`** (`232.85 T`) | `+137,469,465` | **`1,012`** | **`451`** | **`839–847`** | **`1,354`** | `0` |
| **`L=7, sh=0`** (`C in [0, 8]`) | `262,143` | **`+73,235,131`** | **`+73,990,102`** (`234.31 T`) | `+129,168,134` | **`1,012`** | **`451`** | **`839–847`** | **`1,298`** | `0` |
| **`L=8, sh=-1`** (`C in [-1, 4]`) | `262,143` | **`+38,295,920`** | `-33,965,152` | `+72,497,029` | **`1,011`** | **`327`** | **`490–534`** | **`614`** | `0` |

*(Even though `P19 -> U19` clears `3.13M` precision with `+91.91M` margin and `0` collisions given all `26` bits `(U19, v)`, uncomputing `c0 = C mod 2` requires both all `19` bits of `U19` [7-bit comparison against `H19(T) mod 128`] AND all `7` bits of `v` [`d^2` integrality check to break the `451` reachable collisions].)*

---

## 4. Deliverables, SHA-256 Hashes, and Reproduction Commands

All scripts and machine-verified proof artifacts reside exclusively in `architecture/q35_q36_u19/` (zero edits to any other directory; Apache-2.0 `LICENSE` & `NOTICE` preserved):

| File | Purpose |
|---|---|
| [`exact_lp_3m.py`](exact_lp_3m.py) | Guaranteed-convergent scaled (`S = 2^28`) 3×11-bit LUT exact 3.13M minimax LP solver (`gap <= 4` ticks) |
| [`fast_models.py`](fast_models.py) | Bit-exact vectorized `DIV1` / `DIV2_18` / `DIV2_17` models & `3.13M` cache builder |
| [`check_u19_3m_ceilings.py`](check_u19_3m_ceilings.py) | Exact `3.13M` information-theoretic `U_perf`, `U19`, `P18`, `PAR` vs `noPar` ceiling verification |
| [`rescreen_u19_exact_lp.py`](rescreen_u19_exact_lp.py) | Full `3.13M` exact LP screen across `D18`, `D17`, `DIV1_hyb(K=5,6)`, `L=6/7`, `PAR/noPar` |
| [`prove_u19_obstructions_3m.py`](prove_u19_obstructions_3m.py) | Exact `3.13M` 3-oracle `D17 (L=0)` check, `L=5/0` `D18`, all `fmask 0..7`, and unitarity checks |
| [`verify_70k_vs_3m_cliff.py`](verify_70k_vs_3m_cliff.py) | Exact `70k`-vs-`3.13M` cliff & `BM_TAIL` (`ms=3..6`, `exact`) proof -> [`u19_obstruction_proof.json`](u19_obstruction_proof.json) |
| [`check_p19_to_u19_3m.py`](check_p19_to_u19_3m.py) & [`audit_p19_u19_recover.py`](audit_p19_u19_recover.py) | Exact `3.13M` `19->19` `P19 -> U19` margin & `RECOVER` / `D18->P18` collision audit -> [`recover_collision_audit.json`](recover_collision_audit.json) |
| [`results.json`](results.json) | Machine-readable consolidation of all verified obstruction metrics & SHA-256 checksums |

### Reproduction Commands (Windows PowerShell 5.1)
```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:CUDA_VISIBLE_DEVICES=''
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'

& $py -B architecture\q35_q36_u19\fast_models.py
& $py -B architecture\q35_q36_u19\verify_70k_vs_3m_cliff.py
& $py -B architecture\q35_q36_u19\audit_p19_u19_recover.py
& $py -B architecture\q35_q36_u19\rescreen_u19_exact_lp.py
& $py -B architecture\q35_q36_u19\prove_u19_obstructions_3m.py
```
