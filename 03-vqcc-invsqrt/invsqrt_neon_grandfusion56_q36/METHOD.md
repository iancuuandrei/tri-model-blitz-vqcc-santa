# `[Neon invsqrt Grand-Fusion #56]` — 3/3 Official-Salt Certified `Q = 36` `invsqrt` Record (`61,334.68` Mean Official / `61,334.69` Analytical)

## Executive Summary

**Grand-Fusion #56** is a **100% standalone Apache-2.0, zero-binary-patch** 36-qubit Kickmix phase oracle for inverse square root ($n_p = 10$, exact domain $x \in [1, 3{,}133{,}452]$) that passes **3/3 independent salts** on unmodified official Google `verify_submission_invsqrt.py` (**`601,622,784` total verified shots, `0` failures**, peak RSS `522 MiB` on 2 CPU threads), reproduces **byte-identically** from `source.zip` on both Windows and WSL Linux, and sets a new certified record of **`61,334.677085` mean official score** (`61,334.690072` analytical, `-108.00` pts below Lane 1's `61,442.69`, `-72.00` pts below Astra #57's `61,406.69`, and `-1,179.00` pts below Wave 11 `#44`'s `62,513.69`):

| Metric | Wave 11 `#44` | Lane 2 (`HO`) | Lane 1 (`END`) | Astra `#57` | **Grand-Fusion #56 (Certified)** | Delta vs Lane 1 |
|---|---:|---:|---:|---:|---:|---:|
| Qubits (`Q`) | 36 | 36 | 36 | 36 | **36** | `0` |
| Expected Toffolis | `1,501.50` | `1,475.00` | `1,471.75` | `1,470.75` | **`1,469.00`** | **`-2.75` T** |
| Static Products | `1,594` | `1,562` | `1,556` | `1,555` | **`1,559`** (`1,393@1, 140@½, 22@¼, 4@⅛`) | `+3` (lower prob) |
| Arbitrary Rotations (`33`) | `234.4914` T-eq | `234.4914` T-eq | `234.4914` T-eq | `234.4914` T-eq | **`234.4914` T-eq** | `0.0000` |
| Direct `T` Gates | `2` (`0.50` T-eq) | `2` (`0.50` T-eq) | `2` (`0.50` T-eq) | `2` (`0.50` T-eq) | **`1` (`0.25` T-eq)** | **`-0.25` T-eq** |
| Total T-eq | `1,736.4914` | `1,709.9914` | `1,706.7414` | `1,705.7414` | **`1,703.7414`** | **`-3.00` T-eq** |
| **Analytical Score** | `62,513.6901` | `61,559.6901` | `61,442.6901` | `61,406.6901` | **`61,334.6901`** | **`-108.00` pts** |
| **Official 3-Salt Mean** | — | — | — | — | **`61,334.6771`** (`max 61,334.6912`) | **3/3 PASS** |
| Exhaustive `vqk` (`3.13M`) | `62,513.6981` | `61,559.68` | `61,442.5928` | `61,406.6649` | **`61,334.5162`** | **`-108.08` pts** |
| Min Margin (`2^-64` turn) | `71,998,893` | `71,998,893` | `71,998,893` | `71,998,893` | **`71,998,893`** (`worst_x = 183`) | `0` (exact) |
| Total KMB / KMX Ops | — | — | `21,616` | — | **`21,759`** (`199,464` bytes KMB) | — |
| Residual HMR Signs / Failures | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | **`0 / 0`** (`1,263` HMRs) | ALL-GREEN |

---

## Official 3-Salt Google Verifier Certification (`601,622,784` Shots, `0` Errors)

Executed in WSL Linux using unmodified official Google `verify_submission_invsqrt.py` (SHA-256 `ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a`) and pinned official `kickmix.so` (SHA-256 `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e`), with `--n-p 10 --shots-per-x 64 --max-workers 2 --batch-size 5376`, pinned to 2 CPU cores (`10,12`), and strict `RLIMIT_AS = 960 MiB`:

| Salt | Status | Verified Shots | Official Score | Mean Toffoli | Direct `T` | Rotations | Worst Err/Tol (`x`) | Peak RSS | Elapsed |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `""` (default) | **PASS** | `200,540,928` | **`61,334.683837`** | `1,468.999827` | `1.0` | `33.0` | `0.999114` (`183`) | `522,092 KiB` | `802.9s` |
| `"fusion56-A"` | **PASS** | `200,540,928` | **`61,334.691165`** | `1,469.000030` | `1.0` | `33.0` | `0.999114` (`183`) | `521,960 KiB` | `597.9s` |
| `"fusion56-B"` | **PASS** | `200,540,928` | **`61,334.656254`** | `1,468.999061` | `1.0` | `33.0` | `0.999114` (`183`) | `521,336 KiB` | `467.9s` |
| **3-Salt Aggregate** | **3/3 PASS** | **`601,622,784`** | **Mean `61,334.677085` (Max `61,334.691165`)** | **`1,468.999639`** | **`1.0`** | **`33.0`** | **`0.999114` (`183`)** | **`<= 510 MiB`** | `1,868.7s` |

All three JSON verdicts, command receipts, `/usr/bin/time -v` usage logs, and `summary.json` are bundled inside `evidence.zip` under `official/`.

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
| **Total Arithmetic** | **36** | **`755.50`** | **`713.50`** | **`-6`** | **`1,469.00`** | **`CCX = 1,377.0`, `CSWAP = 88.0`, `CCZ = 4.0`** |

- **`END` Sub-Stages:** `digits = 8.0`, `class = 10.0`, `rotations = 104.5`, `unclass = 1.0`, `undigits = 15.0` (`138.50` T).
- **Phase Gates:** `33` arbitrary rotations (`234.491391` T-eq on wires `[18, 19, 24, 28]`), `1` Clifford `S` (`k == 9`), `1` direct `T` (`NORM` `1/8` turn = `0.25` T-eq).

---

## Disjoint Clean-Source Cuts Fused in Grand-Fusion #56

1. **Lane 1 Base (`1,471.75` T, `-4.50` T vs `[Neon #4]`):** `router.py` (`r = 0` 5 `l`-CSWAP + fused `(g=6,8)`; `r = 1` fused `(g=6,7)`), `scale.py` (factored `POST_Q1(rank=1) & POST_Q2(rank=3)`; asymmetric `PRE_FI` + 6-T dual rank-1 stump in `FOLD_K`), `verify_logic.py`.
2. **Lane 2 `HO` Fusion (`-1.25` T):** `residue.py` shared base+difference `carry_pair` (`-0.50` T in `RECOVER`) and `folded.py` early release of `high[0]` (`-0.75` T in `LIFT`).
3. **Astra Council #6 `partial7` in Pure Source (`-0.50` T):** Implemented `_roll5_two_clean` (`L = 5, C = 2`, cubic `CCZ` `pay2` schedule with `BIT_STORE0` / `IF` block gating, `8.125` vs `8.25` T across 4 `MAIN` partial banks) directly inside `core.py` and `vendor/invsqrt_fc_kit.py`, upgraded `core.py`, `ledger.py`, and `audit_cost.py` to exact local Boolean guard-tree probability evaluation, and added `C_CCZ` verification in `branches.py`.
4. **Astra #57 `settle_seven` in Pure Source (`-1.00` T):** In `scale.py` (`unscale`) + `router.py` (`term_exit(3)` / `settle_seven`), frees `e` early into `c.sat_phase`, computes `g = e1 & Q2`, measures `e1`, and defers the `[k == 7] & Q1` phase debt across `first(True)` into residue `r = 3`'s `tl = and_compute(t, l)` boundary via a single conditioned `CCZ` (`c.ccz(t, a, b, cond=m)`).
5. **New Cut — Zero-Direct-T `special_x4` (`-0.25` T-eq = `-9.00` pts):** Retargeted `x = 4` (`k = 9`, target `1/2` turn) in `exception.py` from `(170, -43690)` (`y = 3*2^24 + 1`, requiring an explicit `Z_POW 1/8` `T` gate) to `(170, -43692)` (`y = 3*2^24 - 2`, exact slack `+411.8B`, `5,720x` above global margin `71,998,893`), so `NORM` (`+1/8`) + `FOLD_K` (`+1/4`) + `w33` (`1/8 - 2 ULPs`) hit `1/2` turn with **zero** `Z_POW` in `special_x4`. Re-solved `PRE_STUMP_H0 = (8978335, 19674862)` (preserving `PRE_FI` and `PRE_STUMP_H1`) and `(POST_Q1, POST_Q2_L)` (`131` survivors, rank-3 `POST_Q2`) in `scale.py` at identical arithmetic Toffoli cost, cutting direct `T` gates from `2` to the exact floor of `1`.

---

## Phase 2 Scientific Closures (Verified Before Locking Phase 3)

- **Exact `CCZ` (`pay2`) Carry-Pebbling MDP:** Exact Bellman DP over `(L, C)` proved `V*_ccz(L, C) == V*(L, C) == current` (`0.000` gap) for all `C >= 3, L <= 8` (`(6,3)=8.5`, `(7,3)=10.25`, `(8,3)=12.0`). Only `(5,2)=8.125` (captured by `partial7`) and `(9,3)=13.75` (already beaten by Lane 2's early-release `LIFT` `14.00` vs `13.75 + 0.50`) gain from `pay2`.
- **`HO`-Tight `R = 32` Full-Domain Ablation (`3,133,452` inputs):** Exact 4-way Y-ULP error split (`DIV1` span `3.91`, `DIV2` span `2.21`, `HO` span `4.31`, `BM_TAIL` span `2.22`) proved that even infinite-precision `HO` alone caps at `230.80` T-eq at `R = 33` (`-4.19` T-eq gross) and `231.27` T-eq at `R = 32` (worse than `R = 33`), smaller than the `+6..+15` T to tighten `HO`; `R = 32` at `~218.5` T-eq requires tightening `DIV1 + DIV2 + HO` simultaneously.
- **`router.py` GF(2) Bilinear Rank Floors:** Proved tight lower bounds on `run_lane` (`7` T), `run_lane + term` (`10` T), 4-wire `first`/`restore` groups (`3` T/group), and `r = 0` `5-CSWAP(l)` `(g6, g7, g8)` (`5` T).
- **`CODE = (0, c8, c9)` & `NORM` Even-Lane Floors:** Pigeonhole across `x in {4, 16, 64}` (`D_raw = 131071`, only `D_in in {131071, 131070}` within 4-ULP tolerance) proves `special_x4` (`2.0` T + `0` direct T) is necessary; for `k >= 1`, `X[21]` and `X[20]` can both be `1` (`[3*4^(10-k), 4*4^(10-k))`), proving `NET11` (even) + `NET10` (odd) in `NORM` forward is tight.

---

## Independent Verification & Cross-Platform Clean Rebuild Receipts

All checks passed with **exit code 0** on `invsqrt.kmb` (SHA-256 `6ddd2d5c2a4ff1de8b7fb9ba22262b86afc1540dd710cdf775a8225fa8d37010`, `199,464` bytes) and `invsqrt.kmx` (SHA-256 `faa71b819179d5737585c856689da0e400018affad36b15dd36851956e130ef8`, `21,759` ops):

- **Byte-Identical Isolated Clean Rebuilds from `source.zip` (SHA-256 `92d4417e6de58bfeb8810750d24ce587e2279d70c5c1e1d3d2881cec36a0a75d`):**
  - **Windows (`win32`, CPython 3.13.7, NumPy 2.5.5, `-I -B`, `16.54s`):** PASS — byte-identical `invsqrt.kmb`, `invsqrt.kmx`, `parent.kmx`, `stages.json`.
  - **WSL Linux (`linux`, CPython 3.13.13, NumPy 2.5.5, `-I -B`, `82.47s`):** PASS — byte-identical `invsqrt.kmb`, `invsqrt.kmx`, `parent.kmx`, `stages.json`.
- **Official `kickmix.so` Round-Trip (`check.sh`):** PASS (`Q = 36`, `21,759` ops, byte-identical portable KMB).
- **Exhaustive WSL `vqk` (`--threads 2 --shots-per-x 1`):** PASS — **`3,133,452 / 3,133,452` verified shots, `0` failures**, `score = 61,334.516187`, `min_margin_units = 71,998,893`, `worst_x = 183`.
- **All-Outcome HMR Measurement Proof (`branches.py`):** PASS — `1,263` measurements, **`0` residual signs**, `84` conditional intervals, `220` assignments checked, `largest_group = 3`, `input_restored = True`, `scratch_clean = True`.
- **Full-Domain Exact Simulation (`domain.py`):** PASS — `3,133,452` rows, `33` observables, **`0` mask / phase / carry mismatches**, `input_restored = True`, `scratch_clean = True`.
- **QHDL All-Outcome Activation Equivalence (`activation.py`):** PASS — `EQUIVALENT_ON_ACTIVATING_SAMPLES 3133452` (`717,148` activating rows, `0` skipped, `0` uncovered).
- **Affine Rewrite Proof (`proof_rewrites.py`):** PASS — `6` affine equalities certified on all `3,133,452` rows.
- **Independent Cost Audit (`audit_cost.py`) & Predicate Checks (`verify_logic.py`, `edges.py`):** PASS — exact match to `stages.json` (`1,469.00` expected, `1,559` static, `1` direct `T`, `61,334.690072` analytical).
- **Official 3-Salt Google Verifier (`verify_submission_invsqrt.py`):** **3/3 PASS** (`601,622,784` total shots, `0` failures, mean `61,334.677085`, max `61,334.691165`).
