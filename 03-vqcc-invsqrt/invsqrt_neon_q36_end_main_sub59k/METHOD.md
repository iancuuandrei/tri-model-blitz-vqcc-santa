# Lane 1 (`END + MAIN` Deep Surgery) — Continued-Root `invsqrt` (`Q = 36`, `61,442.69` Analytical / `61,442.59` Exhaustive `vqk`)

## Executive Summary

Rebased cleanly onto the 3-salt certified Apache-2.0 `[Neon #4]` baseline (`61,604.6901` analytical, `1,476.25` expected Toffolis), this Lane 1 release delivers **four new 100% clean-room cuts** in `router.py` and `scale.py`, reducing expected Toffoli-like product gates to **`1,471.75`** (`1,556` static, `21,616` total KMB/KMX ops) while keeping the **exact `3 F + 7 v + 20 U` handoff interface into `MAIN`** completely intact for drop-in fusion with sibling Lane 2 (`NORM + DIV1/DIV2 + HO`):

| Metric | Wave 11 `#44` | `[Neon #4]` Baseline | **Lane 1 Final (`src_v2`)** | Delta vs `[Neon #4]` | Delta vs `#44` |
|---|---:|---:|---:|---:|---:|
| Qubits (`Q`) | 36 | 36 | **36** | `0` | `0` |
| Expected Toffolis | 1,501.50 | 1,476.25 | **1,471.75** | **-4.50 T** | **-29.75 T** |
| Static Products | 1,594 | 1,560 | **1,556** | **-4** | **-38** |
| Arbitrary Rotations (`33`) | 234.4914 T-eq | 234.4914 T-eq | **234.4914 T-eq** | `0.0000` | `0.0000` |
| Direct `T` Gates | 2 (`0.50` T-eq) | 2 (`0.50` T-eq) | **2 (`0.50` T-eq)** | `0` | `0` |
| Analytical Score | `62,513.6901` | `61,604.6901` | **`61,442.6901`** | **-162.00 pts** | **-1,071.00 pts** |
| Exhaustive `vqk` Score (`3,133,452` inputs) | `62,513.6981` | `61,604.6960` | **`61,442.5928`** | **-162.10 pts** | **-1,071.11 pts** |
| Min Margin (`2^-64` turn) | `71,998,893` | `71,998,893` | **`71,998,893`** | `0` (exact) | `0` (exact) |
| Total KMX/KMB Ops | — | 21,745 | **21,616** | **-129 ops** | — |
| Residual HMR Signs / Failures | `0 / 0` | `0 / 0` | **`0 / 0`** | ALL-GREEN | ALL-GREEN |

> **Official 3-Salt Gate Note:** Per coordinator directive (*"certify on 3/3 official Google salts if `vqk < 60,500`"*), this standalone Lane 1 build (`vqk = 61,442.59`) is above the `< 60,500` 3-salt trigger and is packaged ready for immediate Grand Fusion with Lane 2 while passing 100% of local exhaustive gates (`vqk` all `3,133,452` inputs, `qhdl_alloutcome`, `branches.py` 0 residuals, `domain.py` 0 mismatches, `proof_rewrites.py`, `audit_cost.py`, `verify_logic.py`, `edges.py`, and Windows + WSL Linux byte-identical isolated rebuilds).

---

## Stage-by-Stage Delta Table (vs Wave 11 `#44` and `[Neon #4]`)

| Stage | Wave 11 `#44` (Fwd / Rev = Total) | `[Neon #4]` (Fwd / Rev = Total) | **Lane 1 Final (Fwd / Rev = Total)** | Delta vs `[Neon #4]` | Delta vs `#44` |
|---|---:|---:|---:|---:|---:|
| `NORM` | `51.0 / 43.25 = 94.25` | `52.0 / 45.00 = 97.00` | `52.0 / 45.00 = 97.00` | `0.00` | `+2.75` |
| `ROOT` | `35.0 / 35.00 = 70.00` | `35.0 / 35.00 = 70.00` | `35.0 / 35.00 = 70.00` | `0.00` | `0.00` |
| `CENTRE` | `9.0 / 9.00 = 18.00` | `9.0 / 9.00 = 18.00` | `9.0 / 9.00 = 18.00` | `0.00` | `0.00` |
| `DIV1` (after affine) | `150.0 / 182.50 = 332.50` | `150.0 / 177.50 = 327.50` | `150.0 / 177.50 = 327.50` | `0.00` | `-5.00` |
| **`FOLD_K`** | `4.0 / 17.00 = 21.00` | `2.0 / 12.00 = 14.00` | **`2.0 / 11.00 = 13.00`** | **`-1.00`** | **`-8.00`** |
| `DIV2` (after affine) | `122.0 / 132.00 = 254.00` | `122.0 / 121.50 = 243.50` | `122.0 / 121.50 = 243.50` | `0.00` | `-10.50` |
| `HO` (`FIVE+LIFT+RECOVER`) | `59.0 / 77.25 = 136.25` | `59.0 / 75.75 = 134.75` | `59.0 / 75.75 = 134.75` | `0.00` | `-1.50` |
| `BM_HEAD` (`MAIN` prefix) | `39.0 / 44.75 = 83.75` | `39.0 / 44.75 = 83.75` | `39.0 / 44.75 = 83.75` | `0.00` | `0.00` |
| `BM` (`MAIN` 14 full rows) | `112.0 / 152.00 = 264.00` | `112.0 / 152.00 = 264.00` | `112.0 / 152.00 = 264.00` | `0.00` | `0.00` |
| `BM_TAIL` (`MAIN` 7 tail rows) | `37.0 / 43.75 = 80.75` | `37.0 / 43.75 = 80.75` | `37.0 / 43.75 = 80.75` | `0.00` | `0.00` |
| **`END` (round-trip)** | `147.0 / 0.00 = 147.00` | `143.0 / 0.00 = 143.00` | **`139.5 / 0.00 = 139.50`** | **`-3.50`** | **`-7.50`** |
| **Total Expected Toffolis** | **`1,501.50`** | **`1,476.25`** | **`1,471.75`** | **`-4.50`** | **`-29.75`** |

### `END` Sub-Stage Breakdown

| `END` Sub-Stage | Wave 11 `#44` | `[Neon #4]` | **Lane 1 Final** | Delta vs `[Neon #4]` | Delta vs `#44` |
|---|---:|---:|---:|---:|---:|
| `digits` (fwd `w23, w24, w25`) | `8.00` | `8.00` | `8.00` | `0.00` | `0.00` |
| **`class` (`unscale`)** | `13.00` | `13.00` | **`11.50`** | **`-1.50`** | **`-1.50`** |
| **`rotations` (`router.py`)** | `110.00` | `106.00` | **`104.00`** | **`-2.00`** | **`-6.00`** |
| `unclass` (`close`) | `1.00` | `1.00` | `1.00` | `0.00` | `0.00` |
| `undigits` (`restore`) | `15.00` | `15.00` | `15.00` | `0.00` | `0.00` |
| **`END` Total** | **`147.00`** | **`143.00`** | **`139.50`** | **`-3.50`** | **`-7.50`** |
| **`END + FOLD_K` Combined** | **`168.00`** | **`157.00`** | **`152.50`** | **`-4.50`** | **`-15.50`** |

*(Note: `END.rotations = 104.00 T` is `-8.50 T` below public `19ac00a3` and `-6.00 T` below Wave 11 `#44`.)*

---

## Four New Verified Clean-Room Cuts

### Cut A — `END.rotations` Residue `r = 0` (`router.py`: `106.00 -> 105.00 T`, `-1.00 T`)
- Replaced the 6 `l`-controlled cyclic swaps (`12 T` fwd+back) in residue `r = 0` with **5 `l`-CSWAPs** (`i = 5..1`, `10 T` fwd+back), shifting only the `k = 9, g = 2` (`j = 8`, `x = 4..15`) cyclic wrap bit in `observable(y, k)` from `0` to `d5 = (y >> 23) & 1`. This **increases** `k = 9` minimum slack from `22.5B` to `57.7B` (`800.9x` above global margin `71,998,893`) with **zero** change to the 33-angle minimax LP or `234.491391` T-eq rotation charge.
- Fused `(g = 6, g = 8)` in `r = 0` via `s = l & (J ^ d[0])`, `J' = J ^ s`, `m2 = hmr(s)`, emitting `mux(32)` and `mux(24)` on `J'`, `m = hmr(J')`, placing all Clifford repairs outside `Z_POW` intervals, and repaying both `l*(t & ~y24)` cubic measurement terms for **0 extra Toffolis** via `tl = and_compute(t, l)` in `term_exit(0, m, keep=False, m2=m2)`.

### Cut B — `END.class` Factored Two-Stage Classifier (`scale.py`: `13.00 -> 11.50 T`, `-1.50 T`)
- Replaced the single rank-8 quadratic `POST_D` (`8.0 T`) + `ccx(e, tmp, g)` (`1.0 T`) with a factored two-stage quadratic classifier **`[k >= 8] = POST_Q1(rank=1) & POST_Q2(rank=3)`** over the 30-bit `post` signature:
  - `POST_Q1 = (661918913, 1333283021, 116991284)` (`1.0 T` rank-1 quadratic, identically `1` on all `63` `k >= 8` inputs and `0` on `124/192` `k == 7` inputs, leaving `131` surviving rows).
  - `POST_Q2_L = (1234110294, 287270965, 140008448)` (`3.0 T` rank-3 quadratic solved programmatically over `GF(2)` on the `131` surviving rows inside `_solve_post_q2()`).
- Writes `e1 & Q2` directly into `F[2]` (`1.0 T`), measures `m_e1 = hmr(e1)`, repays `(-1)^(m_e1 * e * Q1)` via `cand_compute/cz/cand_erase` (`0.50 T`), recovers `g = e & ~F[2]` (`1.0 T`), frees `e` via `c.sat_phase = hmr(e)`, then finishes with `cx(g, F[1])` + `p9` (`2.0 T`). Total `END.class = 2 + 1 + 1 + 3 + 1 + 0.5 + 1 + 2 = 11.50 T`.

### Cut C — `END.rotations` Residue `r = 1` Fused Terminal Pair (`router.py`: `105.00 -> 104.00 T`, `-1.00 T`)
- At residue `r = 1`, `l & h == 0` holds across all `k = 0..9` (`p in {0, 1, 2}`), whereas `J` is nonlinear (`y24`) at `k = 9`.
- Fused `(g = 6, g = 7)` in **3.0 T** (down from `4.0 T`): compute `s = l & (J ^ d5)` (`1 T`), `J' = J ^ s`, update `s ^= (l ^ h) & d5` (`1 T`, producing exact `j = 29 = l*J ^ h*d5` identically over `GF(2)`), emit `phase(s, 29)`, measure & free `s` (`m2 = hmr(s)`), emit `j = 25` via 1-T `mux(25, [(None, [J']), (h, [J', d4])])` while `J'` is live, measure & free `J'` (`m1 = hmr(J')`), apply immediate Clifford repairs, and repay both `(m1, m2)` cubic `l*(t & ~y24)` terms at **0 extra Toffolis** via `tl = and_compute(t, l)` in `term_exit(1, m1, keep=True, m2=m2)`. Identical observable, zero LP change.

### Cut D — `FOLD_K` Asymmetric `PRE_FI` + 6-T Dual Rank-1 Stump (`scale.py`: `14.00 -> 13.00 T`, `-1.00 T`)
- Replaced balanced `PRE_FI` (`126/129` split) + 7-T 2-leaf split tree with asymmetric `PRE_FI = (62387338, 51757129, 4259736)` (`153/102` split on 25-bit `pre`, putting only `102` rows into Half 1 for `[k == 8]`).
- Paired with a **6-T dual rank-1 decision stump** solved programmatically over `GF(2)` inside `build_split_tree()`:
  - **Half 0 (`e0 -> g = [k == 9]`, `3.0 T`):** `w2_0 = 5146053` yields an identically-zero leaf on `w2_0 == 0` and `57` surviving rows on `w2_0 == 1`, solved by rank-1 quadratic `La_0 = 60631204`.
  - **Half 1 (`e1 -> i_r = [k == 8]`, `3.0 T`, down from `4.0 T`):** `L0_base = 56611432` agrees with `[k == 8]` on all `46` rows where `w2_1 = 66233041` vanishes (affine leaf, `0` ANDs!), leaving only `56` surviving rows on `w2_1 == 1`, solved by rank-1 quadratic `La_1 = 27154634`.
- Drops `FOLD_K` from `14.00 -> 13.00 T` and lowers `FOLD_K` peak qubit usage from `36 -> 35` (only `2` clean temporaries needed per half instead of `3`) while keeping the **exact `3 F + 7 v + 20 U` handoff to `MAIN`** unchanged.

---

## Fusion Interface Preservation (`3 F + 7 v + 20 U` -> `MAIN` -> `END`)

For clean fusion with sibling Lane 2 (`NORM + DIV1/DIV2 + HO`), **only three source modules changed** relative to `[Neon #4]`:
1. `router.py` (Cuts A & C — completely downstream of `MAIN` inside `END`).
2. `scale.py` (Cut B inside `END.class` and Cut D inside `FOLD_K`, preserving exact `F[:3]` and `D` semantics).
3. `verify_logic.py` (independent predicate check updated for Cuts B & D).

No wire ordering, sign convention, or `3 F + 7 v + 20 U` contract entering `mainstage(c, U, v)` was altered; dropping Lane 2's optimized `front.py` / `folded.py` / `vendor/norm_root.py` into this tree composes additively.

---

## Exhaustive Architectural Closures (Proved Floors in `MAIN` & `END`)

During Lane 1 deep surgery, the following candidate avenues were rigorously tested and closed:
1. **Adaptive carry pebbling MDP (`C = 2..4`):** Exact optimal expected AND counts (including `top = 1`):
   - `C = 2`: `L=5: 8.375, L=6: 10.8125, L=7: 13.5938` (`partial_bank` at `C = 2` already beats this via Cuccaro divisor-wire borrowing: `8.25, 10.25, 12.25`).
   - `C = 3`: `L=3: 4.00, L=4: 5.50, L=5: 7.00, L=6: 8.50, L=7: 10.25` — **exact `0.000 T` gap** to every single reverse row in `BM` (`13 x 10.25 T`) and `BM_TAIL` (`10.25, 8.5, 8.5, 7.0, 5.5, 3.0, 1.0`).
   - `C = 4` (`9.50 T/row`, `-11.75 T` gross across `BM + BM_TAIL`) requires freeing a 4th clean wire (`w21` on `191` care keys); `w21(v[6..0], w20)` timed out at `k = 7` unrestricted and `k = 8` 3-temp, leaving minimal/negative net room against the `11.75 T` ceiling.
2. **`BM_HEAD` `frame16/15/14`:** All three proved **UNSAT** at `k = 2` (`3` ANDs is exact floor).
3. **`BM_TAIL` affine carry linearization:** All `32` affine carries scanned across `j = 3, 4, 5, 6` on full-domain LP — zero net wins (best `j = 4` incurred `+14.52` T-eq rotation charge; `j = 4 + 5` incurred `+6.06` T-eq vs `-5.5` T).
4. **`router.py` `r = 0` 4 `l`-CSWAPs:** Changing `j = 12` at `k = 9` violates tolerance by `-973B` (`-13,516x` margin), proving `5` `l`-CSWAPs is the exact `r = 0` wrap floor.
5. **`END.digits` / `END.undigits`:** Shared `g0` between `(w23, w24)` at `6 T` proved **UNSAT**; all `2-deg2` `6-T` `w23` variants proved **UNSAT**; `q18` still requires `w22` under reordered restoration; `w23/q19` 4.0-T star-1 and 4.5-T `cand_compute` schedules and `w22` 6.0-T / `q18` 6.5-T schedules timed out without SAT witnesses.
6. **Single-quadratic `POST_D` & `POST_Q2(rank=2)`:** Single-quadratic `POST_D` bottomed at `err = 8` (`r = 7`) and `err = 17` (`r = 6`); `post` (`30` bits) has full rank `31` (`0` linear invariants) on `k >= 8` (`63` rows), capping rank-1 `POST_Q1` at `z >= 67` (`130` rows), where `POST_Q2(rank=2)` bottomed at `err = 7`. On `k == 8` (`51` rows), `POST_Q1_8(rank=1) & POST_Q2_8(rank=2)` solved (`107` rows), tying `11.50 T` once combined with `k == 9` (`3.0 T`) and `g` recovery (`1.0 T`).
7. **`CODE = (0, c8, c9)` without `special_x4`:** Exhaustive scan of `c8, c9 in 1..255` showed only `c = 1` passes tolerance for both `k = 8` (`0.9731`) and `k = 9` (`0.6712`), colliding `x = 4..15` with `4x = 16..60`.

---

## Verification & Reproducibility Receipts

All checks passed with **exit code 0** on `invsqrt.kmb` (SHA-256 `5671aab3441559bb95c9523638ef17e265f96331149e932c9c63840d5eed5b08`, `198,261` bytes) and `invsqrt.kmx` (SHA-256 `c7a78e542ba8f6520aa52663554b450a3b8876497fde1e96fc3777ac8f3006e1`, `21,616` ops):

- **Kickmix reader round-trip:** PASS (`Q = 36`, `21,616` ops, byte-identical portable KMB).
- **Exhaustive WSL `vqk` (`--threads 2 --shots-per-x 1`):** PASS — **`3,133,452 / 3,133,452` verified shots, `0` failures**, `score = 61,442.592795`, `min_margin_units = 71,998,893`, `worst_x = 183`, `worst_error_over_tolerance = 0.999114167636`.
- **Independent all-outcome HMR measurement proof (`branches.py`):** PASS — `1,264` measurements, **`0` residual signs**, `85` conditional intervals, `210` assignments checked, `input_restored = True`, `scratch_clean = True`.
- **Full-domain exact simulation (`domain.py`):** PASS — `3,133,452` rows, `33` observables, **`0` mask mismatches, `0` phase mismatches, `0` carry mismatches**, `input_restored = True`, `scratch_clean = True`.
- **QHDL all-outcome activation equivalence (`activation.py`):** PASS — `EQUIVALENT_ON_ACTIVATING_SAMPLES 3133452` (`722,180` activating rows across all 4 batches).
- **Affine rewrite proof (`proof_rewrites.py`):** PASS — `6` affine equalities certified on all `3,133,452` rows.
- **Independent cost audit (`audit_cost.py`):** PASS — exact match to `stages.json` (`1,471.75` expected, `1,556` static, `61,442.690072` analytical).
- **Arithmetic & Boolean predicate proof (`verify_logic.py`, `edges.py`):** PASS — `22,853` prefix bins, `523,267` lift words, all `255` PRE/POST scale rows, `x = 1, 2, 3` edge margins.
- **Cross-platform byte-identical isolated rebuilds:** Verified identical SHA-256 on `invsqrt.kmb`, `invsqrt.kmx`, `parent.kmx`, and `stages.json` from clean unpacked `source.zip` on both Windows (CPython 3.13) and WSL Linux.
