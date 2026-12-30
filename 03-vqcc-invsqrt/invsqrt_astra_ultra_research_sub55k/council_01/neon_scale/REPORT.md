# VQCC `invsqrt` · Council 01 (Round 1) · Neon Scale Transport: F-INV-12 (`#65` `2^-3` Ride) Audit & Cross-Check

- **Member / Scope:** Neon (`council_01/neon_scale/` exclusively). Live tactical scope: **F-INV-12** — the specific `#65` `2^-3` fractional-wire ride (`r[-3]` at `DIV1 j = 6`) on frozen `key12`, including witnesses `x = 17, 18, 19, 30, 49` and collisions `(4, 16), (10, 40), (14, 56)`, coupled-code resolution attempts, and independent cross-check of the chair's `FIVE` row-1/3 carry-in swap for `P = 261119`.
- **Frozen Reference (`work/key12/`):** `Q = 36`, `A = 1426.0` (`DIV1 = 321.5`, `FOLD_K = 12.0`, `FIVE = 84.25`, `END = 132.5`), `R = 33`, `D = 1`, `margin = 37,825,881` (`worst_x = 183`), analytical score `59,941.134997` (`kmb` SHA-256 `a8394e92e2b78133aa2b82d186471c7ab2873d9180276655837221f8a0ea5bd4`). Chair's parallel natural-`x4` baseline removes `special_x4` (`FOLD_K: 12.0 -> 10.0 T`).
- **No official salt runs, no GPU, no subagents, no edits outside `council_01/neon_scale/`, zero retained `.kmx`/`.kmb`.**

---

## 1. Executive Verdict

1. **F-INV-12 (`2^-3` ride) Witness Survival on `key12`:**
   - **Collision witnesses `(4, 16), (10, 40), (14, 56)`:** **ALL 3 SURVIVE `key12` IDENTICALLY** under `min(k, 7)` (`D0 ^ Dr3 == 1` on `x = 4, 10, 14` and `16, 40, 56`). Moreover, `{D0(x) ^ Dr3(x) : x in 4..15} = {1, 2, 3, 7, 15}` hits every nonzero residue mod 4, ruling out any `0-T` constant `D` mask on `k = 8` or `k = 9`.
   - **Failure witnesses `x = 17, 18, 19, 30, 49` (and newly surfaced `x = 8, 9, 21, 32, 36`):**
     - `x = 19` is **CURED** by `key12`'s direct `j = 16` step (`Dr3: 3995 -> 3994`, ratio `1.06 -> 0.7904`, passes even on locked `key12` taps and angles).
     - `x = 17` (`0.9936` best `u0`), `x = 21` (`0.949`, pushed up by `j = 16`), `x = 9` (`0.7317`), and `x = 36` (`0.715`) fail locked `key12` taps but pass with a single `u0` flip.
     - **`x = 18` (`1.1165`), `x = 30` (`1.1049`), `x = 49` (`2.0573`, `dD = -7`), AND newly surfaced `x = 32 = 4*8` (`1.1003`, caused by `cube3`'s `linear_low=True` in `FIVE`, not `j = 16`) SURVIVE as hard LP-infeasible witnesses on `k = 8`**, proved via exact Python `Fraction` Farkas duals (`s09_certificates.json`).
     - **Asymmetry on `k = 9`:** `x = 8` (`1.0944` on locked angles, also from `cube3`'s `linear_low=True`) is **100% CURED** by refitting the 33 rotation angles; together with `u0 = 0` on `x = 9`, **`k = 9` alone (`x = 4..15`) on the `2^-3` ride passes all `3,133,452` inputs at the exact `key12` optimal face `390291131920651/10318097` (`min_slack = 37,825,882` at `x = 310,720`, `0` failures)** — with `x = 4` landing naturally on `D = 131070, P = 261121` (no `special_x4`, no external `1/8`-turn, no `FIVE` overflow).
2. **Coupled-Code Resolution & Net Cost Verdict (Scoped Closure of F-INV-12 Against Chair's `10.0 T` Natural-`x4` `FOLD_K`):**
   - **Branch 1 (`k = 9` rides `r[-3]`, `k = 8` on `D`, keeping `min(k, 7)` / 255-row `END`):**
     - `DIV1` saves **`0.00 T`** (`k8` stays live in `F`, so free wires stay 5).
     - `(4, 16, 64)` hits an **exact LP pigeonhole obstruction** at `q = 128`: only `D in {131070, 131071}` are LP-feasible (`D = 131069, P = 261119` is certified infeasible by `-22.90B` ticks on `x = 16` and `-51.18B` on `x = 4` without `W10`/`W11` routing or `q`/front-end change).
     - `(10, 40)` and `(14, 56)` cannot be broken by `D0 ^ 2` (`x = 56` fails at `1.0343`), **are** broken by an explicit self-inverse `1-T` affine transvection `t = k8 & L(D[2..17], v)` (`mask = 1037`) switching to `D0 ^ 3` (`+2.0 T` round trip).
     - `k = 8` (`51` pos / `204` neg) has full GF(2) rank `33/33` even with all 7 `DIV2` row-1 carries `c2..c8`, forcing `FOLD_K` reverse `>= 7.0 T` (`2.0 e + 1.0 q1 + 1.0 e1 + 3.0 q2_stump`). Total `FOLD_K >= 1.0 (k9=g&a) + 2.0 (breaker) + 7.0 (rev) = 10.0 T` -> **`0.0 T` net saving vs chair's `10.0 T` natural-`x4`**, even if the `(4, 16)` pigeonhole is resolved externally.
   - **Branch 2 (`g = [k >= 8]` rides `r[-3]` under `k -> k - 2g`: `8 -> 6, 9 -> 7`):**
     - Eliminates **ALL** collisions (`0` D/P/post-MAIN collisions across `x = 1..1023`), eliminates `FOLD_K` (`12.0 -> 0.0 T`, `-10.0 T` vs chair), and **actual emitted `DIV1` + `affine_erase` drops `321.50 -> 318.00 T` (`-3.50 T` net**, not the naive `-4.50 T` raw estimate, verified `0` restore mismatches in `K.Sim`; patch in `div1_recycled_g_proto.patch`). Total upstream saving = **`-15.50 T` vs `key12` (`-13.50 T` vs chair)**.
     - **Closed by two measured downstream costs:** (i) curing `{18, 30, 32, 49}` (exact `U6` carry lengths `2, 2, 4, 9`; `0/255` XOR masks at `j = 6` fix `>= 3/5`; `>= 8..12 T` round trip via transvections or `NORM` aliases), and (ii) expanding `END` classification from `255` to `1,023` rows (`a = 1`: 204 rows solved by explicit 3-affine annihilator `(1172345166, 1386628427, 63823710)`, `~3 T`; `a = 0`: 819 rows where general rank-1 filters leave `335 -> 132 -> 49` negatives across 1/2/3 stages + degree-4 `HMR(e2)` repayment + stump -> `END class >= 16.5 T`, `+6.5 T` over `key12`). Net delta: **`+1.0 to +5.0 T` worse** than chair's natural-`x4`.
3. **Independent Cross-Check of Chair's `FIVE` Row-1/3 Swap (`five_row1_row3_swap.patch`):**
   - **100% CONFIRMED** at both the integer bit level and full emitted circuit level:
     - Bit-exact `low_words` simulation across all **`447,308` unique `P` values** (all `3,133,452` inputs of `key12` + `P = 261119` + all `2^-3`-ride `P` values): `P = 261119` is the **unique** row-3 overflow (`acc3 = 256`, `val_mism = 1`); exchanging `fold_maj_a` (row 3) and `fold_maj_abz` (row 1) reduces `acc3` to `255` with **`0` overflows and `0` mismatches** across all `447,308` `P` values.
     - Full `key12` emission + verification (`build`, `verify_logic`, `proof_rewrites`, `ledger`, `domain` `3,133,452/3,133,452`, `audit_cost`, `branches` `8/8` forced scenarios × `3,133,452` inputs): **ALL PASS**, `0` residual signs, `expected = 1426.0 T` (`FIVE = 84.25` unchanged), `22,095` ops (`-6` Clifford ops vs `key12`'s `22,101`), identical `margin = 37,825,881`, `analytical_score = 59,941.13499727274`.

---

## 2. Blame Attribution & Witness Audit on `key12`

Reproducing the exact `2^-3` ride (`r[-3] ^= 1` at `DIV1 j = 6`) across the `#56/cube3 -> key11 -> key12` progression (best of `u0 in {0, 1}`, natural `x = 4` with `oct = 0`; scripts `s01_diagnose_ride2m3.py`, `s03_blame_and_coupled.py`):

| Configuration | `x=4` | `x=8` | `x=9` | `x=16` | `x=17` | `x=18` | `x=19` | `x=21` | `x=30` | `x=32` | `x=36` | `x=49` | `k8` fail | `k9` fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cube3` (`j16=adapt`, `mux=4`, `c3_ang`) | 0.47 | **1.09** | 0.73 | 0.45 | 0.99 | **1.12** | **1.06** | 0.66 | **1.10** | **1.10** | 0.72 | **2.06** | 5 | 1 |
| `key11` (`j16=adapt`, `mux=3`, `k11_ang`) | 0.47 | **1.09** | 0.72 | 0.45 | 0.99 | **1.12** | **1.06** | 0.37 | **1.09** | **1.10** | 0.73 | **2.06** | 5 | 1 |
| **`key12` (`j16=dir`, `mux=3`, `k12_ang`)** | 0.47 | **1.09** | 0.73 | 0.45 | 0.99 | **1.12** | **0.79** | 0.95 | **1.10** | **1.10** | 0.71 | **2.06** | **4** | **1** |
| `key12` locked `idle.py` tap (no `u0` flip) | 0.47 | **1.09** | **1.11** | 0.45 | **1.25** | **1.12** | 0.79 | **1.24** | **1.10** | **1.10** | **1.09** | **2.06** | 7 | 2 |

Key attribution findings:
- **`x = 19` cured by `key12`'s `j = 16`:** Direct `j = 16` shifts `Dr3(19)` from `3995 -> 3994` (`-1`), dropping `err/tol` from `1.06` to `0.7904`.
- **`x = 8` (`k = 9`) and `x = 32 = 4*8` (`k = 8`) broken since `cube3`:** `#65` ran on `#56` (`linear_low=False` cubic in `FIVE`), where `k = 9` passed `<= 0.857`. Switching to `cube3`'s `linear_low=True` (`A ^ B`) pushed `Dr3 = 126004` (`+1` above `D0 = 126003`) over `1.0` (`1.0944` on `x = 8`, `1.1003` on `x = 32`).
- **Root cause of `|dD| >= 2` on small `q` and `-7` on `x = 49`:** At `j = 17`, `T_17 ≈ (8q + 4) * 2^-9` in `F1 = 5` units (`2.00..2.12` for `q = 128..135`), so a `±2^-3` (`±4`) shift at `j = 6` inherently moves `D` by `±2`, which exceeds tolerance for `x = 18` (`valid_dD = [-1, 0, 1]`). On exact square `x = 49` (`q = 224, D0 = 131071`), `U6 = -14340 = 0b100011111111100` has `r_m3_init = 1` and nine trailing `1`s above bit 2; XORing `r[-3]` subtracts `4`, flipping `s[15]` and jumping `D` by `-7` (`131071 -> 131064`).

---

## 3. Exact Rational LP Certificates (`s09_certificates.json`)

Every LP bound below is independently verified in exact Python `Fraction` arithmetic (`sum w_i s_i A_i = 0`, `w_i >= 0`, `sum w_i = 1`, certifying `m <= sum w_i (tol_i - s_i e_i)` against `key12`'s 33-rotation phase model with all `x = 64..1023` plus `WITNESS` and sampled `k = 5, 4` rows):

| Claim / Witness Set | Exact Rational Upper Bound (ticks) | Float (ticks) | `|dual|` | Verdict |
|---|---:|---:|---:|---|
| `x = 49` alone (`g3=1`, `u0=0` & `u0=1`) | `-3906900221782746215 / 123057366` | `-31,748,609,195.7` | 33 | **INFEASIBLE** |
| `k = 8 \ {49}` (`g3=1`, best `u0`) | `-90817959727747486 / 56238995` | `-1,614,857,444.2` | 33 | **INFEASIBLE** (`17-, 18+, 27+, 32+`) |
| `k = 8 \ {18, 49}` & `\ {18, 30, 49}` | `-5709194466169899 / 83280316` | `-68,553,948.2` | 32 | **INFEASIBLE** (`17-, 27+, 32+`) |
| `k = 8 \ {18, 32, 49}` | `-1328371019249586 / 41672257` | `-31,876,627.6` | 33 | **INFEASIBLE** (`17-, 27+, 30+`) |
| `k = 8 \ {18, 30, 32, 49}` | `390291131920651 / 10318097` | `+37,825,883.2` | 28 | Feasible (seed) |
| **Pigeonhole `x = 16` (`k=8`, `D=131069`)** | `-6718545947093488825 / 293416658` | `-22,897,629,578.7` | 32 | **INFEASIBLE** (no `W10` toggle) |
| **Pigeonhole `x = 4` (`k=9`, `D=131069`)** | `-5330702678142493343 / 104153165` | `-51,181,379,635.9` | 33 | **INFEASIBLE** (no `W11` toggle) |
| **`k = 9` alone (`x=4..15`, `g3=1`, `x=9` `u0=0`)** | **`390291131920651 / 10318097`** | **`+37,825,883.2`** | **28** | **FEASIBLE ALL `3,133,452` x (`min_slack = 37,825,882` at `x = 310,720`, `0` fails)** |

---

## 4. Coupled-Code Evaluation & Emitted Cost Accounting

| Mechanism | `DIV1` (emitted net) | `FOLD_K` (fwd + rev) | `END class + settle` | Extra cure / breaker | Net vs `key12` (`343.5 T`) | Net vs Chair natural-`x4` (`341.5 T`) |
|---|---:|---:|---:|---:|---:|---:|
| Frozen `key12` baseline | `321.50` | `2.0 + 10.0 = 12.0` | `9.5 + 0.5 = 10.0` | `0.0` | `0.00 T` | `+2.00 T` |
| Chair natural-`x4` (`FIVE` swap + `W11`) | `321.50` | `1.0 + 9.0 = 10.0` | `9.5 + 0.5 = 10.0` | `0.0` | `-2.00 T` | `0.00 T` |
| **Branch 1 (`k=9` rides `r[-3]`, `k=8` on `D`, `min(k,7)`)** | `321.50` (`0.00`) | `1.0 + >=7.0 = >=8.0` | `9.5 + 0.5 = 10.0` | `>=2.0` (`(10,40),(14,56)` breaker) + `(4,16)` fix | `>= -2.00 T` (+ `x4` fix) | **`>= 0.00 T` (no win)** |
| **Branch 2 (`g=[k>=8]` rides `r[-3]`, `k -> k - 2g`)** | **`318.00` (`-3.50`)** | **`0.0 + 0.0 = 0.0`** | **`>= 16.5`** (`+6.5`) | **`>= 8..12`** (`{18,30,32,49}`) | `>= -1.0 to +3.0 T` | **`>= +1.0 to +5.0 T` (loss)** |

### Key Measured Supporting Facts
- **Actual emitted `DIV1` recycled-`g` (`div1_recycled_g_proto.patch`, `s08` & `s09`):**
  - Recycling `F[3]` as `r[-3]` at `j = 6` eliminates `r[-3]`'s mid-adder free at `j = 6` (keeping `C = 8` unchanged at `j = 6`), increases `C: 5 -> 6` at `j = 7..17`, and allows retaining `carry14` in `restore_bundle`.
  - Raw `DIV1` drops `326.50 -> 322.00 T` (`-4.50 T`), **but `affine_erase` finds `4` linear rewrites instead of `5`** (one eliminated `j = 14` carry overlapped a `key12` rewrite), yielding **`318.00 T` (`-3.50 T` net)** with `0` restore mismatches on `K.Sim`. Keeping the 5-wire `restore_bundle` yields `323.00 - 4 = 319.00 T` (`-2.50 T` net).
- **Branch 1 details (`s07`, `s08`, `s10`):**
  - `D0 ^ 2` fails `x = 56` (`ratio = 1.0343` even with free `u0`), whereas `D0 ^ 3` passes both `x = 40` (`0.8839`) and `x = 56` (`0.5645`) with explicit self-inverse affine breaker `L(D[2..17], v)` (`mask = 1037`, `0` collisions on `40, 56`, `0` `k = 8` tolerance failures, `2.0 T` round trip).
  - On the `51` `k = 8` positives, `D + v + c2..c8` (all 7 `DIV2` row-1 carries) has full GF(2) rank **`33/33` (`nullity = 0`)**. General rank-1 `q1 = L0 ^ (A & B)` leaves `>= 55/204` negatives (`>= 106` rows), ruling out a `2.0 T` rank-1 `q2` and forcing `FOLD_K` rev `>= 7.0 T` (`2.0 e + 1.0 q1 + 1.0 e1 + 3.0 q2_stump`).
- **Branch 2 details (`s06`, `s07`, `s08`, `s10`):**
  - Folding `b ^= g; d ^= g` (`8 -> 6, 9 -> 7`) gives **`0` D-, P-, and post-MAIN collisions** across `x = 1..1023`, and moves `k = 9`'s `1/4`-turn Clifford `S` to `P[9]` in `NORM` (`0 T`).
  - `END a = 1` (`{k=7, 9}`, 12 pos / 192 neg, nullity `19`) is solved exactly by 3 affine annihilators `(1172345166, 1386628427, 63823710)` (`0/192` false positives, `~3.0 T`).
  - `END a = 0` (`{k=6, 8}`, 51 pos / 768 neg, full rank `31/31`) leaves `335/768` negs after 1 rank-1 filter, `132/768` (`183` rows) after 2, and `49/768` (`100` rows) after 3, incurring both multi-filter cost and degree-4 `HMR(e2)` repayment at `r = 2` (`>= 11.5 T`, total `END class >= 16.5 T`).
  - Curing `{18, 30, 32, 49}` at `j = 6` via exact `+4` (which passes LP at full `37,825,883.2` margin with `k -> k - 2g` bit-0!) requires 3 distinct carry lengths (`2, 2, 4, 9` trailing ones in `U6`); `0/255` single XOR masks fix `>= 3/5`, and post-`DIV1` `D ^ 3` / `D ^ 6` on 819 rows leaves `192` / `475` `must_be_0` constraints.
- **`2^-4` and `2^-5` rides (`r[-4], r[-5]` at `j = 7`) re-confirmed non-injective on `key12`:** Zero tolerance failures (`max_ratio = 0.8638`), but `21` (`k=8`) / `6` (`k=9`) `D`-collisions for `2^-4` and `33` / `9` for `2^-5` because `r[-4], r[-5]` are measured after `j = 17`.

---

## 5. Independent Verification of Chair's `FIVE` Row-1/3 Swap (`five_row1_row3_swap.patch`)

Applying `five_row1_row3_swap.patch` (`fold_maj_a <-> fold_maj_abz` between `run_row(3, ...)` and `run_row(1, ...)` in `folded.py`) on a clean isolated copy of `work/key12/`:

| Verification Check | Scope | Result | Exact Measurement / Hash |
|---|---|---|---|
| Bit-exact `low_words` simulation (`s09`) | All `447,308` unique `P` (`3,133,452` `key12` + `P = 261119` + all `2^-3`-ride `P`) | **PASS** | Orig: unique overflow `P = 261119` (`acc3 = 256, mism = 1`); Swapped: **`0` overflows, `0` mismatches** (`acc3 = 255` on `P = 261119`) |
| `build.py` + `K.Sim` sample | `25,000` inputs | **PASS** | `0` qubit/ancilla/phase errors, `6` affine rewrites, `22,095` ops (`-6` vs `key12`), `kmx_sha256 = 954923e9...`, `kmb_sha256 = d7426325...` |
| `verify_logic.py` | `22,853` prefix bins, `523,267` lift words, `255` scale rows | **PASS** | Exact match |
| `proof_rewrites.py` | All `3,133,452` inputs | **PASS** | `6` affine equalities proved |
| `domain.py` (`BitSim`) | All `3,133,452` inputs | **PASS** | `0` mask/phase mismatches, `margin = 37,825,881` (`worst_x = 183`), `input_restored = True`, `scratch_clean = True` |
| `ledger.py` + `audit_cost.py` | Final KMX stream | **PASS** | `expected = 1426.0 T` (`FIVE = 84.25`), `static = 1558`, `measurements = 1226`, `analytical_score = 59,941.13499727274` |
| `branches.py` | All `3,133,452` inputs × `8/8` forced overflow scenarios | **PASS** | **`residual_signs = 0`**, `input_restored = True`, `scratch_clean = True` (`80.88s`) |

*(Temporary `.kmx`/`.kmb` deleted after verification; JSON receipts preserved in `receipts/five_swap_*.json`.)*

---

## 6. Front-End (`Astra NORM`) Interface & Unresolved Interfaces for Round 2 Review

### What Front-End (`NORM`) Would Have to Provide to Unlock F-INV-12 (and Why It Still Faces a Hard Cost Bar)
- **Exact non-colliding `NORM` aliases on `key12` (`s09`, `s10`):**
  - `x = 4`: `k = 8, oct = 3, N = 4,194,303` (`q = 255`, `ratio = 0.2510` under `D0^1`, `0.3764` under `Dr3`; breaks `(4, 16)` pigeonhole!).
  - `x = 18`: `k = 7, oct = 1, N = 1,336,925` (`ratio = 0.6224`); `x = 30`: `k = 6, oct = 1, N = 1,235,675` (`0.4950`); `x = 32`: `k = 6, oct = 1, N = 1,527,887` (`= SMALL_N[1]`, `0.2965`); `x = 49`: `k = 5, oct = 1, N = 3,211,265` (`0.2864`).
  - **Interface verdict:** Even if `NORM` recoded `x = 4 -> 4,194,303` for free, Branch 1 still costs `>= 10.0 T` in `FOLD_K` (`0.0 T` over chair's natural-`x4`). And for Branch 2 (`-13.5 T` upstream vs chair, `+6.5 T` `END` penalty), `NORM` would have to absorb **all 4** arbitrary 6-bit aliases `{18, 30, 32, 49}` (each requiring an `oct = 1` `1/8`-turn phase and distinct `k` recoding) in **`< 7.0 T` round-trip total** (currently unrealistic, since each isolated 6-bit recode + uncompute typically costs `>= 2–3 T`).

### Unresolved Interfaces Exposed for Round 2 Adversarial Review
1. **Branch 1 `k = 8` classifier sharpness (`7.0 T` vs `6.0 T`):** Our `>= 7.0 T` bound for classifying `k = 8` (`51` pos / `204` neg) on `D + v + c2..c8` proves `nullity = 0` (`33/33` rank) and gives a random-search floor (`55/204` negs for 1x rank-1 `q1`), ruling out naive `A & B` and `q1 + rank-1 q2`. An adversarial reviewer can attack whether an **exhaustive** `tree65c`-style search over `2^{33}` masks or a **non-split** 4-product Boolean circuit (without factoring through `q1`) solves `51/204` in `<= 4.0 T` after `e = a & b & d` (which would only yield `~1.0 T` net if `(4, 16)` were free).
2. **Branch 2 `END a = 0` classifier (`819` rows) & non-`r[-3]` scale-folding:** Our `>= 16.5 T` `END` bound assumes cascading rank-1 filters (`q1, q2, q3`) + stump on the 30-bit post-MAIN state. An adversarial reviewer can test whether a joint depth-2/rank-3 nonlinear classifier on `(word, v[:3], r)` beats `10.0 T` on `51 pos / 768 neg`, OR whether folding `k -> k - 2g` **without** the `2^-3` ride (parking `g` on `D[0]` instead of `r[-3]` — deliberately left out of Round 1 per live scope) avoids the `{18, 30, 32, 49}` failure set altogether, though it also forfeits the `-3.50 T` `DIV1` win and still faces the `819`-row `END` classifier.
3. **Exact `idle.py` tap retargeting for `k = 9` on `2^-3` ride:** Section 3 proved `37,825,882` full-domain margin with `u0 = 0` on `x = 9` and locked `key12` taps elsewhere; an actual emitted Branch 1 circuit would also require finding a `0-T` tap-set adjustment in `idle.py` that flips `u0(9)` without degrading any of the 34 support witnesses.
4. **Cooperation with Astra's new `NORM`:** If Astra's Round 1 `NORM` redesign changes the scale encoding leaving `NORM` (e.g., unary/thermometer bits, merged `k <= 8` shift, or altered `SMALL_N` / octant phases), both the `FOLD_K` entry cost (`e = a & b & d`) and `x = 4` / `k = 9` routing should be re-evaluated jointly in Round 2.

---

## 7. Deliverables & SHA-256 Inventory (`council_01/neon_scale/`)

| File | Bytes | SHA-256 | Purpose |
|---|---:|---|---|
| `five_row1_row3_swap.patch` | 675 | `bd370139bd257eefb3d95f6a0b7f310e9aeb49cadd9e480a206f2859e0a5c2a1` | Verified 0-extra-gate `folded.py` patch curing `FIVE` overflow on `P = 261119` |
| `div1_recycled_g_proto.patch` | 2,050 | `68e6f4bf2ddcd4609b1b57e1936b480f601bed8e73a2c0ea631b4694e200d172` | Emitted `front.py` recycled-`g` `DIV1` prototype (`321.50 -> 318.00 T`, `-3.50 T` net) |
| `s01_diagnose_ride2m3.py` | 14,591 | `260edd9ec8a1dd8e4da7092af495b802ec60dd4c528d476148fff0d226cf954d` | Exact `key12` witness, collision, and `(g1,g2,g3)` sweep |
| `s02_analyze_failures.py` | 11,560 | `d50721b5dfbf902ce7fb3c6919ea3b55b71a8bfe0399797e3de75a6b51218421` | Anatomy of `2^-3` failures, `U±4`, `j=6..17`, and `2^-4`/`2^-5` checks |
| `s03_blame_and_coupled.py` | 16,069 | `74d97b4646207bc1e2941527d618153607476e91f06ade424b5d1880ad8d7b2b` | `cube3 -> key11 -> key12` blame attribution & valid `dD` intervals |
| `s04_full_lp_and_end_rank.py` | 22,911 | `bed068f7ceaab2ce70f9c4093658b1f4d9551379b2d5eb14eeac8e75efcf8677` | Full-domain tight-row LP screening |
| `s05_cutting_plane_and_end.py` | 26,021 | `a941cce84c00c428fd692d678a5400aa6b7ec319e04395bfbc92b49fb77237af` | Full `3,133,452`-input cutting-plane LP, `DIV1` +1-wire raw measurement, `END` ranks |
| `s06_coupled_mechanisms.py` | 19,733 | `b6da84ae3091184ba1aea325e5ae40bda1ac7f67a1a3ebf1c6d58fb50d2a3e74` | `j=6` XOR mask sweep (`extra in 1..255`), truncated `+4`, initial classifier probe |
| `s07_general_classifier_and_branch_audit.py` | 14,175 | `c3bfcb4fd2bf680c3511b0de347682be2e7ab8b4da16fcf948f35ccc6b53d3a9` | Pigeonhole LP, general `L0^(A&B)` filter bounds (Branch 1 & 2), `D^3`/`D^6` census |
| `s08_deep_cost_and_u6_audit.py` | 25,122 | `88b3abc048cf759763af570f6f90b2032b041e944d04ab8a268bef08da462e5d` | Binary `U6` carry-length anatomy, `DIV1` affine-rewrite audit (`-3.50 T` net) |
| `s09_exact_certificates_and_checks.py` | 36,521 | `deb6a0c18060cd627cf84813316830cda4e615b30e5ab5e13224b8fbd0d8915f` | Exact `Fraction` Farkas LP duals, `447,308`-`P` `FIVE` check, 5-wire `DIV1`, `NORM` aliases |
| `s10_complete_closure_verification.py` | 13,837 | `e386785e73f585fb0e16fd0e39e862da768b34304edd4575169481ea2130be7e` | `x=4` `NORM` alias, `D0^3` affine breaker (`mask=1037`), `33/33` rank, 3-affine `a=1` solver |
| `s11_verify_five_swap_emit.py` + `run_guarded.py` | 6,943 | `0d878731...` / `0c51000e...` | Patch generator & guarded single-threaded runner (`guard.py` `<424 MiB`) |
| `s09_certificates.json` & `s10_results.json` | 29,042 | `be17a9f2...` / `252efbb0...` | Exact rational LP certificates & coupled-code search receipts |
| `receipts/five_swap_*.json` (6 files) | 32,933 | *(listed in `RESULTS.json`)* | Full-pipeline `build`, `affine_proof`, `stages`, `domain`, `cost_proof`, `measurement_proof` receipts |
