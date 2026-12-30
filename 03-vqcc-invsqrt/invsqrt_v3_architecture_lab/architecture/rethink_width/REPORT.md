# InvSqrt · Live-Data Representation Redesign for Q34/Q35 (`architecture/rethink_width`)

**Date:** 29 December 2026  
**Control:** `architecture/chair/fusion36` (`Q=36`, `A=1422.0`, `phase=238.8844426`, score **`59,791.84`**, KMB SHA-256 `117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2`).  
**Target:** `< 58,000` (`A + phase < 1611.111` at Q36, `< 1657.143` at Q35, `< 1705.882` at Q34; with unchanged phase `238.884`, Q35 needs `-3.742` net products and Q34 allows `+44.998`).

---

## Executive Verdict

We tested four live-data representation changes across `fusion36`, falsified three with sharp counterexamples/measurements, and **discovered, verified across all `3,133,452` inputs, and executed on `Tape(34/35/36)` a new 32-live-wire back-end representation (`Centered BM_12` + `32/33`-wire monotone-staircase `END`)** that shrinks all four back-end stages (`BM_HEAD`, `BM`, `BM_TAIL`, `END`) from **34 → 32 live wires**.

1. **Three live-data compression ideas FALSIFIED (PROVED / MEASURED):**
   - **Drop `U[0] = slot` (`19`-bit even `U`, freeing 1 wire from `RECOVER..END`):** `P -> P + (h_cor >> 1)` is **non-injective** (`1,171` collisions on all `524,288` `P`, **`520` collisions** on the `447,308` reachable `P`) because `diff(h_cor >> 1)` reaches `-3` across `128`-boundaries (`slot = T_old[0]` is mathematically required to break ties). LP angle refit on even `U` also halves margin (`38.67M → 19.81M`, `+4.46` phase eq), and dropping `reg[0]` in `BM_TAIL` is LP-infeasible (`min_slack = -9.25e9`, `130,150` fails).
   - **Fold `F[2] = [k >= 4]` (`F`: `3 → 2` bits) into `D`/`P`/`U` or decode `next`'s `V' = V + g(2b-1)` at `END`:** Signed `±1` shifts before `idle.py` have **impossible inputs** (`D±1`: 2 fails, `P±1`: 1 fail, `U±1`: 2 fails). Post-idle `V' = V + g(2b-1)` (`next/selector.json`) has **no degree ≤ 2 GF(2) decoder** on the 32 `END` wires (rank `528/529` overall, `466/466` on `k ∈ {0,4}` alone) because decoding requires inverting `BM + idle` to recover `T_old[0]`.
   - **Pure `Q = 34` on `fusion36` upstream:** Even with our 32-live-wire `Centered BM_12`, squeezing Stages 1–9 (`DIV1..LIFT`) to Q34 loses two carry-bank wires (`DIV1` `C=3` `+31 T`, `DIV2` `+14.5 T`, `FIVE` `+17.5 T`, `LIFT` `1` free wire `+20 T`, `NORM` `+4 T` ≈ `+87 T`), pushing optimistic Q34 to **`62,382`** (`+4,382` over `58,000`).

2. **NEW REPRESENTATION: `Centered BM_12` + `32/33`-Wire `END` (PROVED & EXECUTED on `Tape(34/35/36)`):**
   - **Monotone-Staircase Theorem (verified on all `3,133,452` inputs):** `(v[0..6], y25[25-k..24])` occupies **exactly `127 + 2^k` reachable states** for `k = 1..9` (`191` for `k=6`, `255 < 2^8` for `k=7`). Because `|U| / d <= 2^19 / 257 < 2^11`, centering `BM` at `t = 12` via an **8-segment piecewise-linear `Q_0(v) ∈ [64, 127]`** (`0` dependence on `U`!) gives `|R_12| = |2^12(2^15 - Q_0(v)d) + U| < min(2^12 d, 2^21)` (`max ratio = 0.999998`) with **0 mismatches** on `y25[0..18]`, `y25[19..24] = (Q_0(v) - 1) + s_12`, and `r` across all **`3,133,452` inputs**.
   - **Executable `Tape(34/35/36)` verification (`K.Sim`, `4,129` inputs, `0` bit/ancilla/sign errors):**
     - `BM12 (t=11..0) + BM_TAIL (j=1..7)` runs in **32 live wires** (`reg[0..21] + v[0..6] + F[0..2]`):
       - **`Tape(36)` (`C = 4`):** **`283.50 T`** (`-29.50 T` vs `fusion36` `313.00 T`).
       - **`Tape(35)` (`C = 3`):** **`294.75 T`** (`-18.25 T` vs `fusion36` `313.00 T`; **0 carry-bank penalty at Q35!**).
       - **`Tape(34)` (`C = 2`):** **`329.25 T`** (`+16.25 T`; `NW.fwd` works natively at Q34 without Cuccaro blowup!).
     - `BM_HEAD_22` modular arithmetic core (`U[0..19] -> R_12[0..21]` in 32 live wires, verified `0` errors):
       - Method 1 (`init(-191d) + 6 signed rows` on `reg[11..21]`): **`111.00 T`** (`Q36`), **`115.25 T`** (`Q35`), **`129.125 T`** (`Q34`).
       - Method 2 (`init(-96d) + 5 signed rows` on `reg[12..21]`): **`71.00 T`** (`Q36`), **`73.25 T`** (`Q35`), **`79.125 T`** (`Q34`), plus controlled `+p(v)*d` (~`30–34 T` projected).
     - **33-wire & 32-wire `END` verified:** Dropping `v[2]` (`33` live, `255` care states) OR `v[1..2]` (`32` live, `383` care states) has **0 conflicts across all `3,133,452` inputs**, and `END/unscale` remains **`255/255` distinct with a 1-product `p9`** in both cases (`2` clean wires in `END/route` even at Q34!).
     - **`idle.py` verified at 0 T:** Pure-XOR `folded_bit` re-optimized over ONLY the 130 `BM_12` taps solves all tight witnesses in **7 XORs** (`min_slack = 38,669,880`, `0` fails, unchanged phase `238.884`).

3. **Global Score Verdict (Honest Accounting):**
   - **On `fusion36` upstream alone:** Does **NOT** clear `58,000` at any width — Q36 is `59,837` (optimistic) to `63,365` (with unoptimized `PWL8` = `108 T`), Q35 is `59,682` (optimistic) to `63,182` (because Stages 1–9 still pay `+23.56 T` at Q35), and Q34 is `≥ 62,382`.
   - **Paired with `next`'s measured Q35 linear `DIV1+DIV2` (`525.0 T` at Q35 vs `577.75 T` = `-52.75 T`):** **HAS A CREDIBLE PATH BELOW `58,000` AT `Q = 35` (`57,835.64` at `238.88` phase; `57,718` at `235.53` phase)**, provided the unoptimized `(Q_0(v) + p(v)*d + END recode/restore)` block is synthesized below **`93.2 T`** (optimistic bound: `68 T`; current unoptimized `PWL8`: `156 T`, giving `61,218`).

---

## 1. Falsification of Earlier Live-Data Compression Candidates

All measurements from [probe_live_data.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/probe_live_data.py) and [screen_designs.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/screen_designs.py):

| Candidate | Scope | Measured Result | Verdict |
|---|---|---|---|
| Drop `U[0] = slot` (`P -> P + (h>>1)`) | All `524,288` / `447,308` reach. `P` | **`1,171` / `520` collisions**; `carry[0]` has `520` conflicts on all 19 bits `(T_new, L_new)` | **PROVED NON-INJECTIVE** |
| Even `U` (`u & ~1`, exact `BM_TAIL`) + LP refit | `215k` sample + all 34 witnesses | `LP_margin = 19.81M` (`phase = 243.34`, `+4.46` eq vs `238.88`) | **FALSIFIED** (non-injective + worse phase) |
| Even `U` + drop `reg[0]` in `BM_TAIL` | `215k` sample + all 34 witnesses | `LP_margin = -9.25e9` (`130,150` fails) | **FALSIFIED** (infeasible) |
| Fold `F[2]` (`k>=4`) via `D±1`, `P±1`, `U±1` | All `16,383` `k >= 4` inputs | `2`, `1`, `2` **impossible** inputs (both signs fail `tol(x)`) | **FALSIFIED** |
| Decode `next`'s `V' = V + g(2b-1)` at `END` | `8,000` balanced samples, 32 wires | GF(2) deg ≤ 1: False (`33/33`); deg ≤ 2: False (`528/529`; `466/466` on `k ∈ {0,4}`) | **FALSIFIED** (no low-deg decoder) |

---

## 2. Derivation & Full-Domain Verification of `Centered BM_12` + `32/33`-Wire `END`

### 2.1 Why `fusion36` wastes 2 wires in `BM_HEAD..END`
In `fusion36`, `BM_HEAD` allocates 4 wires (`reg[20..23]`) on top of `U[0..19]` + `v[0..6]` + `F[0..2]` = `34` live wires. Yet `(v[0..6], U[0..19])` has only 27 bits of information. Across all `3,133,452` inputs, `(v[0..6], y25[25-k..24])` lies on a monotone staircase with **exact** cardinality `127 + 2^k` (`k = 1..9`):
- `k = 6` (`y25[19..24]`, 6 bits + `v[0..6]`, 7 bits = 13 wires): **`191` states** (`log2 = 7.577`).
- `k = 7` (`y25[18..24]`, 7 bits + `v[0..6]`, 7 bits = 14 wires): **`255 < 2^8` states** (`log2 = 7.994`).

Because `|U| / d <= 2^19 / 257 < 2^11`, for any `Q_0(v) ∈ [64, 127]` satisfying `|2^15 - Q_0(v)d| <= d - 129` (except `v=0` where actual `U ∈ [-520161, 524286]` admits `Q_0(0) = 127`), the centered remainder
$$R_{12} = 2^{12}(2^{15} - Q_0(v)d) + U$$
strictly satisfies `-min(2^12 d, 2^21) <= R_12 < min(2^12 d, 2^21)` — fitting in **22 signed bits `reg[0..21]`** (`32` live wires total!) with **0 dependence of `Q_0(v)` on `U`**.

### 2.2 Exact 8-Segment Piecewise-Linear `Q_0(v)` (Zero `U` Dependence)
With `seg = v[4..6]` (3 bits) and `vl = v[0..3]` (4 bits), the exact formula
$$Q_0(v) = \min\!\left(127,\ \left\lfloor \frac{A[\text{seg}] - S[\text{seg}] \cdot v_l}{16} \right\rfloor\right)$$
with `(S, A)` = `[(15,2052), (11,1814), (10,1644), (8,1488), (6,1362), (6,1262), (4,1168), (4,1088)]` was verified in [build_and_verify_bm12.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/build_and_verify_bm12.py) across **all `3,133,452` inputs** ([bm12_verified.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/bm12_verified.json)):
- `max |R_12| / (2^12 d) = 0.999998 < 1.0`, `R_12 ∈ [-2^21, 2^21 - 1]` everywhere.
- **0 mismatches** on `y25[0..18] == reg[2..20]`, **0 mismatches** on `y25[19..24] == (Q_0(v) - 1) + s_12`, **0 mismatches** on `r == reg[0..1]`.
- Exact parity identity: `s_12 == w20 ^ ((Q_0(v) - 1) & 1)` on all `191` care states.
- **0 conflicts** for `33`-wire `END` `(y25[18..24], v[0..1]) -> (v[2..6], s_12)` (`255` states) and `32`-wire `END` `(y25[17..24], v[0]) -> (v[1..6], s_12)` (`383` states); `END/unscale` stays **`255/255` distinct with a 1-product `p9`** for both (`synth_qodd_and_end.py`).
- **Strictly-odd `Q_odd(v, U[18..19])` falsified:** Fails on `31 / 512` `(v, quadrant)` pairs where `2^15/d` crosses an even integer inside a quadrant, so the parity bit `p(v) = 1 - (Q_0 & 1)` (or Method 1's 6-row signed expansion) is genuinely needed if `BM_HEAD` avoids `reg[22]`.

---

## 3. Executed Reversible Prototype Measurements (`Tape(34/35/36)` & `K.Sim`)

Every reversible circuit below was built on `fusion36`'s `Tape`/`Circ` and verified bit-exact, ancilla-clean, and measurement-phase-exact (`0` bit, ancilla, or sign errors) on `K.Sim` ([build_and_verify_bm12.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/build_and_verify_bm12.py), [eval_full_budget.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/eval_full_budget.py)):

| Component (32 live wires: `reg[0..21]+v[0..6]+F[0..2]`) | `Q=34` (`C=2`) | `Q=35` (`C=3`) | `Q=36` (`C=4`) | `fusion36` Q36 | Status |
|---|---:|---:|---:|---:|---|
| `BM12` (`t = 11..0`, 12 rows) | 241.50 *(96+145.5)* | **219.00** *(96+123)* | **210.00** *(96+114)* | 237.25 *(13 rows)* | **MEASURED & VERIFIED** (`4,129` x) |
| `BM12_TAIL` (`j = 1..7`, 7 rows) | 87.75 *(35+52.75)* | **75.75** *(35+40.75)* | **73.50** *(35+38.5)* | 75.75 | **MEASURED & VERIFIED** (`4,129` x) |
| **Subtotal `BM12 + BM_TAIL`** | **329.25** (`+16.25`) | **294.75** (`-18.25`) | **283.50** (`-29.50`) | **313.00** | **MEASURED & VERIFIED** |
| `Head22-M1` (`-191d` + 6 signed rows on `reg[11..21]`) | 129.125 *(52+77.125)* | 115.25 *(52+63.25)* | 111.00 *(52+59)* | 102.25 *(BM_HEAD)* | **MEASURED & VERIFIED** (excl. `Q_0`) |
| `Head22-M2` (`-96d` + 5 signed rows on `reg[12..21]`) | 79.125 *(34+45.125)* | 73.25 *(34+39.25)* | 71.00 *(34+37)* | 102.25 *(BM_HEAD)* | **MEASURED & VERIFIED** (excl. `p*d`, `Q_0`) |
| `PWL8` circuit for `Q_0(v) - 64` (all 128 `v`, 0 err) | — | `54` fwd / `108` c+u | `54` fwd / `108` c+u | — | **MEASURED & VERIFIED** (unopt Gidney) |
| `idle.py` (`folded_bit` on `BM_12` taps only) | `0.00` (7 XORs) | `0.00` (7 XORs) | `0.00` (7 XORs) | `0.00` | **MEASURED** (`slack=38.67M`, 0 fails) |

---

## 4. Complete Audited Global Budget (Proved / Measured / Projected / Unknown)

Using `fusion36` post-pass Stages 1–9 (`875.25 T` at Q36; `898.8125 T` at Q35 from `neon_width`'s verified `Tape(35)` `+22.5625 T` + `+1.0 T` dropping `c.rare`; `~962 T` at Q34 from carry-bank DP in `synth_qodd_and_end.py`) and `next`'s verified Q35 linear `DIV1+DIV2` (`525.0 T` vs `577.75 T` = `-52.75 T`, keeping `fusion36` correction/scale conservatively):

| Full-Circuit Scenario | Q | St 1–9 | `BM_HEAD+BM+TAIL` | `END` | Phase | Total `A` | Score | vs `58,000` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Control `fusion36`** *(MEASURED)* | 36 | 875.25 | 415.25 | 131.50 | 238.88 | 1422.00 | **59,791.84** | +1,791.84 |
| `Centered BM12` + `f36` *(M2, opt `Q0=24`, `END+8`)* | 36 | 875.25 | 408.50 | 139.50 | 238.88 | 1423.25 | **59,836.84** | +1,836.84 |
| `Centered BM12` + `f36` *(M1, meas `PWL8=108`, `END+12`)* | 36 | 875.25 | 502.50 | 143.50 | 238.88 | 1521.25 | **63,364.84** | +5,364.84 |
| `Centered BM12` + `f36` *(M2, opt `Q0=24`, `END+12`)* | 35 | 898.81 | 424.00 | 143.50 | 238.88 | 1466.31 | **59,681.89** | +1,681.89 |
| `Centered BM12` + `f36` *(M1, meas `PWL8=108`, `END+18`)* | 35 | 898.81 | 518.00 | 149.50 | 238.88 | 1566.31 | **63,181.89** | +5,181.89 |
| **`Centered BM12` + `next-DIV` *(M2, opt `Q0=24`, `END+12`)*** | **35** | **846.06** | **424.00** | **143.50** | **238.88** | **1413.56** | **57,835.64** | **−164.36** |
| `Centered BM12` + `next-DIV` + `next-ph` *(M2, `Q0=48`, `END+18`)* | 35 | 846.06 | 448.00 | 149.50 | 235.53 | 1443.56 | **58,768.21** | +768.21 |
| `Centered BM12` + `next-DIV` + `next-ph` *(M1, meas `PWL8=108`)* | 35 | 846.06 | 518.00 | 149.50 | 235.53 | 1513.56 | **61,218.21** | +3,218.21 |
| `Centered BM12` + `f36` *(Q34, optimistic LB)* | 34 | 962.00 | 482.38 | 151.50 | 238.88 | 1595.88 | **62,381.82** | +4,381.82 |

*(All `Centered BM12` rows above are **partial-circuit projections** combining measured `Tape` stages with unbuilt `Q_0(v)`/controlled-`p*d`/`END` synthesis; no full `.kmb` was emitted.)*

### Classification: Proved / Measured / Projected / Unknown
- **Proved:** Non-injectivity of `P -> P + (h>>1)` (`520` reachable collisions); exact `127 + 2^k` staircase cardinality; full-domain (`3,133,452`) validity and 0-conflict bijections of `Centered BM_12` (`Q_0(v)` 8-seg PWL), `33`-wire `END`, and `32`-wire `END`; infeasibility of strictly-odd `Q_odd(v, U[18..19])` on `31/512` pairs.
- **Measured:** `fusion36` stage & carry-bank deltas (`C+1`, `C-1`, `C-2`); `BM12 + BM_TAIL` on `Tape(34/35/36)` (`329.25 / 294.75 / 283.50 T`, `0` errors on `4,129` inputs); `Head22-M1` (`129.125 / 115.25 / 111.00 T`) and `Head22-M2` 5-row core (`79.125 / 73.25 / 71.00 T`); unoptimized `PWL8` circuit (`54 T` fwd / `108 T` c+u, `0/128` err); `END/unscale` 1-product `p9` at 32 & 33 live wires; `idle.py` 7-XOR `BM_12` tap solution (`slack = 38.67M`); GF(2) deg-2 non-existence of `next`'s `V'` scale decoder.
- **Projected:** Controlled `+p(v)*d` (`~30–34 T`), optimized low-ancilla `Q_0(v)` synthesis (`24–48 T`), `END` recode+restore delta (`+8..+18 T` at Q35/36, `+20..+32 T` at Q34), and Q34 Stages 1–9 total (`~962 T`).
- **Unknown / Unpriced:** Exact optimal XOR-AND synthesis cost of `(Q_0(v), END recode/restore)` in 3 clean wires; whether integrating `next`'s linear correction block (`110 T` target in `architecture/next/REPORT.md`) + another lane's new phase router (`< 101.5 T`) widens the Q35 margin further; full-domain 3.13M check of the 7-XOR `idle.py` tap (tested on `54k` incl. all 34 witnesses).

---

## 5. Next Decisive Test

To clear `58,000` at **`Q = 35`** (combining `Centered BM_12` with `next`'s linear `DIV1+DIV2`), the exact remaining arithmetic budget for `(BM_HEAD_22 + END recode/restore)` is **`< 166.45 T`** at `238.88` phase (`< 169.80 T` at `235.53` phase). Rather than optimizing `PWL8` (`108 T`) + `p(v)*d` (`~32 T`), the sharpest next test is a **hybrid 23→22-wire transition**: run `fusion36`'s existing 23-bit `BM_HEAD` (`t=16..13`) + `t=12` (`~125 T` at Q35, **zero `Q_0(v)` or `p(v)*d`!**), release `reg[22]` (`w21`) immediately after `t=12` so `BM12 + BM_TAIL` runs in our verified **32-wire `Tape(35)` (`294.75 T`)**, and synthesize the joint `END` recode/restore (`w22, w21, q17`) under **`41 T`** (`125 + 41 = 166 T < 166.45 T` — and even more margin once paired with a cheaper final router).

---

## 6. Reproducibility (Isolated in `architecture/rethink_width/`)

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
$PY = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
& $PY -B architecture/rethink_width/probe_live_data.py
& $PY -B architecture/rethink_width/screen_designs.py
& $PY -B architecture/rethink_width/test_centered_bm12.py
& $PY -B architecture/rethink_width/synth_qodd_and_end.py
& $PY -B architecture/rethink_width/build_and_verify_bm12.py
& $PY -B architecture/rethink_width/eval_full_budget.py
```

Artifacts produced in `architecture/rethink_width/`:
- [bm12_verified.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/bm12_verified.json)
- [budget_summary.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/budget_summary.json)
- [build_and_verify_bm12.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/build_and_verify_bm12.py) · [eval_full_budget.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/eval_full_budget.py) · [screen_designs.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/rethink_width/screen_designs.py)
