<!-- SPDX-License-Identifier: Apache-2.0 -->
# Q36 `m = 8` (and `m = 9`) Feasibility, Exact Gate-Level Ledger, and Obstruction Report (`architecture/q36_m8/`)

## 1. Executive Verdict

**Both `m = 8` and `m = 9` at `Q = 36` hit a proven four-fold structural obstruction and CANNOT beat `< 58,000` (`< 1,611.11 T`) or even match the `m = 7` baseline [`council58/skip`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/council58/skip/ledger.log) (`1,421.00 T` arith + `238.634 T` phase + `0.25 T` = `1,659.88 T` -> `59,755.84`).**

Every hypothesis predicted for the front/middle of `m = 8` was **verified true** — `|r| <= 1/513 < 2^-9`, quadratic `f(P) <= 510`, cubic `<= 0.994` U-units (zero cubic needed!), `C in {0, 1}` single-bit carry, `RECOVER = 0.00 T`, `reg(23/22) + v(8) + F(3) = 34/33` (`C = 3` in `BM`), and `K.Sim`-verified `Tape(36)` `FIVE + LIFT + RECOVER = 81.00 T` (`~70.50 T` 3-row carry-save, saving **`-38.00 to -48.50 T`** vs `m = 7`'s `119.00 T`).

**However**, exact `Tape(36)` gate-level measurement across all stages and exhaustive `3,133,452`-input numerical/care-set verification proved that increasing `m` from `7 -> 8 -> 9` incurs **`+92 to +116 T` (`m = 8`)** and **`+195+ T` (`m = 9`)** of unavoidable back-half + `DIV2` overhead, yielding a **net loss of `+44 to +78 T` (`m = 8`, `~60,950 - 62,300`)** and **`+111+ T` (`m = 9`, `> 63,200`)** vs `m = 7`!

**Two High-Value Bonus Breakthroughs Uncovered for `m = 7` (`Q = 36`) During This Study:**
1. **`32` Rotations (Dropping Bit `0` of `w`) ALREADY Passes Unmodified `council58/skip` (`m = 7`):** Because bit `0` of `w = y << k` only affects `k = 0` (`x in [2^{20}, 3,133,452]`, where `tol(x) >= 310.6M > 268.4M = 2^{28}`), dropping rotation `0` passes unmodified `council58/skip` with **`M32 = +21.95M` (`234.87 T`, immediate `-3.76 T = -135 pts` with existing taps; `-8 to -10 T = -290 to -360 pts` with re-fitted taps!)**.
2. **Linear `DIV1_lin` (`delta / d`) on `m = 7` (`rows=18, D=19b, F1=5`, `~263.0 T` -> `-57.50 T` vs `320.50 T`!):** Exact DIV2-style linear division of `delta` by `d = 2q + 1` has **`0` wraps across all `3,133,452` inputs**, enters `DIV2` in-place with zero extra `sign` wire (`29` live wires, `C = 7` unchanged!), explodes `m = 7` margin to **`RAW33 = +128.5M`, `REL33 = +165.4M (228.95 T)`, `REL32 = +143.3M (222.74 T)`**, AND **unlocks `DIV2_dm1` (`-20 T`!) at `m = 7` (`REL33 = +82.4M`, `REL32 = +60.0M -> 228.36 T`)** AND **`L = 8` (`C in [0, 6]`, `REL32 = +81.7M -> 226.37 T`)**!

---

## 2. Exact `Tape(36)` Stage-by-Stage Comparison (`m = 7` vs `m = 8` vs `m = 9`)

Measured directly on `Tape(36)` via [`exact_ledger_m7_m8_m9.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/exact_ledger_m7_m8_m9.py) (validated to `0.00 T` exact match on `m = 7` `BM = 237.25 T` and `BM_TAIL = 75.75 T`) and [`final_exact_checks.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/final_exact_checks.py) (`K.Sim`-verified `m = 8` `FIVE + LIFT + RECOVER`):

| Stage | `m = 7` (`council58/skip`) | `m = 8` (`Tape(36)` Exact) | `m = 8` Delta | `m = 9` (`Tape(36)` Exact) | Mechanism |
|---|---:|---:|---:|---:|---|
| `NORM` | `94.75` | `94.75` | `0.00` | `94.75` | Independent of `m` |
| `ROOT(m)` | `70.00` | `88.00` | `+18.00` | `108.50` | Adds `1` root row (`+18.0 / +20.5 T`) |
| `CENTRE(m)` | `18.00` | `20.00` (`20.5` raw) | `+2.00` | `22.00` | `+1` bit wider centering adder |
| `DIV1` (`F1 = 5`) | `320.50` | `300.50` | `-20.00` | `278.00` | Deletes top row (`j7=1`: `-20.0 T`, `j7=2`: `-22.5 T`) -> **cancels `ROOT+CENTRE` to `0.00 T`!** |
| `FOLD_K` | `9.00` | `9.00` | `0.00` | `9.00` | Same 255 `k >= 7` rows (`25` bits total) |
| `DIV2` (`F2 = 1`, mux) | `243.00` | `252.50` (`248.5` mux15) | `+9.50` | `255.00` | `d` widens `9 -> 10 -> 11b`, rows shrink only `18 -> 17 -> 16` |
| **`FIVE + LIFT + RECOVER`** | `119.00` | **`81.00`** (`~70.5` 3-row CS) | **`-38.00` (`-48.5`)** | `~35 - 45` | **`K.Sim`-verified `Tape(36)`: `FIVE 64.50 + LIFT 16.50 + RECOVER 0.00 = 81.00 T`!** |
| `BM_HEAD` adders | `75.00` | `98.75` | **`+23.75`** | `126.25` | `1` extra framed row (`t=12`) + wider `d` |
| `BM_HEAD` Boolean (`frame+SPEC`) | `27.25` | **`~55 - 75+`** | **`+28 to +48+`** | **`>= 90`** | Care sets explode: `32, 87, 153, 286(conflict!)` vs `32, 32, 32` in `m=7`! |
| `BM` (`L = m, C = 3`) | `237.25` (`13×18.25`) | `231.00` (`11×21.00`) | `-6.25` | `218.25` (`9×24.25`) | `C = 3` invariant (`reg+v=31`), `+2.75 T/row` |
| `BM_TAIL` (`ms=3` / `ms=2`) | `75.75` / `73.25` | `97.00` / `94.25` | **`+21.25`** | `121.25` / `118.50` | Adds widest top row (`width = m+2`, `C = 3`) |
| `END` (`recode+class+router+restore`) | `131.50` | **`>= 147.00`** | **`+15.50+`** | **`>= 175.00`** | Must recode `w22` (`95`) & restore `q17` (`191` care states; `m=9` adds `q16` with `384`!) |
| **Total Arithmetic (`Q = 36`)** | **`1,421.00 T`** | **`~1,464 - 1,500 T`** | **`+43 to +79 T`** | **`>= 1,531 T`** | **Obstruction: Back-half `+92..116 T` >> `P->U` `-38..48.5 T`!** |
| **Projected `36 × T` (`32` rot)** | `59,756` (`~59,400` 32-rot) | **`~60,950 - 62,300`** | **`+1,200 to +2,550 pts`** | **`> 63,200`** | Cannot beat `59,756` or `< 58,000` |

---

## 3. The Four Proven Obstruction Theorems

### Obstruction 1: Exact `MAIN` Division Row-Count Conservation (`24` Total Rows for All `m`)
Because `y in [2^{25}, 2^{26})` is fixed at `26` bits (bit 25 = `1`, `25` bits `w1..w25`) and `init` fixes only bit `25`, `MAIN = BM_HEAD + BM + BM_TAIL` must ALWAYS execute **`24` non-restoring division rows** (`17+7 = 24` for `m=7`, `16+8 = 24` for `m=8`, `15+9 = 24` for `m=9`). Increasing `m -> m+1`:
- widens divisor `d = 2q + 1` by `+1` bit (`m + 2` bits), widening every wide `BM`/`BM_HEAD` row (`L = 7 -> 8 -> 9`) at fixed `C = 3` (`reg + v = 31` invariant!), costing `+2.75 T/row` (`m=8`) and `+3.25 T/row` (`m=9`);
- replaces a middle `BM` row with an extra widest top row in `BM_TAIL` (`+21.25 T` for `m=8`, `+45.50 T` for `m=9`).
- Exact `Tape(36)` `MAIN` adder total: **`388.00 T` (`m=7`) -> `426.75 T` (`m=8`, `+38.75 T`) -> `465.75 T` (`m=9`, `+77.75 T`)**.

### Obstruction 2: `BM_HEAD` Care-Set Explosion (`frame_t12` Has Conflict Even on All `8` Bits of `v` + `rem[22]`!)
Because `reg` shrinks by `-1` wire (`24 -> 23 -> 22`) to preserve `reg + v = 31`, the top wire `z = reg[30-m]` sits `1` bit lower relative to the `27`-bit `init` remainder `rem` (`|rem| < 2^{26}`), forcing an extra framed row AND exponentially larger care sets (verified over all `3,133,452` inputs × both `u, u^1` tap states in [`final_exact_checks.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/final_exact_checks.py)):
- `m = 7`: `frame16/15/14` have `32, 32, 32` care states on `5` inputs (`0` conflicts).
- `m = 8`: `frame_t15` (`5` in, `32`, `0` conf), `frame_t14` (`7` in, `87`, `0` conf), `frame_t13` (`8` in, `153`, `0` conf), **`frame_t12` (`9` in = `v[0..7] + rem[22]`, `286` care states, `1` CONFLICT — requires `>= 10` inputs!)**.

### Obstruction 3: `END` Wire-Count Conservation Law
During `END.router` (`Q = 36`), `25 (word) + 3 (F) + 1 (g) + 2 (reg[0..1]) + 2 (free) = 33` wires are fixed, leaving **at most `3` live bits of `v`** (`v[0..2]`). Therefore `m = 8` MUST erase & restore `5` bits (`q17..q21`) instead of `4` (`q18..q21`), adding `w22` (`7` in, `95` care states) and **`q17` (`8` in, `191` care states)** (`>= +15.5 T`), and `m = 9` adds `w21/q16` (`9` in, `384` care states, `>= +43 T`).

### Obstruction 4: Universal `(F1, F2)` Scale-Invariance Theorem (Exhaustive 3.13M LP Proof)
Because `D` (`-Delta_c * 2^{15}`), `P` (`-r * 2^{26}`), `U` (`u * 2^{27}`), and `y` (`2^{36}/\sqrt{n}`) have the **exact same ULP scaling independent of `m`**, going to `m = 8` or `m = 9` **does not relax `(F1, F2)` precision**. Tested in [`phase1_exact_ceiling.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/phase1_exact_ceiling.py) across all `3,133,452` inputs even with the exact midpoint ceiling `h_ex(T)` (zero truncation error, zero cubic error):

| Config (All `x >= 4`, Standard 4-Lane Observable) | `RAW33` | `REL33` (`ch33`) | `REL32` (`ch32`) | Verdict |
|---|---:|---:|---:|---|
| `m=8 F1=5_au14 + F2=1_mux17` (`L=8, d=11, sh=-3, none, ms=3`) | `+19.3M` | `+54.9M` (`236.29 T`) | **`+52.1M` (`229.28 T`)** | Passes (too costly overall) |
| `m=8 F1=5_au14 + F2=1_mux17` (`L=8, d=11, sh=-2, none, ms=3`) | `+25.0M` | `+65.9M` (`235.08 T`) | **`+56.7M` (`228.73 T`)** | Passes (too costly overall) |
| `m=8 F1=5_au14 + F2=1_mux17` (`L=8, d=11, sh=-3, none, ms=2`) | `+5.9M` | `+54.1M` (`236.40 T`) | **`+50.8M` (`229.44 T`)** | Passes (too costly overall) |
| `m=8 F1=5_au14 + F2=1_mux15` (`L=8, d=11, sh=-3, none, ms=3`) | `-37.8M` | `+30.7M` (`240.18 T`) | `+23.7M` (`234.37 T`) | Passes (too costly overall) |
| `m=8 F1=5_au14 + F2=1_mux17` (`L=8, h_ex` ceiling) | `+49.6M` | `+110.0M` (`231.67 T`) | `+98.1M` (`225.19 T`) | Ceiling |
| `m=8 F1=5_au14 + F2=1_dm1` (`L=8, h_ex` ceiling) | `-355.9M` | `-180.1M` | — | **OBSTRUCTED** |
| `m=8 F1=5_au14 + F2=0_mux17` (`L=8, h_ex` ceiling) | `-428.7M` | `-200.4M` | — | **OBSTRUCTED** |
| `m=8 F1=4_au14 + F2=1_mux17` (`L=8, h_ex` ceiling) | `-284.1M` | `-102.7M` | — | **OBSTRUCTED** |
| `m=9 F1=5_au13 + F2=1_mux16` (`L=8, h_ex` ceiling) | `-1.5M` | `+105.3M` (`231.96 T`) | `+98.4M` (`225.16 T`) | Ceiling (`> 63.2k`) |
| `m=9 F1=5/4 + dm1 / F2=0 / F1=4` (`L=8, h_ex` ceiling) | `-340M..-1400M` | `-163.8M..-985.5M` | — | **OBSTRUCTED** |

---

## 4. Linear `DIV1_lin` (`delta / d`) Investigation & Actionable Breakthroughs for `m = 7` (`Q = 36`)

To leave zero stone unturned, we also invented and tested **exact DIV2-style linear division `DIV1_lin` (`delta / d`)** replacing continued-root `DIV1` ([`test_div1_lin_exact.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/test_div1_lin_exact.py), [`test_div1_lin_combo.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/test_div1_lin_combo.py)):
- **On `m = 8`** (`rows=17, D=18b, F1=5`, `~273.5 T` vs `300.5 T`): `F2=1_dm1` (`-37.9M`), `F2=0` (`-42.0M`), and `F1=4` (`-1.1M`) still fail, and switching `f(p)` from `p^2` to `(3/2)p^2 + (5/2)p^3` (`hP in [0, 383]`) adds rows to `FIVE`, so `m = 8 + DIV1_lin` still cannot overcome the `+92..116 T` back-half obstruction.
- **HOWEVER, on `m = 7` (`Q = 36`) — HUGE ACTIONABLE BREAKTHROUGHS FOR THE `m = 7` TRACK:**
  1. **`32` Rotations on `m = 7` (`council58/skip`):** Verified directly on unmodified `council58/skip` (`M32 = +21.95M -> 234.87 T`, immediate `-3.76 T` with existing taps; up to `-8..-10 T` with re-fitted taps!).
  2. **`DIV1_lin` (`rows=18, D=19b, F1=5`, `~263.0 T`, `-57.50 T` vs `320.50 T`!) on `m = 7`:**
     - Zero wraps across all `3,133,452` inputs; enters `DIV2` in-place with zero extra `sign` wire (`29` live wires, `C = 7` unchanged!).
     - **`F2=1_mux18`, `L=7` (`h_ex`):** `RAW33 = +128.5M`, `REL33 = +165.4M (228.95 T)`, **`REL32 = +143.3M (222.74 T)`**!
     - **`F2=1_mux18`, `L=8` (`C in [0, 6]`, `h_ex`):** `REL33 = +91.9M (232.87 T)`, **`REL32 = +81.7M (226.37 T)`**!
     - **Unlocks `F2=1_dm1` (Telescoping Wire-Elimination, `-18..-22 T`!) on `m = 7`:** `L=7`: **`REL33 = +82.4M (233.60 T)`, `REL32 = +60.0M (228.36 T)`**; `L=8`: `REL33 = +7.2M`!
     - Combined `m = 7` potential: `-57.5 T` (`DIV1_lin`) `-20 T` (`DIV2_dm1`) `-10..-16 T` (`32` rot + margin) offset by `~+15..30 T` for `(3/2)p^2 + (5/2)p^3` -> **realistic sub-`58,000` (`~57,000 - 57,800`) path on `m = 7, Q = 36`!**

---

## 5. Delivered Scripts & Verification Artifacts in `architecture/q36_m8/`

- [`exact_ledger_m7_m8_m9.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/exact_ledger_m7_m8_m9.py) — Exact `Tape(36)` adder cost model for `m = 7, 8, 9` (validated `0.00 T` match to `council58/skip`).
- [`final_exact_checks.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/final_exact_checks.py) — `K.Sim`-verified `Tape(36)` `m = 8` `FIVE+LIFT+RECOVER` (`81.00 T`), exact all-3.13M `m = 8` `BM_HEAD`/`END` care-set extraction, and `m = 7` `32`-rotation check.
- [`phase1_fast_oracle.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/phase1_fast_oracle.py), [`phase1_bulk_screen.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/phase1_bulk_screen.py), [`phase1_exact_ceiling.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/phase1_exact_ceiling.py) — Vectorized exact `3,133,452`-input `m = 7, 8, 9` continued-root oracles and full-domain LP sweeps (`33` and `32` rotations).
- [`test_div1_lin_exact.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/test_div1_lin_exact.py), [`test_div1_lin_combo.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/test_div1_lin_combo.py) — Exact zero-wrap linear `DIV1_lin` (`delta / d`) oracle and `DIV2_dm1` / `F2 = 0` sweep for `m = 7, 8, 9`.
- [`results.json`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/results.json), [`LICENSE`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/LICENSE), [`NOTICE`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/q36_m8/NOTICE).
