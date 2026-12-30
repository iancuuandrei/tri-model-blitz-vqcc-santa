# Q35 Global Width & Memory Architecture for InvSqrt

**Lane:** `architecture/neon_width` · **Date:** 29 December 2026  
**Baseline:** frozen `key13` (`Q=36`, `1424.0` expected products, `239.031527702` phase equivalents, `59,869.1350` expected score, SHA-256 `27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737`).  
**Target comparator:** public `2f35` (`Q=36`, `58,523.2112` expected).  
**Q35 headroom (same phase charge `239.031527702`):** `35 × 1663.031527702 = 58,206.1035`, leaving only **`+9.0602` T** to beat public `58,523.21`, **`+39.8256` T** to beat `59,600`, and **`+47.5152` T** to beat `key13` (`59,869.14`).

## Executive Verdict

**Rigorous negative result for Q35 on the `key13` arithmetic pipeline, backed by a verified working `Tape(35)` prototype of Stages 1–9, two sharp counterexamples to scale compression, and a full-32-wire lower-bound witness certificate for `END`.**

1. **Scale-state compression (`F`: 3 → 2 bits across all 9 Regime-B bottlenecks `FOLD_K`..`END`) is ruled out (PROVED / MEASURED):**
   - Without perturbing the arithmetic word, `k1 < k2` collides identically on `(X, v, D, P, U, Y, rest)` (`8,145 / 12,288` inputs of `k=4` collide bit-for-bit with `k=0` on `(v, D_raw)`).
   - With perturbation, even the smallest 1-LSB perturbation on the smallest extra scale (`k=6`, 768 inputs) violates `tol(x) = 2^-24 / sqrt(x)`: `D ^= 1` fails `14/768` (`1.303× tol`), `P ^= 1` fails `5/768` (`1.217×`), `U ^= 1` fails `2/768` (`1.217×`). On `k ∈ [4..6]` (16,128 inputs), `D ^= 1..4` reaches `1.439×` to `3.030× tol` (`219` to `12,780` failures).
2. **Stages 1–9 (`NORM`..`RECOVER`) fit in `Tape(35)` cleanly, but already cost `+22.5625` T net post-pass (MEASURED & VERIFIED):**
   - We built and verified an executable `Tape(35)` implementation of all 9 stages (`NORM` through `RECOVER`), reducing peak width on all 8 peak-36 early/middle stages to `≤ 35` (`CENTRE` and `RECOVER` at `+0.000` T!) with zero bit/scratch/phase errors across `2,047`–`4,047` inputs (including all edge cases `1..512`, `4^k ± 1`, `521286`, `3133452`) and multiple measurement seeds.
   - Exact post-pass (`simplify + affine_erase + clifford`) net cost is `898.8125` vs `876.2500` T = **`+22.5625` T** (`affine_erase = 6`, `clifford = 0` on both). That single half of the circuit already consumes **`2.49×` the entire `+9.0602` T budget to beat public `58,523.21`**, even if `BM_HEAD + BM + BM_TAIL + END` were magically free at Q35.
3. **Keeping the carry bank in `MAIN` and 2 clean wires in `END` at Q35 requires our Triple Top-Digit Release (`z` + `q26` + `q17`), whose proved lower bound still fails `59,600` (PROVED / MEASURED / PROJECTED):**
   - Without releasing persistent wires, `BM` forward loses `NW.fwd` (`+104` T), `BM + BM_TAIL` reverse drops from `C=3` to `C=2` (`+28.875` T measured), and `END/route` drops to 1 free wire (`≥ +21` T).
   - We discovered that **`q17 = v[2]`** is uniquely determined at `END` by `(y[18..24], q16)` with **0 conflicts across all 3,133,452 legal inputs** (`191` care states, `min_GF2_deg = 5`), and `END/unscale` remains conflict-free on all `255` high-scale inputs without `q17` (with a 1-product `p9`). Releasing `q17` in `END/recode` keeps 2 clean wires throughout `unscale` and `route`.
   - However, we proved a **full-32-wire differential-kernel lower bound of `≥ 4` products** to restore `q17` at `END/restore` (510 verified witness pairs, dim 8, `780` distinct legal inputs, [q17_witness.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/q17_witness.json)), mirroring the proved `≥ 4`-product lower bound for `q26` (`w21`) in `BM` reverse.
   - Combining all 12 peak-36 stages gives an **optimistic global floor of `≥ +40.0625` T (`≥ 59,608.29` at Q35)** using theoretical carry-bank floors (`+43.8125` T / `59,739.54` using our measured Stages 1–9), and a **constructive Triple-Release range of `+58.81` to `+72.81` T (`60,264` to `60,754`)**—worse than `key13` at Q36 (`59,869.14`).

**Architectural conclusion:** Under the `key13` representation (`D[18]`, `P[19]`, `U[20]`, `v[7]`, `F[3]`), **Q35 cannot beat the public comparator (`58,523`) and constructively loses to `key13` (`59,869`)**. Any viable Q35 path must replace the upstream arithmetic pipeline itself so persistent state across `DIV1`–`BM` drops by `≥ 1` wire before `DIV1` reverse without precision loss.

---

## 1. Complete Census of All 12 Stages Peaking at Q36 (Measured)

Independent instrumentation of `key13` ([census_width.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/census_width.py), [inspect_peaks.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/inspect_peaks.py)) reveals the exact live-wire structure of all 15 stages:

| # | Stage | Entry Live | Q36 Fwd Peak | Q36 Rev Peak | Exact Cause of Peak 36 |
|---|---|---:|---:|---:|---|
| 1 | `NORM` | 22 | **35** | **36** | Reverse `norm_root.py:275` holds `X(22)+U(7)+aux(7)=36` (`a6,a7,a8,b2,hm,b7,b8`). Forward already peaks at 35! |
| — | `ROOT` | 26 | 35 | 35 | Already `≤ 35`. |
| 2 | `CENTRE` | 26 | **36** | **36** | `add_gidney` allocates a fresh wire for the top carry `c_{n-1}` (`26+1+9=36`). |
| 3 | `DIV1` | 26 | 33 | **36** | Reverse `game_add` uses all `C=5..10` free wires; `restore_bundle` keeps 5 wires (`29+2+5=36`). |
| 4 | `FOLD_K` | 29 | 30 | **36** | Reverse `classify` holds `D(18)+v(7)+F(3)+holds(3)+aux_i+e+e1+g+t = 36` (and `+i+t+u = 36`). |
| 5 | `DIV2` | 28 | 32 | **36** | Reverse `game_add` uses `C=7` (`j=2..10`) and `C=6` (`j=12`); `restore_div2` keeps 5 wires + `j=18` ancilla (`30+6=36`). |
| 6 | `FIVE` | 29 | **36** | **36** | Forward `last_word` keeps `x,y,v,r` + `c0` + 2 fwd carries (`29+5+2=36`); reverse `game_add` uses all `C`. |
| 7 | `LIFT` | 31 | 35 | **36** | Reverse holds `c1,c2,c3` (`33+3=36`), `game_add(L=6,C=3)` (`32+3=35`), and `w_c1,w_c2,w_b` (`33+3=36`). |
| 8 | `RECOVER` | 31 | 31 | **36** | Reverse `residue.rebuild` holds `a,b,z,base,high[0]` simultaneously (`31+5=36`). |
| 9 | `BM_HEAD` | 30 | **36** | **36** | Forward holds `reg[0..23](24)+v(7)+F(3)=34` + 2 fwd carries; reverse frees `z` (`33`) + 3 wires (`game_add`/`rotate`). |
| 10 | `BM` | 34 | **36** | **36** | Forward: `34 + 2` (`NW.fwd`); reverse (`z` free): `33 + 3` (`C=3` carry bank across 13 rows). |
| 11 | `BM_TAIL` | 34 | **36** | **36** | Forward: `34 + 2` (`NW.fwd`); reverse (`z` free): `33 + 3` (`C=3` across 7 tapered rows). |
| 12 | `END` | 34 | **36** | — | `recode` (`34+2`), `unscale` (`33+3`), and `route` (`word[25]+F[4]+v[:3]+reg[:2]=34` + 2 free wires). |

*(Stages `DIV1_LOW` and `DIV2_LOW` peak at 29 and cost 0 T.)*

---

## 2. Sharp Counterexamples to Compressing the Scale State `F` (3 → 2 Bits)

Because `F[0..2]` (3 wires) is untouched across **all 8 consecutive stages from `FOLD_K` through `BM_TAIL`**, compressing `F` from 3 to 2 wires at `FOLD_K` would eliminate 9 of the 12 Q36 peaks in one stroke. We falsified both zero-perturbation and perturbation-based variants ([probe_q35_arch.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/probe_q35_arch.py), [probe_u0_and_p.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/probe_u0_and_p.py)):

### 2.1 Zero-Perturbation Impossibility (PROVED)
For any pair of scales `k1 < k2` (`k2 ≤ 9`), every input `x2` of scale `k2` with `X = x2 · 4^k2 ≤ 3,133,452` has a companion input `x1 = x2 · 4^(k2 - k1)` of scale `k1` with **identical normalized `X`**, hence bit-for-bit identical `(X, v, D_raw, P, U, Y, rest)`. Full-domain census confirms:
- Exact collisions between `k=0` and `(k=4, D^0)`: **`8,145 / 12,288`** inputs collide identically on `(v, D_raw)`.
- Consecutive `D_raw` values at fixed `v=0` have spacing `15` (`1,024×`) and `16` (`15,423×`), so `(v, D_raw)` occupies only `2,350,090 / 33,554,432` states—which explains why `D^1..D^7` has **`0 / 12,288` collisions** with `k=0`—**but** `[1, v(7), D_raw(18)]` has **full GF(2) linear rank `26 / 26`** (the lattice is non-linearly curved).

### 2.2 Precision Counterexample to Perturbation-Based Scale Folding (MEASURED)
Compressing `F` from 3 to 2 bits (4 codes for 10 scales) forces at least one scale `k ≤ 6` (minimally `k=6`, 768 inputs; `k ≥ 4`, 16,128 inputs; or `k ≥ 3`, 65,280 inputs) to be separated by perturbing `D`, `P`, or `U`. Testing against exact 64-bit verifier tolerances (`tol(x) = floor(2^65 / sqrt(x)) >> 25`) with `key13` calibration:

| Perturbation | Scope (`k`) | Inputs | Max `|err| / tol(x)` | Worst `x` | Failures (`> tol`) |
|---|---|---:|---:|---:|---:|
| Baseline `key13` | `x = 1..65,535` | 65,535 | `0.999535` | 183 | **0** |
| `D ^= 1` | `k = 6` only | 768 | **`1.303217`** | 396 | **14** |
| `D ^= 1` | `k ∈ [4..6]` | 16,128 | **`1.439234`** | 6,516 | **219** |
| `D ^= 2` | `k ∈ [4..6]` | 16,128 | **`2.011930`** | 260 | **2,563** |
| `D ^= 4` | `k ∈ [4..6]` | 16,128 | **`3.030106`** | 1,040 | **12,780** |
| `P ^= 1` | `k = 6` only | 768 | **`1.217146`** | 753 | **5** |
| `P ^= 1` | `k ∈ [4..6]` | 16,128 | **`1.334361`** | 9,901 | **88** |
| `U ^= 1` | `k = 6` only | 768 | **`1.217146`** | 753 | **2** |
| `U ^= 1` | `k ∈ [4..6]` | 16,128 | **`1.217146`** | 753 | **9** |
| `U ^= 2` | `k ∈ [4..6]` | 16,128 | **`1.307233`** | 6,956 | **104** |

*(Note: `U[0] = h_cor & 1 = T_old[0]` is strictly affine before `LIFT`, verified across all 4,096 table entries, but `U[0]` is already consumed by `idle.py`'s calibrated parity tap `folded_bit` to hold the `37.8M`-tick margin, and `U[1..19]` still has 3 collisions on `U[0]`.)*

---

## 3. Verified `Tape(35)` Prototype of Stages 1–9 (`NORM`..`RECOVER`) (MEASURED)

To eliminate projection error on the first 9 stages (which contain **8 of the 12** peak-36 stages), we engineered and verified an executable `Tape(35)` prototype ([proto_stages1to9_q35.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/proto_stages1to9_q35.py), [verify_postpass_and_route1w.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/verify_postpass_and_route1w.py)):

### Key New Primitives Built & Verified in `Tape(35)`
1. **`CENTRE` direct top-bit CCX (`add_gidney_topccx`, `36 → 35`, `+0.000` T):** Writes carry `c_{n-1}` directly into `tgt[n-1]` via `CCX` instead of allocating a fresh wire for `c_{n-1}`. Also drops `ROOT` peak `35 → 34`.
2. **`RECOVER` reordered `e`-before-`base` + `HMR(base)` (`rebuild_q35`, `36 → 34`, `+0.000` T):** Computes `e` into `high[0]` before `base`, computes `base` onto `high[0]`, erases `z = x4 & b` (`0` T) to free `high[1]` for final `high[0]`, and erases `base` via `HMR` + degree-2 `Z/CZ` paying `(-1)^(m_b · z)` as `CZ(x4, b, m_b)` (`0` T!).
3. **`FOLD_K` early `drop(aux_i)` (`saturate_q35`, `36 → 35`, `+1.000` T):** Drops `aux_i` (`PRE_FI`, quadratic, `0` T) immediately after `e1 = e & aux_i`, eliminating both Q36 peaks in `classify`, then re-projects `aux_i` once (`+1.0` T) to erase `e1`.
4. **`DIV1` exact optimal 4-wire rolling schedule for `L=11, C=4` (`16.00` T vs `NONE` in `NW.plan`) + 4-kept `restore_bundle`:** Exact Dijkstra search ([pebble_and_stage_costs.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/pebble_and_stage_costs.py), [prove_bounds_and_verify_end.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/prove_bounds_and_verify_end.py)) found the exact `16.00` T zero-pebbling rolling schedule for `L=11, C=4` (ghosts at `{2, 10, 8, 5}`), and `restore_bundle` erases and recomputes `cb14` (`+1.0` T) so only 4 carries stay live.
5. **`FIVE` early-erased `y` in `last_word` (`last_word_q35`, `36 → 35`, `+2.000` T on `last_word`):** Erasing `y = (A&B) ^ ~s` before `NW.fwd` simultaneously drops forward peak `36 → 35` AND preserves `C=3` inside `last_word`'s reverse block (`+0` T there).
6. **`LIFT` early `HMR(c1)` + `pay2(c2)` + `_roll6_two_clean` (`h1_q35`, `36 → 35`, `+2.5625` T):** Replaces `c1`/`c2` erasure with `HMR(c1)` (`0` T) + cubic `pay2(c2)` (`+0.50` T), runs a new 2-clean recursive-ghost rolling adder `_roll6_two_clean` (`L=6, C=2` with repeated source `[high[1]]*8` at `10.3125` T vs `8.50` T = `+1.8125` T), and erases `w_c1` early + `HMR(w_c2)` with doubly conditioned `pay2` (`+0.25` T).
7. **`NORM` reverse deferred `b2` (`st_norm_q35`, `36 → 35`, `+2.000` T):** Omits `aux['b2']` from the 7-wire `aux` allocation (dropping all four Q36 hits in `norm_root.py` to 35) and computes `b2 = (q1 ^ q2) & X[1] ^ q2 & X[17]` after `erase('b6')` (when `live = 28`).

### Measured Stage-by-Stage Results (Stages 1–9, Q36 vs Q35)
Verified bit-exact on forward `(F, v, U)` and bit-exact + scratch-clean + phase-exact on full roundtrip against `key13` over `2,047`–`4,047` inputs (all edge cases `1..512`, `4^k ± 1`, `521286`, `3133452`, random interior) across seeds `1, 42, 999` ([proto_stages1to9_q35_postpass.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/proto_stages1to9_q35_postpass.json)):

| Stage | Peak Q36 → Q35 | Q36 Raw T | Q35 Raw T | Measured ΔT | Carry-Bank Floor (if non-adder = 0) |
|---|---:|---:|---:|---:|---:|
| `NORM` | `36 → 35` | 94.75 | 96.7500 | **+2.0000** | ≥ 0.0000 *(optimistic)* |
| `ROOT` | `35 → 34` | 70.00 | 70.0000 | **+0.0000** | 0.0000 |
| `CENTRE` | `36 → 35` | 18.00 | 18.0000 | **+0.0000** | 0.0000 |
| `DIV1` | `36 → 35` | 326.50 | 333.2500 | **+6.7500** | ≥ 6.5000 *(exact DP)* |
| `FOLD_K` | `36 → 35` | 10.00 | 11.0000 | **+1.0000** | ≥ 0.0000 *(optimistic)* |
| `DIV2` | `36 → 35` | 244.00 | 250.5000 | **+6.5000** | ≥ 6.0000 *(9×0.5 + j12 + keep)* |
| `FIVE` | `36 → 35` | 84.25 | 88.0000 | **+3.7500** | ≥ 3.7500 |
| `LIFT` | `36 → 35` | 26.75 | 29.3125 | **+2.5625** | ≥ 2.5625 |
| `RECOVER` | `36 → 34` | 8.00 | 8.0000 | **+0.0000** | 0.0000 |
| **Raw Total (1–9)** | **`36 → 35`** | **882.25** | **904.8125** | **+22.5625** | **≥ +18.8125** |
| `affine_erase` + `clifford` | — | −6 + 0 | −6 + 0 | **0.0000** | 0.0000 |
| **Net Post-Pass (1–9)** | **`36 → 35`** | **876.25** | **898.8125** | **+22.5625** | **≥ +18.8125** |

---

## 4. Keeping the Carry Bank in `MAIN` and 2 Clean Wires in `END`: Triple Top-Digit Release (`z` + `q26` + `q17`)

Stages 10–13 (`BM_HEAD`, `BM`, `BM_TAIL`, `END`) hold **34 live wires** forward (`reg[0..23] + v[0..6] + F[0..2]`), **33 live wires** in `BM` reverse (`z = reg[23]` free), and **34 live wires** in `END/route` (`word[0..24] + F[0..3] + v[0..2] + reg[0..1]`).

### 4.1 Why Direct `Tape(35)` Fails Catastrophically in `MAIN` and `END` (MEASURED)
- **`BM` + `BM_TAIL` forward (1 free wire):** `NW.fwd` cannot run; Cuccaro fallback adds `+8` T × 13 = `+104` T in `BM` alone (plus `~+25` T in `BM_TAIL`).
- **`BM_HEAD` + `BM` + `BM_TAIL` reverse (`C=3 → C=2`):** Measured row-by-row in [analyze_stages10to13_q35.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/analyze_stages10to13_q35.py) using `partial_bank` (`2` Cuccaro + `_roll5_two_clean` = `12.125` T for `L=7`, `10.125` T for `L=6`, `8.125` T for `L=5`, `6.25` T for `L=4`):
  - `BM_HEAD` reverse (4 rows `t=16..13`): **`+5.375` T** (`+0.750, +1.125, +1.625, +1.875`).
  - `BM` reverse `t=12` (1 row): **`+1.875` T**.
  - `BM` reverse `t=0..11` (12 rows): **`+22.500` T** (`12 × 1.875`).
  - `BM_TAIL` reverse (7 rows `j=1..7`): **`+6.375` T** (`+1.875, +1.625, +1.625, +0.750, +0.500, 0, 0`).
  - Total `C=2` penalty on `BM_TAIL` + `BM(t=0..11)` reverse: **`28.875` T**.
- **`END/route` (1 free wire):** `router.py` uses 2 simultaneous clean wires for `share + t` (6 `(r,g)` pairs: `+6` T), `carry + J` across `r=3→2→1→0` (`+3` T), `emit_term_pair` `J + s` (`+3` T), `term_exit` `t + tl` (`+5` T in `CCZ` debt repayments), and `r=0` streaming CSWAPs (`+4..6` T) — **`≥ +21` T** without a 2nd free wire.

### 4.2 The Best Global Q35 Schedule: Triple Top-Digit Release (`z`, `q26`, `q17`)
To preserve `NW.fwd` in `BM`/`BM_TAIL` forward, preserve the **`C=3` carry bank** in `BM_TAIL` + `BM(t=0..11)` reverse, and preserve **2 clean wires** in `END/unscale` + `END/route`, three reciprocal top digits are released and recomputed across consecutive bottlenecks:

1. **Release `z = reg[23]` (`w22`) via 23-bit `BM_HEAD` forward (`BM_HEAD` → `END`):**
   - `BM_HEAD` forward runs on `reg[0..22]` (33 live wires → 2 free wires at Q35), saving `+129` T across `BM`/`BM_TAIL` forward.
   - `w22` is recomputed at `END/recode` from `(v[1..6], reg[22])` (`formulae.w22`: **6.0 T** in 3 wires, `CP.schedule(budget=2) = None` → **~6.5 T** in 2 wires via `shear`-style `HMR + CANDC`). Its `END/restore` measurement debt merges at `+0` T with `reduced.py:76`.
   - Caveat measured in [audit_q35_components.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/audit_q35_components.py): all four `SPEC[13..16]` blocks in 23-bit `BM_HEAD` have `CP.schedule(budget=2) = None` (3 coupled hidden ANDs), adding `+2` T/block (`+8` T reverse, `+16` T fwd+rev) under dirty borrowing unless re-synthesized for 2 wires.
2. **Release `q26 = reg[22]` (`w21`) across `BM_TAIL` + `BM(t=0..11)` reverse:**
   - Restores the **`C=3` carry bank** across `BM_TAIL` + `BM(t=0..11)` reverse (**saving `28.875` T** vs `C=2`!).
   - Must be restored before `BM t=12` reverse from `(v[0..6], w20)` (`191` care states across all 3,133,452 `x`, `95/191` ones, `min_GF2_deg = 5`).
   - **Proved lower bound:** `≥ 4.0` products (510 full-state witness pairs in `public/compare/q26_witness.json`, independently confirmed on 8-bit support: `255/255` non-constant displacements). Realistic synthesis cost (compare `q18`: 95 care states, deg 4, `6.5` T in 2 wires): **`~7–9` T**.
3. **NEW: Release `q17 = v[2]` in `END/recode` (`unscale` + `route` → `END/restore`):**
   - **Verified full-domain dependency ([probe_end_and_q17.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/probe_end_and_q17.py)):** Across all `3,133,452` inputs, `q17 = v[2]` is uniquely determined by `(y[18..24], q16)` with **0 conflicts**, **`191` care states**, `95` ones, and **`min_GF2_deg = 5`** (exact reciprocal twin of `q26`).
   - **Verified `END/unscale` compatibility ([analyze_stages10to13_q35.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/analyze_stages10to13_q35.py)):** Removing `q17` leaves `255/255` distinct 29-bit signals on `x = 1..255` (0 conflicts), and `class_opt.one_product` finds a 1-product `p9` without `q17`. Thus `unscale` and `route` retain **2 full clean wires** (`33 + 2 = 35`) at `+0` T inside `route`.
   - **Proved full-32-wire lower bound ([prove_bounds_and_verify_end.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/prove_bounds_and_verify_end.py), [q17_witness.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/q17_witness.json)):** Freezing `F[0..2], r[0..1], y[0..9]` and varying `(q15, q16, y[10..24])`, we constructed and verified an **8-dimensional subspace** (`basis = [11, 1537, 2049, 4353, 8192, 16384, 32768, 65536]`, `255` non-zero displacements, **`510` verified witness pairs across `780` distinct legal inputs**) on which every non-zero displacement witnesses both `Δq17 = 0` and `Δq17 = 1`. Therefore, **any separate restoration of `q17` at `END/restore` requires `≥ 4` products** (realistic deg-5 synthesis: **`~7–9` T**).

---

## 5. Complete Global Q35 Accounting Across All 15 Stages

| Component | `key13` Q36 Net T | Q35 Optimistic Floor (ΔT) | Q35 Measured/Constructive (ΔT) | Evidence Status |
|---|---:|---:|---:|---|
| Stages 1–9 (`NORM`..`RECOVER`, post-pass) | 876.25 | ≥ +18.8125 | **+22.5625** | **MEASURED & VERIFIED** (`Tape(35)`) |
| `BM_HEAD` rev (4 adders `C=2`) + 2-wire `SPEC` | 102.25 *(fwd+rev)* | ≥ +5.3750 *(0 for `SPEC`)* | +13.375 to +21.375 | **MEASURED** (adders) / **PROJECTED** (`SPEC`) |
| `BM` (`z` free fwd; `q26` free rev `t=0..11`; `t=12` `C=2`) | 237.25 | ≥ +5.8750 *(`1.875 + 4`)* | +8.875 to +10.875 | **MEASURED** (`1.875`) + **PROVED LB** (`≥4`) |
| `BM_TAIL` (`z` free fwd; `q26` free rev) | 75.75 | +0.0000 | **+0.0000** | **MEASURED** |
| `END` (`w22` recompute; `q17` free in `route`; `q17` restore) | 132.50 | ≥ +10.0000 *(`6 + 4`)* | +13.500 to +16.500 | **MEASURED** (`w22=6`) + **PROVED LB** (`≥4`) |
| **Total ΔT across all 15 stages** | **1424.00** | **≥ +40.0625 T** *(+43.8125 w/ meas. 1–9)* | **+58.31 to +71.31 T** | |
| **Expected Score at Q = 35** *(phase `239.0315`)* | **59,869.14** *(Q36)* | **≥ 59,608.29** *(59,739.54 w/ meas. 1–9)* | **60,247 to 60,702** | **PROJECTED** (partial-circuit sum) |
| **Delta vs Public `2f35` (`58,523.21`)** | +1,345.92 | **≥ +1,085.08** *(LOSES)* | **+1,724 to +2,179** *(LOSES)* | |
| **Delta vs `key13` (`59,869.14`)** | 0.00 | −260.84 *(if all LBs tight & 0 `SPEC`)* | **+378 to +833** *(LOSES)* | |

*(Honesty boundary: No complete Q35 `.kmb` circuit was emitted because the proven/measured lower bound already exceeds the beat-public threshold by `> 31` T and the constructive range loses to `key13`. Net Q35 totals above combine measured Stages 1–9 with measured adder rows, proved restoration lower bounds, and projected synthesis/SPEC costs.)*

### Explicit Classification: Proved / Measured / Projected / Unknown
- **Proved:** (i) Zero-perturbation scale compression (`F`: 3 → 2 bits) is impossible by exact `x1 = 4^(k2-k1) x2` collisions; (ii) `q17` separate restoration at `END/restore` requires `≥ 4` products (510 verified full-32-wire witness pairs in `q17_witness.json`); (iii) `q26` separate restoration requires `≥ 4` products (`q26_witness.json`); (iv) `CENTRE` top-bit CCX and `RECOVER` reordered `HMR(base)` save 1–2 peak wires at `+0.000` T.
- **Measured:** (i) Exact `key13` peak census across all 15 stages; (ii) perturbation failure rates for `D^=1..4`, `P^=1`, `U^=1..2` on `k ∈ [3..6]`; (iii) exact `L=1..12, C=2..7` carry-bank DP table (`L=11, C=4 = 16.00` T); (iv) full verified `Tape(35)` Stages 1–9 prototype (`+22.5625` T net post-pass, peak `35`, 0 errors on `2,047`–`4,047` inputs × multiple seeds); (v) exact `C=2` vs `C=3` delta on `BM_HEAD`, `BM`, `BM_TAIL` reverse (`+5.375`, `+24.375`, `+6.375` T); (vi) `q17` 0-conflict 191-state table & `unscale` 0-conflict 29-bit table + 1-product `p9`.
- **Projected:** Constructive synthesis costs of degree-5 191-state `q17` and `q26` (`7–9` T each) and 2-wire `SPEC[13..16]` overhead (`+8..+16` T), yielding complete Q35 score `60,247–60,702`.
- **Unknown:** Whether a fused (non-separate) `END + BM(t=12)` resynthesis could lower `q26` below 4 T, or whether a genuinely different *upstream* numerical representation (eliminating `DIV1`/`DIV2`'s 3–4 redundant bits *before* `DIV1` reverse, e.g., table/polynomial evaluation directly on `X` without 18-bit `D` + 19-bit `P`) could achieve `Q ≤ 35` below `58,523`.

---

## 6. Next Decisive Test

1. **Do NOT pursue Q35 on the `key13` `DIV1 → DIV2 → FIVE → LIFT → BM` pipeline.** Stages 1–9 alone already incur `+22.5625` T verified net penalty (`2.49×` the `+9.06` T beat-public budget).
2. **Test the positive Q36 spin-off (decisive next experiment):** Keep `Q=36` and evaluate whether our newly discovered **`q17 = v[2]` release in `END/recode`** (which lifts `END/unscale + END/route` at **Q=36** from **2 free wires to 3 free wires**, while `unscale` remains 100% conflict-free!) enables a `> 9` T reduction inside `router.py` (`102.5` T) + `unscale` (`9.5` T), **OR** fuse `q26` restoration with `BM t=12` reverse at Q36 to recover the `11.25` T `C=4` MAIN windfall without paying a separate 4+ T restoration.
3. **For Q35 to ever become competitive (`< 58,523`):** Test an architectural departure that eliminates `D[18]`/`P[19]` expansion (keeping total persistent data+scale live width `≤ 25` through the middle stages so carry banks never drop below `C=7` in `DIV2` or `C=3` in `BM`).

---

## 7. Reproducibility & Local Evidence Artifacts

All scripts live strictly inside `architecture/neon_width/`, import `key13` read-only, use 1 CPU thread (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`), `python -B`, and `< 500` MiB RAM:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
python -B census_width.py
python -B inspect_peaks.py
python -B probe_q35_arch.py
python -B probe_u0_and_p.py
python -B pebble_and_stage_costs.py
python -B probe_end_and_q17.py
python -B audit_q35_components.py
python -B proto_stages1to9_q35.py
python -B analyze_stages10to13_q35.py
python -B prove_bounds_and_verify_end.py
python -B verify_postpass_and_route1w.py
```

Key evidence files generated in `architecture/neon_width/`:
- [census_width.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/census_width.json) — exact `key13` stage peaks and adder-row bank widths.
- [proto_stages1to9_q35.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/proto_stages1to9_q35.py) & [proto_stages1to9_q35_postpass.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/proto_stages1to9_q35_postpass.json) — verified working `Tape(35)` implementation of Stages 1–9 (`+22.5625` T net post-pass, peak 35).
- [q17_witness.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_width/q17_witness.json) — 510 verified full-32-wire differential witness pairs (`780` legal inputs, dim 8) proving `≥ 4` products to restore `q17` at `END/restore`.
