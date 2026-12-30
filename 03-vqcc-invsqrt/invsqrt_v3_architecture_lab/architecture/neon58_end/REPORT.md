# InvSqrt · END + BM Inverse Boundary Study (`neon58_end`)

**Control:** Isolated source copy of `architecture/chair/fusion36` in [src](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/src) (retaining `LICENSE`, `NOTICE`, `LICENSES`). Baseline reproduced bit-for-bit:
- `kmb_sha256`: `117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2`
- `Q = 36`, `A = 1422.0` (raw `1428.0` minus 6 affine rewrites in `DIV1`/`DIV2`), `phase = 238.8844426` (33 fine rotations on 4 wires `[18, 20, 24, 28]` + 1 direct `T`), analytical score **`59,791.83993`**.
- `END = 131.5 T` (`digits 7.0`, `class 9.5`, `rotations 101.5`, `unclass 0.0`, `undigits 13.5`); `MAIN` reverse = `229.25 T` (`BM_TAIL 40.75`, `BM 133.25`, `BM_HEAD 55.25`).
- Clearing `< 58,000` at Q36 with unchanged phase requires **`> 49.773 T` net** saved.

---

## Executive Summary (Measured vs Proved vs Conjectured)

1. **Measured composable 3-free-wire `END` + 4-free-wire `BM` reverse prototype ([exp_end126_3free.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/exp_end126_3free.py)):**
   - Implemented **continuous `eq(r)` carry** from `unscale`'s `and3(F)` (`t_ab = F[0] & F[1]`, updated to `eq(3)` via `cx(g, t_ab)`, stepped across `r = 3 → 2 → 1 → 0` with zero-Toffoli CNOT transitions) — **measured `-5.0 T` in `router` (`101.5 → 96.5 T`)**.
   - Implemented **zero-CANDC 3-ancilla `restore18_3free`** (direct `formulae.q18` `m0, m1, m2` with reverse Clifford `HMR+CZ`) — **measured `-0.5 T` in `undigits` (`13.5 → 13.0 T`)**.
   - Composed with **`C = 4` carry workspace in `BM_TAIL` + `BM(t=0..11)` reverse** — **measured `-11.25 T` in `MAIN` reverse (`229.25 → 218.00 T`)**.
   - **Result (Q37 controlled wire-budget diagnostic, 0 errors on 25,000 inputs):** **`END` drops from `131.5` to EXACTLY `126.0 T` (`-5.5 T`)**, and **`END + MAIN` reverse drops by `-16.75 T` (`1428.0 → 1411.25` raw; `1405.25` after the 6 unchanged `DIV1/DIV2` rewrites)**, keeping 33 rotations on 4 wires `[18, 19, 24, 28]` and 1 direct `T`.
   - This directly confirms **plausibility of the `END = 126.0` reference** without shifting cost into `MAIN`, *conditional* on having one extra free wire during `END` (or saving an equivalent 5.5 T in `class` + `router` via upstream signal transport).

2. **Measured real Q = 36 drop-in KMB for `w21` (`reg[22]`) boundary release ([exp_q36_w21_dropin.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/exp_q36_w21_dropin.py)):**
   - Emitted real executable **Q = 36** KMB [invsqrt.kmb](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/w21_q36_out/invsqrt.kmb) (`sha256: 85fd4b16ae5ceb9a089352e0e235c88ca30fea2979b16d0223faf4e22d9e022b`), verified on 2×25,000 inputs with random HMR outcomes (`0` qubit, `0` scratch, `0` phase errors; peak `Q = 36`).
   - Measures **`-11.25 T` gross** in `BM_TAIL` (`-2.25 T`) + `BM(t=0..11)` (`-9.00 T`) with **0-T HMR sign repayment** `c.z(reg[22], c.w21_mark)` upon restoration right before `BM` row `t = 12`.
   - **Measured negative net score:** our explicit 5-piece disjoint-cascade `w21` restorer costs **`20.0 T`** (`sp10=1, sp11=3, sp01=2, sp000=3, sp001=2` + guards + 2×0.5 T `CCZ`), giving **`1430.75 T`** (**`+8.75 T` net**, score `60,106.84`).
   - **Breakeven contract:** dropping any `< 11.25 T` circuit into `emit_w21_restore()` immediately beats `fusion36` by `11.25 - K` T at Q36.

3. **Proved exact reciprocal duality (`w21` ↔ `q17`) & negative/lower-bound certificates:**
   - **Discovered `q17` (`v[2]`) as the unique idle wire reconstructible inside `END`:** full `(v, u)` bin proof + 258,755-input scan ([check_idle_end_wires.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/check_idle_end_wires.py), [check_q17_q16.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/check_q17_q16.py)) show `q17` is uniquely determined by `(q16, w19..w25)` (`191` reachable care states, `0` conflicts), while `r0` (`3` conflicts), `r1` (`12` conflicts), and `w20` at `t=11` (`21` conflicts from `(v, w19)`, `9` conflicts from `(v, w19, w18)` across all 3,133,452 inputs) fail determinacy.
   - **Exact duality (`d·y ≈ 2²⁷` symmetry):** `q17(q16, w19..w25)` and `w21(q15..q21, w20)` have **identical** quarter care-set sizes `(57, 49, 44, 42)`, **identical** quarter minimum GF(2) degrees `(4, 3, 2, 3)`, and **identical** full 8-dimensional displacement witness spaces (`255/255` nonzero displacements → **`≥ 4` products lower bound** for separate restoration; [check_q17_cost.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/check_q17_cost.py)).
   - **CaDiCaL SAT lower bound ([pysat_mc.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/pysat_mc.py)):** Quarter `Q(0,1)` of `w21` (`49` cares) is **UNSAT for 2 ANDs** (`0.47 s`), proving even a single quarter needs `≥ 3` products.
   - **Router lane bilinear lower bound (proved):** In `r ∈ {3, 2, 1}`, outputs `g = 1..7` satisfy `out_g = d_g ⊕ (l⊕h)e_g ⊕ h e_{g-1}`. Even under `l & h == 0`, the `(l, h) = (1, 0)` image has dim `7`, `(0, 1)` has dim `6`, and their XOR difference has dim `6`; hence `a+c ≥ 7, a+b ≥ 6, b+c ≥ 6 ⇒ a+b+c ≥ 10 T/lane` (`30 T` across `r = 3, 2, 1`, already achieved tightly by `fusion36`).

---

## Detailed Cost Accounting (Distinguishing END vs MAIN vs WHOLE)

| Experiment / Model | Status | Q | END (`dig/cls/rot/uncls/undig`) | `BM_TAIL` rev | `BM` rev | `BM_HEAD` rev | Total `A` | Score (analytic) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `fusion36` control | **Measured KMB** | 36 | **131.5** (`7/9.5/101.5/0/13.5`) | 40.75 | 133.25 | 55.25 | 1422.00 | **59,791.84** |
| `exp_end126_3free` (+1 wire diag) | **Measured KMX** | 37* | **126.0** (`7/9.5/96.5/0/13.0`) | 38.50 | 124.25 | 55.25 | 1405.25† | 59,188.84‡ |
| `exp_q36_w21_dropin` (`w21` = 20 T) | **Measured KMB** | **36** | **131.5** (`7/9.5/101.5/0/13.5`) | **38.50** | **144.25** | 55.25 | 1430.75 | 60,106.84 |
| `w21` at 4-T LB (separate restore) | *Conjectured ceiling* | 36 | 131.5 | 38.50 | 128.25 | 55.25 | 1414.75 | 59,530.84 |
| `END=126` + `w21` at 4-T LB | *Conjectured ceiling* | 36 | 126.0 | 38.50 | 128.25 | 55.25 | 1409.25 | 59,332.84 |

\* Controlled Q37 wire-budget diagnostic isolating gross value of 1 extra free wire before paying wire-restoration cost.  
† Measured `1411.25` raw minus the 6 unchanged `DIV1`/`DIV2` affine rewrites.  
‡ Hypothetical Q36 score `36 × (1405.25 + 238.8844426)` *before* paying restoration cost of the freed wire.

---

## Tested Negative Results & Counterexamples

1. **Delayed HMR collapse of `restore18`'s `0.5 T` `CANDC` ([check_cubic_collapse.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/check_cubic_collapse.py), [check_delayed_hmr.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/check_delayed_hmr.py), [check_final_opportunities.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/check_final_opportunities.py)):**
   - Neither `b = m0 ⊕ m1` nor its cubic debt `(q17⊕w20⊕w22⊕w24)·w23·(w24⊕w25)` is quadratic on any wire set live at `j=0` (even adding `q18, q15, q16, w19`), `j=1` (with `q19`'s live `q19_A, q19_B`), `j=2` (with `q20_m0`), pre-`q21`, end-of-restore (`q15..q21, w20, w21, w23, w24`), or `BM_HEAD` (`q16..q21, w20..w22`).
   - Replacing `q19`'s feature `P_A` or `P_B` with `w23 & (w24 ⊕ w25)` yielded `0` rank-2 hits in `10,000` trials on exact `q19 ⊕ J` ([search_shared_debts.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/search_shared_debts.py)).
   - CaDiCaL SAT timed out on 6-T zero-CANDC `q18`, 6-T `q19`-shared `q18`, 5-T `q18`, 3-T `w23`, and 3-T `q19` ([pysat_mc.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/pysat_mc.py), [sat_real_wins.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/sat_real_wins.py)).

2. **`unscale` (`scale.py`) classifier bounds ([search_fast.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/search_fast.py), [search_unscale_rank.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/search_unscale_rank.py), [probe_goldmines.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/probe_goldmines.py)):**
   - Both `x = 1..63` (`k ≥ 8`) and `x = 1..255` (`k ≥ 7`) have **affine nullity 0** (full rank 31 over the 30 `signals` bits + constant), ruling out linear prefilters and `L0_base = 0` stumps.
   - `[k == 9]` on `x = 1..63` is non-affine (`p9` needs `≥ 1` product); `POST_Q1` is non-affine on `k == 7` (`settle_seven` stays `0.5 T`).
   - Nullspace coordinate descent over the 334-dim quadratic nullspace of `q2` on `surv132` stalled at symplectic rank `5` (and rank `10` on all 255 rows).

3. **Plausibility of `END = 126` vs `< 58,000` target:**
   - Our measured `exp_end126_3free.py` shows `END = 126.0` is **exact and plausible** as soon as 1 extra free wire is available in `END` (`-5.0 T` continuous `eq(r)` carry in `router` + `-0.5 T` zero-CANDC `restore18`), or equivalently via upstream `[x ≤ 15]` transport reducing `unscale` + partial router/restore sharing.
   - **However, `END` + separate `w21` boundary release alone cannot reach `< 58,000` at Q36:** even at the unproven 4-T lower bound for `w21` plus `END = 126.0`, the score ceiling is `59,332.84`, still **`37.02 T` (`1,333 pts`) above `58,000`**.
   - **Next decisive test:** Either (a) fuse `w21` restoration directly into `BM` row `t = 12` / `BM_HEAD` (breaking the separate-restoration model where `w21` needs `< 11.25 T`), or (b) run a global 7–9 AND synthesizer (SAT/equivalence-class/Boyar-Peralta) targeting `emit_w21_restore()` in [exp_q36_w21_dropin.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/exp_q36_w21_dropin.py), combined with upstream/MAIN-row architectural reductions (other lane) or Q35 width reduction.

---

## Reproducible Artifacts (All under `architecture/neon58_end/`)

- Baseline copy & reproduced control: [src/baseline_out/stages.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/src/baseline_out/stages.json)
- Composable 3-free-wire `END = 126.0` + `BM` reverse prototype: [exp_end126_3free.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/exp_end126_3free.py) → [end126_3free_out/result.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/end126_3free_out/result.json)
- Real Q = 36 `w21` boundary-release KMB drop-in: [exp_q36_w21_dropin.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/exp_q36_w21_dropin.py) → [w21_q36_out/invsqrt.kmb](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/w21_q36_out/invsqrt.kmb), [w21_q36_out/result.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/w21_q36_out/result.json)
- Bounds, duality, SAT, and negative-result scripts: [probe_all.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/probe_all.py), [probe_targets.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/probe_targets.py), [check_idle_end_wires.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/check_idle_end_wires.py), [check_q17_cost.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/check_q17_cost.py), [pysat_mc.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/pysat_mc.py), [sat_real_wins.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/sat_real_wins.py), [check_final_opportunities.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/check_final_opportunities.py)
- Structured data: [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_end/results.json)
