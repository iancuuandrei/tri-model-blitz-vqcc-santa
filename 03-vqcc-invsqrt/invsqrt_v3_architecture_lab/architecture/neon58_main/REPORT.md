# MAIN Carry-Line Borrowing on `fusion36` (`architecture/neon58_main`)

**Date:** 29 December 2026  
**Control:** `architecture/chair/fusion36` (`Q=36`, `A=1422.0`, phase `238.8844426`, expected score `59,791.83993`, KMB SHA-256 `117e7a3c...efbbf2`)  
**Goal:** Investigate and implement a 4th clean, conditionally clean, or dirty carry line across `BM` reverse rows (especially the 17 adders of `BM_TAIL` + `BM`), compare exact logic to the existing 23-bit reduced adjoint (`reduced.py`), challenge the claim that public MAIN (`396.96875`) vs our MAIN (`415.25`) is obtainable by one borrowed qubit, and evaluate viability toward `< 58,000` (`> 49.7733` net T at Q36).

## Executive Summary & Verdict

- **Concrete Drop-In Implementation & Full 36-Qubit KMB Built and Verified:** We implemented an exact, composable drop-in 4th clean carry line by X-measuring (`HMR`) and retiring `reg[22]` (`q26 = ~w21 = ~s12`) at the end of `endpoint.py`, supplying **`C = 4` clean carry wires** (`[32, 33, 35, 26]`) across all 7 `BM_TAIL` reverse rows and `BM` reverse rows `t = 0..11` (16 non-optimal adders), and restoring `reg[22]` + repaying its HMR sign right before row `t = 12` via a 5-leaf rank-1 reversible module [`borrow_w21.py`](borrow_w21.py) using only the 3 clean ancillas (`peak = 36` qubits).
- **Measured Net Result (Negative for Separate Borrowing):**
  - Gross arithmetic saved across `BM_TAIL` (`-2.25` T) + `BM t=0..11` (`-9.00` T): **`-11.25` T** (measured directly on emitted KMB).
  - Borrowing (`HMR`) + phase-sign repayment (`Z(reg[22], w21_measure)`): **`0.00` T**.
  - Concrete gate restoration cost (`restore_w21_complemented` on 3 clean ancillas): **`+18.00` T** (`2.0 + 1.0 + 3.0 + 3.0 + 4.5 + 4.5`, zero `CCZ` overhead, two `HMR + CANDC` octants).
  - **Net full-circuit delta:** **`+6.75` T** (`1422.00 -> 1428.75` expected Toffolis; analytical score **`60,034.83993`** vs control `59,791.83993`).
  - **Full-Domain Proof:** [`domain.py`](domain.py), [`audit_cost.py`](audit_cost.py), [`proof_rewrites.py`](proof_rewrites.py), and [`branches.py`](branches.py) **ALL PASSED** on all **3,133,452** inputs (`0` mask mismatches, `0` phase mismatches, margin `38,669,880` ticks, `0` residual signs across all `8` overflow scenarios and `1,222` measurements, `input_restored=True`, `scratch_clean=True`, `qubits=36`).
- **Refutation of the Single-Borrowed-Qubit Claim for Public MAIN (`396.96875` vs `415.25`):** **Proved false.** Even with an **arbitrary adaptive measurement-branching carry scheduler** (`CREDIT` + `pay2` + arbitrary branch-dependent policies) and **zero** borrowing/restoration cost, one extra clean wire (`C = 3 -> 4`) saves at most **`11.25` T** on `BM_TAIL + BM(t=0..11)`, **`12.00` T** on the 17 adders `BM_TAIL(4) + BM(13)`, and **`14.25` T** across all 21 MAIN adders (`415.25 -> 401.00`), leaving **`>= 4.03125` T** strictly unexplained (and **`>= 11.03125` T** unexplained after accounting for the `>= 4` T separate-restoration lower bound on `q26`).
- **Implication for `< 58,000`:** Even removing the *entire* reverse overhead over forward across all of `BM_HEAD` (`8.25`), `BM` (`29.25`), and `BM_TAIL` (`5.75`) sums to only **`43.25` T < `49.7733` T**. Reaching `< 58,000` at Q36 cannot come from MAIN carry-line borrowing on `fusion36`'s fixed arithmetic; it requires an intrinsic width/representation reduction (e.g., Q35 or joint upstream `U`/prefix/NORM/END redesign).

---

## 1. Exact Adaptive Carry-Schedule Optimality & Refutation of Public MAIN Claim

In [`exp/opt_carry_dp.py`](exp/opt_carry_dp.py), we solved the exact finite-horizon Markov Decision Process over **all** adaptive measurement-branching carry schedules for an `L`-carry in-place reverse adder on `C` clean wires with `place` (`1.0`), `remove` (`0.0`), `top` (`1.0`), `ghost` (`HMR`, 50/50 adaptive branching), `repay1` (`Z+CZ`, `0.0`), `CREDIT` (`BIT_STORE0`, `0.0`), and `pay2` (cubic `CCZ`, `1.0`).

| Carries `L` | Opt `C=3` | Opt `C=4` | Opt `C=5` | `fusion36` `C=3` | Max saving `C=3->4` | States (`C=4`) |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | `4.000` | `4.000` | `4.000` | `4.000` | `0.000` | 34 |
| 4 | `5.500` | `5.000` | `5.000` | `5.500` | `0.500` | 89 |
| 5 | `7.000` | `6.500` | `6.000` | `7.000` | `0.500` | 231 |
| 6 | `8.500` | `8.000` | `7.500` | `8.500` | `0.500` | 595 |
| 7 | `10.250` | `9.500` | `9.000` | `10.250` | `0.750` | 1,519 |

**Theorem 1 (Proved):** `fusion36`'s `NW.game_add` schedules at `C = 3` and `C = 4` are **globally optimal** over all adaptive branching policies with `CREDIT` and `pay2` (in fact `no_pay2` achieves the exact same optimum for all `C >= 3, L <= 7`). Therefore, granting **one** extra clean wire (`C = 3 -> 4`) with `0.0` T overhead yields exact hard ceilings:
- `BM_TAIL` (`j=1..4`: `L=7,6,6,4`): `0.75 + 0.5 + 0.5 + 0.5 = 2.25` T.
- `BM` (`t=0..11`, 12 rows of `L=7`): `12 * 0.75 = 9.00` T.
- `BM` (`t=12`, 1 row of `L=7`): `0.75` T -> **17 adders (`BM_TAIL(4) + BM(13)`) ceiling = `12.00` T**.
- `BM_HEAD` (`t=13..16`: `L=7,6,5,4`): `0.75 + 0.5 + 0.5 + 0.5 = 2.25` T -> **all 21 MAIN adders ceiling = `14.25` T**.

### Exact Decomposition of the `18.28125` T Gap (`fusion36` `415.25` vs Public `2f35` `396.96875`)

Cross-referencing `public/compare/audit.json` (`window_stats` and `stage_estimates`) with our exact `fusion36` ledger proves the `18.28125` T difference is **four separate effects**, not one borrowed qubit:

| MAIN Sub-Region | `fusion36` (`C=3`) | Free `C=4` on `fusion36` | Public `2f35` | Unexplained by 1 Free Wire |
|---|---:|---:|---:|---:|
| Forward MAIN (`BM_HEAD+BM+BM_TAIL`) | `186.00000` | `186.00000` | `185.00000` | **`+1.00000`** (narrower fwd) |
| Reverse `BM` `t=0..11` (12 rows) | `123.00000` | `114.00000` | `114.00000` | `0.00000` (explained by `C=4`) |
| Reverse `BM_TAIL` (7 rows) | `40.75000` | `38.50000` | `36.50000` | **`+2.00000`** (34 vs 35 certain + 2.5 vs 3.5 guarded) |
| Reverse `BM t=12 + BM_HEAD` | `65.50000` | `62.50000` | `61.46875` | **`+1.03125`** (denom 32; zero separate restore tax) |
| **Total MAIN** | **`415.25000`** | **`401.00000`** | **`396.96875`** | **`+4.03125`** (or **`+11.03125`** with `>= 4` T restore) |

---

## 2. Wire Liveness, Uniqueness of `reg[22]`, and Dirty Carry Analysis

At the entry to `BM_TAIL` reverse (after `endpoint.py` retires `reg[23] = q33 = w22`), the 36 qubits partition into:
- **3 clean wires (`c.free`):** `[32, 33, 35]`.
- **3 scale wires (`F`):** `[22, 23, 25]` (`min(k, 7)`). Notably, `idle.TAPS` has **no `'k'` key**, so `F` is **100% untouched** across all 21 adders of `BM_TAIL`, `BM`, and `BM_HEAD`, forward and reverse. However, `F` carries 3 independent bits of `k` (cannot be reconstructed from `(U, v)`), so `F` is purely **dirty**.
- **7 divisor wires (`v`):** `[15..21]`, read in `BM_TAIL j=3..1` and every `BM` row `t=0..12`.
- **23 register wires (`reg[0..22]`):** carrying 20 bits of `U` (3 bits redundant: `reg[23]` already retired, `reg[22]` still live).

### Theorem 2 (Uniqueness of `reg[22] = q26 = w21` Among Single-Bit Quotient Signs)
Because `U in [-2^19, 2^19)` spans `2^20 = 1,048,576`, and the divisor satisfies `d = 257 + 2v >= 257`:
- At `t = 12`: `d * 2^12 >= 257 * 4096 = 1,052,672 > 2^20`. Hence for every `v`, `(2^27 + U)/(d * 2^12)` spans `< 1`, so `s12 = w21` (`reg[22]`) is uniquely determined by `(v, s11)` (**`191` reachable keys, `0` conflicts** on both the 22,853-bin expanded grid and all 3,133,452 inputs), and is **linear in `w20`**: `w21(v, w20) = f_0(v) ^ (f_1(v) & w20)`.
- At `t = 11`: `d * 2^11 = 526,336 < 2^20`. Consequently `s11 = w20` (`reg[21] = q34`) has **`21` conflicts** from `(v, s10)` and **`11` conflicts** even from `(v, s12, s10)`.

### Theorem 3 (Why Dirty Carry Lines Fail at `C = 3`)
Every `BM` row `t` touches only 21 qubits (`7` in `v`, `10` in `tgt`, `1` sign `s`, `3` clean), leaving **15 dirty qubits** untouched (including `F[0..2]` across all 21 adders). However, in VQCC's Clifford+Toffoli cost model (`ANDE = 0` T via `HMR + CZ`, `CCX = 1` T):
- A carry placed on a **dirty** wire `|g>` (`d -> g ^ c_k`) cannot be `HMR`-erased without destroying `|g>` and cannot advance `c_{k+1}` without knowing `g`; uncomputing it requires a second `CCX` (`+1.0` T).
- Even using a source wire `v[i]` as a Cuccaro dirty carry (`partial_bank` / `hybrid_add` in `core.py` / `invsqrt_fc_narrow.py`) pays `MAJ + UMA = 2.0` T (`+1.0` T excess per carry), whereas clean checkpointing at `C = 3` pays only `+0.50..0.75` T per carry. Thus `Cuccaro(1) + game_add(L=6, C=3) = 2.0 + 8.5 = 10.50 > 10.25`, and `Cuccaro(2) + game_add(L=5, C=3) = 4.0 + 7.0 = 11.00 > 10.25`. Dirty/source carries only win at `C = 2` (where `L >= 6` is infeasible for clean checkpointing), never at `C = 3`.

---

## 3. Exact Logic Comparison: Existing 23-Bit Reduced Adjoint vs 22-Bit Reduced Adjoint vs Borrowed `reg[22]`

We evaluated extending `reduced.py` from 23 bits (`reg[0..22]`) down to **22 bits (`reg[0..21]`)** so `reg[22]` stays free (`C = 4`) through `BM_HEAD` (`t = 12..16`) and `head.init(reg[:22])`.

| Metric | 24-bit Forward | Existing 23-bit (`reduced.py`) | 23-bit + Borrowed `reg[22]` (Implemented) | 22-bit Reduced Adjoint (Analyzed) |
|---|---:|---:|---:|---:|
| Clean wires `C` in `BM_TAIL`/`BM`/`BM_HEAD` | `2` | `3 / 3 / 3` | `4 / 4(t=0..11), 3(t=12) / 3` | `4 / 4 / 4` |
| `BM_TAIL` + `BM` + `BM_HEAD` adder T | `172.0` | `205.25` | `194.00` (`-11.25`) | `185.50` (`-19.75`*) |
| `t=13..16` top-bit debt payment | fwd `NW.fwd` | `last_debt` (`0` T) | `last_debt` (`0` T) | `t_top` `ANDC/ANDE` pays `debts[n-1]` & `debts[n]` (`0` T!) |
| Entry sign care set (`w22` vs `w21`) | `w23` (6 vars, `4` T) | `w22`: `n=7`, `95/128`, `deg=4` (`6` T) | `w21`: `n=8`, `191/256`, `deg=5` (`18.0` T) + `w22` (`6` T) | `w21`: `n=8`, `191/256`, `deg=5` (`>=4` LB, `~10..18` T) |
| Frame-flip care sets (`t=12..16`) | `3+3+3` = `9` T (`n=5`) | `t=13..16`: `n=5..6`, `32..56/64`, **`17` T** | unchanged (`17` T) | `t=12..16`: all 5 have `0` conflicts from `(v, R[t]>>21 raw)`, **`n=7`, `107..114/128`, `deg=5..6`** (`22b_t13` fails `d=3`; est `>= 30..40` T) |
| Structural obstructions | none | `post14` wire 23 (`0` T) | none (`t=12..16` untouched) | (1) `s12` at `t=12->13` exit has **`9` conflicts** from `(v, R[12]>>21, R[12]>>20)` blocking free unframing of `reg[12]`; (2) `idle.TAPS` wire 22 in `post13` (`9` conflicts), `post16` (`deg=6`), `init` (`deg=2`); (3) `c.join_sign` owes `cz(pivot, reg[22])` |
| **Net MAIN Total (fwd + rev)** | `186.0` fwd | **`415.25`** | **`422.00`** (`+6.75` measured) | **`> 425` T** (projected negative) |

*Note:* The 22-bit adder saving of `-19.75` T includes `-2.25` (`BM_TAIL`), `-9.75` (`BM t=0..12`), and `-7.75` (`BM_HEAD t=13..16` shrinking width by 1 bit and raising `C=3->4` using `t_top` `ANDC/ANDE` to repay both `debts[n-1]` and `debts[n]` at `0` extra T). Even with that zero-cost top-debt trick, doubling every flip's care set (`32..56 -> 107..114` and `95 -> 191`) plus the `t=12` `reg[12]` conflict wall outweighs the `19.75` T gross gain.

---

## 4. Concrete Gate Implementation & Full Accounting (`borrow_w21.py`)

We analyzed `w21(v[0..6], w20)` across all `191` reachable care states:
- Splitting by `(v6, v5)` reveals steep curvature concentrated in `Q00` (`v=0..31`, `deg=4`, 57 pts):
  - `Q10` (`v=64..95`, 44 pts): **exact rank-1 quadratic (`1` T)**: `v2 ^ v3 ^ v4 ^ MAJ(v1, v3, w20)`.
  - `Q01 ^ Q10` (`v=32..63`, 49 pts): **1 hidden AND (`v3 & v4`) + rank 1 (`2` T)**.
  - `Q11` (`v=96..127`, 41 pts): **1 hidden AND (`(v1^v2)&(v1^v4)`) + rank 1 (`2` T)**.
  - `O000` (`v=0..15`, 30 pts): **1 hidden AND (`v2 & v3`) + rank 1 (`2` T)**.
  - `O001` (`v=16..31`, 27 pts): **1 hidden AND (`(v0^v1)&(v0^v3)`) + rank 1 (`2` T)**.
- Global LSB-echelon prefix-reach synthesis (`exp/synth_w21_march.py`) confirmed `F_3quads` (`v>=32`, 134 pts) requires `5` hidden ANDs + rank `3` (`8` T before 3-wire uncompute overhead) and full `w21` (`191` pts) did not reach quadratic closure through depth `8` (`max_reach = 166/191` at `d=7`).
- [`borrow_w21.py`](borrow_w21.py) implements the exact 5-leaf rank-1 decomposition on **3 clean ancillas** (`w0, w1, w2`) with zero extra peak qubits:
  1. `(v6 ^ v5) & Q10`: `1 ANDC + 1 CCX + ANDE` = **`2.0` T** (`0` HMR).
  2. `w0 = (~v6) & (~v5)` (`s00`, shared for `s01, s11, o000, o001`): `1 ANDC + ANDE` = **`1.0` T**.
  3. `s01 & (Q01 ^ Q10)`: `2 ANDC + 1 CCX + 2 ANDE` = **`3.0` T** (`0` HMR).
  4. `s11 & Q11`: `2 ANDC + 1 CCX + 2 ANDE` = **`3.0` T** (`0` HMR).
  5. `(s00 & ~v4) & O000`: `3 ANDC + 1 CCX + HMR(w1)/CZ(0 T) + ANDE + HMR(w2)/CANDC(0.5 T)` = **`4.5` T**.
  6. `(s00 & v4) & O001`: identical `HMR + CANDC` pattern = **`4.5` T**.
  - **Total restoration cost:** **`18.0` T** (`14` certain + `2` at `p=1/2` -> wait: `17` certain + `2` at `p=1/2` = `18.0` T exact!).

### Full Circuit Cost & Verification Table (Measured vs Control)

| Metric | `chair/fusion36` (Control) | `neon58_main` (Measured) | Delta |
|---|---:|---:|---:|
| Peak Qubits (`Q`) | `36` | `36` | `0` |
| `BM_TAIL` reverse T | `40.75` | `38.50` | **`-2.25`** |
| `BM` reverse T (`t=0..11` + `t=12` + `restore_w21`) | `133.25` | `142.25` (`114.00 + 10.25 + 18.00`) | **`+9.00`** (`-9.00 + 18.00`) |
| `BM_HEAD` reverse T | `55.25` | `55.25` | `0.00` |
| Total MAIN (fwd + rev) | `415.25` | `422.00` | **`+6.75`** |
| Total Expected Products (`A`) | `1,422.00` | `1,428.75` | **`+6.75`** |
| Static Products (`1` / `1/2` / `1/4` / `1/8`) | `1,554` (`1333/140/71/10`) | `1,544` (`1350/126/58/10`) | `-10` static (`-14` `p=1/2`, `-13` `p=1/4`, `+17` `p=1`) |
| Measurements (`HMR`) | `1,225` | `1,222` | `-3` |
| Phase Charge (33 rotations + 1 direct T) | `238.8844426` | `238.8844426` | `0.0000000` |
| Margin (`ticks`, worst `x`) | `38,669,880` (`x=346,169`) | `38,669,880` (`x=346,169`) | `0` |
| **Analytical Expected Score (`Q*(A+phase)`)** | **`59,791.83993`** | **`60,034.83993`** | **`+243.00000`** |
| `domain.py` (3,133,452 inputs) | PASS | **PASS** (`0` err, `16.0s`) | — |
| `proof_rewrites.py` (3,133,452 inputs) | PASS (`6` eq) | **PASS** (`6` eq) | — |
| `audit_cost.py` (exact rational walk) | PASS | **PASS** (`1428.75` exact) | — |
| `branches.py` (8 scenarios x 3,133,452 inputs) | PASS | **PASS** (`0` residual signs, `1,222` HMRs, `41.6s`) | — |

---

## 5. Files Delivered & How to Reproduce

All work is isolated under `architecture/neon58_main/` (retaining `LICENSE`, `NOTICE`, `LICENSES/`):
- **Changed/added files relative to `chair/fusion36`:**
  - `borrow_w21.py` (new portable module, 134 lines)
  - `bm.py` (+12/-1 lines)
  - `endpoint.py` (+4/-0 lines)
  - `fusion36_borrow_w21.patch` (unified diff relative to `chair/fusion36`)
- **Built circuit & proof receipts:** `output/invsqrt.kmb` (`e8f7ace41d676b390858c01bd38976d99e66a1b7d38c34a49684c0f3111e74d3`), `output/invsqrt.kmx`, `output/stages.json`, `output/domain.json`, `output/cost_proof.json`, `output/measurement_proof.json`.
- **Analysis & DP scripts:** `exp/opt_carry_dp.py`, `exp/find_w21_circuit.py`, `exp/synth_w21_march.py`, `exp/extract_leaves.py`.
- **Single-command reproduction:**
  ```powershell
  D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe -B architecture/neon58_main/run_checks.py --proof
  ```
- **What is missing:** Official verifier / WSL `vqk` run (left to orchestrator per instructions); global `< 11.25` T synthesis of `w21(v[0..6], w20)` remains open between the proved lower bound `>= 4` T and our `18.0` T constructive upper bound (even at the `4` T lower bound, net savings would be `<= 7.25` T = `261` pts, far short of the `49.7733` T needed for `< 58,000`).

## 6. Next Decisive Architectural Test
To get `C = 4` across MAIN *without* paying a `w21` restoration tax (and to approach `< 58,000`), the next decisive test is **not** post-hoc borrowing in MAIN, but reducing the live register footprint *intrinsically* by 1 wire before `MAIN` (carrying 22 live `reg` bits instead of 23 into `END`, or shrinking `U` / `FOLD_K` / `NORM` jointly) or moving to a Q35 global architecture where only `3.742` net product savings clear `< 58,000`.
