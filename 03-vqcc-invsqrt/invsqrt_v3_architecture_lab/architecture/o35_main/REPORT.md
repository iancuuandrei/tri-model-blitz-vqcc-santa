# `o35_main`: Q35 (`m = 6, F1 = 5, F2 = 1`) `MAIN` Backend Optimization, Full-Domain Verification & Tightness Audit

**Date:** 30 December 2026  
**Ownership:** `architecture/o35_main/` (read-only integration with `architecture/o35_end/o35_end.py` and `architecture/council58/`)  
**Target Interface:** 35 qubits — signed 21-bit parity-encoded `U` (`0..20`), 6-bit `v` (`23..28`, `d = 129 + 2v`), 3-bit saturated `min(k, 7)` (`29..31`), clean scratch (`21, 22, 32, 33, 34`), exact 33 phase observables `T.obs_standard(y, k)`.

---

## 1. Executive Summary & Verdict

1. **Drop-In Verified Backend Delivered (`main_opt.py` + `.kmx`):**
   - [`main_opt.py`](main_opt.py) combines an audited, `pay2`-enabled `m = 6` `MAIN` (`BM_HEAD + BM + BM_TAIL`, `365.50 T`) with read-only `architecture/o35_end/o35_end.py` (`135.00 T` for `high_t=False`, `136.50 T` for `high_t=True`), achieving **`500.50 T`** expected backend products (`-11.00 T` vs `council58/short_end.py`'s `511.50 T`, peak `Q = 35`).
   - **Verified `MAIN` Circuit Refinement (`BM_HEAD` `pay2`):** `council58/short_end.py` tagged the 4-row asymmetric header as `'HEAD'`, which missed `invsqrt_fc_narrow.py`'s `pay2` allowlist `('DIV2','FIVE','LIFT','BM_HEAD','BM','BM_TAIL')`. Tagging `'BM_HEAD'` activates conditional cubic `CCZ` carry repair (`pay2`) on `HEAD` reverse rows `t = 14, 15, 16`, replacing 6 conditional `CANDC`/`CANDE` pairs and 5 HMR measurements with `CCZ` at identical `500.50 T` expected cost (`534` static products):
     - **HMR measurements:** `371 -> 366` (**`-5` HMRs**).
     - **QHDL symbolic conditional intervals:** `22 -> 18` (**`-4` intervals**).
     - **QHDL symbolic assignments checked:** `44 -> 36` (**`-8` assignments**).
   - **Full 3,133,452-Input Certification Passed:** Both `o35_main_opt_without_t.kmx` (`high_t=False`, `500.50 T`) and `o35_main_opt_with_t.kmx` (`high_t=True`, `502.00 T`) passed multi-seed `K.Sim` HMR checks (5 seeds × 4,096 inputs incl. all `k = 7, 8, 9`), exhaustive 3,133,452-input `K.Sim`, independent `audit_cost.count`, exhaustive 3,133,452-input QHDL `BitSim` + symbolic all-outcome HMR sign proof (`branches.proof_batch`, **`residual_signs = 0`**), and the full 3,133,452-input two-block Q35 bridge against `council58/m6_0/u5_front.kmx` (`margin = 28,958,391` at `x = 1,075,946`, `phase_charge = 240.812040 T`).

2. **Honest Verdict on Expected Toffoli Reduction in `m = 6` `MAIN` (`365.50 T`):**
   - **No further expected-Toffoli reduction below `365.50 T` was found — and we mathematically proved that `m = 6` `MAIN` is at a near-absolute optimality floor.**
   - Out of **`365.50 T`** in `MAIN` (`HEAD 91.00 + BM 217.00 + BM_TAIL 57.50`):
     - **`BM` (`217.00 T`, 14 rows)** and **`BM_TAIL` (`57.50 T`, 6 rows)** are **100% tight** under single-row forward ANF-degree and reverse adaptive-MDP bounds at `C = 3`, with `0` affine invariants, `0` `affine_erase` / `clifford` hits, double-blocked `r[22]` and `r[0]` wire borrowing, and all 32 affine `j = 3` carry-in approximations proved invalid (`worst_margin <= -713,964,539`).
     - In **`HEAD` (`91.00 T`)**, **`80.00 T`** (`init 5.0`, `add17..14 50.0`, `f17/f16/f15 9.0`, `w23 4.0`, `rot17/rot16/rot15 12.0`) — **including 100% of `HEAD` forward (`42.00 T`) and 7 of 9 `HEAD` Boolean functions** — is **mathematically proved strictly optimal** (new Grassmannian `Gr(4, 6)` proofs for `w23` and `rot15`, plus `END.restore q19`).
     - Across all of `MAIN` + `END.digits` + `END.restore`, **only two `MAIN` functions (`rev rot14 = 5.0 T`, `rev w22 = 6.0 T`) and one `END` function (`restore q18 = 6.5 T`, exact involution-isomorphic to `w22`)** remain above their proved algebraic lower bounds (`<= 3.0 T` theoretical ceiling in `MAIN`, `<= 2.0 T` in `END.restore`). Exhaustive Grassmannian factorization (`0/11,811` `Gr(4, 7)`, `0/127` 1-form, `0/2,667` 2-form divisors), Shannon subfunction UNSAT proofs (`MC >= 3` on `rot14 A1/B`, `MC = 3` on `w22 A1/B`), and >190 targeted CaDiCaL SAT runs found no smaller circuits.
     - All alternative multi-row / 1-row `HEAD` architectures (Designs B, C1, D), 22-bit `HEAD` reverse, `q_w` chains, and `MAIN + END.router` 3rd-wire borrowing are quantitatively obstructed (Section 4).

3. **Strategic Implication for `< 58,000` on Q35:**
   - With `o35_div1 + o35_div2` (`769.75 T`), `o35_main + o35_end` (`500.50 T`), and `phase_charge = 240.812040 T`, the outer total is `1,511.062040 T`, leaving **`146.080817 T`** of strict budget for `P -> U` to break `58,000` (`58,000 / 35 = 1,657.142857 T`). Further Q35 score reductions will come from `P -> U` synthesis (and any future `END.router` / `DIV1+DIV2` fusion), not `MAIN`.

---

## 2. Exact Row-by-Row Cost Table (`MAIN` + `END` = `500.50 T`, `high_t=False`)

### 2.1 `BM_HEAD` (`91.00 T` = `42.00` fwd + `49.00` rev; `C_fwd = 2`, `C_rev = 3`)

| Sub-step | Width / Inputs | `L` (`C_rev`) | Fwd T | Rev T | Total T | Tightness / Proof Status |
|---|---|---:|---:|---:|---:|---|
| `init` (`U -> R18`) | 23b (`reg[1:]` fwd / `r[1:]` rev) | — | `4.0` | `1.0` | `5.0` | **PROVED TIGHT** (`deg=5` fwd; nonlinear `U[20]` restore rev) |
| `f17` / `rot17` | `n=5, M=27` / `n=5, M=32` | — | `3.0` | `4.0` | `7.0` | **PROVED OPTIMAL** (`deg=4` UNSAT `k=2`; `deg=5`, exhaustively checked) |
| `add17` (`t = 17`) | `n=7` fwd / `n=6` rev (`F=1`) | `3` (`3`) | `5.0` | `4.0` | `9.0` | **PROVED OPTIMAL** (forward tight; `L=3, C=3` MDP opt) |
| `f16` / `rot16` | `n=5, M=29` / `n=6, M=54` | — | `3.0` | `4.0` | `7.0` | **PROVED OPTIMAL** (`deg=4` UNSAT `k=2`; `deg=5 -> MC >= 4`) |
| `add16` (`t = 16`) | `n=8` fwd / `n=7` rev (`F=1`) | `4` (`3`) | `6.0` | `5.5` | `11.5` | **PROVED OPTIMAL** (`L=4, C=3` MDP opt; `pay2` CCZ enabled) |
| `f15` / `rot15` | `n=5, M=28` / `n=6, M=54` | — | `3.0` | `4.0` | `7.0` | **PROVED OPTIMAL** (`deg=4` UNSAT `k=2`; `rot15` `Gr(4,6)=0/651`!) |
| `add15` (`t = 15`) | `n=9` fwd / `n=8` rev (`F=1`) | `5` (`3`) | `7.0` | `7.0` | `14.0` | **PROVED OPTIMAL** (`L=5, C=3` MDP opt; `pay2` CCZ enabled) |
| `w23` / `rot14` | `n=6, M=47` / `n=6, M=56` | — | `4.0` | `5.0` | `9.0` | `w23` **PROVED OPTIMAL** (`Gr(4,6)` exhaustive); `rot14` `>=4` (`A1,B >=3`) |
| `add14` (`t = 14`) | `n=9` fwd / `n=9` rev (`F=1`) | `6` (`3`) | `7.0` | `8.5` | `15.5` | **PROVED OPTIMAL** (`L=6, C=3` MDP opt; `pay2` CCZ enabled) |
| `w22` (rev entry) | `n=7, M=95, deg=4` | — | `0.0` | `6.0` | `6.0` | `MC>=4` (`Gr(4,7)=0/11,811`); `<=2` int impossible; `0` 1-/2-form divisors |
| **Subtotal `BM_HEAD`** | | | **`42.0`** | **`49.0`** | **`91.0`** | **`80.0 / 91.0 T` mathematically proved optimal** |

### 2.2 `BM` (`217.00 T` = `98.00` fwd + `119.00` rev; 14 rows `t = 13..0`)

| Rows | Width `n` | `F` | `L` | `C_fwd` / `C_rev` | Fwd T / row | Rev T / row | Total T | Tightness / Proof Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `t = 13..0` (14 rows) | `9` | `1` | `6` | `2` / `3` | `7.0` | `8.5` | **`217.0`** | **TIGHT** (ANF-deg fwd LB; `L=6, C=3` adaptive MDP LB; `0` affine inv.) |

### 2.3 `BM_TAIL` (`57.50 T` = `27.00` fwd + `30.50` rev; 6 rows `j = 1..6`)

| Row | Target | Width `n` | `F` | `L` | `C_fwd` / `C_rev` | Fwd T | Rev T | Total T | Tightness / Proof Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `j = 1` | `r[0:8]` (`cin=r[8]`) | `8` | `0` | `6` | `2` / `3` | `7.0` | `8.5` | `15.5` | **TIGHT** (`L=6, C=3` MDP opt; `16/16` affine rank) |
| `j = 2` | `r[0:7]` (`cin=~r[7]`) | `7` | `0` | `5` | `2` / `3` | `6.0` | `7.0` | `13.0` | **TIGHT** (`L=5, C=3` MDP opt; `14/14` affine rank) |
| `j = 3` | `[v1]+r[0:6]` (`cin=s^v0^r[7]`) | `7` | `0` | `5` | `2` / `3` | `6.0` | `7.0` | `13.0` | **TIGHT** (`L=5, C=3` MDP opt; all 32 affine `cin3` fail margin) |
| `j = 4` | `r[0:5]` (`cin=v2`) | `5` | `0` | `3` | `2` / `3` | `4.0` | `4.0` | `8.0` | **TIGHT** (`0.0 T` rev overhead; `10/10` affine rank) |
| `j = 5` | `r[0:4]` (`cin=v3`) | `4` | `0` | `2` | `2` / `3` | `3.0` | `3.0` | `6.0` | **TIGHT** (`0.0 T` rev overhead; `8/8` affine rank) |
| `j = 6` | `r[1:3]` (`cin=v5`) | `2` | `0` | `0` | `2` / `3` | `1.0` | `1.0` | `2.0` | **TIGHT** (`0.0 T` rev overhead; `4/4` affine rank) |
| **Subtotal `BM_TAIL`** | | | | | | **`27.0`** | **`30.5`** | **`57.5`** | **100% single-row tight** |

### 2.4 `END` (`o35_end/o35_end.py`, read-only; `135.00 T` for `high_t=False`)

| Stage | Expected T (`high_t=False`) | Expected T (`high_t=True`) | Tightness Notes |
|---|---:|---:|---|
| `digits` (`w23=4, w24b=2, w25=1`) | `7.0` | `7.0` | **100% PROVED OPTIMAL** (`w23` via `Gr(4,6)`) |
| `unscale` | `9.5` | `9.5` | Factored `Q1(rk 1) & Q2_stump(2 prod)` + `P8` |
| `router` | `101.5` | `101.5` | `sat_phase` + `settle_seven` + `t_ab` carry sharing |
| `close` | `3.5` | `5.0` | `k9`-assisted restore + `m_g`-guarded `CANDC/CCZ` |
| `restore` (`q18=6.5, q19=4, q20=2, w25=1`) | `13.5` | `13.5` | `q19` **PROVED OPTIMAL** (`Gr(4,6)`); `q18` `0`-HMR impossible |
| **Subtotal `END`** | **`135.0`** | **`136.5`** | |
| **Total Backend (`MAIN + END`)** | **`500.50`** | **`502.00`** | **Peak `Q = 35`**, `-11.00 T` vs `council58` (`511.50 T`) |

---

## 3. Full-Domain Verification & Audited Artifacts

All checks were executed single-threaded (`OPENBLAS/MKL/OMP/NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`) via [`verify_main_opt.py`](verify_main_opt.py) and recorded in [`results.json`](results.json).

| Artifact / Check | `high_t=False` (`o35_main_opt_without_t.kmx`) | `high_t=True` (`o35_main_opt_with_t.kmx`) |
|---|---|---|
| **File SHA-256** | `5959936b35dfe784dd771e5a9ca39a39fa78589bf5edba1e5d2e453eafe92f9f` | `de80d8ff940baf647287469e08aec7078849194ecb86ebdef63931d2dff2d0dd` |
| **`main_opt.py` SHA-256** | `a852ac79fd8fa5d57df8a0b4fef10977920b3f6b1ce3bdd3e7e73b2e056623b9` | (same) |
| **Peak Qubits** | `35` | `35` |
| **Expected Products (`audit_cost.count`)** | **`500.50 T`** (`468×1 + 64×½ + 2×¼`) | **`502.00 T`** (`469×1 + 65×½ + 2×¼`) |
| **Static Products (`CCX / CCZ / CSWAP`)** | `534` (`461.5 / 22.0 / 17.0` exp) | `536` (`463.0 / 22.0 / 17.0` exp) |
| **HMR Measurements** | **`366`** (`-5` vs `o35_end`'s `371`) | **`368`** (`-5` vs `o35_end`'s `373`) |
| **Phase Gates** | `33` arbitrary on `[2, 3, 25, 27]`, `0` direct T, `1` Clifford S | `33` arbitrary on `[2, 3, 25, 27]`, `1` direct T, `1` Clifford S |
| **Multi-Seed `K.Sim` HMR (5 seeds × 4,096)** | **PASS** (`0` qubit/scratch/phase errors) | **PASS** (`0` qubit/scratch/phase errors) |
| **Full-Domain `K.Sim` (3,133,452 inputs)** | **PASS** (`0` errors) | **PASS** (`0` errors) |
| **QHDL `BitSim` + `branches.proof_batch` (3,133,452)** | **PASS**: `residual_signs = 0`, `cond_intervals = 18` (`-4`), `assignments = 36` (`-8`), `input_restored = True`, `scratch_clean = True` | **PASS**: `residual_signs = 0`, `cond_intervals = 18` (`-4`), `assignments = 36` (`-8`), `input_restored = True`, `scratch_clean = True` |
| **Full Two-Block U5 Bridge (3,133,452)** | **PASS**: `margin = 28,958,391` at `x = 1,075,946`, `max_ratio = 0.9999543821`, `phase_charge = 240.812040 T` | `margin = 28,958,391` at `x = 1,075,946`, `phase_charge = 240.812040 T` |

**Q35 `< 58,000` Budget Accounting (`58,000 / 35 = 1,657.142857 T`):**
- With `council58/m6_0/u5_front.kmx` (`809.50 T`, SHA-256 `7eb31451...2322a5`) + `o35_main_opt_without_t.kmx` (`500.50 T`) + `phase` (`240.812040 T`): remaining `P -> U` budget = **`106.330817 T`** (`+11.00 T` vs `council58`'s `95.330817 T`).
- With verified `o35_div1 + o35_div2` (`769.75 T`) + `o35_main_opt_without_t.kmx` (`500.50 T`) + `phase` (`240.812040 T`): remaining `P -> U` budget = **`146.080817 T`**.

---

## 4. Mathematical Tightness & Obstruction Proofs

### 4.1 Grassmannian Algebraic Proofs for `HEAD` & `END` Boolean Functions

**Lemma (Grassmannian Necessary Condition for `MC <= 3` and `2`-Internal-Gate Circuits):**  
For any partial Boolean function $f: S \to \mathbb{F}_2$ ($S \subseteq \mathbb{F}_2^n$) of minimum ANF degree $4$ on $S$:
1. Every $3$-AND circuit ($g_0, g_1, g_2$) and every quadratic polynomial $Q(x, g_0, g_1)$ over **any** two internal AND gates $(g_0, g_1)$ (at arbitrary output rank!) has algebraic degree $\le 4$ with **zero** degree-5 wrap-around, and its degree-4 homogeneous part is a **single decomposable 4-form** $L_1 L_2 L_3 L_4 \pmod{\deg \le 3}$ whose span lies in the Grassmannian $\operatorname{Gr}(4, n)$.
2. Every $0$-HMR 2-wire overwrite-shear circuit $a = m_0(x),\; b = m_1(x),\; a' = a \oplus m_2'(x, b),\; f = Q(x, b, a')$ has algebraic degree $\le 4$ (since $b^2 = b$) and its degree-4 part factors as $m_1(x) \cdot Q_2(x) \pmod{\deg \le 3}$ for a 2-dim subspace $\operatorname{span}(m_1) \in \operatorname{Gr}(2, n)$.

Applying exhaustive Grassmannian checks ([`probe_grassmann.py`](probe_grassmann.py), [`probe_head_pay2_and_alg.py`](probe_head_pay2_and_alg.py), [`probe_shannon_gold.py`](probe_shannon_gold.py)) establishes:

| Function | `(n, M, deg)` | Current T | Proved Lower Bound & Algebraic Certificate |
|---|---|---:|---|
| `HEAD fwd f17, f16, f15` | `(5, 27..29, 4)` | `3.0` each | **PROVED `MC = 3` (TIGHT):** $\deg = 4 \implies \text{MC} \ge 3$; CaDiCaL UNSAT for $k=2$ (`0.17–0.43s`). |
| `HEAD fwd / END w23` | `(6, 47, 4)` | `4.0` | **PROVED `MC = 4` (TIGHT):** Only `2 / 651` `Gr(4,6)` hits; exhaustive test of all `8,960` Topo-P + `430,080` Topo-C circuits (`22.0s`) yields `0` solutions. |
| `HEAD rev rot17` | `(5, 32, 5)` | `4.0` | **PROVED `MC = 4` (TIGHT):** $\deg = 5 \implies \text{MC} \ge 4$; exhaustively verified across all `620` $g_1 \times g_2$ (`25.3s`). |
| `HEAD rev rot16` | `(6, 54, 5)` | `4.0` | **PROVED `MC = 4` (TIGHT):** $\deg = 5 \implies \text{MC} \ge 4$. |
| `HEAD rev rot15` | `(6, 54, 4)` | `4.0` | **PROVED `MC = 4` (TIGHT):** **`0 / 651`** `Gr(4,6)` hits (`0.13s`). |
| `END.restore q19` | `(6, 47, 4)` | `4.0` | **PROVED `MC = 4` (TIGHT):** Only `2 / 651` `Gr(4,6)` hits; exhaustive `8,960` Topo-P + `430,080` Topo-C (`25.2s`) yields `0` solutions. |
| `HEAD rev rot14` | `(6, 56, 5)` | `5.0` | **PROVED `MC >= 4`:** `32 / 63` `Gr(5,6)` hits; Shannon split on `v1` gives `A1(M=26)` and `B(M=24)` both proved `MC >= 3` (UNSAT `k=2` in `0.48s, 1.06s`); `C4` with `v_perp=100000` proved UNSAT (`1.16s`, plus 3/32 UNSAT at 80k); 160 `Gr(5,6)`×5-DAG SAT runs + 10 Shannon SAT runs found `0` 4-AND solutions (while sanity-check `rot16` solved in `0.53s`). |
| `HEAD rev w22` | `(7, 95, 4)` | `6.0` | **PROVED `MC >= 4`, `<=2`-int IMPOSSIBLE:** Exact involution-isomorphic to `q18` under bit reversal. **`0 / 11,811`** `Gr(4,7)` hits (`0.26s`), **`0 / 127`** 1-form divisors, **`0 / 2,667`** `Gr(2,7)` 2-form divisors; Shannon `A1(v5=1)` and `B(v5, v0)` proved `MC = 3` (`UNSAT k=2`); 16 targeted 5-AND & 4-int shear SAT runs negative (sanity `6.0 T` solved in `0.45s`). Adding unframed `R14[14..21]` bits yields **0** other conflict-free subsets of size $\le 7$ and preserves $\deg = 4$. |
| `END.restore q18` | `(7, 95, 4)` | `6.5` | **PROVED `MC >= 4`, `<=2`-int IMPOSSIBLE, `0`-HMR shear IMPOSSIBLE:** Exact involution-isomorphic to `w22`; `0 / 11,811` `Gr(4,7)` kills `2-int + 4-out` (`6.0 T`), and `0 / 2,667` `Gr(2,7)` kills `0`-HMR overwrite shear (`5.0 / 6.0 T`). Targeted `5.5 T` 2-wire shear SAT negative (sanity `6.5 T` solved in `4.83s`). |

### 4.2 `BM` (`217.00 T`) and `BM_TAIL` (`57.50 T`) Obstructions

1. **Exact Single-Row Lower Bounds:** Every `BM` row (`n=9, F=1, L=6, C=3`) achieves `7.0 T` forward (matching the ANF-degree bound) and `8.5 T` reverse (matching the exact adaptive-MDP lower bound with `CREDIT` and `pay2` proved in `neon58_main/REPORT.md` Theorem 1). Every `BM_TAIL` row (`L = 6, 5, 5, 3, 2, 0` at `C = 3`) matches its exact forward and adaptive-MDP reverse lower bounds (`8.5, 7.0, 7.0, 4.0, 3.0, 1.0`), with `j = 4, 5, 6` already having `0.00 T` reverse overhead.
2. **Zero Affine Invariants & Zero Post-Pass Gate Reductions:** Exhaustive GF(2) rank audits confirm full affine rank on all 14 `BM` rows (`16/16` each), all 6 `BM_TAIL` rows (`16/16, 14/14, 14/14, 10/10, 8/8, 4/4`), and post-`BM_TAIL` (`34/34`). Full-circuit `clifford.reduce_circuit` finds `0` products saved and `0` signs cancelled; full-domain `affine_erase` across `k = 0..9` finds `0` valid hits.
3. **Wire Borrowing (`C = 3 -> 4`) Double-Blocked on `m = 6`:**
   - Borrowing `r[22]` (`s13 = ~w21`) has a gross `C = 3 -> 4` ceiling of only `14 × 0.5 + 3 × 0.5 = 8.50 T` across `BM + BM_TAIL`, AND unlike `m = 7` (where `d * 2^12 >= 1,052,672 > 2^20`), on `m = 6` we have `d * 2^13 >= 1,056,768 < 2^21`, causing **`10` conflicts** from `(v, w20)` (requiring 6 bits `R13[16..21]`, 12 vars, `M = 1,517` for 0 conflicts!).
   - Borrowing `r[0]` (`U[0]`) has **`4,847` conflicts** from `U[1..20]` (`U[0] != U[7]` on `1,480,133 / 3,133,452` inputs).
4. **`BM_TAIL j = 3` Carry-In Mandatory:** Testing all **32** affine approximations of `MAJ(v0, v1, s3 ^ v0 ^ s2)` on `x = 1..65,536` ([`probe_j3_and_rot14_c4.py`](probe_j3_and_rot14_c4.py)) proves every affine `cin3` violates the phase margin (best worst-case margin = **`-713,964,539`** vs exact `+28,958,391`).

### 4.3 Alternative `HEAD` Architectures & `MAIN + END` Interface Obstructions

| Alternative Design | Baseline Budget Replaced | Exact Quantitative Obstruction |
|---|---:|---|
| **Design B** (`3`-row `h_B = 28 - 4v4 - 8v5`) | `21.0 T` (`init + t=17`) | `M_B(v) = -(7 - v4 - 2v5)d mod 128` has bit ANF degrees `[1, 2, 3, 2, 4, 5, 6]`; `f15_B` **conflicts** on `(v2..5, R16B[9])`; `rot16_B` proved `MC >= 4` (`0/651` `Gr(4,6)` hits); net `> 24 T > 21.0 T`. |
| **Design C1** (`2`-row `h_lin = 30 - (v >> 2)`) | `39.5 T` (`init + t=17, 16`) | `R16 in [-637, 755]` wraps 10-bit signed (`f15 = 3 T`, `unfr_s15 = 5 T`); `C_lin` requires 13 products + carries (`~46 T > 39.5 T`). |
| **Design D** (`1`-row `S = Xhi + C(v)` + `t=14`) | `69.5 T` (`HEAD - 21.5 T` for `add14`+`w22`) | Canonical `C(v)` has 9-bit ANF degrees `[5, 5, 6, 5, 5, 6, 6, 6, 4]` and `h_cut(v)` has degrees `[5, 6, 6, 5]`. Even restricting to 5-bit `u = v >> 1` (`2^17` exhaustive scan): 2 hidden ANDs reach max dim `23/32` (`0` solutions); 4 hidden ANDs give `C_even(u)` rank sum `20` (`17–18` shared ANDs unbounded-wire -> `>= 36 T` fwd+rev) + `-2v0*h_cut(u)` (`~17 T`) + 6-bit add (`~16 T`) + explicit `owed[14..15]` (`w23, w24`) & `z_sign` (`>= 10 T`) = **`>= 79 T > 69.5 T`** even before 5-wire pebbling overhead. |
| **22-bit `HEAD` reverse** / **`q_w` chain** | `~10–14 T` | Framed `r[21]` (and `r[21]^r[20]`, `r[20]^r[19]`) **conflicts** on all 4 `rot14..17`; unframed `r[21]` needs all 6 `v[0..5]` (`M = 107..111`, `> 3` hidden ANDs). `m_w22..w25` from unframed `R_t[21]` conflict or need `M = 107..426`. |
| **`END.router` 3rd free wire** (`-5.0 T`) | `5.0 T` | `r[0], r[1]` conflict from the other 28 wires; only `v[1] = q17` (`191` care states) is redundant and costs `>= 12 T` to retire & restore (`net >= +7 T`). |
