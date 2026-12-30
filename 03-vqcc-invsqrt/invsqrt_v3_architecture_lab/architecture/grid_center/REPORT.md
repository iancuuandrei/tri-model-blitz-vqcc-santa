# InvSqrt · Quotient Encoding, Grid Partitions & Cell Centers (`grid_center`)

## Executive Verdict

**Rigorous negative result for sub-58,000 across the five tested grid/center/aliasing quotient-encoding families** relative to the verified 36-qubit control [`chair/fusion36`](../chair/fusion36/output/stages.json) (`Q = 36`, `1,422.0` expected products, `238.8844` phase equiv., score **59,791.84**, SHA-256 `117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2`). Clearing **58,000** requires total cost `< 1,611.11` T at Q36 (`-49.77` net T), `< 1,657.14` T at Q35, or `< 1,567.57` T at Q37.

Every mechanism in the cell-partition / asymmetric-center / extra-root-digit / $\alpha$-root / coarser-or-finer-grid design space was screened mathematically, verified numerically (including full-domain $N = 3,133,452$ 33-angle minimax LPs), and measured reversibly using `fusion36`'s unmodified `core.py`/`NW` compiler and `K.Sim` simulator:

| Family tested | Status | Best measured/bounded outcome | Primary obstruction |
|---|---|---|---|
| **1. Static asymmetric centers** $c_\alpha = 8q + \alpha$ ($m=7$) & even center $c = 8q$ | **PROVED + MEASURED** | Minimax linear residual $\ge \pm 1,012\text{ U}$ ($126.5\times$ tol); `DIV2` even 8-bit $q$ saves only **2.0 T** (`226` vs `228`) | Affine $s \mapsto (c-s)/c_2$ cannot cancel $f''(s)=2/s^3$; even center overflows 15-bit $\Delta$ (`32,703` at $q=255$) |
| **2. Aliasing $k=1..9$ extra root digits** into `DIV2` divisor ($m=7$) | **PROVED + MEASURED** | $k=1$ (`b1 = sign`, 0 Q): `DIV2` costs **+25.0 T** (`253` vs `228`), residual still $\pm 255.5\text{ U}$ ($32\times$ tol); zero-`H1` needs $k \ge 8$ (**Q39+**) | Destroys 1D $P$-only invariance of `H1`: spread across $q$ at fixed 12-bit $P$ is **253–508 U** ($16$–$32\times$ tol); GF(2) rank $+7$ nonlinear bits |
| **3. Finer root grids** $m \in \{8, 9, 10, 11, 12\}$ ($\alpha \in \{0,1,2\}$) | **PROJECTED (NW.plan)** | Zero-`H1` reached at $m = 11$ ($\pm 2$–$6\text{ U}$), but remaining budget for `orient + recode(8b)` is **$-101.8$ to $-126.5$ T** at Q36 (**$-66.8$ T** at Q37) | Each $+1$ in $m$ widens all 24 `MAIN` rows (`+~50 T`) + `ROOT+CENTRE` (`+20..28 T`) = `+70..78 T`, outweighing `H1`'s 119 T ceiling |
| **4. Dyadic $\alpha = 2$ continued root** ($\sqrt{c^2 + 2\Delta} - c$, $m=7$, Q36) | **MEASURED + LP** | Halves quad (`<=1024`) & cubic (`<=4`), passes LP with cubic (`227.34` phase equiv.); pure quad w/o cubic fails (`587,674` fails) | `H1` pure-quad alone costs **97.5 T** (excl. cubic/`RECOVER`), `q -> q±1` escape costs **+28.0 T** (measured), `2,398` inputs overflow 18-bit $D$ (forces 19-bit $D$) |
| **5. Coarser grid $m = 6$** ($\alpha=1$, `F1=5`, `F2=1`, Q35) & $\alpha=0$ (`DIV1_lin`, Q35) | **MEASURED (`K.Sim`) + LP** | `ROOT+CENTRE` **70 T**, `DIV1` **378.1 T**, `DIV2` **239.5 T**, `MAIN_body+tail` **290.0 T** (`C_rev=3`) all fit Q35; `H1_m6` floor **151.0 T** (excl. cubic/high/recover) $\implies$ **$\ge 58,742$** (realistic **$\ge 59,967$**) | Quad $4\times$ (`<=8192`) & cubic $8\times$ (`<=64`): `bits<=8` breaks Q35 `LIFT` width, while `bits>=7` fails full-domain LP (`582` to `3.01M` fails) & `ovU = 6..10` |

No new complete KMB circuit was emitted; no files outside `architecture/grid_center` were modified; no official salt runs were executed.

---

## 1. Exact Mathematical Derivations

Normalize $n = x \cdot 4^k \in [2^{20}, 2^{22})$, $s = \sqrt{n} \in [2^{10}, 2^{11})$, $x = 1,2,3$ mapped to `SMALL_N = (4194301, 1527887, 1600561)` at $k=8$. With $m$ variable root bits, $q = \lfloor s / 2^{10-m} \rfloor \in [2^m, 2^{m+1}-1]$, odd divisor $d = 2q+1$, cell center $c = 2^{9-m} d$, cell half-width $h = 2^{9-m}$, and $\Delta = n - c^2$ on $22-m$ signed bits. `MAIN` divides $2^m(2^{27} + U)$ by $d$ to produce $Y \approx 2^{36}/s$ within tolerance $2^{12}/s$, i.e. $|\Delta U| \lesssim 8$.

### 1.1 Chebyshev Obstruction for Static Asymmetric Centers (PROVED)
For any static center $c_\alpha(q) = 8q + \alpha$ ($\alpha \in [0,8]$) and any fixed cell-dependent divisor $c_2(q)$, the linear quotient $(c_\alpha - s)/c_2$ is affine in $s$, so $\frac{d^2}{ds^2}[c/s - (a + bs)] = 2c/s^3$. On any interval $[s_0, s_1]$ of width $W = 2h$, Chebyshev equioscillation gives exact minimax error
$$\min_{a,b}\max_{s \in [s_0, s_1]}\left|\frac{2^{27} c}{s} - (a + bs)\right| = 2^{26} c \left(\frac{1}{s_0} + \frac{1}{s_1} - \frac{2}{\sqrt{s_0 s_1}}\right) \approx \frac{2^{24} W^2}{c^2}.$$
At $m=7$ ($q=128$, $s \in [1024, 1032]$), this evaluates to **$\pm 1,012.1$ to $\pm 1,020.0$ U** (**$126.5\times$ to $127.5\times$ tolerance**) for every $\alpha \in [0,8]$ ([`screen_all.json`](screen_all.json)). Moving $\alpha$ away from $4$ increases the raw uncentered residual from $2,040\text{ U}$ up to $8,128\text{ U}$ at $\alpha \in \{0, 8\}$.

### 1.2 $\alpha$-Parametric Dyadic Continued Root Identity (PROVED)
Solving the continued square root $W = \sqrt{c^2 + \alpha \Delta} - c$ with $\tau = -W/(\alpha c)$ yields $n/c^2 = 1 - 2\tau + \alpha \tau^2$ (independent of $d$) and
$$\frac{c}{\sqrt{n}} = (1 - 2\tau + \alpha\tau^2)^{-1/2} = 1 + \tau + \frac{3 - \alpha}{2}\tau^2 + \frac{5 - 3\alpha}{2}\tau^3 + \frac{35 - 30\alpha + 3\alpha^2}{8}\tau^4 + \cdots$$
- $\alpha = 0$ (`new_linear`): $+1.5\tau^2 + 2.5\tau^3$
- $\alpha = 1$ (`fusion36`): $+1.0\tau^2 + 1.0\tau^3$
- **$\alpha = 2$ (dyadic `2*Delta` wire shift, 0 T multiply, 0 non-dyadic scaling loss)**: $+\mathbf{0.5\tau^2} - \mathbf{0.5\tau^3} - 1.625\tau^4$. Halves both quadratic and cubic curvature vs `fusion36`.
- $\alpha = 4$: $-0.5\tau^2 - 3.5\tau^3$ (strictly worse cubic than $\alpha=2$).
- $\alpha = 3$ (tested in `neon_approx`): $0\tau^2 - 2\tau^3$, but incurs `MUL3`, $+3$ live wires, and $3/4$ non-dyadic tolerance loss.

### 1.3 Constant-Width Top-Bit Recoding Across General $m$ (PROVED)
At every $m \in \{5..12\}$, total live wires before `MAIN` remain constant (`ROOT+CENTRE`: $m + (22-m) + 5 = 27$; `DIV1`: $27 + F_1$; `DIV2`: $m + (25-m) + 1 + 3 + F_2 = 29 + F_2$; `H1`: $m + (26-m) + 3 = 29$). In `MAIN`, recoding the top $r_{\text{rec}} = m - 3$ bits of $Y$ onto $q$ (generalizing `fusion36`'s 4-bit recode `w22..w25 <-> v[3..6]` in `endpoint.py`) keeps live wires constant at $34$ for Q36 (or $r_{\text{rec}} = m - 2$ gives $33$ live wires for Q35, $C_{\text{fwd}}=2, C_{\text{rev}}=3$). However, all 24 non-restoring `MAIN` rows still execute at divisor width $m+2$ (`24-m` full rows + `m` tail rows).

---

## 2. Measured Reversible Costs & Full-Domain Numerical Results

All reversible measurements use `fusion36`'s unmodified `core.py`/`NW`/`root.py` on 1 CPU thread (`python -B`), and `K.Sim` checks verify forward arithmetic, reverse restoration, zero ancilla dirt, and zero uncancelled phase signs.

### 2.1 Measured Reversible Primitives (`exp_deep_results.json`, `exp_lp_clean.json`, `exp_bounds_closure.json`)
| Primitive / Block | Width | Measured Fwd | Measured Rev | Measured Total | Verification |
|---|---:|---:|---:|---:|---|
| `DIV2` 9-bit odd $d = 2q+1$ (control) | Q36 | 114.0 | 114.0 | **228.0 T** | `core.py` row compiler |
| `DIV2` 8-bit even $q$ (shifted center $c=8q$) | Q36 | 113.0 | 113.0 | **226.0 T** (`-2.0 T`) | Constant `ONE` LSB in $2q+1$ was already free in exact rows |
| `DIV2` 10-bit $b_1$-aliased (`[1,q6..q0,b1,1]`) | Q36 | 124.0 | 129.0 | **253.0 T** (`+25.0 T`) | `core.py` row compiler |
| $\alpha=2$ cell-escape `q -> q±1` (8-bit inc/dec) | Q36 | 7.0 | 7.0 | **28.0 T** ($4\times$ fwd/rev) | `core.py` (`peak = 34`) |
| $\alpha=2$ pure-quad `H1` (`m=7, k_top=11`, no cubic/`RECOVER`) | Q36 | 45.0 | 52.5 | **97.5 T** | `core.py` (`k_top=10`: `105.0 T`) |
| `DIV1_lin` (`m=6, alpha=0, F1=5`, 20-bit $D$) | Q35 | 118.0 | 134.5 | **259.5 T** (`+7 T` rem) | `core.py` (`peak = 35`); `4,289` inputs overflow 19-bit $D$ |

### 2.2 Aliasing Extra Root Digit $b_1$ Breaks 1D Invariance (MEASURED, `exp_bounds_closure.json`)
Dividing $D = 2^{15}(c-s)$ by $d_{\text{eff}} = d + \gamma(2b_1 - 1)$ yields residual $H_{\text{new}} = 2^{27}\frac{t(t - \gamma/d)}{(1-\sigma t)(1-\sigma\gamma/d)}$, whose linear term $-\gamma/d$ depends directly on $d$:
- At $\gamma = 0.5$: $H_{\text{new}} \in [-128, 1020]$; at fixed top 12 bits of $P$, spread across different $q$ reaches **253 U** ($15.8\times$ total $\pm 8$ tolerance span).
- At $\gamma = 1.0$: $H_{\text{new}} \in [-511, 1]$; spread across $q$ at fixed 12-bit $P$ reaches **508 U** ($31.8\times$ tolerance span), GF(2) rank rises from 27 (inputs) to 34 (union, +7 nonlinear bits).
- Eliminating `H1` completely while holding `MAIN` at $m=7$ requires $k \ge 8$ extra root digits in `DIV2`, pushing `DIV2` width to **Q39–Q40** (`screen_exact.json`).

### 2.3 Finer & Coarser Root Grids ($m \in \{5..12\}$) — Calibrated NW.plan Budgets (`screen_exact.json`)
Model calibration against actual `fusion36` (`m=7, a=1, Q=36`): `ROOT+CENTRE` `88.0` (actual `88.0`), `DIV1_lin` `259.0` (actual `259.0`), `MAIN_body` `240.5` (`237.25`), `MAIN_tail` `76.0` (`75.75`), `DIV2` `249.5` (`243.0`), `DIV1_sqrt` `335.5` (`321.5`). Remaining budget below includes an optimistic `-20.5 T` (`a=1,2`) / `-12.5 T` (`a=0`) `fusion36` bundle credit and fixes `NORM(94.75) + FOLD_K(9) + END_non_rec(111) + init(11) + phase(238.88) = 464.63 T` (at Q36):

| $(Q, m, \alpha)$ | `RC` | `DIV1` | `DIV2` | `MAIN` adders | Max lin. err (U) | Budget left for `orient + recode + H1` to hit 58k |
|---|---:|---:|---:|---:|---:|---:|
| `(36, 7, 1)` control | 88.0 | 335.5 | 249.5 | 382.0 | $\pm 1020$ | `112.2 T` (actual `165.0 T` $\implies$ `59,791.84`) |
| `(36, 8, 0)` | 108.0 | 267.0 | 258.5 | 433.0 | $\pm 384$ | `92.5 T` (must pay 5b `orient+rec` $\ge 55\text{ T}$ + quad `<=768`) |
| `(36, 9, 0)` | 130.5 | 270.0 | 260.5 | 488.0 | $\pm 96$ | `10.0 T` (raw `-2.5 T`) — **eliminated** |
| `(36, 10, 2)` | 155.5 | 273.0 | 255.0 | 547.0 | $\pm 8$ | `-63.3 T` (Q37: `-31.3 T`) — **eliminated** |
| `(36, 11, 0/1/2)` | 183.0 | 253–257 | 242.0 | 591.0 | $\pm 2$–$6$ (**0 `H1`**) | **`-101.8` to `-114.0 T`** (Q37: `-66.8` to `-79.6 T`) — **eliminated** |
| `(35, 6, 1)` | 70.0 | 376.5 | 239.5 | 329.0 | $\pm 4096$ | `198.0 T` (incl. `orient+rec(4b)` ~46 T $\implies$ `~152 T` for `H1` + Q35 `NORM` penalty!) |

### 2.4 Decisive Measured Test: Coarser Grid `m = 6, alpha = 1, F1 = 5, F2 = 1` on Q35 (`exp_m6_q35_results.json`)
We compiled and simulated `m=6` directly on **Q = 35** via `core.py` + `K.Sim` (2,048 inputs, fwd + rev, zero dirt/sign errors):
- **`ROOT6 + CENTRE6` (MEASURED + `K.Sim`)**: **70.00 T** (`27+27+8+8`, peak 35)
- **`DIV1_M6 (F1=5)` (MEASURED + `K.Sim`)**: **158.00 fwd + 205.125 rev** (+ ~15 T low-bit restore = **378.125 T**, peak 35; `C = 3` at `F1 = 5`)
- **`DIV2_M6 (F2=1)` (MEASURED + `K.Sim`)**: **117.00 fwd + 117.50 rev** (+ ~5 T low-bit restore = **239.50 T**, peak 35)
- **`MAIN_body + MAIN_tail (m=6)` (MEASURED)**: **290.00 T** with `C_rev = 3` (`105 + 127.5 + 27 + 30.5`) or **321.625 T** with `C_rev = 2` (peak 35)
- **`H1_M6` folded XOR-triangle (`depth=15`, MEASURED)**:
  - `bits = 7` (`n_carry=3, high=2`) and `bits = 8` (`n_carry=2, high=3` needed for 5-bit carry $H_1 \le 8192$) **EXCEED Q = 35** during `LIFT` (`NW.hybrid_add` runs out of clean wires); on Q36 their quad+upper-LIFT subtotals alone are **139.5 T** and **135.0 T** (before 6-bit cubic, `high` generation, lower `LIFT` carries, and `RECOVER`).
  - Only `bits = 9` (`n_carry=2, high=2`) fits Q35, costing **151.0 T** (`135.0` quad + `16.0` upper LIFT) **before** cubic, `high` generation, lower `LIFT`, and `RECOVER`.

**Complete Q35 Audit for `m = 6, alpha = 1, F1 = 5` (Distinguishing Measured vs Projected):**
- Measured blocks: `NORM_Q35` (`97.75`, from `new_m6/norm_q34_35_proof.json`) + `ROOT+CENTRE` (`70.0`) + `DIV1` (`378.125`, optimistic w/ `-14 T` bundle = `364.125`) + `DIV2` (`239.5`, optimistic w/ `-6.5 T` bundle = `233.0`) + `H1_B9_floor` (`151.0`, **strict floor** excl. cubic/high/recover) + `MAIN_body+tail` (`290.0`, `C_rev=3`) = **1,205.88 T** (optimistic) / **1,226.38 T** (raw measured).
- Projected unchanged blocks: `FOLD_K` (`9.0`) + `BM_HEAD` (`~93.0`, 4 prefix rows of width 9 + 4b orient + init) + `END` (`131.5`, same 4b recode) + `Phase` (`~239.0`, 33 rot + 1 T) = **472.50 T**.
- **Strict optimistic lower bound (even with ZERO cubic/high/recover in `H1`)**: $35 \times (1,205.88 + 472.50) = 35 \times 1,678.38 = \mathbf{58,743} > 58,000$. Including a realistic $\ge 35\text{ T}$ for 6-bit cubic (`|cub|<=64`), `high` population, and `RECOVER` yields **$\ge 59,968$** (worse than `fusion36`'s `59,791.84`).

### 2.5 Full-Domain ($N = 3,133,452$) 33-Angle Minimax LP Verification (`exp_lp_clean.json`, `exp_m6_q35_results.json`)
| Config | Bit-exact `DIV1`/`DIV2`? | `ovD` / `ovU` | Max $|U_{\text{err}}|$ | LP Pass? | Failing $x$ | Min slack (ticks) | Phase equiv. |
|---|---|---:|---:|---|---:|---:|---:|
| `m=7, a=1, ideal H1+cub` (control) | ideal `D`, `f2=3` | 0 / 0 | 7.00 | **PASS** | 0 | 226,347,362 | 227.107 |
| `m=7, a=2, pure quad (no cubic)` | ideal `D`, `f2=3` | 2,398 / 10 | 9.00 | **FAIL** | 587,674 | $-1.43\times 10^9$ | — |
| `m=7, a=2, quad + cubic` | ideal `D`, `f2=3` | 2,398 / 10 | 6.85 | **PASS** | 0 | 218,506,836 | 227.342 |
| `m=6, a=1, ideal H1+cub` | ideal `D`, `f2=3` | 0 / 0 | 7.00 | **PASS** | 0 | 238,200,106 | 226.767 |
| `m=6, a=2, quad + cubic` | ideal `D`, `f2=3` | 4,478 / 0 | 6.47 | **PASS** | 0 | 242,648,149 | 226.643 |
| `m=6, a=1, F1=5, F2=1, b=7, d=15, clk=6` | **bit-exact** | 0 / 8 | 9.54 | **FAIL** | 582 | $-1.60\times 10^8$ | — |
| `m=6, a=1, F1=5, F2=1, b=8, d=15, clk=5` | **bit-exact** | 0 / 8 | 13.67 | **FAIL** | 2,967,102 | $-5.60\times 10^{10}$ | — |
| `m=6, a=1, F1=5, F2=1, b=9, d=15, clk=5` | **bit-exact** | 0 / 10 | 20.67 | **FAIL** | 3,013,574 | $-7.54\times 10^{10}$ | — |

At `m=6, F1=5`, `b=7..9` fail because the steeper slope $2|P|/2^{25} \le 2^{-5}$ requires `b <= 6` (`n_top >= 14`) and `n = 2^{20}` hits $U = 2^{20}$ (`ovU = 6..10` overflows 21-bit signed $U$). Even `m=7, a=2` with Chebyshev slope tweak `c1 = 2^-17` (no cubic) drops `max_U_err` to `6.27` on a 120k sample (`exp_bounds_closure.json`), but its reversible overhead (`+28 T` `q` escape + 19-bit `D` + `97.5 T` pure-quad `H1` before `RECOVER`) still exceeds `fusion36`.

---

## 3. Caveats, Unknowns & Next Decisive Test

- **What is proved/measured:** Static center Chebyshev obstruction; `DIV2` even-center (`-2 T`), $b_1$-aliased (`+25 T`), `q±1` escape (`+28 T`), `m=7, a=2` pure-quad `H1` (`97.5 T`), `m=6` Q35 `ROOT+CENTRE` (`70 T`), `DIV1(F1=5)` (`378.1 T`), `DIV2(F2=1)` (`239.5 T`), `H1_B9` floor (`151.0 T`), `MAIN_body+tail` (`290.0 T`), `DIV1_lin` (`259.5 T`), and all full-domain LP outcomes above.
- **What remains projected/unknown:** Exact hand-bundled `BM_HEAD`, `FOLD_K`, and `END` for `m != 7` (assumed near `fusion36` control costs); whether a non-three-pass architecture that eliminates `DIV2` or `MAIN` altogether (rather than tuning the cell grid of the `ROOT -> DIV1 -> DIV2 -> H1 -> MAIN` 3-pass skeleton) can break the `70..78 T` per-bit `MAIN` scaling law.
- **Next decisive test:** Stop varying $(m, c, \alpha, b_1)$ inside the 3-pass `DIV1 + DIV2 + MAIN` skeleton—the `MAIN` width penalty ($\sim 50\text{ T}$ per bit of $d$) vs `H1` curvature growth ($4\times$ per $-1$ bit of $d$) locks `fusion36`'s `m=7, alpha=1` at a tight local optimum near `59.8k`. The next decisive direction to clear `58,000` must eliminate a pass or replace `DIV1 + H1` directly without widening `d` (e.g., paired reciprocal transitions as in `architecture/reciprocal`, or fusing `H1` into `MAIN`'s sliding dividend without materializing an explicit quadratic register).

## 4. Reproduction

All scripts run single-threaded (`OPENBLAS/MKL/OMP/NUMEXPR_NUM_THREADS=1`, `python -B`, `< 200 MiB` RAM):

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
& $py -B architecture\grid_center\screen_all.py
& $py -B architecture\grid_center\screen_exact.py
& $py -B architecture\grid_center\exp_deep_candidates.py
& $py -B architecture\grid_center\exp_lp_clean.py
& $py -B architecture\grid_center\exp_m6_q35_and_bounds.py
& $py -B architecture\grid_center\exp_bounds_closure.py
```
