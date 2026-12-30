# InvSqrt · Rational and Padé Denominator Coordinates (`grid_pade`)

**Verdict: Negative (rigorous falsification across all tested rational / Möbius / Padé denominator-shift families).** No sub-58,000 circuit is achieved or projected. While two mathematically clean rational/Padé encodings (`P2a` exact Möbius and `L3` $\lambda=3$ scaled-root Padé) eliminate the quadratic correction table (`FIVE` + `LIFT` + `RECOVER` = 119.00 T in `fusion36`) and **pass the full 3,133,452-input 33-angle minimax LP with 6–8 fewer phase equivalents** than the control, reversible block measurements in `chair/fusion36`'s unmodified `core.Tape` assembler prove that shifting the divisor width and/or scaling by 3 adds **+340 to +550 net Toffolis** and increases minimum peak width to **$Q \ge 37$–$43$**, yielding conditional whole-circuit lower bounds of **74,000–86,000+** versus the `fusion36` control (**59,791.84** at $Q = 36$) and target (**< 58,000**).

No full KMB circuit was emitted and no `vqk` or official salt runs were executed.

---

## 1. Exact Algebraic Classification (Proved)

Using the control normalization $n = x \cdot 4^k$, $q = \lfloor \sqrt{n}/8 \rfloor \in [128, 255]$, $d = 2q + 1 \in [257, 511]$, $c = 4d$, $\Delta = n - 16d^2$, and $\varepsilon = \Delta / (16 d^2)$ ($|\varepsilon| \le 0.00780$), `MAIN` requires $U^* = 2^{27} f(\varepsilon)$ where
$$f(\varepsilon) = (1 + \varepsilon)^{-1/2} - 1 = -\frac{1}{2}\varepsilon + \frac{3}{8}\varepsilon^2 - \frac{5}{16}\varepsilon^3 + \frac{35}{128}\varepsilon^4 - \dots, \qquad \text{tol}_U \approx \frac{8}{\sqrt{1+\varepsilon}}.$$

Consider the general two-stage rational/Möbius coordinate:
1. **`DIV1`** solves $(2d + \alpha w) w = -\Delta/16$ (dividing $-\Delta/32$ by the self-shifted denominator $d + \frac{\alpha}{2} w$, yielding $v = w/d = -\frac{1}{2}\varepsilon - \frac{\alpha}{8}\varepsilon^2 - \frac{\alpha^2}{16}\varepsilon^3 + O(\varepsilon^4)$).
2. **`DIV2`** divides $w$ by the shifted denominator $d + \beta w$, yielding $y = \frac{w}{d + \beta w} = \frac{v}{1 + \beta v}$.

Expanding $y(\varepsilon)$ gives:
$$y(\varepsilon) = -\frac{1}{2}\varepsilon - \frac{\alpha + 2\beta}{8}\varepsilon^2 - \frac{\alpha^2 + 2\alpha\beta + 2\beta^2}{16}\varepsilon^3 + O(\varepsilon^4).$$

- **Quadratic ($\varepsilon^2$) cancellation** holds iff $\alpha + 2\beta = -3$. Under this condition, the cubic error simplifies to $-\frac{\alpha^2 - 1}{32}\varepsilon^3$.
- **Simultaneous quadratic + cubic cancellation** holds iff $\alpha^2 = 1$, giving **exactly two real solutions**:
  1. **`P2a` Exact Möbius** $(\alpha, \beta) = (-1, -1)$: `DIV1` is `fusion36`'s continued square root $s = d(\sqrt{1+\varepsilon}-1)$, and `DIV2` computes $y = \frac{-s}{d + s} = (1+\varepsilon)^{-1/2} - 1$ (**exact to all orders**, analytic error $0.000$ U).
  2. **`P2b` Alternate Möbius** $(\alpha, \beta) = (+1, -2)$: $w = d(\sqrt{1-\varepsilon}-1)$, $y = \frac{w}{d - 2w}$ (analytic error $-\frac{1}{32}\varepsilon^4 \le 0.015$ U; requires +1 divisor bit over `P2a` since $|\beta|=2$).
- **`P1` [1/1] Padé** $(\alpha, \beta) = (0, -3/2)$: plain linear `DIV1` ($w = -\Delta/(32d)$) + shifted `DIV2` ($y = \frac{w}{d - \frac{3}{2}w} = \frac{-\frac{1}{2}\varepsilon}{1+\frac{3}{4}\varepsilon}$). Cubic error is $+\frac{1}{32}\varepsilon^3 \le 1.996$ U (no cubic table required analytically).
- **`P4` Raw-residual shift** ($d_1 = d + \gamma \Delta$): since $\Delta / d = 16 d \varepsilon$ scales linearly with $d \in [257, 511]$, a constant $\gamma$ varies by $2\times$ across $d$, leaving $\max|\delta U| = 1016.0$ U (2,273,886 failures).
- **`P3` / `P3c` Pure `DIV1` self-shifted Padé** ($\alpha = -3, \beta = 0$): `DIV1` solves $2dw - 3w^2 + 4w^3/d = -\Delta/16$ (equivalently dividing $-\Delta/32$ by the [1/2] Padé denominator $d - \frac{3}{2}w + 2w^2/d$), keeping `DIV2` as unmodified plain 9-bit odd division by $d$ (analytic error $0.079$ U).
  - **Dyadic-scaling reduction (`L3`, $\lambda = 3$ scaled-root Padé):** Setting $u = 3w$ eliminates the non-dyadic factor of 3 from `DIV1`'s inner loop:
    $$16(d - u)^2 = 16d^2 + 3\Delta \implies u = d\left(1 - \sqrt{1 + 3\varepsilon}\right), \qquad y = \frac{u}{3d} - 2\left(\frac{u}{3d}\right)^3$$
    canceling both $\varepsilon^2$ and $\varepsilon^3$ identically (analytic error $\frac{7}{32}\varepsilon^4 \le 0.108$ U), replacing `FIVE + LIFT + RECOVER` with a 4- or 5-bit pure cubic lookup on top bits of $P$.

---

## 2. Full-Domain Numerical Screen & 33-Angle Minimax LP (Measured, $N = 3,133,452$)

All full-domain fits use the unmodified `fusion36` `MAIN` (`bm_main`), standard cyclic route, `code = (0, 1, 2)` for $k \in \{7, 8, 9\}$, and exact signed 64-bit modular error against the independent `isqrt` reference (`architecture/direct/reference.npy`, spot-checked against `numeric.reference`). Phase equivalents include the direct T (+0.25).

### 2.1 Analytic & Quantization Screen (`screen_pade.py` $\to$ [screen_analytic.json](screen_analytic.json))

| Model | $\max|\delta U|$ (ordinary) | Raw `MAIN` max ratio | Raw `MAIN` bad ($x \ge 4$) | Notes |
|---|---:|---:|---:|---|
| `P4_raw_delta_shift` | 1016.023 | 126.5006 | 2,273,886 | Falsified by $2\times$ variation in $d$ |
| `P1_pade11_exact` | 1.996 | 0.6538 | 0 | Exact [1/1] Padé |
| `P1_pade11_b7` / `b8` / `b9` | 9.783 / 5.916 / 3.919 | 1.372 / 0.971 / 0.761 | 2,256 / 0 / 10* | *10 inputs hit $U = +2^{19}$ boundary |
| `P2a_mobius_exact` | 0.000 | 0.6195 | 10* | Exact to all orders |
| `P2a_mobius_b6` / `b7` / `b8` / `b9` | 15.874 / 7.969 / 3.992 / 1.998 | 2.102 / 1.204 / 0.794 / 0.676 | 81,646 / 405 / 10* / 10* | Needs $b \ge 8$ before `DIV1`/`DIV2` rounding |
| `P2b_mobius_a1_b2` | 0.015 | 0.6195 | 10* | Strictly worse $|\beta|=2$ vs `P2a` |
| `P3_div1_quad_only` | 16.111 | 2.1641 | 88,247 | Missing cubic $-4w^3/d$ |
| `P3c_div1_quad_cubic_exact` | 0.079 | 0.6195 | 10* | Exact [1/2] Padé in `DIV1` |

### 2.2 Full Integer Recurrence + 33-Angle LP (`fit_pade_models.py`, `bench_div1_l3.py` $\to$ [fit_pade_models.json](fit_pade_models.json), [div1_l3_bench.json](div1_l3_bench.json))

| Integer Model (with tapered `mux` rounding) | OOB | `unique` (pre/post) | Raw fail | LP fail | Min Slack (ticks) | Phase Charge (eq) | Status |
|---|---:|---|---:|---:|---:|---:|---|
| `P2a_mobius_b7_f2=1` (8 bits of $s$) | 0 | 255 / 255 | 18,155 | 3,017,746 | $-1.32 \times 10^{10}$ | — | **FAIL** |
| `P2a_mobius_b8_f2=1` (9 bits of $s$) | 0 | 255 / 255 | 2,765 | 6,272 | $-3.77 \times 10^{8}$ | — | **FAIL** |
| `P2a_mobius_b8_f2=2` (9 bits of $s$) | 0 | 255 / 255 | 3,325 | 182 | $-9.29 \times 10^{7}$ | — | **FAIL** |
| **`P2a_mobius_b9_f2=2` (10 bits of $s$)** | **0** | **255 / 255** | 1,188 | **0** | **97,841,896** | **232.697144** | **PASS (all 3.13M)** |
| `P1_pade11_f5_b8_f2=2` (10 bits of $w$) | 0 | 255 / 255 | 15,142 | 2,432 | $-3.36 \times 10^{8}$ | — | **FAIL** |
| `P1_pade11_f5_b9_f2=2` (11 bits of $w$) | 0 | 255 / 255 | 8,270 | 1,401 | $-2.04 \times 10^{8}$ | — | **FAIL** |
| `P1_pade11_f5_b10_f2=2` (12 bits of $w$) | 0 | 255 / 255 | 6,454 | 216 | $-1.08 \times 10^{8}$ | — | **FAIL** |
| `L3_f3_f2=1_cub4` ($\lambda=3$, $f_1=3$) | 10 | 255 / 253 | 1,967 | 1,307,820 | $-2.11 \times 10^{9}$ | — | **FAIL** |
| **`L3_f4_f2=1_cub4_oob0` ($\lambda=3$, $f_1=4$, 4-bit cubic)** | **0** | **255 / 255** | 52 | **0** | **93,416,864** | **233.005619** | **PASS (all 3.13M)** |
| **`L3_f4_f2=1_cub5_oob0` ($\lambda=3$, $f_1=4$, 5-bit cubic)** | **0** | **255 / 255** | 23 | **0** | **130,758,503** | **230.764226** | **PASS (all 3.13M)** |

*(For `L3`, `oob = 0` is achieved with zero interior bias by giving the $|P| \ge 2^{18}$ overflow bin an explicit entry of 24 units in the cubic lookup, clamping $U \in [-520164, 524287]$.)*

---

## 3. Measured Reversible Blocks (`core.Tape` + `K.Sim` Verified)

All blocks below were compiled through `chair/fusion36`'s unmodified `core.Tape` / `core.row` / `core.plus` / `NW` assembler and verified **bit-exact** (forward output matching the integer recurrence, reverse restoring exact inputs, zero dirty scratch wires, zero measurement sign/phase errors) on $N_{\text{test}} = 16,384$ inputs (8,192 for `MUL3`) using `K.Sim`. Source: [reversible_bench.py](reversible_bench.py), [measure_div1_l3.py](measure_div1_l3.py), [reversible_bench.json](reversible_bench.json), [div1_l3_measured.json](div1_l3_measured.json), [div1_l3_bench.json](div1_l3_bench.json).

| Reversible Block | Width $Q$ | Forward (T) | Reverse (T) | Total (T) | Verification |
|---|---:|---:|---:|---:|---|
| `MUL3_17` (in-place $x \mapsto 3x \bmod 2^{17}$, 8 free) | 36 | 15.00 | 22.00 | **37.00** | `K.Sim` 8,192 |
| `MUL3_11` (in-place $x \mapsto 3x \bmod 2^{11}$, 8 free) | 36 | 9.00 | 16.00 | **25.00** | `K.Sim` 8,192 |
| `DIV2_SHIFT(b=7, f2=1)` (fails LP) | 38 / 40 | OOS / 182.00 | — / 339.38 | **521.38** ($Q40$) | `K.Sim` 16,384 |
| `DIV2_SHIFT(b=8, f2=2)` (fails LP) | 41 / 42 | OOS / 200.00 | — / 391.38 | **591.38** ($Q42$) | `K.Sim` 16,384 |
| **`DIV2_SHIFT(b=9, f2=2)` (min passing `P2a`)** | **42 / 43 / 44** | OOS / 203.00 / 203.00 | — / 398.38 / 368.12 | **601.38** ($Q43$) / **571.12** ($Q44$) | `K.Sim` 16,384 |
| `MULT_8x8_TRUNC_BOUND` (top 9 bits of $d \cdot P_{\text{hi}}$) | 44 | 70.00 | 72.00 | **142.00** | Structural bound |
| **`DIV1_L3(f=4)` (`MUL3_DELTA` + `DIV1` + `RES` + `RESTORE_Q`)** | **36 / 37 / 38** | OOS / 275.00 / 274.00 | — / 403.62 / 372.12 | **678.62** ($Q37$) / **646.12** ($Q38$) | `K.Sim` 16,384 |
| `DIV1_L3(f=3)` (fails LP) | 36 | 260.00 | 373.88 | **633.88** ($Q36$) | `K.Sim` 16,384 |
| **`DIV2_3D(f2=1)` (19-row 11-bit odd `3*d`)** | **36 / 37 / 38** | 303.00 / 161.00 / 161.00 | 310.00 / 266.62 / 226.00 | **613.00** ($Q36$) / **427.62** ($Q37$) / **387.00** ($Q38$) | `K.Sim` 16,384 |

---

## 4. Full Budget Comparison & Structural Obstruction (Conditional Projections)

Keeping `chair/fusion36`'s surrounding stages fixed as a **conditional cost assumption** (`NORM` 94.75 + `ROOT` 70.0 + `CENTRE` 18.0 + `BM_HEAD/BM/BM_TAIL` 415.25 + `END` 131.5 = **729.50 T**; `fusion36` middle `DIV1 + FOLD_K + DIV2 + FIVE + LIFT + RECOVER` = **692.50 T**):

| Architecture | Width $Q$ | Measured Middle Parts (T) | Unpriced Extra Parts (T) | Phase (eq) | Conditional Total Cost | Conditional Score Lower Bound | Budget for < 58,000 |
|---|---:|---:|---|---:|---:|---:|---:|
| **`chair/fusion36` (control, verified KMB)** | **36** | **692.50** | none (complete KMB) | 238.88 | **1,660.88** | **59,791.84** | 1,611.11 |
| **`P2a` Exact Möbius (`b=9, f2=2`)** | **43** | `DIV1` 321.5 + `DIV2_SHIFT` **601.38** + `MULT8x8` **142.0** = **1,064.88** | `s_q` prep, $1/(1+y)$ factor in uncompute, `FOLD_K`, scale decoders | 232.70 | $> 2,027.08$ | **$> 87,164$** | 1,348.84 |
| **`P2a` Exact Möbius (`b=9, f2=2`, kept across `MAIN`+`END`)** | **46** | `DIV1` 321.5 + `DIV2_SHIFT` **571.12** = **892.62** | `s_q` prep, `FOLD_K`, scale decoders (+10 wires live through `MAIN`+`END`) | 232.70 | $> 1,854.82$ | **$> 85,322$** | 1,260.87 |
| **`L3` Scaled-Root Padé (`f1=4, f2=1, cub4/5`)** | **37** | `DIV1_L3` **678.62** + `DIV2_3D` **427.62** = **1,106.24** | `MUL3_D` compute+uncompute ($\ge 50$ T), `u[0]` cleanup, `FOLD_K`, 4/5-bit cubic + 1-bit lift, scale decoders | 230.76 | $> 2,066.50$ | **$> 76,461$** | 1,567.57 |
| **`L3` Scaled-Root Padé (`f1=4, f2=1, cub5`)** | **38** | `DIV1_L3` **646.12** + `DIV2_3D` **387.00** = **1,033.12** | same unpriced parts ($\ge 95$ T) | 230.76 | $> 1,993.38$ | **$> 75,748$** | 1,526.32 |

### Why Every Rational / Padé Denominator Shift Fails the 58,000 Threshold

Three coupled mechanisms kill all variants in this family:

1. **Input-shifted `DIV2` (`P1`, `P2a`, `P2b`) hits a reversibility + width wall.** Shifting `DIV2`'s denominator to $d + \beta w$ requires $b = 9$–$10$ fractional bits of $w$ (10–12 qubits) to stay live while `DIV2` overwrites $D$ with $P$. That forces $Q \ge 43$, widens `DIV2` alone from 243 T to **571–601 T** (more than double the 119 T saved by dropping `FIVE + LIFT + RECOVER`), and still requires either an $\ge 8\times 8$ multiplier ($\ge 142$ T) to uncompute $w_{\text{hi}}$ from $(q, P)$ or carrying 10 ancillas through `MAIN`+`END` ($Q \ge 46$).
2. **Self-shifted `DIV1` (`P3c`, `L3`) hits the non-dyadic factor-of-3 wall.** In `fusion36`, the continued square root $d + s$ has coefficient $1$ and $|s| < 1$, so it never carries into $q$ (0 ancillas, 0 updates, 9-bit `DIV2`). Canceling the $\frac{3}{8}\varepsilon^2$ curvature inside `DIV1` introduces the factor **3** ($d - 3w$).
   - Keeping $d - 3W_k$ explicitly (`P3c`) requires 6–7 ancillas (overflowing 36 qubits) plus ~108 T of divisor updates and incremental cubic shifts (without overlap, static jumps at step $L$ trap non-restoring binary at dyadic boundaries; with 1-bit overlap, it reintroduces the `h`-decoder that defeated `boolean`).
   - Factoring 3 out via $u = 3w$ (`L3`) cleanly restores a coefficient-1 continued root and passes the full-domain LP with 130.8M slack (230.76 eq phase), **but** scaling $\Delta \to 3\Delta$ and $d \to 3d$ adds +2 bits to `DIV1`'s dividend, +2 overflow bits to $S$, +2 bits to `DIV2`'s divisor (11-bit `3*d`), and +1 row to `DIV2` (19 rows because $|P_{\text{L3}}| > 2^{18}$ on extreme inputs). Even before `MUL3_D`, `FOLD_K`, and the 4-bit cubic, `DIV1_L3 + DIV2_3D` already costs **1,033–1,106 T** at $Q = 37$–$38$ (vs 692.5 T in `fusion36` and 564–605 T budget for $< 58,000$). Even aggressive `fusion36`-style bundling on `DIV1_L3` and `DIV2_3D` cannot recover the $> 400$ T deficit.

---

## 5. Next Decisive Direction

Within the two-division `(DIV1, DIV2)` architecture, changing the divisor of `DIV1` or `DIV2` by a rational/Padé shift is decisively closed: any divisor wider than 9-bit odd $d$ pays more across 18–19 two-way division rows (and width $Q$) than the 119 T spent on `FIVE + LIFT + RECOVER`. A viable sub-58,000 redesign must **keep both divisions at $\le 9$-bit divisors (or eliminate one of the three divisions entirely, e.g., by changing `MAIN` or the root/normalization split)** rather than widening `DIV1`/`DIV2` divisors to absorb curvature.

---

## 6. Reproduction

Run from the workspace root in Windows PowerShell with single-threaded BLAS/OpenMP and `python -B`:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
& $py -B architecture\grid_pade\screen_pade.py
& $py -B architecture\grid_pade\fit_pade_models.py
& $py -B architecture\grid_pade\reversible_bench.py
& $py -B architecture\grid_pade\bench_div1_l3.py
& $py -B architecture\grid_pade\measure_div1_l3.py
```

All outputs are captured in `architecture/grid_pade/{screen_analytic,fit_pade_models,reversible_bench,div1_l3_bench,div1_l3_measured}.json`.
