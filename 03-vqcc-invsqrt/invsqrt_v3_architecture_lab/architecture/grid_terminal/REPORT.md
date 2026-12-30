# InvSqrt · Terminal Curvature Fusion & Quotient Encoding (`grid_terminal`)

**29 December 2026 · Independent exploration against `fusion36` Q36 control (`59,791.84`)**

## Executive Verdict

**Honest negative result for sub-58,000 via post-`DIV2` terminal curvature fusion, paired with one verified reversible Q36 building block (`-11.25 T` inside `MAIN`).**

Eliminating `FIVE` (`84.25 T`) + `LIFT` (`26.75 T`) + `RECOVER` (`8.00 T`) = **`119.00 T`** and keeping `reg[0]` clean until row `t = 0` of `MAIN` saves **`130.25 T` gross** on `36` qubits (measured bit-exact on `Tape(36)` and verified on `K.Sim` over 507 inputs). Reaching `< 58,000` at `Q = 36` requires `> 49.7733 T` net savings (`59,791.84 -> < 58,000`), leaving a complete two-way budget of **`80.48 T`** (or `~93 T` optimistic if rotation margin also improves) to supply the quadratic+cubic curvature $\Delta y(q, P) = \frac{128}{d}\left(\frac{P^2}{2^{25}} + \frac{(2P)^3}{2^{54}}\right) \in [0, 1024]$.

Every explored terminal / phase-domain / modified-`MAIN` curvature fusion runs into a hard structural wall that pushes complete two-way cost above the `80.48 T` sub-58k budget (and mostly above the `130.25 T` break-even):

1. **Pure weighted-digit re-weighting of `y_lin` (33 rotations):** Infeasible by **254×** (`min_rel = 254.25`).
2. **Separate weighted-digit phase channel (`y_lin << k` + `Delta_y << k`, no addition):** Blocked by a **Rotation-Count Wall**. Precision requires at least 9-bit `Delta_y` (`step = 2`, `rel = 0.9951`; `step = 4` fails at `rel = 1.4342`). Shifting 9 bits across `k in 0..9` adds **18 extra arbitrary `ZP` rotations** (`R = 51`), raising rotation synthesis alone by **`+119.52 T`** (`238.63 -> 358.16 T`, already `>= 59,406` at `Q = 36` before computing or routing a single curvature bit).
3. **Post-`MAIN` terminal addition (`y_lin += Delta_y`, keeping `R = 33`):** Measured two-way addition alone (`NW` split adder + upper incrementer at `C = 2/3`) costs **`46.00–49.25 T`** on 22b `reg` (**`52.25–55.50 T`** on 25b `word`) even with a free oracle for `Delta_y`. Materializing 9–10b `Delta_y` across `MAIN` blows width to `Q = 43–44` (`score >= 67,370`); reconstructing `Delta_y` after `MAIN` from `(y_lin, q)` requires 17 top bits of `y_lin` (`y_lin >> 12` fails by `4.60×`) plus squaring and `1/d` scaling (`> 120 T` two-way, total `> 166 T` > `130.25 T`).
4. **Inline `MAIN` curvature injection & curved divisor `d' = d(1 + 2 eps_tilde)`:**
   - Bit-injection of `h(P)` at `BM` rows `t = 10..0` fails on **two walls**: (a) 10-bit signed window overflow at `d = 511` (`31–67` overflows in a 12k sample), and (b) `BM_HEAD` (`t = 16..13`) overwrites `P[12..18]` before `BM` reaches `t = 10`.
   - Curved divisor `d' = d(1 + 2 eps_tilde)` on 5-bit `P` cells cancels $\delta \tilde{\varepsilon}$ identically, leaving $O(\delta^2) \le 2^{-26}$, but rounding $d(1+2\tilde{\varepsilon})$ to 9 bits leaves $|\delta \rho / d| \le 2^{-22}$ (`4×` over tolerance); keeping 2–3 fractional bits widens the divisor to `11–12` bits (`Q >= 39` and `~+115 T` in `MAIN`).
5. **5-bit `q` control cells (`q_hi = (q - 128) >> 2`, 32 cells):** Constant `1/d_cell` fails (`rel = 3.1063`, max error `18.2` units of `y`). Adding linear `dq = q & 3` passes (`rel = 0.9456`, matching exact `1/d`), but still requires full 9–10b `Delta_y` synthesis and 22–25b addition into `y_lin`.

**Positive partial-savings lead identified (projected `~23–27 T` saved, `~58,850` at Q36 — not sub-58k):**
`hsearch(depth=12)` produces an **even** `h(P)` (`U[0] = 0`) and passes on `x >= 16` (`rel = 0.9148`, `margin = 144.6M`). Because `U[0] = 0` keeps `reg[0]` free through `BM_HEAD` and `BM[12..1]`, it directly unlocks the **measured `11.25 T` `MAIN` clean-wire bonus** plus `~12–16 T` from 1-bit narrower `FIVE` adders, if `k = 9` (`x = 4..15`) and `idle.py` are re-fitted without touching `reg[0]` before `t = 0`.

---

## 1. Exact Mathematical Formulation & Target Budget

In `fusion36` (`architecture/chair/fusion36/output/stages.json`), after `NORM + ROOT + CENTRE + DIV1 + FOLD_K + DIV2` (`756.25 T` post-simplify, `762.25 T` raw `Tape`), live state is `29` qubits (`3` scale `F`, `7` root `v = q - 128` with odd divisor `d = 2q + 1 in [257, 511]`, `19` signed `DIV2` quotient `P in [-2^18, 2^18)`), leaving `7` clean ancillas on `Q = 36`.

With $\varepsilon = \frac{\sqrt{n} - 4d}{4d} \approx -\frac{2P}{2^{27}} \in [-2^{-8}, 2^{-8}]$, the target quotient word before `k`-shifting (`router.py`) is:
$$Y_{\text{target}}(q, P) = \frac{2^{34}}{d}\left(1 + \frac{2P}{2^{27}} + \frac{h(P)}{2^{27}}\right) = \underbrace{\frac{2^{34} + 2^8 P}{d}}_{y_{\text{lin}}} + \underbrace{\frac{128 \cdot h(P)}{d}}_{\Delta y(q, P)}, \quad h(P) = \frac{P^2}{2^{25}} + \frac{(2P)^3}{2^{54}} \in [-2, 2048].$$

Key exact invariant: tolerance in units of $y$ (before $\ll (28 + k)$) is $\text{tol}_y(d) = \frac{1024}{d} \in [2.004, 3.984]$, so the dynamic-range-to-tolerance ratio is **independent of $d$**:
$$\frac{\max \Delta y(d)}{\text{tol}_y(d)} = \frac{128 \cdot 2048 / d}{1024 / d} = 256.$$
Thus $\Delta y$ needs at least $\log_2(256) \approx 8$–$9$ bits of information everywhere, and $h(P)$ cannot lose more than `~±2` in `U`-units without violating tolerance after `DIV1/DIV2/MAIN` rounding.

### Verified Control vs. Sub-58k Budget (`Q = 36`)

| Component | `fusion36` control (measured) | Linear `MAIN`, delayed `reg[0]` (measured) | Delta |
|---|---:|---:|---:|
| Front end (`NORM..DIV2`, post-simplify) | `756.25 T` | `756.25 T` | `0.00 T` |
| Curvature (`FIVE 84.25 + LIFT 26.75 + RECOVER 8.00`) | `119.00 T` | `0.00 T` | **`-119.00 T`** |
| `BM_HEAD` (`t = 16..13`) | `102.25 T` | `100.00 T` | **`-2.25 T`** |
| `BM` (`t = 12..0`) | `237.25 T` | `228.25 T` | **`-9.00 T`** |
| `BM_TAIL` (`j = 1..7`) | `75.75 T` | `75.75 T` | `0.00 T` |
| `END` (`digits + class + router + undigits`) | `131.50 T` | `131.50 T` | `0.00 T` |
| Phases (`33 ZP + 1 direct T`) | `238.8844 T` | *(needs curvature)* | — |
| **Total equivalents / Score (`Q = 36`)** | **`1660.8844 T` / `59,791.84`** | **`1291.75 T` arith** (gross `-130.25 T`) | **Budget for `< 58k`: `<= 80.48 T`** |

*(Evidence: `rev_experiment.py` / `rev_experiment.json`. On `K.Sim` over `N = 507` inputs `x >= 256`, the Linear `MAIN` circuit with `reg[0]` delayed until `t = 0` matches `numeric.main(q, 2*P)` on all 22 `reg` bits and restores all 22 `x` wires, all 14 scratch wires, and zero phase sign on peak `Q = 36`.)*

---

## 2. Precision Floor & Rotation-Count Measurements

All LP tests use exact `scipy.optimize.linprog` (HiGHS) cutting-plane minimax on `N = 12,490` stratified inputs for `x >= 16` (`k in 0..8`) with pure dyadic shift `w = y << k` (`decisive_bounds.py` / `decisive_bounds.json`). Note: `x = 4..15` (`k = 9`) in `fusion36` uses `FOLD_K`'s `D ^ 2` perturbation (`D = 131069` at `x = 4`) cancelled specifically by `router.py`'s `extra << 11` parity; isolating `x >= 16` exposes the true mathematical precision floor without that control-specific artifact.

| Family / Encoding (`x >= 16`, `w = y << k`) | Status | `min_rel` | Sample margin (ticks) | `R` (arb `ZP`) | `rot_T` | `dT` vs control (`238.63 T`) |
|---|---|---:|---:|---:|---:|---:|
| Control `h_ctrl` (`depth=13`, no idle) | PASS | `0.9732` | `158,452,399` | `33` | `229.23` | `-9.40` |
| `hsearch(depth=12)` (even `h`, shift `-3`) | **PASS** | `0.9148` | `144,613,475` | `33` | `229.84` | `-8.79` |
| `hsearch(depth=11)` (shift `-8`) | **FAIL** | `1.2090` | — | `33` | — | — |
| `h_exact(P >> 7)` (12b `P`) | PASS | `0.8964` | `332,102,689` | `33` | `224.30` | `-14.33` |
| `h_exact(P >> 8)` (11b `P`) | PASS (`8` oob*) | `0.9425` | `293,410,798` | `33` | `225.13` | `-13.51` |
| `h_exact(P >> 9)` (10b `P`) | **FAIL** | `1.0613` | — | `33` | — | — |
| Cheb PWL on 5-bit `P` cells (`b = 5`, 32 cells) | PASS | `0.9049` | `304,329,544` | `33` | `224.88` | `-13.75` |
| Cheb PWL on 4-bit `P` cells (`b = 4`, 16 cells) | **FAIL** | `1.1874` | — | `33` | — | — |
| `y_lin` + 33 angles alone (`explore_encodings.py`) | **FAIL** | `254.2466` | — | `33` | — | — |
| `y_lin + round(dy, step=1)` (10b add) | PASS | `0.9461` | `260,552,442` | `33` | `225.92` | `-12.72` |
| `y_lin + round(dy, step=2)` (9b add) | PASS | `0.9955` | `153,207,672` | `33` | `229.46` | `-9.18` |
| `y_lin + round(dy, step=4)` (8b add) | **FAIL** | `1.6237` | — | `33` | — | — |
| `y_lin + dy(5b q-cell const 1/d_cell)` | **FAIL** | `3.1063` | — | `33` | — | — |
| `y_lin + dy(5b q-cell linear in dq)` | PASS | `0.9456` | `264,758,844` | `33` | `225.81` | `-12.82` |
| `y_lin` + `18` extra `ZP` (`step=1`, `k=0..8`) | PASS (`10` oob*) | `0.7795` | `280,892,374` | `51` | `352.86` | **`+114.22`** |
| `y_lin` + `17` extra `ZP` (`step=2`, `k=0..8`) | PASS (`10` oob*) | `0.9951` | `167,953,499` | `50` | `350.93` | **`+112.30`** |
| `y_lin` + `18` extra `ZP` (`step=2`, `k=0..9`, `true_bounds.py`) | PASS (`10` oob*) | `0.9942` | `167,953,499` | `51` | **`358.16`** | **`+119.52`** |
| `y_lin` + `16` extra `ZP` (`step=4`, `k=0..8`) | **FAIL** | `1.4342` | — | `49` | — | — |
| `y_lin` + `19` extra `ZP` of `h(P)` (no `1/d`) | **FAIL** | `209.2696` | — | `52` | — | — |
| `y_lin + h(P) * const` (no `q` dependence) | **FAIL** | `56.9781` | — | `33` | — | — |

*\*Note on `oob`: on 8–10 inputs at `q = 255, P < 0`, `y_lin` dips down to `33,554,319 < 2^25 = 33,554,432`, breaking `fusion36`'s bit-25=1 assumption in `endpoint.py` unless offset upward (which is itself capped by `y_true max = 67,108,863 = 2^26 - 1` at `q = 128, P > 0`).*

---

## 3. Complete Two-Way Score Bounds by Mechanism

| Mechanism | Status | Peak `Q` | Arith `T` (two-way) | Phase `T` | Complete Score Bound | Gap vs `< 58,000` |
|---|---|---:|---:|---:|---:|---:|
| **`fusion36` control** *(measured)* | PASS | `36` | `1422.00` | `238.88` | **`59,791.84`** | `+1,791.84` |
| **Linear `MAIN` + free curvature oracle** *(measured)* | *(upper bound)* | `36` | `1291.75` | `238.88` | `55,102.84` *(uncorrected)* | `80.48 T` budget |
| **1. Separate weighted-digit phase channel (`step=2`, `k=0..9`)** *(proved + measured lower bound)* | PASS (with `oob` fix) | `>= 36` | `>= 1291.75` *(+0 compute, +0 route)* | `>= 358.41` (`51 ZP + 1 T`) | **`>= 59,406`** *(realistic w/ `>=36 T` routing & `>=30 T` compute: `> 61,780`)* | **Impossible** (`>= +1,406` even w/ free oracle) |
| **2. Post-`MAIN` terminal add (`y_lin += Delta_y`, 9b `step=2`, materialized across `MAIN`)** *(measured add + width)* | PASS | `>= 43` | `>= 1337.75` (`+46.00 T` add only) | `~229.71` | **`>= 67,401`** *(before computing `Delta_y`)* | **Impossible** (`>= +9,401`) |
| **3. Post-`MAIN` terminal add (`y_lin += Delta_y`, 9–10b, recomputed from `(y_lin, q)` at `Q = 36`)** *(measured add + projected compute)* | PASS | `36` | `1291.75 + 46..55.5` add `+ >120` compute/uncompute `> 1458` | `~226–230` | **`> 60,600`** *(projected)* | Fails break-even (`> 130.25 T` total) |
| **4a. Inline `h_t` bit-injection in `MAIN` (`t = 10..0`)** *(falsified)* | **FAIL** | `>= 41` if `P` kept | — | — | Overflows 10-bit window at `d = 511` (`31–67` hits); `BM_HEAD` destroys `P[12..18]` | Falsified |
| **4b. Curved divisor `d' = d(1 + 2 eps_tilde)` on 5b `P` cells** *(derived + projected)* | **FAIL** at 9b; PASS at 11–12b | `>= 39` | `~1292 + 115` wider `MAIN` `+ >35` setup `> 1442` | `~230` | **`> 65,200`** *(projected)* | Fails width & `MAIN` row cost |
| **5. Hybrid `hsearch(depth=12)` + delayed `reg[0]`** *(measured `MAIN` bonus + sample LP; projected `FIVE`)* | Sample PASS (`x>=16`) | `36` | `~1395–1399` *(projected `-11.25` `MAIN`, `-12..-16` `FIVE`)* | `~230–239` | **`~58,500–58,950`** *(projected, not built)* | Partial (`~23–27 T` vs `49.77 T` needed) |

### Why Each Wall Is Fundamental (Exact Assumptions & Proofs)

- **Why a separate weighted-digit phase channel cannot share `y_lin`'s 33 `ZP` gates (Proved):** Applying $\exp(i\theta (y_j + c_j))$ has three distinct eigenvalues $\{1, e^{i\theta}, e^{2i\theta}\}$, while any single `ZP` gate on one qubit has only two. Splitting via $y_j + c_j = (y_j \oplus c_j) + 2(y_j \land c_j)$ forces carry propagation (i.e., binary addition `y_lin + Delta_y`). Without addition, any separate curvature word spanning dynamic range `256` with accuracy `<= 1`–`2` needs at least 9 binary levels (`step=2`); shifting by `k in 0..9` touches `9 + 9 = 18` distinct non-Clifford rotation positions (top bit `2^9 << 9 = 2^{18}` sits at `2^{46}` ticks, 15 bits below `T = 2^{61}` — zero Clifford/T overlap). Arbitrary non-dyadic weights `{w_m}` perform strictly worse (up to `10 * M` distinct `2^k w_m` angles). Under Kickmix's `HMR` model, `ZP` gates cannot be Z-conditioned on `x`-dependent data, so all 18 extra `ZP` gates execute with probability `1.0`, costing **`+119.52 T`** on rotations alone.
- **Why post-`MAIN` recomputation is strictly harder than pre-`MAIN` `FIVE/LIFT/RECOVER` (Measured + Proved):** Before `MAIN`, `h(P)` depends **only on `P`** (zero `d` dependence), is added into a 19-bit register while `P` is live, and exploits the signed-digit identity $(1-2z_i)(1-2z_j) = 1 - 2(z_i \oplus z_j)$ to eliminate all quadratic `AND` gates. After `MAIN`, `P` has been overwritten by `y_lin`, `Delta_y = 128 h(P)/d` depends jointly on `(q, P)`, recovering `P` to within `±128` (`h(P >> 9)` fails!) requires 17 top bits of `y_lin` (`y_lin >> 12` has `max |dy_err|/tol_y = 4.60`), and adding 9–10b `Delta_y` into 22–25b `y_lin` already consumes **`46.00–55.50 T`** (measured on `Tape`) before any synthesis or uncomputation of `Delta_y`.
- **Why curved-divisor algebraic identity fails at `Q = 36` (Proved):** Decomposing $\varepsilon = \tilde{\varepsilon} + \delta$ with 5-bit `P` cells ($|\delta| \le 2^{-13}$) gives the exact identity
  $$\frac{1}{1+\varepsilon} - \frac{1 - \varepsilon + 2\tilde{\varepsilon} - \tilde{\varepsilon}^2 + \tilde{\varepsilon}^3}{1 + 2\tilde{\varepsilon}} = \frac{\delta^2 + \delta\tilde{\varepsilon}^2 - \tilde{\varepsilon}^4 - \delta\tilde{\varepsilon}^3}{(1+\varepsilon)(1+2\tilde{\varepsilon})},$$
  cancelling $\delta\tilde{\varepsilon}$ identically with $|\delta^2| \le 2^{-26}$. However, the divisor $d(1 + 2\tilde{\varepsilon}) = \hat{d} + \rho$ is non-integer: rounding to 9-bit integer $\hat{d}$ ($|\rho| \le 0.5$) injects $-\delta \cdot (\rho/\hat{d})$ of magnitude up to $2^{-13} \cdot 2^{-9} = 2^{-22}$ (`4×` over $2^{-24}$). Keeping 2–3 fractional bits expands the divisor to 11–12 bits, violating `Q = 36` (`Q >= 39`) and adding `~+115 T` across `MAIN`.

---

## 4. Epistemic Status & Next Decisive Test

- **Proved:** Rotation-count lower bound (`>= 18` extra `ZP` for separate phase channel, no Clifford/T overlap, 3-eigenvalue no-sharing lemma); exact $\delta\tilde{\varepsilon}$ cancellation & $\rho/\hat{d}$ rounding obstruction for curved divisor `d(1 + 2 eps_tilde)`; $d$-independence of $\max \Delta y / \text{tol}_y = 256$.
- **Measured:** Exact `Tape(36)` + `K.Sim` (`N = 507`, `x >= 256`) two-way counts for `fusion36` control (`119.00 + 415.25 = 534.25 T`), Linear `MAIN` with delayed `reg[0]` (`404.00 T`, **`130.25 T` gross savings including `11.25 T` `MAIN` clean-wire bonus**, peak `Q = 36`), and split terminal addition `y_lin += Delta_y` (`46.00–55.50 T`); HiGHS minimax LP precision floors on `N = 12,490` (`x >= 16`) and `10`-bit window overflow counts for inline `MAIN` injection.
- **Projected / Unknown:** Full 3,133,452-input margin and `x = 1..15` (`k = 8, 9`) re-calibration of the `hsearch(depth=12)` + delayed `reg[0]` hybrid; whether `FIVE`'s 5 rows can be reduced to 4 rows with a non-triangular `11`-bit `P` polynomial (`h(P >> 8)` passed on sample) while keeping `U[0] = 0`.

**Next decisive test:** Check on the full `3,133,452` domain (including `x = 1..15` with `fusion36`'s `observable(y, k)` and no `idle.py` taps before `t = 0`) whether an **even** `h(P)` (`depth = 12`, `U[0] = 0`) passes the 33-angle LP with positive margin `>= 38M` ticks. If it passes, emitting a modified `fusion36` build with `depth = 12` + delayed `reg[0]` directly yields an estimated **`~23–27 T`** net savings (`~58,850` at `Q = 36`, beating `fusion36` by `~900` points, though still above `58,000`). Breaking `< 58,000` on `Q = 36` cannot come solely from moving `h(P)` downstream of `MAIN`; it requires cutting cost inside `DIV1`/`DIV2`/`MAIN` themselves (e.g., freeing a 4th clean wire during `BM` reverse, or reducing `NORM`/`END`/`DIV1` jointly).

---

## 5. Artifacts & Reproduction

All scripts are self-contained under `architecture/grid_terminal/` and run single-threaded with `python -B` (`<= 150 MiB` RAM):

- [probe_control.py](probe_control.py): Analytic decomposition of `y_true`, `y_lin`, `Delta_y`, and piecewise-constant `(q_hi, P_hi)` quantization check.
- [inspect_fusion36.py](inspect_fusion36.py): Row-by-row cost audit of `fusion36`'s `FIVE`, `LIFT`, `RECOVER`, `BM_HEAD`, `BM`, `BM_TAIL`, `END`.
- [explore_encodings.py](explore_encodings.py): `y_lin` 33-angle infeasibility (`254.25×`), `P` PWL test, inline `MAIN` overflow test, 5-bit `q`-cell test, and `P` recovery from `y_lin >> drop`.
- [decisive_bounds.py](decisive_bounds.py) → [decisive_bounds.json](decisive_bounds.json): Clean `x >= 16` (`k = 0..8`) HiGHS minimax LP precision floors across all 5 curvature families.
- [true_bounds.py](true_bounds.py) → [true_bounds.json](true_bounds.json): `k = 0..9` (`x >= 4`) LP test documenting the `x = 4` `D ^ 2` (`131069`) interaction and `R = 51` (`358.16 T`) separate-channel bound.
- [rev_experiment.py](rev_experiment.py) → [rev_experiment.json](rev_experiment.json): Runnable Q36 reversible `Tape` + `K.Sim` experiment measuring exact control (`534.25 T`), Linear `MAIN` with delayed `reg[0]` (`404.00 T`, `-130.25 T` gross, bit-exact verified on 507 inputs), and post-`MAIN` terminal addition floors (`46.00–55.50 T`).

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
python -B architecture/grid_terminal/decisive_bounds.py
python -B architecture/grid_terminal/rev_experiment.py
```
