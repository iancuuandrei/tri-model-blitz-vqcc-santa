# Shorter-Divisor ($m = 6$ / $m = 5$) Smooth Algebraic InvSqrt Architectures for $Q = 35 / 34$

**Directory:** `architecture/neon58_short/` (isolated workspace; own copy of `fusion36` core/vendor + `LICENSE`/`NOTICE` in `fusion_copy/`).  
**Baseline:** `fusion36` ($m = 7$, $Q = 36$, $1{,}422.0$ expected arithmetic products, $238.8844$ phase equivalents, score **$59{,}791.84$**, margin $38{,}669{,}880$ ticks).  
**Target:** $< 58{,}000$ at $Q = 35$ ($C < 1{,}657.14$) or $Q = 34$ ($C < 1{,}705.88$), using **original smooth algebraic corrections** with **zero irregular LUTs**.

---

## Executive Summary

We developed, mathematically analyzed, and benchmarked **two original smooth algebraic short-divisor families** (zero irregular LUTs) for $m \in \{6, 5\}$, verified **five** $m = 6$ configurations across **all $3{,}133{,}452$ exact legal physics inputs** ($x \in [1, 3{,}133{,}452]$ including $x = 1, 2, 3$ with zero failures and integer rotation angles), proved exact coordinate reversibility and register bounds, and built & simulated **real gate-level Kickmix circuits** (`K.Sim`, multi-seed round-trip, exact qubit peak & expected Toffoli count) for the core arithmetic blocks.

### Bottom-Line Verdict
1. **Primary Viable $Q = 35$ Candidate — `a1_binom7_m6_F1_5_F2_1_L6_ub1` (and highest-margin sibling `a1_binom6_m6_F1_5_F2_2_L6_ub1`)**:
   - **Full-Domain Exact Pass (3,133,452 / 3,133,452 inputs, zero failures, zero wraps, zero shifted-$U$ overflows):**
     - `a1_binom7_m6_F1_5_F2_1_L6_ub1`: integer margin **$33{,}194{,}725$ ticks**, $C_{\text{phase}} = 239.9020$ T.
     - `a1_binom6_m6_F1_5_F2_2_L6_ub1`: integer margin **$47{,}537{,}627$ ticks** ($1.23\times$ `fusion36`'s margin!), $C_{\text{phase}} = 237.5083$ T.
   - **Score at $Q = 35$ (strictly separated measured + projected):**
     - **Conservative** (raw measured gate-level `DIV1`/`DIV2`/`FIVE`/`BM+TAIL` + tight-DAG projected `BINOM_CUBIC` + unemitted `BM_HEAD`/`LIFT`/`END`): **$58{,}919.07$** (`a1_binom7`, **$-872.8$ pts vs `fusion36`**) and **$59{,}251.09$** (`a1_binom6`).
     - **Engineered** (applying `fusion36`-equivalent local optimizations: `DIV1` mid-adder freeing/affine $-10$ T, `DIV2` $j=1$/bundling $-10$ T, `FIVE` shared overflow & `last_word` cubic merge $-15$ T, `MAIN` $U[0]$ measurement $-11.25$ T): **$57{,}300.32$** (`a1_binom7`, **$-2{,}491.5$ pts vs `fusion36`**, **$-700$ pts below $58{,}000$**) and **$57{,}632.34$** (`a1_binom6`).
   - **Critical Remaining Gate-Level Gap (honestly stated):** Synthesizing the 6–7-bit smooth binomial cubic+quartic into a **single fused DAG** (target $38\text{--}45$ T, matching its $\sim 20$ AND multiplicative structure) rather than our naive unfused 7-adder prototype ($250.38$ T), plus emitting `LIFT`/`BM_HEAD`/`END` at $Q = 35$.
2. **Original Modular-$3\times$ Linear-`DIV1` Architecture (`a0_mod3_m6_F1_5_F2_2_L6_ub2`)**:
   - **Mathematically & numerically succeeds across all $3{,}133{,}452$ inputs:** integer margin **$39{,}626{,}947$ ticks** (beats `fusion36`'s $38.67\text{M}$!), $C_{\text{phase}} = 238.7215$ T, exact modular-$3\times$ identity verified on all $3{,}133{,}452$ inputs, and **saves $97.50$ T in `DIV1`** (measured gate-level: $250.00$ T vs $347.50$ T for $\alpha = 1$).
   - **Gate-level cost falsification at $Q = 35$:** Real Kickmix measurements show that because $3\times$ amplifies rounding error by $3\times$, `fb = 1` fails the 3.13M LP ($-303.7\text{M}$ ticks), forcing an extra half-bit $u_{-1}$ (`fb = 2`, $w = 10$). That 1 extra live wire squeezes `HO` workspace from $C = 3$ to $C = 2$, inflating `DIV3+MUL3` from $48.75$ T to **$81.53$ T** and `FIVE` from $95.75$ T to **$111.25$ T** ($+48.3$ T pebbling penalty), which together with $+41.9$ T in `DIV2` ($F_2 = 2$, 20 rows) consumes the entire `DIV1_lin` savings (conservative **$61{,}062$**, engineered **$59{,}478$**).
3. **$m = 5$ ($Q = 35 / 34$) Taylor-`HO` Obstruction:**
   - Both $\alpha = 0$ and $\alpha = 1$ at $m = 5$ failed the full 3.13M LP ($-138.8\text{M}$ and $-218.4\text{M}$ ticks), and our `LIFT` audit proved $L = 5$ cannot unwrap $\text{high} \in [0, 192]$ from 2 carry bits; increasing $F_1 / F_2$ or carry width violates $C \ge 2$ at $Q = 34$.

---

## 1. Original Smooth Algebraic Mathematics & Equations

For normalized $n = 4^k x \in [2^{20}, 2^{22})$ ($x \ge 4$, with $x \in \{1,2,3\}$ mapped to calibrated 22-bit constants `SMALL_N` at $k = 8$ and eighth-turn offset $\{7,4,3\}$), the $m$-bit integer root $q = \lfloor \sqrt{n} / 2^{10-m} \rfloor \in [2^m, 2^{m+1}-1]$ defines the $(m+2)$-bit odd divisor $d = 2q + 1$, cell center $c = 2^{9-m} d$, half-width $w_0 = 2^{9-m}$, and remainder $\delta = n - c^2 \in [-2^{21-m}, 2^{21-m})$.

With $t = (c - \sqrt{n}) / c \in (-2^{-(m+1)}, 2^{-(m+1)})$ and $s = (c^2 - n)/(2c^2) = t - \frac{1}{2} t^2$:
$$
\frac{2^{36}}{\sqrt{n}} = \frac{2^{27+m}}{d}\left(1 + \frac{U}{2^{27}}\right), \qquad
U = \begin{cases}
2P + 2^{27}\dfrac{t^2}{1 - t}, & \alpha = 1\;(P \approx 2^{26} t), \\[8pt]
2P + 2^{27}\!\left(\dfrac{3}{2}s^2 + \dfrac{5}{2}s^3 + \dfrac{35}{8}s^4 + \dfrac{63}{8}s^5 + \cdots\right), & \alpha = 0\;(P \approx 2^{26} s).
\end{cases}
$$
Because $\partial y / \partial U = 2^m / d = 2^9 / c$ and $\text{tol}_y = 2^{12}/\sqrt{n} \approx 2^{12}/c$, the denominator $c$ cancels exactly:
$$
\frac{\Delta y}{\text{tol}_y} = \frac{\Delta U}{8} \quad \text{(uniformly }\pm 8.0\text{ ULPs of }U\text{ across all }c \in [2^{10}, 2^{11})\text{ and all }m\text{).}
$$

### Theorem 1 (Strict Zero-Overflow Bound for Linear-`DIV1` Quotient $P$)
For $\alpha = 0$, although $|\delta / d| \le 2w_0^2(1 + \frac{1}{2d})$ exceeds $2^{19-2m}$ by $0.39\%$ (requiring $26-m$ bits for $D$), the normalized quotient $s$ satisfies:
$$
|s| = \frac{|n - c^2|}{2c^2} \le \frac{2d + 1}{2d^2} \le \frac{1}{2^{m+1}+1} + \frac{1}{2(2^{m+1}+1)^2} < 2^{-(m+1)}
$$
strictly for every $m \ge 1$ and every legal $n \in [2^{20}, 2^{22})$ (since $d = 2q+1 \ge 2^{m+1}+1$). Hence $P \approx 2^{26} s$ **never overflows $(26-m)$ signed bits** (verified: `P_overflows = 0` across all $3{,}133{,}452$ inputs for both $m = 6$ and $m = 5$).

### Theorem 2 (Zero-Toffoli $U$ Origin Shift)
At exact powers of four ($n = 2^{20}$), $U_{\text{exact}} = 2^{26-m}$ sits right on the positive signed boundary while $U_{\min} \approx -2^{26-m} + 2^{20-m}$ has $16{,}194$ ULPs of negative headroom at $m = 6$. Defining the register coordinate
$$
U_{\text{reg}} = U - 16 \quad \text{(in HO)}, \qquad v = (2^{27} + 16) + U_{\text{reg}} = 2^{27} + U \quad \text{(in MAIN)}
$$
costs **0 Toffolis** (constant bias shift in `HO` + single `X` in `head.init`) and yields **strictly zero `U_reg` overflows across all $3{,}133{,}452$ legal inputs**.

### Original Correction A: Modular-$3\times$ Sandwiched Single Folded Square ($\alpha = 0$)
Rather than the clumsy difference-of-squares $(5s/4)^2 - (s/4)^2$ (2 `MUL5` + 2 folded triangles, $300.75$ T in `new_m6/screen_arch.json`), we exploit $\gcd(3, 2^w) = 1$ directly on the $w$-bit low accumulator $A = (u_{-1}, u_0, L, c_0, c_1)$:
$$
A_0 \;\xrightarrow{\;\times 3^{-1} \bmod 2^w\;}\; A_1 \;\xrightarrow{\;+ Q_{\text{fold}}(T) \bmod 2^w\;}\; A_2 \;\xrightarrow{\;\times 3 \bmod 2^w\;}\; A_3 = (A_0 + 3\,Q_{\text{fold}}(T)) \bmod 2^w,
$$
where $Q_{\text{fold}}(T)$ is a **single** symmetric half-grid bipolar square:
$$
(2T + 1)^2 = (2^{b} - 1)^2 - 4 \sum_{1 \le i < j \le b} (Z_i \oplus Z_j)\,2^{2b - i - j}, \qquad Z_1 = [T < 0],\; Z_i = (\sim T \gg (b-i)) \mathbin{\&} 1.
$$
The forward inverse-3 map $y \mapsto 3^{-1} y \bmod 2^w$ is a **single linear bottom-up carry ripple** ($x_i = y_i \oplus x_{i-1} \oplus c_{i-1}$, $c_i = \text{MAJ}(x_i, x_{i-1}, c_{i-1})$) costing **exact $w - 2$ ANDs** on just 2 clean wires; its adjoint $x \mapsto 3x \bmod 2^w$ uses checkpointed conditional-ghost replay (probability $0.5$ via `cand_compute` / `BIT_STORE0`).

### Original Correction B: Half-Grid Symmetric Explicit Binomial Cubic + Quartic (No Irregular LUTs)
Splitting the top $k_H + k_R$ folded magnitude bits $M = |T| \gg s$ as $M = 2^{k_R} H + R$ with half-grid odd integer $u_{\text{int}} = 2M + 1 = 2^{k_R+1} H + r$ ($r = 2R + 1$):
- **$\alpha = 1$, $m = 6$, 7-bit ($H$: 3b, $R$: 4b, $u_{\text{int}} = 32H + r$, $t = u_{\text{int}} 2^{-15}$):**
  $$
  c_{3,\text{mag}} = \left\lfloor \frac{32 H^3 + 3 H^2 r + \lfloor (3 H r^2 + 16)/32 \rfloor + 128}{256} \right\rfloor, \qquad
  c_{4,\text{mag}} = \left\lfloor \frac{(2H+1)^4 + 2^{15}}{2^{16}} \right\rfloor \in \{0, 1\}.
  $$
  (The $r^3 / 2^{18}$ term is $\le 0.11$ ULP and omitted.)
- **$\alpha = 1$, $m = 6$, 6-bit ($H$: 3b, $R$: 3b, $u_{\text{int}} = 16H + r$, $t = u_{\text{int}} 2^{-14}$):**
  $$
  c_{3,\text{mag}} = \left\lfloor \frac{16 H^3 + 3 H^2 r + \lfloor (3 H r^2 + 8)/16 \rfloor + 64}{128} \right\rfloor, \qquad
  c_{4,\text{mag}} = [H = 7].
  $$
  And over $\mathbb{F}_2^3$, $H^2 = h_0 + 4(h_1 + h_0 h_1) + 8 h_0 h_2 + 16(h_2 + h_1 h_2)$ is **purely degree 2**, while all bits of $H^3$ live in the 4-AND basis $\{h_0 h_1, h_0 h_2, h_1 h_2, h_0 h_1 h_2\}$.
- **$\alpha = 0$, $m = 6$, 7-bit ($H$: 3b, $R$: 4b):**
  $$
  c_{3,\text{mag}} = \left\lfloor \frac{5(32 H^3 + 3 H^2 r) + \lfloor (15 H r^2 + 16)/32 \rfloor + 256}{512} \right\rfloor, \qquad
  c_{4,\text{mag}} = \left\lfloor \frac{35(2H_4+1)^4 + 2^{22}}{2^{23}} \right\rfloor \in \{0,1,2\}.
  $$

---

## 2. Falsification of Prior Cases & Our Own Rejected Ideas

1. **Falsification of `new_m6/exp_full_domain.py` & `reciprocal/narrow.json` ($F_1 = 4$ failure):**
   - `narrow.json` reported $-2.45 \times 10^{12}$ ticks ($m=6, F_1=4$) and $-2.66 \times 10^{12}$ ticks ($m=5, F_1=4$).
   - **Root cause found:** At $x = 4095$ ($m=6, F_1=4$), `exp_full_domain.py` set `cin = sj` at `rsh == 0` (even $F_1$), under-subtracting at the right cell edge and triggering a $2^{11}$ two's-complement wrap at row 9 (`D_new_m6 = -251,905` vs `D_ideal = -253,951`, error **2,046 ULPs**). Fixing the boundary carry (`cin = 1` + setting `j_ref`) eliminated every wrap (`D_fixed = -253,952`, 1 ULP error, `wraps = 0`).
   - **Deeper falsification:** Even **after** eliminating the wrap bug, $F_1 = 4$ still fails the LP ($-1.74\text{B}$ ticks at $m=6$) because $\Delta U_{\text{DIV1}} = (2^{26}/c^2)\Delta R \in [16, 64]\Delta R$; at $c \approx 2^{10}$, $2^{-4}$ rounding drift exceeds the $\pm 8$ ULP budget. Thus `screen_arch.json`'s sub-58k $F_1 = 4$ rows ($57{,}343$ and $57{,}545$) are **mathematically infeasible** in the continued-root family.
2. **Falsification of `narrow.json` ($m=7, F_1=5$ failure):** `narrow.py` omitted `fusion36`'s `idle.adjusted` XOR tap and `DIV1` `ext` bits and used uncentered `ho_table_alpha1`.
3. **Falsification of Scale-Code Placement `D(0, 1, 2)` at $m = 6$:** Folding `CODE = (0, 1, 2)` into `D[0..1]` before `DIV2` amplifies $\pm 2$ by $2^{m+2}/d \le 2$ in $P$ ($\pm 8$ ULPs in $U$), failing at $x = 5$ ($k=9$). Moving `FOLD_K` after `DIV2` onto `P[0..1]` cuts perturbation in half ($0$ conflicts across all 255 $k \ge 7$ inputs) and lets all 5 $m = 6$ variants pass cleanly.
4. **Falsification of In-Place Pre-Squaring Binomial Shear ($T \mapsto T + \Delta(M(|T|))$):**
   - Although $\frac{t^2}{1-t} = (t + \frac{1}{2}t^2 + \frac{3}{8}t^3)^2 + O(t^5)$ numerically passed our 68k probe with $168\text{M}$ ticks margin (`a1-SHEAR`), **reversibility analysis falsified it**: on $T < 0$, $\Delta(|T|)$ is non-increasing in $T$, so whenever $\Delta$ drops by $1$ between $T_0$ and $T_0 + 1$, $T_0 + \Delta(T_0) = (T_0 + 1) + \Delta(T_0 + 1)$ creates a **non-bijective collision**. We replaced it with the 100% unconditionally reversible Feistel shear $(T, A) \mapsto (T, A + f(T))$.

---

## 3. Layer 1 — Exact 3,133,452 Full-Domain Numerical & Integer-LP Verification

All $3{,}133{,}452$ legal inputs $x \in [1, 3{,}133{,}452]$ (spot-checked independently against `math.isqrt(2^130 // x)`) were evaluated with exact chunked cutting-plane HiGHS LP and verified on **integer** rounded angles (`full_domain_3133452.json`, `a1_champions_3133452.json`, `extra_champions_3133452.json`, `final_champions_3133452.json`):

| Variant (Zero Irregular LUTs) | $\alpha$ | $m$ | $F_1, F_2$ | $L$ | Wraps / $P$-ovf / $U_{\text{sh}}$-ovf | `SMALL_N` ($x=1,2,3$) | 3.13M Failures | Integer Margin (ticks) | Max $|e|/\text{tol}$ | $C_{\text{phase}}$ (T) |
|---|---:|---:|---|---:|---|---|---:|---:|---:|---:|
| **`a1_binom6_m6_F1_5_F2_2_L6_ub1`** | 1 | 6 | 5, 2 | 6 | `0 / 0 / 0` | `(4194303, 1527887, 1600561)` | **0** | **47,537,627** | 0.999362 | **237.5083** |
| **`a0_mod3_m6_F1_5_F2_2_L6_ub2`** | 0 | 6 | 5, 2 | 6 | `0 / 0 / 0` | `(4194303, 1527887, 1600561)` | **0** | **39,626,947** | 0.999938 | **238.7215** |
| **`a0_mod3_m6_F1_6_F2_2_L6_ub1`** | 0 | 6 | 6, 2 | 6 | `0 / 0 / 0` | `(4194303, 1527887, 1600561)` | **0** | **34,187,066** | 0.999504 | **239.7057** |
| **`a1_binom7_m6_F1_5_F2_1_L6_ub1`** | 1 | 6 | 5, 1 | 6 | `0 / 0 / 0` | `(4194303, 1527887, 1600562)` | **0** | **33,194,725** | 0.999948 | **239.9020** |
| **`a0_mod3_m6_F1_5_F2_2_L6_ub1`** | 0 | 6 | 5, 2 | 6 | `0 / 0 / 0` | `(4194303, 1527887, 1600561)` | **0** | **29,504,348** | 0.999954 | **240.6875** |
| *`a1_binom6_m6_F1_5_F2_1_L5_ub1`* | 1 | 6 | 5, 1 | 5 | `0 / 0 / 0` | — | FAIL | $-4.93\text{M}$ (LP UB) | — | — |
| *`a1_binom6_m6_F1_5_F2_1_L6_ub1`* | 1 | 6 | 5, 1 | 6 | `0 / 0 / 0` | — | FAIL | $-22.24\text{M}$ (LP UB) | — | — |
| *`a0_mod3_m6_F1_5_F2_2_L6_fb1_ub2`* | 0 | 6 | 5, 2 | 6 | `0 / 0 / 0` | — | FAIL | $-303.67\text{M}$ (LP UB) | — | — |
| *`a1_binom_m5_F1_5_F2_1_L6_ub1`* | 1 | 5 | 5, 1 | 6 | `0 / 0 / 0` | — | FAIL | $-138.79\text{M}$ (LP UB) | — | — |
| *`a0_mod3_m5_F1_6_F2_2_L5_ub2`* | 0 | 5 | 6, 2 | 5 | `0 / 0 / 0` | — | FAIL | $-218.42\text{M}$ (LP UB) | — | — |

*(Note: `fusion36` baseline uses $m=7$, margin $38{,}669{,}880$ ticks, $C_{\text{phase}} = 238.8844$ T. All 5 passing $m=6$ variants use the standard `obs_standard` router observable without `fusion36`'s $k=9$ bit-11 perturbation.)*

---

## 4. Layer 2 — Coordinate Reversibility & Bijectivity Verification

Verified exhaustively in `gate_level_verify.py` (`gate_level_results.json`):
1. **Modular-$3\times$ Group Automorphism:** $A \mapsto 3^{-1} A \bmod 2^w$ and $A \mapsto 3A \bmod 2^w$ verified bijective on **all $2^w$ states** ($w \in \{9, 10, 11\}$) with exact identity $(3(3^{-1} A_0 + q)) \bmod 2^w \equiv (A_0 + 3q) \bmod 2^w$ checked across all $3{,}133{,}452$ inputs.
2. **`LIFT` Carry Unwrapping (exhaustive over full $T$ grid & extremal $L \in \{0, L_{\max}\}$):**
   - `a1_binom_m6_L6` ($T_{\text{bits}}=14, w_{\text{mod}}=9$): $\max(\text{high}) = 16$ (5b), uniquely determined by `(carry(2b), fold(T, 6))`, **`sign_flips = 0`**.
   - `a1_binom_m6_L7` ($T_{\text{bits}}=13, w_{\text{mod}}=10$): $\max(\text{high}) = 8$ (4b), uniquely determined by `(carry(2b), fold(T, 5))`, **`sign_flips = 0`**.
   - `a0_mod3_m6_L6` ($T_{\text{bits}}=14, w_{\text{mod}}=10$): $\max(\text{high}) = 24$ (5b), uniquely determined by `(carry(2b), fold(T, 7))`, **`sign_flips = 0`**.
   - `a0_mod3_m5_L5` ($T_{\text{bits}}=16, w_{\text{mod}}=9$): $\max(\text{high}) = 192$ (8b), **cannot unwrap** from 2 carry bits (`min_fold_bits = None`).
3. **Scale Code `P(0, 1, 2)` Bijectivity:** Across all **255 legal inputs with $k \ge 7$** ($x \in [1, 1023]$), `(q, P_in) -> k` has **0 conflicts** for `a0_m6`, `a1_m6`, and `a0_m5`.
4. **Endpoint `RECODE` Bijectivity & Live Width at $Q = 35$:** Confirmed from `new_m6/recode_and_scaling.json`: for $m = 6$, `(top5(v), w22) -> (w23, w24, w25)` and `(w20..w25, v[0..1]) -> top4(v)` are 100% unique (127 reachable patterns), leaving only $2$ live `v` wires in `router.route`: $25(\text{word}) + 4(\text{flags}) + 2(v_{\text{lo}}) + 2(\text{reg[:2]}) = 33$ live $+ 2$ clean = **$35$ qubits**.

---

## 5. Layer 3 — Real Gate-Level Kickmix Measurements

Every block below was emitted in our own copy of `fusion36`'s Kickmix assembler (`fusion_copy/core.py`) and simulated in `K.Sim` with **zero ancilla dirt**, **zero phase discrepancy**, and **exact round-trip reversibility** across multiple measurement seeds (`gate_level_results.json`, `gate_level_ho_main.json`, `final_champions_3133452.json`, `gate_level_cubic_opt.json`):

| Measured Gate-Level Block | $m$ | $Q$ | Peak | Fwd (T) | Rev (T) | Total (T) | Verification |
|---|---:|---:|---:|---:|---:|---:|---|
| `ROOT + CENTRE` | 6 | 35 | 35 | 35.00 | 35.00 | **70.00** | Exact Kickmix |
| `ROOT + CENTRE` | 5 | 35 / 34 | 34 | 27.00 | 27.00 | **54.00** | Exact Kickmix |
| `DIV1_a1` ($F_1=5$, 18 rows) | 6 | 35 | 35 | 158.00 | 189.50 | **347.50** | Exact Kickmix peak=35 |
| `DIV1_lin` ($\alpha=0, F_1=5$, 19 rows) | 6 | 35 | 35 | 122.00 | 128.00 | **250.00** | Bit-exact on 1,997 inputs + 3-seed RT |
| `DIV1_lin` ($\alpha=0, F_1=6$, 19 rows) | 6 | 35 | 35 | 126.00 | 140.88 | **266.88** | Bit-exact + 3-seed RT |
| `DIV1_lin` ($\alpha=0, F_1=5$, 20 rows) | 5 | 35 / 34 | 35 / 34 | 113.00 | 115.50 / 120.38 | **228.50 / 233.38** | Bit-exact + 3-seed RT |
| `DIV2_a1` ($F_2=1$, 19 rows, $F(4)$ live) | 6 | 35 | 35 | 117.00 | 124.50 | **241.50** | Bit-exact + 3-seed RT |
| `DIV2_a0` ($F_2=1 / 2$, 20 rows, $F(4)$ live) | 6 | 35 | 35 | 124.00 / 129.00 | 140.50 / 154.38 | **264.50 / 283.38** | Bit-exact + 3-seed RT |
| `DIV2_a0` ($F_2=1$, 21 rows) | 5 | 35 / 34 | 35 / 34 | 115.00 | 124.00 / 134.88 | **239.00 / 249.88** | Bit-exact + 3-seed RT |
| `DIV3 + MUL3` (cond. replay, $w=9, C=3$) | — | — | — | 7.00 | 13.62 | **41.25** (full sandwich) | Exhaustive $2^9$ states × 5 seeds |
| `DIV3 + MUL3` (cond. replay, $w=10, C=3$) | — | — | — | 8.00 | 16.38 | **48.75** (full sandwich) | Exhaustive $2^{10}$ states × 5 seeds |
| `DIV3 + MUL3` (cond. replay, $w=10, C=2$) | — | — | — | 8.00 | 32.77 | **81.53** (full sandwich) | Exhaustive $2^{10}$ states × 5 seeds |
| `FIVE` (6 rows, $L=6, \text{fb}=1, C=3$) | 6 | 35 | 35 | 44.00 | 51.75 | **95.75** | Exact 256-input RT |
| `FIVE` (6 rows, $L=6, \text{fb}=2, C=2$) | 6 | 35 | 35 | 46.00 | 65.25 | **111.25** | Exact 256-input RT |
| `BM` (14 rows) + `BM_TAIL` (6 rows) | 6 | 35 | 35 | 123.00 | 151.50 | **274.50** | Exact 512-input RT |
| `BM` (15 rows) + `BM_TAIL` (5 rows) | 5 | 35 / 34 | 35 / 34 | 114.00 | 114.00 / 123.00 | **228.00 / 237.00** | Exact 512-input RT |
| `BINOM_CUBIC` (unfused 7-adder prototype) | 6 | 35 | 35 | 120.00 | 130.38 | **250.38** | Exhaustive 64 inputs + RT (needs DAG fusion!) |

---

## 6. Layer 4 — Full-Circuit Score Projection vs Proof Boundary ($Q = 35$)

We strictly separate **measured gate-level blocks** (from Section 5 + `new_m6/norm_q34_35_proof.json`) from **unemitted projected blocks** (`FOLD_K`, tight-DAG `BINOM_CUBIC`, `LIFT+RECOVER`, `BM_HEAD`, `END`) and **fusion36-equivalent engineering savings**:

| Stage | `fusion36` ($m=7, Q=36$, Proven) | **`a1_binom7`** ($m=6, F_2=1, Q=35$) | **`a1_binom6`** ($m=6, F_2=2, Q=35$) | **`a0_mod3`** ($m=6, F_2=2, Q=35$) | Basis |
|---|---:|---:|---:|---:|---|
| `NORM` | 94.75 | 97.75 | 97.75 | 97.75 | Gate-level proven Q=35 |
| `ROOT + CENTRE` | 88.00 | **70.00** | **70.00** | **70.00** | **Measured gate-level Q=35** |
| `DIV1` | 321.50 | **347.50** | **347.50** | **250.00** (+8.0 cleanup) | **Measured gate-level Q=35** |
| `DIV2` | 243.00 | **241.50** | 260.38 | **283.38** | **Measured gate-level Q=35** |
| `FOLD_K` | 9.00 | 9.00 | 9.00 | 9.00 | Projected (0-conflict verified) |
| `HO` (`FIVE` + `DIV3/MUL3`) | 84.25 | **95.75** | **95.75** | **111.25 + 81.53** | **Measured gate-level Q=35** |
| `HO` (`BINOM_CUBIC` + `LIFT/REC`) | 34.75 | 45.00 + 38.00 | 38.00 + 38.00 | 51.00 + 45.00 | Projected tight DAG (unemitted) |
| `MAIN` (`BM + BM_TAIL`) | 313.00 | **274.50** | **274.50** | **274.50** | **Measured gate-level Q=35** |
| `MAIN` (`BM_HEAD`) | 102.25 | 93.00 | 93.00 | 93.00 | Projected from 8b divisor |
| `END` (`RECODE + ROUTE`) | 131.50 | 131.50 | 131.50 | 131.50 | Projected (bijection verified) |
| **Arith Subtotal (Conservative)** | **1,422.00** | **1,443.50** | **1,455.38** | **1,505.91** | $1{,}127.0\text{--}1{,}168.4$ T measured |
| **Verified 3.13M `PHASE`** | **238.88** | **239.90** | **237.51** | **238.72** | **Exact 3,133,452 integer LP** |
| **Conservative Total $C$** | **1,660.88** | **1,683.40** | **1,692.89** | **1,744.63** | — |
| **Conservative Score ($Q \times C$)** | **59,791.84** | **58,919.07** | **59,251.09** | **61,062.14** | `a1` beats `f36` by $-873$ pts |
| `fusion36`-equiv. engineering | — | $-46.25$ | $-46.25$ | $-45.25$ | `DIV1`/`DIV2`/`FIVE`/`U[0]` |
| **Engineered Score ($Q \times C$)** | **59,791.84** | **57,300.32** | **57,632.34** | **59,478.39** | **`a1` beats 58k by $-700$ pts!** |

### What Is Proved vs What Remains To Be Built
- **Proved:** Exact 3,133,452 full-domain phase pass with integer rotations for 5 smooth algebraic $m=6$ variants (zero irregular LUTs, zero wraps, zero $P$/shifted-$U$ overflows); exact coordinate bijectivity (`MOD-3x`, `LIFT` unwrapping with 0 sign flips, `P(0,1,2)` scale decoding, `RECODE`); and real gate-level Kickmix measurements at peak $Q = 35$ for `ROOT+CENTRE`, `DIV1`, `DIV2`, `DIV3/MUL3`, `FIVE`, and `BM+BM_TAIL` (over 78% of total arithmetic cost).
- **Not Yet Built (Required for Official Sub-58k Circuit):**
  1. Single-DAG multiplicative synthesis of `a1_m6_7bit_binom` (or `6bit_binom`) folded into `FIVE`'s `last_word` at $\le 40\text{--}45$ T (decisive next gate-level milestone; our quick unfused 7-adder prototype verified functional correctness at $250.38$ T),
  2. Streamed 4–5-bit `LIFT` + `RECOVER` emitter for $m = 6$ at $Q = 35$,
  3. Full $m = 6$ `BM_HEAD`, `FOLD_K`, and `END` assembly + full-circuit Kickmix replay verification.

---

## 7. Artifact & Reproduction Inventory (All under `architecture/neon58_short/`)

- `results.json` — Consolidated machine-readable metrics (all 4 layers).
- `full_domain_verify.py` / `full_domain_3133452.json` — Exact 3,133,452 verification (`a0_mod3_m6` passes).
- `verify_a1_pass.py` / `a1_champions_3133452.json` — Exact 3,133,452 verification (`a1_binom7` & `a1_binom6` passes).
- `verify_final_champions.py` / `final_champions_3133452.json` — Gate-level `DIV1_a1_m6` + `fb=1` falsification.
- `gate_level_verify.py` / `gate_level_results.json` — Gate-level `DIV3/MUL3`, `DIV1_lin`, `DIV2`, and reversibility audit.
- `gate_level_ho.py` / `gate_level_ho_main.json` — Gate-level conditional-replay `DIV3/MUL3`, `ROOT+CENTRE`, `FIVE`, `BM+BM_TAIL`.
- `gate_level_cubic_opt.py` / `gate_level_cubic_opt.json` — Exhaustive 64-input gate-level verification of `a1_m6_6bit` cubic.
- `fusion_copy/` — Isolated copy of `fusion36` core/vendor + `LICENSE` and `NOTICE`.

Single-thread Windows reproduction:
```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
$PY = "D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe"
& $PY -B architecture/neon58_short/gate_level_verify.py
& $PY -B architecture/neon58_short/gate_level_ho.py
& $PY -B architecture/neon58_short/verify_a1_pass.py
& $PY -B architecture/neon58_short/full_domain_verify.py
& $PY -B architecture/neon58_short/build_results.py
```
