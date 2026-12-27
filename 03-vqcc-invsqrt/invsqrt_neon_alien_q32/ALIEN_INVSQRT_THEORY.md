# Mathematical & Alien-Compilation Feasibility Analysis — VQCC `invsqrt` #4 (`n_p = 10`)

> **Arena:** Completely Non-`DIV1+DIV2` Paradigms Targeting $Q \le 30\text{--}34$ and Score $< 50{,}000$ (vs. Published SOTA `58,597.44` at $Q=36$, Clean-Source SOTA `62,994` at $Q=39$)  
> **Domain:** Exhaustive evaluation over all $3{,}133{,}452$ legal inputs $x \in [1, 3{,}133{,}452]$, target phase $\theta(x) = 1/\sqrt{x} \pmod 1$ in turns, relative tolerance $\text{tol}(x) = 2^{-24}/\sqrt{x}$ turns ($\text{tol}(x_{\max}) = 3.367197 \times 10^{-11} \approx 2^{-34.790}$ turns).  
> **Official Pricing Model (`verify_submission_invsqrt.py`, unmodified):**
> $$\text{Score} = Q \times C, \qquad C = \bar{N}_{\text{Toffoli}} + \frac{\bar{N}_{T} + \bar{n}_{\text{rot}}\bigl(0.56 \log_2(1/\epsilon) + 5.3\bigr)}{4}, \qquad \epsilon = \frac{\pi \cdot \min_{x} \bigl(\text{tol}(x) - |\text{err}(x)|\bigr)}{\bar{n}_{\text{rot}}}$$
> **Reproducible Experiment Scripts (all in this directory):**
> - [`exp1_walsh_and_phase_poly.py`](exp1_walsh_and_phase_poly.py) $\to$ [`exp1_results.txt`](exp1_results.txt)
> - [`exp2_quake_log_ipmn.py`](exp2_quake_log_ipmn.py) $\to$ [`exp2_results.txt`](exp2_results.txt)
> - [`exp3_q32_deep_analysis.py`](exp3_q32_deep_analysis.py) $\to$ [`exp3_results.txt`](exp3_results.txt)
> - [`exp4_halley_pade_exact.py`](exp4_halley_pade_exact.py) $\to$ [`exp4_results.txt`](exp4_results.txt)
> - [`exp5_halley_pade_full_fix.py`](exp5_halley_pade_full_fix.py) $\to$ [`exp5_results.txt`](exp5_results.txt)
> - [`exp6_short_divisor_m5_m6_exact.py`](exp6_short_divisor_m5_m6_exact.py) $\to$ [`exp6_results.txt`](exp6_results.txt)
> - [`exp7_definitive_comparison.py`](exp7_definitive_comparison.py) $\to$ [`exp7_results.txt`](exp7_results.txt)
> - [`exp8_exact_ho_and_delta_div.py`](exp8_exact_ho_and_delta_div.py) $\to$ [`exp8_results.txt`](exp8_results.txt)
> - [`exp9_final_verification.py`](exp9_final_verification.py) $\to$ [`exp9_results.txt`](exp9_results.txt)

---

## 0. Executive Verdict (Brutally Honest Summary)

**No completely non-`DIV1+DIV2` paradigm tested beats `58,597.44` (or even clean-source `62,994`) at $Q \le 34$, and hitting $< 50{,}000$ is blocked by sharp mathematical obstructions under Google's exact `kickmix` gate set and rotation-synthesis pricing.** Accordingly, no non-`DIV1+DIV2` `.kmb` circuit was emitted or submitted for 200M-shot certification.

Specifically, we establish **five rigorous quantitative results** verified over all $3{,}133{,}452$ inputs:

1. **Paradigm 1 (Carry-Save / Direct Phase-Polynomial Kickback, keeping `x` intact at $Q \le 34$) — CLOSED (`Score > 68,000`):**  
   Because `kickmix` lacks Hadamards and $Z$-basis measurement (no phase-gradient catalyst state) and prices every non-Clifford `Z_POW` at **$\approx 6.8\text{--}7.2$ Toffoli-equivalents**, eliminating wide product/accumulator registers by phasing polynomial terms in separate streams explodes rotation count ($n_{\text{rot}} = 72\text{--}108 \implies 502\text{--}762$ Tof-eq in rotations alone). Keeping normalized `n` (22q) + `k` (3q) intact leaves $\le 9$ ancillas at $Q \le 34$, forcing multi-pass chunked QROM and spooky carry pebbling ($> 1{,}800$ Toffolis).
2. **Paradigm 2A (Quantum Quake-III Magic-Shift + Newton / Halley / Householder-3 / Log-Domain / Brand-New IPMN) — CLOSED (`Score > 90,000` or $Q \ge 47$):**  
   - Zero-Toffoli fixed-point Quake-III (`y_0 = C - 0.3125 m` on $[1, 2)$) achieves only **5.0 bits** of relative accuracy (`1-NR = 9.3b`, `1-Halley = 16.8b`, `2-NR = 18.1b` — all fail 24 bits). Only `1-Padé[2/2]` reaches `28.7b`, but forming $z_0 = m y_0^2$ requires holding both $m$ (22q) and $z_0$ (25q) $\implies Q \ge 47$.
   - Log-domain (`log2 -> -1/2 -> exp2`) requires $B_L \ge 24$ fractional bits (`26` bits total) and two complete transcendental shift-add pipelines.
   - Our newly tested **In-Place Multiplicative Normalization (`IPMN`)** ($m \prod_{j=1}^L (1 + d_j 2^{-j})^2 \to 4$, $Y = \prod (1 + d_j 2^{-j})$, **zero divisor register `d`**) succeeds mathematically at `0.5000x tol` ($L=25$) and `0.2500x tol` ($L=26$), **but** hits a hard **reversibility overlap obstruction**: self-shift-and-add $A \leftarrow A + \lfloor A / 2^s \rfloor$ for $s < W/2$ has overlapping source/target wires and carries into the source, forcing either a $26$-qubit buffer ($Q \ge 55$) or $O(W^2)$ Toffolis ($> 3{,}000$ Tof) via top-down odd multiplication.
3. **Paradigm 2B (Single-Division Halley / Padé `[1/1]` `ROOT(b_D) + AZ-STNRD` — Auditing & Refuting Prior `< 50,000` Claims!) — CLOSED (`Best Honest Score = 133,366` at $Q = 43$):**  
   Prior projections in `moonshot_invsqrt` (`Theorem 16` / `sweep_theorem16_v2`) estimated `~35k–48k` by omitting (i) the peak qubits of the `y_0(D)` load/phase stage while $k(3)+D_{\text{var}}+R_c=25$ qubits are live, (ii) QROM unary-iteration ancillas, and (iii) exact passing `(w_R, w_D, L)` widths across all $3{,}133{,}452$ inputs. Auditing EVERY stage gate-by-gate reveals a **two-wall pinch**:
   - For $b_D \le 9$: division width forces $Q_{\text{div}} \ge 41\text{--}44$.
   - For $b_D = 10$ ($N=512$ segments, the lowest passing honest config at $w_R=18, w_D=16, p_{\text{sh}}=2, L=18$, exhaustive max err `0.9315x tol`): $Q_{\text{div}} = 42$, $Q_{\text{end}} = 43$, $Q_{y_0,\text{1-pass}} = 54$ ($Q_{y_0,\text{2-chunk}} = 41$), `TotTof = 2,766`, `46` rotations $\implies$ **Honest Score = `133,366`** ($2.28\times$ worse than SOTA).
4. **Paradigm 3 (Exact Boolean-Fourier / Walsh-Hadamard Sparse Phase & Hybrid Walsh-LP) — CLOSED (`5,964+` Tof-eq / `112x` tol failure):**  
   Exact FWHT spectra over $B \in \{8, 10, 12, 14\}$-bit mantissas show $1/\sqrt{m}$ is too smooth-in-$\mathbb{R}$ / non-sparse-in-$\mathbb{F}_2$: on 10-bit $[1, 4)$, reaching `0.81x tol` requires **`800` Walsh terms (`5,964` Tof-eq in rotations alone!)** even BEFORE $2^k$ exponent scaling. With $3$-bit $k$, top-`2,048` joint Walsh terms still fail at `8,989x tol` (`15,871` Tof-eq). Even replacing *only* the `144`-Toffoli `HO` block on $k=0$ via properly scaled HiGHS minimax LP over 60 weight-$\le 3$ Walsh parities of `(Q_top3, u_5b)` fails at **`112.24x tol`** (`426` Tof-eq in rotations alone!).
5. **Positive Structural Discovery (Theorem 5 — The `m + F_min(m) = 29` Conservation Law & the `m = 6 (Q=35)` / `m = 5 (Q=34)` + `delta/d DIV1` Opening):**  
   Exhaustive $3{,}133{,}452$-input analysis proves that inside the in-place root-and-divide family, for **every** divisor width $m \in \{3, 4, 5, 6, 7\}$, the exact number of leading `MAIN` quotient signs determined by $d$ (or $d$ plus 1 carry bit) is identically $m$ (`const_y = 2`, `fn_d_y = m - 2`), locking the irreducible `MAIN` field width to $F_{\min}(m) = 29 - m$:
   $$m + F_{\min}(m) = 29 \quad \Longrightarrow \quad Q_{\min} = 3(k) + 29 + 2(\text{carries}) = \mathbf{34}$$
   This proves $Q = 30\text{--}33$ is algebraically unreachable by shrinking $m$ below $5$. However, moving from $m=7$ ($Q=36$, where $F_{\text{easy}}=24$ wastes 2 wires) to **$m=6$ ($Q=35$)** or **$m=5$ ($Q=34$)** AND switching `DIV1` from continued-root (width $11\text{--}13$) back to `delta/d` (width $m+1 = 7$ or $6$, utilizing the 4–5 idle carry-bank wires inside $Q=34\text{--}35$ for **zero undo premium**) projects **`55,794` (`54,219` with V30 undo polish) at $Q=35$ ($m=6$)** and **`55,894` (`54,364` polished) at $Q=34$ ($m=5$)** — beating published SOTA (`58,597.44`) by **$-4.8\%$ to $-7.5\%$**!

---

## 1. Exact Google Rotation-Synthesis Pricing & Information-Theoretic Floors

From `verify_submission_invsqrt.py` (exact 64-bit fixed-point verification over $x \in [1, 3{,}133{,}452]$) and `exp1_walsh_and_phase_poly.py`:

- Tightest tolerance: $\text{tol}(x_{\max}) = 2^{-24}/\sqrt{3{,}133{,}452} = 3.367197 \times 10^{-11} \text{ turns} = 2^{-34.790} \text{ turns}$.
- Because $n_{\text{rot}}$ enters **both linearly and inside $\log_2(n_{\text{rot}} / (\pi m))$**, every non-Clifford `Z_POW` costs $\approx 6.8\text{--}7.3$ Toffoli-equivalents:

| $n_{\text{rot}}$ | $C_{\text{rot}}$ (ideal $m = \text{tol}_{\min}$) | $C_{\text{rot}}$ ($m = 0.5\,\text{tol}_{\min}$) | $C_{\text{rot}}$ ($m = 0.1\,\text{tol}_{\min}$) | Marginal Tof-eq / rot ($0.5\times$) | Rotation-Only Score at $Q=30$ |
|---:|---:|---:|---:|---:|---:|
| **19** *(counting floor)* | 124.87 | 127.53 | 133.71 | 6.699 | 3,826 |
| **31** *(B=34 pos.)* | 206.65 | 210.99 | 221.06 | 6.798 | 6,330 |
| **32** *(B=35 optimal pos.)* | 213.51 | 217.99 | 228.39 | 6.804 | 6,540 |
| **33** *(B=36 SOTA)* | 220.38 | 225.00 | 235.73 | 6.811 | 6,750 |
| **50** | 337.97 | 344.97 | 361.23 | 6.894 | 10,349 |
| **80** | 548.20 | 559.40 | 585.41 | 6.989 | 16,782 |
| **100** | 689.70 | 703.70 | 736.21 | 7.034 | 21,111 |
| **200** | 1,407.15 | 1,435.15 | 1,500.16 | 7.174 | 43,054 |
| **500** | 3,610.03 | 3,680.03 | 3,842.56 | 7.360 | 110,401 |

**Exhaustive Positional Binary Grid Floor across all $3{,}133{,}452$ inputs (`exp1_results.txt` §1B):**

| Grid Width $B$ | $n_{\text{rot}} = B - 3$ | $\max_x (|\text{err}|/\text{tol})$ | $\min_x (\text{tol} - |\text{err}|)$ (turns) | $\epsilon$ | $C_{\text{rot}}$ (Tof-eq) |
|---:|---:|---:|---:|---:|---:|
| 33 | 30 | 1.728085 **(FAIL)** | $-2.452 \times 10^{-11}$ | — | $\infty$ |
| 34 | 31 | 0.863743 (PASS) | $4.590 \times 10^{-12}$ | $4.651 \times 10^{-13}$ | 219.12 |
| **35** | **32** | **0.432050 (PASS)** | **$1.913 \times 10^{-11}$** | **$1.878 \times 10^{-12}$** | **217.16 *(GLOBAL MIN)*** |
| 36 | 33 | 0.215981 (PASS) | $2.640 \times 10^{-11}$ | $2.514 \times 10^{-12}$ | 222.00 |
| 37 | 34 | 0.107998 (PASS) | $3.004 \times 10^{-11}$ | $2.776 \times 10^{-12}$ | 228.04 |

**Target Break-Even Budgets vs. $Q$ (`exp1_results.txt` §1C):**

| $Q$ | Max $C$ to beat `58,597.44` | Max Toffolis (at 33r) | Max $C$ for `< 50,000` | Max Toffolis (`< 50k`, 33r) |
|---:|---:|---:|---:|---:|
| 28 | 2,092.77 | 1,862.77 | 1,785.71 | 1,555.71 |
| 30 | 1,953.25 | 1,723.25 | 1,666.67 | 1,436.67 |
| 32 | 1,831.17 | 1,601.17 | 1,562.50 | 1,332.50 |
| 34 | 1,723.45 | 1,493.45 | 1,470.59 | 1,240.59 |
| 35 | 1,674.21 | 1,444.21 | 1,428.57 | 1,198.57 |
| 36 | 1,627.71 | 1,397.71 | 1,388.89 | 1,158.89 |

**Fundamental Consequence:** Any phase-kickback algorithm whose non-Clifford rotation count exceeds $\sim 180\text{--}200$ is mathematically dead **before counting a single Toffoli**, because $C_{\text{rot}} \ge 1{,}435$ alone exceeds SOTA's entire Toffoli count ($1{,}388.66$).

---

## 2. Paradigm 1 — Carry-Save & Direct Phase-Polynomial Kickback Without Wide Product Registers ($Q = 26\text{--}34$)

### 2.1 Why "Direct Monomial Kickback" Fails Under `kickmix` Rotation Pricing
After in-place normalization $x \mapsto (k, n)$ with $n = x \cdot 4^k \in [2^{20}, 2^{22})$ (`22` qubits for $n$ + `3` qubits for $k$ = `25` live qubits), splitting $n$ into top $b$ segment bits $s$ ($N_{\text{seg}} = 3 \cdot 2^{b-2}$ segments on $[1, 4)$) and bottom $r = 22 - b$ offset bits $\delta$ yields a piecewise minimax polynomial:
$$\frac{1}{\sqrt{m}} \approx c_0(s) + c_1(s)\,\delta + c_2(s)\,\delta^2 + c_3(s)\,\delta^3$$
Exact minimax polynomial errors and **optimistic lower-bound** rotation counts (summing each polynomial degree into its own separate stream, shifted by 3-bit $k$; `exp1_results.txt` §3A):

| Degree | $b$ | $N_{\text{seg}}$ | $r$ bits | Max Rel Err | Err / Tol | Coeff widths $(w_0, w_1, w_2, w_3)$ | Separate-Stream $n_{\text{rot}}$ | $C_{\text{rot}}$ Alone (Tof-eq) |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 10 | 768 | 12 | $7.13 \times 10^{-7}$ | 11.96x *(FAIL)* | (26, 17, 0, 0) | 57 | 394.7 |
| **2** | **8** | **192** | **14** | **$3.65 \times 10^{-8}$** | **0.612x (PASS)** | **(26, 19, 12, 0)** | **78** | **545.0** |
| 2 | 9 | 384 | 13 | $4.61 \times 10^{-9}$ | 0.077x (PASS) | (26, 18, 10, 0) | 75 | 523.5 |
| **3** | **6** | **48** | **16** | **$2.92 \times 10^{-8}$** | **0.490x (PASS)** | **(26, 21, 16, 11)** | **102** | **718.2** |
| 3 | 7 | 96 | 15 | $1.93 \times 10^{-9}$ | 0.032x (PASS) | (26, 20, 14, 8) | 96 | 674.8 |

### 2.2 The Ancilla Pinch at $Q \le 34$ (Keeping `n` Intact)
1. **Direct partial-product phasing (`a_i * b_j * theta_{ij}`):** Without summing partial products into a register, phasing each partial product $(c_{1,p}(s) \land \delta_q)$ separately requires $\ge w_1 \cdot r \approx 200\text{--}300$ rotations ($> 1{,}500\text{--}2{,}200$ Tof-eq in rotations alone — even worse than separate-term streams!).
2. **Column-by-column Hamming-weight phasing (Gidney 1709.06648):** Grouping column $m$ into a 4-bit Hamming-weight counter still applies 4 rotations per column across 20+ columns ($\ge 80$ rotations $\implies \ge 560$ Tof-eq) *and* still requires $k$-shifting.
3. **Bit-serial / carry-save streaming ($Y_{36}, Y_{35}, \dots, Y_{11}$):**
   - To keep rotations at $33$, output bit $Y_{w+k}$ must be routed by $k \in [0..7]$ before `Z_POW(2^-w)`. That requires either holding an 8-bit sliding window + 4-bit carry (`25 + 12 = 37` qubits, already $> 36$) or recomputing carries from LSB via spooky pebbling ($O(\sqrt{L})$ to $O(L)$ blowup).
   - Decisively, at $Q \le 34$, keeping `n` (22q) + `k` (3q) leaves only $\le 9$ ancillas, so neither $c_0(s)$ (`26`b) nor $c_1(s)$ (`19`b) can be held. Loading them in 4-bit chunks multiplies QROM passes by $4\text{--}6\times$ (at `deg=2, b=8, N=192`: $4 \times 192 = 768$ Tof for $c_1$ + $6 \times 192 = 1{,}152$ Tof for $c_0$ + partial products + undo $> 2{,}500$ Toffolis!).
   - **Result:** Any circuit keeping `x` (or `n`) intact at $Q \le 34$ scores $> 68{,}000$ (and typically $> 90{,}000$, matching the 62-qubit `Table+Horner` SOTA at `93,555`). **To beat `58,597`, `x` MUST be consumed in place.**

---

## 3. Paradigm 2 — Quake-III Magic-Shift, Log-Domain, IPMN, and Single-Division Halley / Padé `[1/1]`

### 3.1 Fixed-Point Quake-III (`y_0 = C - slope * m`) + Newton / Halley / Padé `[2/2]` (`exp2_results.txt` §1)

| Domain | Zero-Toffoli Shift Guess | $y_0$ | 1-Newton | 2-Newton | 1-Halley | 1-Householder-3 | 1-Padé `[2/2]` |
|---|---|---:|---:|---:|---:|---:|---:|
| $[1, 2)$ *(1b octave)* | `1.62033 - 0.5000*m` (`m>>1`) | $-3.0$b | $-5.4$b | $-10.2$b | $-10.8$b | $-7.6$b | $-18.7$b |
| $[1, 2)$ *(1b octave)* | `1.21677 - 0.2500*m` (`m>>2`) | $-4.9$b | $-9.2$b | $-17.9$b | $-16.7$b | $-13.4$b | **$-28.4$b** |
| $[1, 2)$ *(1b octave)* | `1.30958 - 0.3125*m` | **$-5.0$b** | $-9.3$b | $-18.1$b | $-16.8$b | $-13.6$b | **$-28.7$b** |
| $[1, 4)$ *(no octave)* | `1.37761 - 0.2500*m` | $-2.0$b | $-3.4$b | $-6.2$b | $-7.5$b | $-4.5$b | $-13.2$b |

- **Precision Obstruction:** Even on $[1, 2)$, zero-Toffoli `y_0 = C - (m >> 2)` fails after 1 Newton, 2 Newton, 1 Halley, or 1 Householder-3 step (all $\le 18.1$ bits vs. 24 bits required).
- **Space Obstruction:** Even for 1-step Padé `[2/2]` (28.7b) or 3-step Newton, computing the residual $z_0 = m y_0^2$ requires holding $m$ (`22`q) and $z_0$ (`25`q) simultaneously $\implies Q \ge 47+$, *unless* $y_0 = 1/(4d)$ comes from an in-place square root that consumes $n$ directly into $(d, \delta = n - (4d)^2)$ (which reduces directly to §3.3 and §5 below!).

### 3.2 Log-Domain (`x -> log2 -> -1/2 -> exp2`) & In-Place Multiplicative Normalization (`IPMN`) (`exp2_results.txt` §2–3)
- **Log-Domain Precision Floor:** Because $\left|\frac{d}{dL}(2^{-L/2})/2^{-L/2}\right| = \frac{\ln 2}{2} = 0.3466$, quantizing $L = \log_2 m$ to $B_L$ fractional bits gives relative error `0.3466x tol` at $B_L = 23$ and `0.1733x tol` at $B_L = 24$ (requiring 26 total bits + two full transcendental pipelines).
- **Fused Log+Exp = In-Place Multiplicative Normalization (`IPMN`, ZERO divisor register `d`!):**
  Compute binary digits $d_j \in \{0, 1\}$ such that $m \prod_{j=1}^L (1 + d_j 2^{-j})^2 \to 4$, then form $Y = \prod_{j=1}^L (1 + d_j 2^{-j}) \approx 2/\sqrt{m}$.
  - **Mathematical accuracy (`exp2_results.txt` §3):** Exact binary `IPMN` passes with `0.5000x tol` at $L=25$ and `0.2500x tol` at $L=26$ — **with ZERO divisor register `d`!**
  - **Fatal Reversibility Overlap Obstruction:** Both Pass 1 ($R \leftarrow R + d_j(R \gg (j-1)) + (R \gg 2j) + \text{const}$) and Pass 2 ($Y \leftarrow Y + d_j(Y \gg j)$) require in-place self-shift-and-add $A \leftarrow A + \lfloor A / 2^s \rfloor$.
    - For $s < W/2$ ($j = 1\dots 12$), source $A[s\dots W-1]$ and target $A[0\dots W-1-s]$ **overlap**, and carries propagate upward into the source register.
    - Reversible execution therefore requires either (a) an out-of-place copy of $A$ ($Q \ge 26 + 26 + 3 = 55$), or (b) top-down odd-constant multiplication (`Theorem 5`: controlled increments from MSB down to LSB), which costs $O(W^2/2) \approx 300$ Toffolis **per step** ($> 3{,}000$ Toffolis total!).
    - Even for non-overlapping steps ($s \ge W/2$), the upward carry into the high half requires a reversible comparator $c = [L' < H']$ to uncompute the carry bit, doubling/tripling Toffoli cost.

### 3.3 Single-Division Halley / Padé `[1/1]` (`ROOT(b_D) + AZ-STNRD`) — Honest Gate-Level Audit & Refutation of Prior `< 50,000` Claims!

Starting from in-place $b_D$-bit square root $n = S \cdot D^2 + R$, $R_c = R - SD$, Halley's `[1/1]` Padé identity eliminates `DIV1 + DIV2 + HO` completely in favor of ONE single division:
$$\frac{1}{\sqrt{n/2^{20}}} \approx y_0(D) - \frac{R_c}{D_0(D) + D_1(D)\,R_c}, \qquad D_0(D) \approx 2 u_c^{3/2}, \quad D_1(D) \approx \frac{3}{2} u_c^{1/2}$$
Prior estimates in `moonshot_invsqrt` (`THEOREM_LAB_A_REPORT.md` & `sweep_theorem16_v2_sub50k.py`) projected scores of **`~34,500–48,000`** at $Q = 35\text{--}42$. **Our exhaustive $3{,}133{,}452$-input and gate-by-gate `kickmix` audit (`exp4`, `exp5`, `exp7`, `exp8`) refutes those sub-50k projections and identifies three critical accounting omissions:**

1. **Omission 1 (`y_0(D)` stage peak qubits):** Before division starts, $k(3) + D_{\text{var}}(b_D-1) + R_c(23-b_D) = 25$ qubits are live. Loading and phasing $y_0(D)$ ($K_b = 11\text{--}26$ bits) into qubits while those 25 qubits are live hits $Q_{y_0,\text{1-pass}} = 25 + K_b + 3 = \mathbf{39\text{--}54}$ qubits! Even splitting $y_0(D)$ into 2 chunks ($Q_{y_0,\text{2-chunk}} = 34\text{--}41$) doubles QROM Toffolis and adds $+7$ overlapping rotations.
2. **Omission 2 (True division width $Q_{\text{div}}$ and end-router width $Q_{\text{end}}$ over ALL $3{,}133{,}452$ inputs):** Because $D_0(D) \propto D^3$ spans 3 octaves on $[1, 4)$ (`2` piece qubits) and `|2 * N_al| < D_al` must hold without overflow on every single $x \in [64, 3{,}133{,}452]$, exhaustive verification (`exp8_results.txt` Part 1) shows the true minimum passing configurations are:

| $b_D$ | $N_{\text{rows}}$ | $(w_R, w_D, p_{\text{sh}}, L)$ | Exhaustive 3.13M `err/tol` | $Q_{y_0}$ (1p/2c) | $Q_{\text{swap}}$ | $Q_{\text{div}}$ | $Q_{\text{end}}$ | Honest $Q_{\text{peak}}$ | `DivTof` | Honest `TotTof` | $n_{\text{rot}}$ | **Honest Score $Q \times C$** |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 256 | $(19, 17, 2, 19)$ | 1.0070x *(FAIL)* | 39 / 34 | 33 | 44 | 45 | 45 | 456 | 2,274 | 53 | $\infty$ *(~120k if $L=20$)* |
| **10** | **512** | **$(18, 16, 2, 18)$** | **0.9315x (PASS)** | **40 / 34** | **34** | **42** | **43** | **43** | **409** | **2,766** | **46** | **133,366** |

3. **Omission 3 (Two-Wall Pinch):** Trying to shrink $Q_{\text{div}}$ by pushing $b_D \ge 10$ ($N_{\text{rows}} \ge 512$) explodes the QROM + Feistel swap Toffolis (`swap_tof = 2*(anf_f + anf_i) + 100` $\approx 1{,}180$ Tof at $b_D=10$, `y0_tof` $\approx 540$ Tof) and split-stream rotations ($46\text{--}60$ rotations = $+100\text{--}200$ extra Tof-eq). Conversely, keeping QROM cheap ($b_D \le 8$) drives $Q_{\text{div}} \ge 41\text{--}44$. **Single-Division Halley/Padé `[1/1]` cannot beat `62,994` or `58,597.44`.**

---

## 4. Paradigm 3 — Exact Boolean-Fourier / Walsh-Hadamard Sparse Phase & Hybrid LP

Every Walsh character $\chi_S(m) = (-1)^{S \cdot m}$ can be phased with **0 Toffolis and 0 ancillas** via a CNOT-ladder + 1 `Z_POW` gate. However, **each `Z_POW` costs $\approx 7.0\text{--}7.4$ Toffoli-equivalents**! Exact FWHT spectra (`exp1_results.txt` §2 and `exp3_results.txt` Part 0):

### 4.1 Exact Walsh-Hadamard Spectrum of $1/\sqrt{m}$ on 10-Bit Mantissa Blocks ($N = 1{,}024$)

| Domain | Top-$K$ Walsh Terms (excl. const) | Max Hamming Weight | Max Rel Error | Err / Tol | Rotation Cost Alone (Tof-eq) |
|---|---:|---:|---:|---:|---:|
| $[1, 2)$, $B=10$ | 32 | 3 | $1.73 \times 10^{-3}$ ($2^{-9.18}$) | 29,001x | 218.0 |
| $[1, 2)$, $B=10$ | 200 | 5 | $9.67 \times 10^{-6}$ ($2^{-16.66}$) | 162.3x | 1,435.1 |
| $[1, 2)$, $B=10$ | 400 | 6 | $3.09 \times 10^{-7}$ ($2^{-21.63}$) | 5.18x | 2,926.0 |
| $[1, 2)$, $B=10$ | 800 | 8 | $3.63 \times 10^{-10}$ ($2^{-31.36}$) | 0.01x *(PASS)* | **5,963.8** |
| $[1, 4)$, $B=10$ | 200 | 6 | $1.91 \times 10^{-4}$ ($2^{-12.35}$) | 3,203x | 1,435.1 |
| $[1, 4)$, $B=10$ | 400 | 7 | $1.21 \times 10^{-5}$ ($2^{-16.33}$) | 203.0x | 2,926.0 |
| $[1, 4)$, $B=10$ | **800** | **8** | **$4.83 \times 10^{-8}$ ($2^{-24.30}$)** | **0.81x (PASS)** | **5,963.8** |

### 4.2 Joint Exponent-Mantissa Walsh Spectrum & Replacing `HO` via Scaled HiGHS Minimax LP
- **Joint $(k:3\text{b}, m:10\text{b})$ FWHT (`exp1_results.txt` §2B):** Multiplying by $2^k$ spreads Walsh energy across all bit positions; even **Top-2,048 Walsh terms (`15,871` Tof-eq in rotations alone!)** still fail at **`8,988.6x tol`**.
- **Walsh-Only `HO` Replacement (`exp1_results.txt` §2C & `exp3_results.txt` Part 0):**
  - Unscaled $(u^2 - u^3)$ on 8-bit $u$ needs 28 Walsh terms (`~200` Tof-eq, already $> 143.6$ Tof of arithmetic `HO`).
  - Multiplying by $1/(4d)$ on $(Q:7\text{b}, u:6\text{b})$: Top-256 Walsh terms still fails at `2.22x tol`.
  - Joint $(2^k / 4d)(u^2 - u^3)$: Top-1,024 Walsh terms (`7,792` Tof-eq) still fails at `40.0x tol`.
  - **Properly scaled HiGHS Minimax LP on $k=0$ alone ($x \in [2^{20}, 3{,}133{,}452]$):**
    - 15 weight-$\le 2$ parities of $u_{5\text{b}}$: **`143.98x tol`** (`106` Tof-eq before $k$-scaling).
    - 60 weight-$\le 3$ parities of `(Q_top3, u_5b)`: **`112.24x tol`** (`426` Tof-eq before $k$-scaling).
- **Verdict:** Sparse Walsh-Hadamard phasing is strictly infeasible both standalone and as an LP-assisted replacement for arithmetic `HO`.

---

## 5. Deep Structural Discovery — Why `DIV1+DIV2+HO+MAIN` Dominates, the `m + F_min = 29` Conservation Law, and the Sub-58,597 `Q = 34..35` Path!

### 5.1 Why Factoring $1/(4d + t) = \frac{1}{4d} \cdot \frac{1}{1+u}$ Beats Every Direct Multiplication/Reciprocal Method
After an in-place $26$-bit square root consumes $n$ into $s = \sqrt{n} = s_{\text{hi}} + s_{\text{lo}}$ (`Q = 31`), computing $1/s$ via:
- Newton/Goldschmidt or long division by $s$ holds two 26-bit registers ($Q \ge 52$).
- Piecewise polynomial $c_0(s_{\text{hi}}) - c_1(s_{\text{hi}}) s_{\text{lo}}$ must hold the 18-bit multiplier $c_1 \approx 1/s_{\text{hi}}^2$ alongside 18-bit $s_{\text{lo}}$ ($Q \ge 45$).
- **Only** factoring $1/s_{\text{hi}}^2 = (1/s_{\text{hi}}) \cdot (1/s_{\text{hi}})$ (i.e. dividing twice by the short $m$-bit divisor $d = s_{\text{hi}}$) avoids holding any wide coefficient or divisor register!

### 5.2 Theorem 5 — The Exact `m + F_min(m) = 29` Conservation Invariant (`exp3` Part 2 & `exp7`–`exp9`)
Exhaustive verification across all $3{,}133{,}437$ inputs $x \ge 16$ for divisor widths $m \in \{3, 4, 5, 6, 7\}$ ($d = 2Q + 1$ has $m + 2$ bits, $c_0 = 2^{9-m} d$, `MAIN` always executes 26 non-restoring rows $t = 25-m \dots -m$):

| $m$ | $d$ width | $\max|u|$ | `N_reg` bits | `C_ho` bits | `const_y` | `fn_d_y` | `const + fn` | $F_{\text{easy}} / F_{\min}$ | **$m + F_{\min}$** | $Q_{\text{easy}} = 5 + m + F_{\text{easy}}$ | $Q_{\min} = 5 + m + F_{\min}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 9b | 0.003891 | 21 | 12 | 2 | 5 | **7** | 24 / 22 | **29** | 36 | **34** |
| **6** | **8b** | **0.007752** | **22** | **14** | **2** | **4** | **6** | **24 / 23** | **29** | **35** | **34** |
| **5** | **7b** | **0.015385** | **23** | **16** | **2** | **3** | **5** | **24 / 24** | **29** | **34** | **34** |
| 4 | 6b | 0.030303 | 24 | 18 | 2 | 2 | **4** | 25 / 25 | **29** | 34 | **34** |
| 3 | 5b | 0.058824 | 25 | 20 | 2 | 1 | **3** | 26 / 26 | **29** | 34 | **34** |

**Proof & Consequence:** Because $|u| \le 2^{-(m+1)}$, exactly $m$ leading quotient signs of $N/d$ (`const_y = 2`, `fn_d_y = m - 2`) are determined by $(Q, y_{m+1})$, leaving $27 - m$ irreducible held signs plus 2 remainder bits:
$$F_{\min}(m) = 29 - m \quad \Longrightarrow \quad m + F_{\min}(m) = 29 \quad \Longrightarrow \quad Q_{\min} = 3(k) + 29 + 2(\text{carries}) = \mathbf{34}.$$
Shrinking $m$ below $5$ **cannot** reduce $Q$ below `34` because $F_{\min}$ grows bit-for-bit as $m$ shrinks while `HO` explodes!

### 5.3 Actionable Sub-58,597 Opening Inside the Root-and-Divide Family: `m = 6 (Q=35)` & `m = 5 (Q=34)` + `delta/d DIV1`
Calibrated identically against `19ac00a3612d` (`m=7, Q=36`, measured `60,127.78`, model `59,085` at ideal-rounded raw 33r) and `lijiancheng123 V30` (`58,597.44`, `-45` Tof undo polish), **replacing Continued-Root `DIV1` (11–13b row width, `+32.5` undo premium) with `delta/d DIV1` (width $m+1$, using the 4–5 spare carry wires available inside $Q=34\text{--}35$ during `DIV1` for 0 undo premium)** yields (`exp8_results.txt` Part 2 & `exp9_results.txt` Part 2):

| Variant | $Q$ | `ROOT+NORM` | `DIV1` | `DIV2` | `HO` | `MAIN` | `END` | `ROT (33r)` | Total $C$ | **Projected Score** | **With V30 Undo (-45 Tof)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $m=7$ Cont-Root *(cal. `19ac00a3`)* | 36 | 174 | 332 | 243 | 144 | 388 | 133 | 227 | 1,641.2 | 59,085 | 57,465 |
| $m=6$ Cont-Root | 35 | 152 | 354 | 224 | 212 | 348 | 133 | 227 | 1,649.0 | **57,715** | **56,140** |
| **$m=6$ `delta/d DIV1`** *(BEST CLEAN)* | **35** | **152** | **244** | **224** | **267** | **348** | **133** | **227** | **1,594.1** | **55,794** | **54,219** |
| $m=5$ `delta/d DIV1` | 34 | 133 | 221 | 202 | 403 | 305 | 133 | 248 | 1,643.9 | **55,894** | **54,364** |

- **Exhaustive 3,133,452-input precision verified (`exp9_results.txt` Part 2):** `delta/d` at $m=6$ (`delta=16b, W_Peps=21b, C_eps=15b`) achieves **`0.3662x tol`** (`rot = 223.0` Tof-eq) with raw dyadic 33 rotations before any HiGHS LP optimization, and $m=6$ keeps $F_{\text{easy}} = 24$ (exact same 3-sign top fold as $m=7$, zero 8-input END synthesis!).
- **Engineering caveat (`exp9_results.txt` Part 1):** Unlike $m=7$ where 2-stage triangular in-place `HO` fits in `col = 0` collisions with `0.95` N-LSB max error, at $m=6$ (`L_ho = 13..15`) achieving `col = 0` bijectivity requires using the 4–5 spare ancillas available during `HO` (since `k(3) + d(6) + 2P(21) = 30 < 35`) for a clean carry-parked Wallace-tree + Horner-cube synthesis (`~84..106` Tof fwd).

---

## 6. Final Summary Matrix of All Paradigms Tested

| Paradigm | Non-`DIV1+DIV2`? | Exhaustive 3.13M Pass? | Honest Peak $Q$ | Honest $C$ (Tof-eq) | Honest Score $Q \times C$ | Primary Mathematical Obstruction / Status |
|---|---:|---:|---:|---:|---:|---|
| Published SOTA (`lijiancheng123 V30`) | No | Yes (official) | 36 | 1,627.7 | **58,597** | Reference benchmark |
| Clean-Source SOTA (`V155`) | No | Yes (official) | 39 | 1,615.2 | **62,994** | Reference benchmark |
| **1. Carry-Save / Direct Phase-Poly ($Q \le 34$)** | **Yes** | Yes (deg 2, $b=8$) | $\le 34$ | $> 2{,}300$ | **$> 78{,}000$** | 78–102 rotations (`545–718` Tof-eq) + chunked QROM (`>1,800` Tof) |
| **2A. Quake-III + NR / Halley / Padé `[2/2]`** | **Yes** | Only Padé `[2/2]` | $\ge 47$ | $> 1{,}900$ | **$> 90{,}000$** | 5.0b seed too weak for 1-Halley/2-NR; $m y_0^2$ forces $Q \ge 47$ |
| **2B. In-Place Multiplicative Norm. (`IPMN`)** | **Yes** | Yes ($L=25$: `0.50x`) | 55 *(or 32)* | $> 1{,}700$ *(or $> 3{,}300$)* | **$> 93{,}500$** | $A \leftarrow A + (A \gg s)$ overlap forces $Q \ge 55$ or $O(W^2)$ Tof |
| **2C. Single-Div Halley / Padé `[1/1]` (`b_D=10`)** | **Yes** | Yes (`0.9315x`) | **43** | **3,101.5** | **133,366** | Refutes prior `<50k` claims: $Q_{\text{div}}=42, Q_{y_0}=41\text{--}54$, 512-row QROM |
| **3. Walsh-Hadamard Sparse / Hybrid LP** | **Yes** | 800 terms ($[1,4)$) | 26 | $> 6{,}000$ | **$> 156{,}000$** | 800 terms = `5,964` Tof-eq BEFORE $2^k$; 60-term `HO` LP fails (`112x`) |
| **4. In-Family `m=6` (`delta/d DIV1`) + Carry Bank** | No (variant) | Yes (`0.366x` raw) | **35** | **~1,549–1,594** | **~54,219–55,794** | **Best actionable sub-58,597 path** (handoff to `Q=35` clean-source lane) |
| **5. In-Family `m=5` (`delta/d DIV1`) + Carry Bank** | No (variant) | Yes (`0.371x` raw) | **34** | **~1,599–1,644** | **~54,364–55,894** | Hits exact $Q_{\min} = 34$ floor (`m + F_min = 29`), harder `HO_m5` |
