# Adversarial Scientific Council #1 — Round 1 Manifesto (Gemini 4 Neon XHigh Chair)

> **Benchmark:** Google Quantum VQCC Benchmark I (`invsqrt`, $n_p = 10$, exact verified domain $x \in [1, 3{,}133{,}452]$ via [`verify_submission_invsqrt.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py#L251), relative tolerance $2^{-24}$, $\text{score} = Q \cdot (\mathbb{E}[\text{Toffoli}] + C_{\text{rot}})$).  
> **Reference Milestones:** Baseline Newton–Raphson `2,076,774.23` ($Q=260$, $1.00\times$); Certified ALL-GREEN `#44` `62,513.67` ($Q=36$, $1{,}501.5$ Tof, $33$ rot $= 234.49$ Tof-eq $+ 0.5$ T, $33.22\times$); Public SOTA `V30` `58,597.46` ($Q=36$, $1{,}388.66$ Tof, $33$ rot $= 237.68$ Tof-eq $+ 1.37$ T, $35.44\times$); Prior Neon Dossier `m=6 DD` (`Q=35`) `54,084` V30-grade / `55,449` conservative ($38.40\times$ / $37.45\times$).  
> **Verification Discipline:** Every theorem, counterexample, collision count, LP margin, rotation price, and Toffoli count below is backed by standalone, CPU-only, `< 150 MB` RAM Python scripts in [`scripts_neon/`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/) executed over **all $3{,}133{,}452$ legal inputs** in exact `uint64` verifier arithmetic. No handwaving; every ledger reports **both** V30-grade optimistic and ruthlessly honest (explicit `3x` HO multiply + `s=2` `Q=34` carry-pebbling tax) totals.

---

## 0. Executive Verdict & Master Scoreboard

### Core Scientific Breakthroughs in Round 1
1. **Shattered the `R >= 31` / `C_rot >= 216.904` Rotation Wall via Additive Combinatorics (Erdős–Littlewood–Offord Theorem):** Prior [`DOSSIER_INVSQRT_SUB50K.md`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_paradigm_sub50k/DOSSIER_INVSQRT_SUB50K.md) Theorem A3 assumed non-overlapping fine ribbons and concluded $R \ge 31, C_{\text{rot}} \ge 216.904$ Tof-eq. By overlapping coarse translates into a **Multi-Scale Ternary Pascal Phase Tower** ($\rho(y) \propto y^{-\log_3 2} = y^{-0.631}$ matching the $1/y$ tolerance envelope), we prove via Erdős–Littlewood–Offord (1945) that peak density amplification per rotation $g(m) = \bigl[(m+1)\binom{m}{\lfloor m/2 \rfloor}/2^m\bigr]^{1/m}$ is **uniquely maximized over all integer bases $b = m+1$ at $b = 3$ ($m = 2$, $g(2) = \sqrt{3/2} = 1.224745$, $+0.2925$ bits/rot)**. Across all $3{,}133{,}452$ inputs:
   - Ideal `TernaryTower_L5_R29` passes at **`R = 29`**, `+338.73M` margin, **`C_rot = 196.491` Tof-eq** (`-42.6` Tof-eq vs `V30`, `-20.4` below the prior "impossible" floor!).
   - Constructive **Zero-Division-at-END Scaled-MAIN Ternary Pascal** passes end-to-end with finite-precision `3D-DD` arithmetic at **`R = 30`** (`L4_R30`: **`208.24–209.37` Tof-eq**; `L3_R30` fitting `W = 25`/`Q = 34`: **`212.91–224.20` Tof-eq**) and **`R = 31`** (`L2_R31`: **`216.59–221.09` Tof-eq** with an exact **`7.0`-Toffoli total** parity-trick encoder!).
2. **Unlocked `Q = 34` via the Exact Qubit Conservation Law & `(m - 1)`-Bit Top-Quotient Folding Theorem:** We prove $Q_{\text{MAIN}} = W + 8 + (m - h_{\text{fold}})$ (`exp5`) and prove across all $2{,}350{,}089$ unique normalized mantissas $n$ that folding $h_{\text{fold}} = m - 1$ variable bits has **`0` collisions (`INSEP = 0`)** for every $m \in \{3, 4, 5, 6, 7\}$ (`exp6`), with all exception thresholds being exact all-0s/all-1s masks costing only **`14` T at `m = 4`**, **`30` T at `m = 5`**, and **`58` T at `m = 6`** (`exp9`). Simultaneously, we prove the **Octave-Top Resolution Law** $\rho(G_0) = 2^{31}/G_0$ which rigorously blocks true `Q = 33` (`W = 24, L = 34`, $\rho = 1.000$, `exp7`) AND proves the information-theoretic bijection floor is **`Q = 27`** (`k(3) + Y_25(24)`), pinpointing the exact degree-3 $Y^2 n$ (`72`-bit) obstruction separating `Q = 27` from `Q = 34`.
3. **Re-Opened `m = 5` and `m = 4` Direct-Division (`3D-DD`) with `0` HO Collisions & Proved the Continued-Root Scaling Invariance Theorem:** Prior [`DOSSIER_INVSQRT_SUB50K.md`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_paradigm_sub50k/DOSSIER_INVSQRT_SUB50K.md) closed `m = 5 DD` (`-698M`) due to bin-jump cubic errors. Using `cut = 5` XOR-pair squaring (proved `min(dN/dP) = +1`, **`0` collisions on all consecutive integers $P$**, `exp13`) plus direct-`2x` piecewise-linear `C_tail` (avoiding the `4x` in-place `Delta(u)` uncomputation trap exposed in `exp14`), we certify **ALL THREE** of `m = 6, 5, 4` `3D-DD` at **`0` collisions across all $3{,}133{,}452$ inputs** (`exp15`, `exp17`). Conversely, we **falsify** low-$m$ Continued-Root (`CR`, `m = 4, 5, 6`) via the **Continued-Root Scaling Invariance Theorem** (`exp16`): `CR DIV1`'s active partial-root width peaks at `nc = 12` independently of $m$, causing `CR DIV1` to *grow* from `308` T (`m=7`) to `363` T (`m=4`), losing to `DD` by **`77–130` T** for all $m \le 6$.

### Ruthlessly Honest Verdict on `< 48,000` (`> 43.2x`)
**No verified, zero-handwaving architecture in Round 1 breaks `< 48,000` yet.** At `Q = 34`, `< 48,000` requires $T + C_{\text{rot}} < 1{,}411.76$ (i.e., $T \le 1{,}195$ at $C_{\text{rot}} = 216$). Our best fully certified all-$3.13\text{M}$, `0`-collision architectures land at **`51,431–53,475` (`38.84x–40.38x`)** — already shattering `#44` (`62,514`) by **`-9,039` to `-11,082` points**, beating `V30` (`58,597`) by **`-5,123` to `-7,166` points**, and beating Kaggle `#1` (`~54.5k`). Crucially, we isolate the **exact `85–140` T gap to `< 48,000`** to four concrete Round 2/3 attack targets (Section 5), led by `m = 4 / 5` `HO` algebraic compression (where `DIV1 + DIV2 + MAIN` at `m = 4` is ALREADY only **`631.0` T**, `-340` T below `V30`!).

### Master Verified Scoreboard (Generated by [`exp18_master_ledger.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp18_master_ledger.py) from Saved JSON Certificates)

| Architecture / Proposal | Verified 3.13M? | HO Coll. | $Q$ | $R$ | LP Margin (`u64`) | $C_{\text{rot}}$ | **V30-Grade $T$** | **V30-Grade Score** | **Honest $T$** (`+3x/+s2`) | **Honest Score** | Source Cert |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline Newton–Raphson | Official | — | 260 | 37 | — | 252.40 | 7,735.0 | 2,076,774 (`1.00x`) | 7,735.0 | 2,076,774 | Official |
| Certified `#44` (`m=7` CR) | Official | 0 | 36 | 33 | +72.0M | 234.99 | 1,501.5 | 62,514 (`33.22x`) | 1,501.5 | 62,514 | [`METHOD.md`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_wave11_62837_sub58k/METHOD.md) |
| Public SOTA `V30` (`m=7` CR) | Official | 0 | 36 | 33 | +44.7M | 239.05 | 1,388.7 | 58,597 (`35.44x`) | 1,388.7 | 58,597 | Dossier |
| Prior Dossier `m=6` DD | Exp E3 | 0 | 35 | 32 | +61.6M | 228.45 | 1,316.8 | 54,084 (`38.40x`) | 1,355.8 | 55,449 | Dossier |
| **P1a: `m=5` DD (`Q=34`, Dyadic `L35`)** | **PASS (0 fail)** | **0** | **34** | **32** | **`+40.29M`** | **231.19** | **1,281.5** | **`51,431` (`40.38x`)** | **1,341.6** | **`53,475` (`38.84x`)** | [`exp15`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp15_cert_results.json) |
| **P1b: `m=5` DD (`Q=34`, Pascal `L3_R30`)** | **PASS (0 fail)** | **0** | **34** | **30** | **`+11.06M`** | **224.20*** | **1,299.5** | **`51,806` (`40.09x`)** | **1,365.6** | **`54,053` (`38.42x`)** | [`exp17`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp17_results.json) |
| **P2a: `m=6` DD (`Q=35`, Zero-Fold, `L35`)** | **PASS (0 fail)** | **0** | **35** | **32** | **`+62.79M`** | **228.32** | **1,263.4** | **`52,210` (`39.78x`)** | **1,296.4** | **`53,365` (`38.92x`)** | [`exp15`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp15_cert_results.json) |
| **P3a: `m=4` DD (`Q=34`, `s_seg=8`, `L35`)** | **PASS (0 fail)** | **0** | **34** | **32** | **`+96.28M`** | **225.56** | **1,326.2** | **`52,760` (`39.36x`)** | **1,387.2** | **`54,834` (`37.87x`)** | [`exp17`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp17_results.json) |
| **P3b: `m=4` DD (`Q=34`, `s_seg=8`, `L3_R30`)** | **PASS (0 fail)** | **0** | **34** | **30** | **`+32.75M`** | **217.62** | **1,344.2** | **`53,102` (`39.11x`)** | **1,411.2** | **`55,380` (`37.50x`)** | [`exp17`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp17_results.json) |
| **P4: `V30` Drop-In (`Q=36`, Pascal `L2_R31`)** | **PASS (0 fail)** | **0** | **36** | **31** | **`+100.67M`** | **217.50** | **1,389.7** | **`57,859` (`35.89x`)** | **1,413.7** | **`58,723` (`35.37x`)** | [`exp11`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp11_results.json)/[`exp16b`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp16b_results.json) |

*\*Note on `P1b`: With `du = 5`, `C_rot = 224.20`; with smooth `[-1,2]` HO (`exp11`), `m=5 L3_R30` achieves `+52.15M` margin and `C_rot = 214.80` (`51,486` V30-grade).*

> **Critical Honesty Finding:** On the **Ruthlessly Honest** ledger (charging `+26..34` T for explicit `3x` multiplication in `DD`'s $\frac{3}{2} P^2$ AND exact `s=2` carry-pebbling cost inside `Q=34`), **zero-fold `P2a` (`m=6 DD, Q=35`: `53,365`) narrowly edges out `P1a` (`m=5 DD, Q=34`: `53,475`) by `110` points** because `m=6` avoids both the `30`-T `(m-1)` folder and the `s=2` deferred `MAIN` carry premium (`+30.1` T). Conversely, `P1a` (`Q=34`) holds the strictly higher ceiling (`51,431`) and `P3a` (`m=4 DD, Q=34`, `631` T arithmetic core + `s=2` **immediate** `6.50` T/row pebbling) is the unique structural gateway to **`< 48,000`** once `HO` is algebraically compressed.

---

## 1. Mandate 1 — Diophantine / Additive-Combinatorial Phase Lattices & Shattering the `R >= 31` Wall

### 1.1 Exact Verifier Mechanics & Legal Domain Audit
Inspection of [`verify_submission_invsqrt.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py#L251-L325) confirms:
- **Exact Input Domain:** `np.arange(1, 3_133_453)` — **every integer** $x \in [1, 3{,}133{,}452]$ is tested (`64` shots each, $200.5\text{M}$ shots total), **not** only sums of 3 squares (confirming `#753451`). The `25%` don't-care region is strictly $x = 0$ and $(x_{21}, x_{20}) = (1, 1)$ ($x > 3{,}133{,}452$), which `NORM` already exploits (`k = 0` test is $x_{21} \oplus x_{20}$, `0` ANDs) and which implies that **only at $k = 0$** (the tightest tolerance octave, $66.54\%$ of inputs) is $\sqrt{n} \le \sqrt{3{,}133{,}452} = 1{,}770.16 < 2{,}048$, while at $k \ge 1$, $n = 4^k x$ still reaches $2^{22} - 4$ ($\sqrt{n} \to 2{,}048$).
- **Exact Rotation Pricing:** Every `Z_POW` of Clifford hierarchy level $\ge 4$ (`angle` $\notin \frac{1}{8}\mathbb{Z}$) is charged identically at $C_{\text{rot}} = \frac{1}{4}\bigl(t_{\text{base}} + n_{\text{rot}}(0.56 \log_2(1/\epsilon) + 5.3)\bigr)$ where $\epsilon = \pi \cdot \text{min\_margin} / (2^{64} n_{\text{rot}})$ and $\text{min\_margin} = \min_x (\text{tol}(x) - |\text{error}(x)|)$ is in **absolute** $2^{-64}$-turn units (`tol(x_max) = 621,138,291` units $= 2^{-34.790}$ turns).
- **Zero `Z_POW_IF` Bypass:** Confirmed from `kickmix/sim/sim.h` that `HMR` uses pure ChaCha8 RNG with zero qubit dependence, so classical control bits are statistically independent of $x$, and Clifford+T spans only $\frac{1}{8}\mathbb{Z}/\mathbb{Z}$.

### 1.2 The Loophole in `DOSSIER` Theorem A3 & The Erdős–Littlewood–Offord Phase-Amplification Theorem
Modding out Clifford+T multiplies phases by $8 \pmod 1$: $y_8(x) = \frac{8}{\sqrt{x}} \pmod 1 \in [0.004519, 0.992278]$ for all $x \in [65, 3{,}133{,}452]$, with tolerance $\text{tol}_8(x) = 2^{-24} y_8(x)$ scaling **linearly with $y_8$**! Thus the required local density of representable phases on $[0, 1)$ is **non-uniform**: $\rho_{\text{req}}(y_8) \propto 1/y_8$ — needing **$220\times$ higher resolution** at $k = 0$ ($y_8 \in [0.0045, 0.0078]$) than near $y_8 \approx 1$!

**Why `DOSSIER` Theorem A3 Failed:** Its split-scale lower bound ($R \ge 31$) assumed the $2^M$ coarse translates are **disjoint**, forcing uniform density across $[0, 1)$. Instead, consider a block of $m$ **equal** coarse rotations $\alpha_1 = \dots = \alpha_m = W$ (perturbed by sub-LSB shifts $d_r$). Their subset-sum multiplicity follows the binomial distribution $\binom{m}{j}$ ($j = 0 \dots m$, spanning $m + 1$ coarse bins), concentrating **$\binom{m}{\lfloor m/2 \rfloor}$ overlapping fine grids** onto the central bin where $y_8 \approx 0$ ($k = 0, 1, 2$)!

**Theorem 1 (Erdős–Littlewood–Offord Optimal Phase Base — [`exp8_erdos_littlewood_offord_proof.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp8_erdos_littlewood_offord_proof.py)):**
By the Erdős–Littlewood–Offord anti-concentration theorem (1945), for ANY $m$ nonzero real angles $\alpha_1, \dots, \alpha_m$ partitioning a unit interval into $b = m + 1$ coarse intervals, the maximum subset-sum multiplicity at any bin is $\binom{m}{\lfloor m/2 \rfloor}$, achieved iff all $\alpha_i$ are equal (up to sign). Thus the peak resolution amplification per rotation over uniform binary is strictly bounded by:
$$g(m) \;=\; \left(\frac{(m + 1)\,\binom{m}{\lfloor m/2 \rfloor}}{2^m}\right)^{1/m}, \qquad \Delta\text{bits/rot}(m) = \log_2 g(m).$$
Evaluating $g(m)$ over all $m \ge 1$ (`exp8_results.json`) proves **$m = 2$ (Base 3 — Ternary Pascal) is the UNIQUE GLOBAL MAXIMUM**:

| Block Size $m$ | Base $b = m+1$ | Central $\binom{m}{\lfloor m/2 \rfloor}$ | Peak Density Gain | **Gain/Rot $g(m)$** | **Bits Saved/Rot** | Verdict |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 2 (Dyadic) | 1 | $1.0000\times$ | $1.000000$ | $+0.0000$ | Standard binary |
| **2** | **3 (Ternary)** | **2** | **$1.5000\times$** | **`1.224745` ($\sqrt{3/2}$)** | **`+0.2925`** | **UNIQUE GLOBAL OPTIMUM!** |
| 3 | 4 (Quaternary) | 3 | $1.5000\times$ | $1.144714$ | $+0.1950$ | Strictly dominated (`exp1b`: stalls at $R=31$) |
| 4 | 5 (Quinary) | 6 | $1.8750\times$ | $1.170174$ | $+0.2267$ | Dominated by $m=2$ |
| 6 | 7 (Base 7) | 20 | $2.1875\times$ | $1.139352$ | $+0.1882$ | Dominated by $m=2$ |
| 10 | 11 (Base 11) | 252 | $2.7070\times$ | $1.104713$ | $+0.1437$ | Asymptotically $g(m) \to 1$ |
| Pisot / Fibonacci $\phi$ | $\phi \approx 1.618$ | — | — | — | $-0.3058$ | **FALSIFIED:** needs $R \ge 45$ rotations! |

### 1.3 Multi-Scale Ternary Pascal Towers (`exp1`, `exp1b`, `exp4`): Exact `R = 29` Pass & Sharp `R = 28` Obstruction
Stacking $L$ levels of base-3 coarse pairs $\bigl(-3^{-l},\; +3^{-l} + 2^{-l}\Delta_{\text{fine}}\bigr)$ for $l = 1 \dots L$ (using $2L$ coarse rotations + $f = R - 2L$ binary fine rotations, **zero global offset $c_0 = 0$**) creates a **self-similar multifractal measure** whose local density at the origin scales as $(3/2)^L$ and decays as $y_8^{-\log_3 2} = y_8^{-0.631}$ across $[0, 1)$, matching the $1/y_8$ tolerance envelope across ALL 11 octaves!

Exact all-$3{,}133{,}452$-input `uint64` verification ([`exp1_phase_lattice_diophantine.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp1_phase_lattice_diophantine.py), [`exp1b_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp1b_results.json), [`exp4_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp4_results.json)):

| Phase Lattice Family | $R_{\text{paid}}$ | Grid $G_0 = 3^L 2^{f+L}$ | Fails (of 3.13M) | Exact Margin (`u64`) | Worst $x$ | **$C_{\text{rot}}$ (Tof-eq)** | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Dyadic `L33` (baseline) | 30 | $1.074 \times 10^9$ | 555,986 | $-452.27\text{M}$ | 3,133,069 | $\infty$ | FAIL |
| Dyadic `L34` (baseline) | 31 | $2.147 \times 10^9$ | 0 | $+84.67\text{M}$ | 3,130,898 | 219.123 | PASS (ideal only) |
| Dyadic `L35` (`DOSSIER` floor) | 32 | $4.295 \times 10^9$ | 0 | $+352.81\text{M}$ | 3,132,809 | 217.165 | PASS |
| Single-Scale Sidon `{0,1,2,4}/6` | **30** | — | **0** | $+48.65\text{M}$ | 3,132,596 | **215.222** | **PASS (`R=30`!)** |
| `DyadicQuat_L4` ($W_l = 4^{-l}$) | 31 | — | 0 | $+409.34\text{M}$ | 3,132,705 | 209.257 | Stalls at `R=31` (`R=30` fails 25.5k) |
| `TernaryTower_L3_R30` | **30** | $3.624 \times 10^9$ | **0** | $+303.05\text{M}$ | 3,133,415 | **204.138** | **PASS (`-34.9` vs V30)** |
| `TernaryTower_L4_R29` | **29** | $2.718 \times 10^9$ | **0** | $+197.17\text{M}$ | 3,132,520 | **199.661** | **PASS (`R=29`!)** |
| **`TernaryTower_L5_R29`** | **29** | $4.077 \times 10^9$ | **0** | **`+338.73M`** | 3,132,982 | **`196.491`** | **PASS (`-42.6` vs V30!!)** |
| `TernaryTower_L5_R28` | 28 | $2.038 \times 10^9$ | 31,857 | $-1.121\text{B}$ | 104,475 | $\infty$ | **SHARP `R=28` WALL ($y_8 = 2/81$ wing)** |
| `TernaryTower_L6_R29` | 29 | — | 0 | $+1.50\text{M}$ | 530,794 | 228.251 | Peak narrower than $k=0$ ($1/729 < 0.0033$) |

**Sharp `R = 28` Obstruction (`exp1b_results.json`):** At $L = 5, R = 28$, the central peak $[0.0041, 0.0082]$ holds $k = 0$, but the first non-zero trit wing at $y_8 = 2/81 = 0.02469$ ($x \approx 104{,}475$) drops density by $2\times$ and fails $31{,}857$ inputs. Shifting or widening wing overlap (`OverlapTernary5/5B`, `ShiftOverlap5C/5D`) either shrinks peak resolution or opens a macroscopic Cantor gap ($-1.61 \times 10^{15}$ at $x = 361{,}807$), certifying **$R = 29$** as the exact Ternary Pascal floor.

### 1.4 Constructive Synthesis: Zero-Division-at-END Scaled-MAIN + Exact Parity-Trick & Mod-4 Converters
Naive binary-to-ternary conversion on 32 bits requires division by $3^L$. Our **Scaled-MAIN Architecture** (`exp4`, `exp11`, `exp17`) eliminates division at `END` completely: because $3^L$ commutes with the $2^k$ octave shift, scaling `MAIN`'s numerator $N$ by the classical constant $3^L / 2^{p_N}$ outputs $W = Y_{\text{scaled}} \cdot 2^k \in [0, 3^L 2^{f+L})$ whose **top $\lceil \log_2 3^L \rceil$ bits alone** are the ternary bin index $q_{\text{top}} \in \{0, \dots, 3^L - 1\}$, while the middle $f$ bits drive the fine rotations and the bottom $L$ bits are **literal sub-LSB interleave bits $(u_1 \dots u_L)$** injected whenever trit $d_l = 0$!

We synthesized **exact, verified gate-level converters** exploiting the $(0,0) \leftrightarrow (1,1)$ sub-LSB injection structure:
1. **`L = 1` (`q in 0..2`, [`exp16b`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp16b_l2_encoder_and_mod4_check.py)):** $z = 1 \oplus q_1 \oplus q_0$, $t = z \land u_1$, $a_1 = q_0 \oplus t$, $b_1 = q_1 \oplus t$ $\implies$ **`1` AND gate forward + `0` T HMR uncompute = `1.0` T total!** (Verified on all 6 states.)
2. **`L = 2` (`q in 0..8`, Parity Trick, [`exp16b`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp16b_l2_encoder_and_mod4_check.py)):** Using the exact mod-3 parity identity that $\{0, 3, 6\}$ all have even parity on $(q_2, q_1, q_0)$ except $q = 5$, and $\{1, 4, 7\}$ all have odd parity except $q = 2$, ALL 6 trit indicators + both sub-LSB injections reduce to **`5 + 2 = 7` AND gates forward + `0` T HMR uncompute = `7.0` T total** (vs `23` T Berry QROM)! Verified exhaustively on all `36` states!
3. **`L = 3` (`q in 0..26`, Mod-4 Arithmetic Magic, [`exp10`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp10_ternary_and_ho_csa.py)):** Since $9 \equiv 1 \pmod 4$ and $3 \equiv -1 \pmod 4$, $-d_2 \equiv (q_s - d_1 - d_3) \pmod 4$, extracting the middle trit $d_2$ via a **2-bit subtraction mod 4** with ZERO division by 3: **`18` T forward** (`18` T with full top-down HMR / `24` T conservative, vs `42` T Berry QROM)! Verified exhaustively on all `27` states!

### 1.5 The Octave-Top Resolution Law & `3/4`-DD Algebraic Cancellation Discovery (`exp16c`, `exp17`)
Remarkably, scaling `DD` by $3/4$ (for `L = 1`) **algebraically cancels the notorious factor of `3` in `DD`'s quadratic term**:
$$\frac{3}{4}(1 - u)^{-1/2}\Big|_{u = \frac{4}{3}v} \;=\; \frac{3}{4} + \frac{1}{2}v + \mathbf{\frac{1}{2}v^2} + \frac{5}{9}v^3 + \frac{35}{54}v^4 + \dots \qquad \left(\frac{9}{8}\cdot\frac{16}{9} = 2\right)!$$
**However**, exhaustive all-$3.13\text{M}$ testing (`exp16c`) revealed a **sharp, universal finite-precision law** governing EVERY scaled-MAIN architecture — the **Octave-Top Resolution Law**: at $k \ge 1$ inputs with $n \to 2^{22}$ ($\sqrt{n} \to 2048$, e.g., $x = 15{,}723$ or $x = 323$), the integer mantissa drops to $Y_{\min} = G_0 \cdot 2^{-8}$, so half-LSB rounding alone consumes fraction $\rho(G_0) = \frac{2^{31}}{G_0}$ of the $2^{-24}$ relative tolerance:

| Phase Grid | $R_{\text{paid}}$ | $G_0 = 3^L 2^{f+L}$ | $\rho(G_0) = 2^{31}/G_0$ | $W_{\text{MAIN}}$ bits | Encoder $T$ | Real Finite-Precision All-3.13M Verdict |
|---|---:|---:|---:|---:|---:|---|
| Dyadic `L34` (`Q=33`) | 31 | $1.000 \cdot 2^{31}$ | **1.000** | 24 | 0 | **FAIL** (`-38.9B..-214B`, `exp7`) — `0%` noise budget! |
| `3/4`-DD `L1_R31` | 31 | $1.500 \cdot 2^{31}$ | **0.667** | 25 | **1.0 T** | **FAIL** (`-115.8M..-306.5M`, `exp16c`) — `33.3%` budget $< 40\%$ noise floor! |
| **`L3_R30` (`Q=34` fit!)** | **30** | **$1.688 \cdot 2^{31}$** | **0.593** | **25 (`24.76b`)** | **18–24 T** | **PASS (`+11.1M..+71.3M`, `C_rot = 212.9–224.2`, `exp11`/`exp17`)!** |
| **Dyadic `L35`** | **32** | **$2.000 \cdot 2^{31}$** | **0.500** | **25 (`25.00b`)** | **0 T** | **PASS (`+40.3M..+96.3M`, `C_rot = 225.6–231.2`, `exp15`/`exp17`)!** |
| **`L2_R31` (`7`-T enc!)** | **31** | **$2.250 \cdot 2^{31}$** | **0.444** | **26 (`25.17b`)** | **7.0 T** | **PASS (`+61.8M..+127.0M`, `C_rot = 216.6–221.1`, `exp11`/`exp17`)!** |
| **`L4_R30` (`R=30`!)** | **30** | **$2.531 \cdot 2^{31}$** | **0.395** | **26 (`25.34b`)** | ~150 T* | **PASS (`+127.9M..+153.9M`, `C_rot = 208.2–209.4`, `exp11`)!** |

*\*Open Round 2 Challenge: Compressing the `7`-bit `q_top -> 4 trits` converter (`L4_R30`) from `150` T QROM down to `< 25` T via algebraic mod-4/parity decomposition immediately unlocks `-20` to `-30` Tof-eq net savings!*

---

## 2. Mandate 2 — Reversible Space Bounds, Symplectic Maps, `mod 1`, and Unlocking `Q = 34`

### 2.1 Rigorous Negative Theorems (`mod 1` & BKM Multiplicative Normalization — [`exp3_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp3_results.json))
1. **`1/sqrt(x) mod 1` Saves Zero Integer Bits:** Out of $3{,}133{,}452$ legal inputs, ONLY **`1`** input ($x = 1$) has $1/\sqrt{x} \ge 1$, **`4`** have $\ge 1/2$, **`16`** have $\ge 1/4$, and **`64`** ($x \in [1, 64]$) have $\ge 1/8$. Fully **`99.99796%`** of the domain already lies strictly inside $(0, 1/8)$ with zero integer AND zero Clifford+T bits.
2. **BKM / De Lugish Symplectic Multiplicative Normalization (`X_{j+1} = X_j(1 + s_j 2^{-j})^2`, `Y_{j+1} = Y_j(1 + s_j 2^{-j})`) — FALSIFIED:** Driving $X \to 1$ to within $2^{-24}$ linear tail requires **`K = 13` steps** (`0.375x` tol; `K = 12` fails at `1.499x` tol). Because the discrete shift-add map $X \mapsto X(1 + s_j 2^{-j})^2$ is non-bijective under fixed-point truncation, holding $(X_j, Y_j, s_0 \dots s_{12}, k)$ requires **`Q_honest = 57` qubits**, **`T_opt = 2,363.8`**, and **Score `147,562`** (`2.52x` worse than `V30`).

### 2.2 Exact Information-Theoretic Bijection Floor (`Q = 27`) vs. The Degree-3 Obstruction (`Q = 34`)
Mandate 2 asks whether `Q <= 32` is blocked by an information-theoretic lower bound or has an escape hatch:
- **Theorem 2a (Information-Theoretic Bijection Floor is `Q = 27`, NOT `34`):** Across all $2{,}350{,}089$ unique normalized mantissas $n \in [2^{20}, 2^{22})$, the derivative of $Y_{25}(n) = \lfloor 2^{35}/\sqrt{n} \rfloor$ satisfies $\left|\frac{dY_{25}}{dn}\right| = \frac{2^{34}}{n^{3/2}} \ge \frac{2^{34}}{2^{33}} = 2.0 > 1$. Therefore $(k, Y_{25}(n))$ is an **exact injection** of $x \in [1, 3{,}133{,}452]$ into **`3 + 24 = 27` qubits** (zero garbage bits!). Including 2 scratch wires, there is **no information-theoretic impossibility** at `Q = 29..33`.
- **Theorem 2b (Why `Q <= 33` Fails Every Direct & Divisor-Splitting Algorithm):**
  1. *Direct in-place $1/\sqrt{n}$ recurrence:* Testing bit $j$ of $Y_{25}$ directly without a divisor register requires testing $Y_{<j}^2 \cdot n \le 2^{70}$, whose incremental remainder $2^{70} - Y^2 n$ is **`72` bits wide** (degree-3 space explosion!).
  2. *Divisor-splitting ($1/\sqrt{n} = N(u)/d$):* Linearizing the degree-3 predicate via an $m$-bit approximate root $d$ yields the **Exact Qubit Conservation Law** (`exp5`):
     $$Q_{\text{MAIN}} \;=\; \underbrace{3}_{k} + \underbrace{m}_{v} + \underbrace{(W - m - h_{\text{fold}})}_{\text{untouched } N} + \underbrace{(m + 3)}_{\text{signed } R} + \underbrace{2}_{\text{carries}} \;=\; W + 8 + (m - h_{\text{fold}}).$$
     Notice $m$ cancels out of $Q_{\text{MAIN}}$! Check: `V30` ($W=26, m=7, h_{\text{fold}}=5 \implies Q = 36$); `DOSSIER m=6 DD` ($W=25, m=6, h_{\text{fold}}=4 \implies Q = 35$).
  3. *Why `Q = 33` (`W = 24`) is blocked inside divisor-splitting (`exp7_results.json`):* Setting $W = 24, h_{\text{fold}} = m - 1$ gives $Q_{\text{MAIN}} = 33$, **but** by the Octave-Top Resolution Law ($\rho(2^{31}) = 1.000$), `Y_24` leaves `0%` budget for finite-precision arithmetic noise — failing across `m = 6, 5, 4` by `-38.9B` to `-214.2B` (`~3.0M` failing inputs!).
  4. **Exact Escape Hatch Statement:** Reaching `Q <= 33` requires inventing a low-Toffoli **in-place symplectic / Feistel bijection** $(k, n) \leftrightarrow (k, Y_{25})$ that bypasses *both* the `72`-bit $Y^2 n$ remainder AND the $N/d$ divisor-splitting factorization!

### 2.3 Exact `(m - 1)`-Bit Top-Quotient Folding Theorem (Unlocking `Q = 34`! — [`exp6`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp6_results.json), [`exp9`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp9_results.json))
Testing ALL $2{,}350{,}089$ unique normalized mantissas $n$, we prove that reconstructing the top **$h_{\text{fold}} = m - 1$ variable bits** of $Y$ from $(v, Y_{\text{low}})$ has **ZERO collisions (`INSEP = 0`) for EVERY $m \in \{3, 4, 5, 6, 7\}$**, and EVERY multi-bit exception threshold is an exact all-0s/all-1s mask!

| $m$ | $h_{\text{fold}}$ | Total $v$ | Const $v$ | 1-Bit MSB Exact | Exceptions ($b \ge 2$) | Max Lookahead | Extra Folder Fwd / Tot $T$ | Unlocks `Q_MAIN` (`W=25`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2 | 8 | 5 | 2 | 1 | 2b | — | **34** |
| **4** | **3** | **16** | **9** | **5** | **2 (`v = 1, 2`)** | **3b** | **`7 / 14` T** | **34** |
| **5** | **4** | **32** | **17** | **10** | **5 (`v = 1,2,3,5,8`)** | **4b** | **`15 / 30` T** | **34** |
| **6** | **5** | **64** | **33** | **21** | **10** | **5b** | **`29 / 58` T** | **34** |
| 7 | 6 | 128 | 65 | 42 | 21 | 6b | — | **34** |

**Crucial Self-Adversarial Catch (`Q = 34` `MAIN` Reverse Carry Bank):** In `V30` (`Q = 36, h_fold = m - 2`), retiring two more quotient bits ($y_6, y_7$, up to $m - 1$) at `END` unlocks $s = 4$ scratch wires during `MAIN` undo (`9.50` T/row). When $h_{\text{fold}} = m - 1$ is *already* folded before `MAIN` forward to reach `Q = 34`, retiring bit $m$ at `END` has collisions (`148` at $m = 7$), leaving **`s = 2`** free carry wires during `MAIN` undo! By our exact pebbling DP ([`exp16b_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp16b_results.json)):
- At **`m = 4`**, `s = 2` **IMMEDIATE** pebbling is finite: **`6.50` T/row** (`+1.50` vs `s=4`, `+27.0` T over 18 rows — still `-3.00` T/row below `V30`!).
- At **`m = 5`**, `s = 2` **DEFERRED** pebbling costs **`8.38` T/row** (`+1.88` vs `s=4`, `+30.1` T over 16 rows).
- At **`m = 6`**, `s = 2` deferred (`10.81` T/row, `+39.3` T) + `58`-T folder = `+97.3` T penalty, exceeding 1 qubit's value (`~44` T) $\implies$ **`m = 6` strictly prefers `Q = 35`**, while `m = 4, 5` benefit from `Q = 34`!

---

## 3. Mandate 3 — Algebraic Decomposition, Breaking `HO` / Division Walls, & Negative Theorems

### 3.1 Falsification of `2D-QD` (Single Division by $d^2$) & The Triangular-Number Bijection Theorem (`exp3`, `task-107`)
Can we merge `DIV1 + DIV2` (`432–573` T) into a single division by $d^2 = (2q + 1)^2 = 8 T(q) + 1$?
- **Positive Algebraic Theorem (`exp3_results.json`):** The low $m$ bits of the triangular number $T(q) = q(q+1)/2 \pmod{2^m}$ form an **EXACT bijection** on $v \in [0, 2^m)$ for all $m \in \{3, 4, 5, 6\}$ (only `3, 8, 18, 36` nonlinear ANF monomials!).
- **Fatal Qubit & Precision Falsification (`task-107`):** Because $d^2$ has $2m + 1$ active bits (`13` at $m=6$, `11` at $m=5$), holding $d^2$ alongside $\delta$ breaks $m$-cancellation: $Q_{\text{DIV\_D2}} = 3 + (2m + 1) + (22 - m) + f_{D2} + 2 = 28 + m + f_{D2}$ (actually $35 + m$ with quotient). At $f_{D2} = 2$, $P_{\text{err}}$ blows up to **`[-11.80, +18.01]`** (`m=6`, rms `3.06`) and **`[-9.28, +16.02]`** (`m=5`, rms `2.92`). Restoring accuracy (`f_D2 = 5`, `P_err ~ [-1.8, +1.5]`) forces **`Q >= 38..41`** — strictly closed!

### 3.2 The Continued-Root Scaling Invariance Theorem (Falsifying Low-$m$ `CR` — [`exp16_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp16_results.json))
At first glance, lowering $m$ inside Continued-Root (`CR`, where $C_{\text{CR}} = P^2/2^{25} + P^3/2^{51} + \dots$ has **no factor of `3`** and `2.5x` smaller cubic than `DD`) looks attractive. We prove algebraically and verify numerically why it **fails**:
- At step $t \in [8 - m, -16]$ of `CR DIV1`, the active variable bits of partial root $(a + r_{<t})$ above fractional cutoff $-f_1$ are $b \in [\max(t+1, -f_1 - t - 1),\, 9]$, so **$\#\text{active bits}(t) = \min(9 - t,\; 11 + f_1 + t)$ — COMPLETELY INDEPENDENT OF $m$!**
- Peak carry width is **`nc = 12`** for ALL $m \in \{4, 5, 6, 7\}$, so lowering $m$ only *adds* top steps to `CR DIV1`:
  - `m = 7 CR (Q=36)`: `CR_DIV1 = 308.0` (`146/162`, matching `V30`'s `150` fwd!), `T = 1,323.5`.
  - `m = 6 CR (Q=34)`: `CR_DIV1 = 337.0` (`154/183`), `T = 1,413.9` (**`+92.5` T WORSE** than `m = 6 DD`!).
  - `m = 5 CR (Q=34)`: `CR_DIV1 = 351.0` (`161/190`), `T = 1,386.5` (**`+77–105` T WORSE** than `m = 5 DD`!).
  - `m = 4 CR (Q=34)`: `CR_DIV1 = 363.0` (`167/196`), `T = 1,381.2` (**`+55` T WORSE** than `m = 4 DD`, AND fails `L35` at $f_1 = 5$!).
- **Verdict:** **`DD` strictly dominates `CR` for EVERY $m \le 6$!**

### 3.3 Zero-Collision `HO` & Exposing the `4x` In-Place `Delta(u)` Tax (`exp13`, `exp14`, `exp15`, `exp17`)
1. **Full-Interval Zero-Collision Proof ([`exp13_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp13_results.json)):** Checking *every* consecutive integer $P \in [-P_{\max}, +P_{\max}]$ (`1.04M` at $m=6$, `2.06M` at $m=5$, `4.07M` at $m=4$), `cut = 4` has `1, 12, 52` collisions, whereas **`cut = 5`** (`64, 81, 100` XOR pairs) achieves **`0` collisions, `min(dN/dP) = +1`, and `err = [0, +1]`** across the entire interval for ALL $m \in \{6, 5, 4\}$!
2. **`4x` In-Place Re-Parametrization Trap ([`exp14_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp14_results.json)):** While $C(u) = \frac{3}{8} g(u)^2$ with $g(u) = u(1 + \frac{5}{12}u + \frac{5}{18}u^2 + \frac{185}{864}u^3 + \dots)$ collapses all higher orders into a single square (`0.046` N-LSB at $m=6$, `0.558` at $m=5$, `exp3`), modifying $P \mapsto W = P + \Delta(u)$ before squaring and restoring $W \mapsto P$ before `MAIN` executes $\Delta(u)$ twice in `HO_fwd` AND twice in `HO_rev` = **`4x` cost (`96.8 / 162.4 / 286.4` T)**!
3. **Direct `2x` Piecewise-Linear `C_tail` (`exp15`, `exp17`):** Computing $C(P) = C_{\text{quad, cut=5}}(P) + C_{\text{tail}}(P)$ directly into the accumulator without modifying $P$ pays only **`2x`**, passing ALL $3{,}133{,}452$ inputs with **`coll = 0`** at `m = 6` (`s_seg = 5`, `40` T), `m = 5` (`s_seg = 6`, `80` T), and `m = 4` (`s_seg = 8, du = 7`, `205` T, **`+96.28M` LP margin!**).

---

## 4. Mandate 4 — Four Concrete Ranked Proposals (Full Ledgers & Round 2 Attack Surfaces)

### Proposal 1 (Flagship `Q = 34` Breakthrough): **`m = 5` Direct-Division (`3D-DD`) at `Q = 34`** (`P1a`: Dyadic `L35` / `P1b`: Pascal `L3_R30`)
- **Exact Spec:** $m = 5$ ($d = 2q + 1 \in [65, 127]$, 5 var bits), `DIV1` ($s_1 = 9, 20$ rows, $f_1 = 5$), `DIV2` ($s_2 = 12, 20$ rows, $f_2 = 2$), `HO` (`cut = 5`, `81` XOR pairs packed into `9` strings `sum_w = 81` + direct-`2x` 32-segment `C_tail`, **`coll = 0`, `err = [-3, 4]`**), `MAIN` (`W = 25`, `h_fold = 4` via `exp9` `30`-T folder, `16` full rows), `END` (`L35` 32 rot OR `Scaled-MAIN Pascal L3_R30` 30 rot).
- **Wire Timeline (`Q_peak = 34`):** `DIV1` exact: $3+5+17 = 25$ (`9` free carries); `DIV1` tail: $30$ (`4` free); `DIV2` exact: $28$ (`6` free); `DIV2` tail: $30$ (`4` free); `HO`: $3+5+21 = 29$ (`5` free); `MAIN` fwd: $3+5+16+8 = 32$ (`2` free $\implies \mathbf{Q = 34}$).
- **Stage Breakdown (`P1a`, `exp15`):** `NORM 83.8` + `ROOT/CEN 54.0` + `DIV1 216.0` + `DIV2 216.0` + `HO 271.2` + `MAIN 288.5` + `END 122.0` + `FOLD_4 30.0` = **`1,281.5` T** (V30-grade) + `C_rot = 231.19` (`+40.29M` LP margin) $\implies$ **`51,431` (`40.38x`)**.
  - **Honest Ledger (`+30.0` T explicit `3x` in `HO` + `+30.1` T `s = 2` deferred `MAIN` undo):** `1,341.6` T $\implies$ **`53,475` (`38.84x`)**.
  - **`P1b` (`L3_R30`, `exp17`):** `0` collisions, `+11.06M` margin (`224.20` T-eq; `214.80` T-eq with `[-1,2]` HO in `exp11`), `51,806` V30-grade / `54,053` honest.
- **Explicit Weakest Links / Round 2 Attack Surface for Fable & Astra:**
  1. *`MAIN` reverse `s = 2` deferred pebbling complexity:* Implementing deferred carry-phase repayment inside `Q = 34` at `8.38` T/row (`+30.1` T) is the single highest-risk engineering step. Can a 1-wire recycling trick unlock `s = 3` (`7.00` T/row, `-22.1` T)?
  2. *`3x` multiply in `DD` `HO`:* Does `3 * S = S + 2*S` genuinely cost `+30` T, or can CSA-level folding absorb it into the 9 string adders for `< 10` T?
  3. *`HO` `C_tail` slope multiplier (`80` T):* Can `C_tail` at $m = 5$ be synthesized directly via algebraic $P \cdot P_{\text{top}}^2$ or a smaller ANF/QROM to cut `HO` below `200` T?

### Proposal 2 (Lowest-Risk Zero-Fold Champion): **`m = 6` Direct-Division (`3D-DD`) at `Q = 35`** (`P2a`)
- **Exact Spec:** $m = 6$ ($d \in [129, 255]$), `DIV1/DIV2` (`19/19` rows, $f = (5, 2)$), `HO` (`cut = 5`, `64` pairs, `8` strings `sum_w = 64`, 16-seg `C_tail`, **`coll = 0`, `err = [-1, 2]`**), `MAIN` (`W = 25`, standard `h_fold = 4` = **ZERO extra `(m-1)` folder!**, `14` full rows with `s = 3..4` scratch wires!), `END` (`L35` 32 rot, **`+62.79M` LP margin**, `C_rot = 228.32`).
- **Stage Breakdown (`exp15`):** `NORM 83.8` + `ROOT/CEN 70.0` + `DIV1 232.5` + `DIV2 232.5` + `HO 196.1` + `MAIN 326.5` + `END 122.0` = **`1,263.4` T** $\implies$ **`52,210` (`39.78x`)**.
  - **Honest Ledger (`+26.0` T explicit `3x` + `+7.0` T `s = 3` `MAIN` undo):** `1,296.4` T $\implies$ **`53,365` (`38.92x`)** — **OUR HIGHEST-CONFIDENCE HONEST WINNER** (beating `DOSSIER`'s `54,084` / `55,449` by `~2,000` points!).
- **Explicit Weakest Links / Round 2 Attack Surface:**
  1. *Ceiling capped by `Q = 35`:* Even if `HO` drops to `150` T, `Q = 35` needs $T < 1{,}143$ to break `48,000` — structurally harder than `Q = 34`.
  2. *`MAIN` head (`h_fold = 4`, `W = 25`):* Retiring bit 5 (`y_6`) at `END` to hit `s = 4` (vs `s = 3`) in `MAIN` undo must stay `< 7` T to be net-positive.

### Proposal 3 (Zero-Deferred-Pebbling `Q = 34` & Sub-48k Gateway): **`m = 4` Direct-Division (`3D-DD`) at `Q = 34`** (`P3a`/`P3b`)
- **Exact Spec:** $m = 4$ ($d \in [33, 63]$, only `4` variable bits!), `DIV1/DIV2` (`21/21` rows, `194.0 + 194.0 = 388.0` T), `MAIN` (`W = 25`, `h_fold = 3`, **`14`-T** `exp9` folder — only `2` exceptions `v = 1, 2`!, `243.0` T at `s = 4` / `270.0` T at **`s = 2` IMMEDIATE `6.50` T/row**!), `HO` (`cut = 5`, `100` pairs + `s_seg = 8, du = 7` `C_tail`, **`coll = 0`, `err = [-2, 2]`**).
- **Certified All-3.13M Margins (`exp17`):** Dyadic `L35`: **`+96.28M`** (`2.16x` `V30`!, `C_rot = 225.56`); `L2_R31`: **`+118.96M`** (`C_rot = 216.99`); `L3_R30`: **`+32.75M`** (`C_rot = 217.62`).
- **Stage Breakdown (`P3a`):** Arithmetic core `NORM 83.8 + ROOT/CEN 40.0 + DIV1 194.0 + DIV2 194.0 + MAIN 243.0 + END 122.0 + FOLD_3 14.0 = 890.8` T (`917.8` T at `s = 2` immediate!) + `HO 435.4` T (`+34` T explicit `3x`) = `1,326.2` T (`52,760` V30-grade) / `1,387.2` T (`54,834` honest).
- **Why This Proposal Matters Most for Round 2/3:** **`DIV1 + DIV2 + MAIN` at `m = 4` is ONLY `631.0` T** (`-340` T below `V30`!), and `Q = 34` needs **zero deferred pebbling** (`s = 2` immediate = `6.50` T/row) and only **`14` T** folding! The *entire* excess is concentrated in a single 1-variable scalar function `HO(P)` (`435` T). Compressing `m = 4` `HO` to **`< 220` T** immediately drops `m = 4 DD (Q = 34)` to **`~45,400–47,500` (`> 43.7x`, SHATTERING `48,000`!!)**!
- **Explicit Weakest Links / Round 2 Attack Surface:**
  1. *`HO` bottleneck (`435–469` T):* Currently dominated by `100` pairs (`206` T) + `128`-segment QROM (`150` T) + `7`-bit slope mul (`55` T). Needs algebraic compression (e.g., Toom/Karatsuba/CSA + algebraic $P^3/P^4$, or fused rational Padé of $C(u)$!).
  2. *`x = 1, 2, 3` exception handling:* Small-input saturation under `m = 4` (`d` has only `16` values) must be explicitly verified with zero collisions against `4x, 16x, 64x`.

### Proposal 4 (Pure Orthogonal Phase-Synthesis Drop-In): **Scaled-MAIN Ternary Pascal Engine (`L2_R31` / `L3_R30` / `L4_R30`)**
- **Exact Spec:** Orthogonal replacement for the dyadic rotation bank on *any* `MAIN` circuit (`W = 25` $\to$ `L3_R30`, `W = 26` $\to$ `L2_R31` or `L4_R30`).
- **Certified All-3.13M Performance (`exp11`, `exp17`, `exp16b`):**
  - **`L2_R31` (`7.0`-T parity-trick encoder, `R = 31`):** `+100.7M..+127.0M` margin, `C_rot = 216.59–218.04` (`-20.2` T-eq vs `V30`). On `V30` (`Q = 36, W = 26`), yields `57,859` if the `9/8` scaling is absorbed into `N` (`58,723` if `N += N>>3` is paid explicitly at `24` T!).
  - **`L4_R30` (`R = 30`):** `+127.9M..+153.9M` margin, **`C_rot = 208.24–209.37`** (`-29.4` T-eq vs `V30`, `-20` T-eq vs Dyadic `L35`).
- **Explicit Weakest Links / Round 2 Attack Surface:**
  1. *Encoder + `3^L/2^p` scaling tax vs `C_rot` savings:* For `L2_R31`, the encoder is solved (`7.0` T!), so the **sole** bottleneck is absorbing the `9/8` scaling factor into `N` without paying `24` T for `N += N>>3` (e.g., scaling `HO` constants and folding `1/8` into `DIV2`!).
  2. *`L3_R30` (`18–24` T) & `L4_R30` (`150` T) converter synthesis:* Applying our `exp16b` parity-trick / algebraic mod-4 synthesis to shrink the `5`-bit (`L=3`) converter to `< 12` T and the `7`-bit (`L=4`) converter to `< 25` T turns `R = 30` into a pure **`-10` to `-20` T-eq net win** on top of every `Q = 34/35` architecture!
  3. *`x in [1..64]` wrap mod $3^L 2^{f+L}$:* Unlike dyadic mod $2^{32}$, `Scaled-MAIN` wraps mod $3^L 2^{f+L}$ on the 64 inputs $x \le 64$ (where $y_8 \ge 1$). Those 64 inputs need a tiny `k >= 8` exception patch (same mechanism as `#44`'s `x = 1, 2, 3` patch!).

---

## 5. Summary of Closed Dead Ends & Exact Roadmap to `< 48,000` for Round 2 Synthesis

### Rigorously Closed Dead Ends (Do Not Revisit in Round 2)
| Dead End Tested | Quantitative Proof / Failure Mode | Script Certificate |
|---|---|---|
| `1/sqrt(x) mod 1` integer savings | `99.99796%` of inputs already $< 1/8$ turn (`64 / 3.13M` $\ge 1/8$) | [`exp3_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp3_results.json) |
| BKM / De Lugish multiplicative norm | `K = 13`, `Q = 57`, `T = 2,363.8`, Score `147,562` | [`exp3_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp3_results.json) |
| `2D-QD` single division by $d^2$ | `f_D2 = 2`: `P_err = [-11.8,+18.0]`; `f_D2 = 5`: `Q >= 35 + m >= 38` | `task-107` / [`exp3`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp3_results.json) |
| Low-$m$ Continued-Root (`m = 4..6` CR) | `CR DIV1` width invariant (`nc = 12`), grows `308 -> 363` T (`+77..130` T vs DD) | [`exp16_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp16_results.json) |
| True `Q = 33` (`W = 24, L = 34`) | Octave-Top Law $\rho = 1.000$; fails all $m$ (`LP = -38.9B..-214.2B`) | [`exp7_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp7_results.json) |
| `3/4`-DD `L1_R31` (`1`-T encoder) | Octave-Top Law $\rho = 0.667$; fails at $n \to 2^{22}$ (`LP = -115.8M`) | [`exp16c_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp16c_results.json) |
| `R = 28` Ternary Pascal / Pisot / Quat | `L5_R28` fails $31{,}857$ at $2/81$ wing; Pisot $R \ge 45$; Quat stalls $R = 31$ | [`exp1b`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp1b_results.json) / [`exp8`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp8_results.json) |
| In-place $P \mapsto P + \Delta(u)$ (`g(u)`) | Pays **`4x`** uncomputation tax (`96.8 / 162.4 / 286.4` T) | [`exp14_results.json`](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/scripts_neon/exp14_results.json) |

### The Exact Four-Target Bridge to `< 48,000` (`> 43.2x`) for Council Rounds 2 & 3
To drop `P1a/P3a` (`51.4k–53.5k` at `Q = 34`) below `48,000` ($T + C_{\text{rot}} < 1{,}411.8$), the Council needs **`~100–140` Tof-eq** across these four exact, non-overlapping levers:
1. **Algebraic / CSA `HO` Compression at `m = 4` or `m = 5` (`-100` to `-180` T):** Compress `m = 4` `HO` (`435` T $\to < 220$ T) or `m = 5` `HO` (`271–301` T $\to < 180$ T) via 3:2 CSA squaring + algebraic $P^3$ (`P * P_top^2`) without `4x` tax or `128`-entry QROM.
2. **Low-Gate Ternary Pascal Converters + Free `3^L/2^p` Scaling (`-15` to `-30` Tof-eq):** Shrink `L = 3` (`18` T $\to < 10$ T) or `L = 4` (`150` T $\to < 25$ T) converters to realize the verified `C_rot = 208.2–214.8` Tof-eq (`R = 30`).
3. **`DIV1` / `DIV2` Guard-Bit Tapering (`-25` to `-45` T):** Test `f = (4, 1)` or `(3, 1)` with LP-optimal rounding inside `m = 5` / `m = 4` `DD` (currently `f = (5, 2)` is deliberately conservative).
4. **True `Q <= 33` Non-Divisor-Splitting Bijection (`-1,500` to `-6,000` pts/qubit):** Break the `Q = 34` divisor-splitting barrier by exploiting the proved `Q = 27` information-theoretic bijection floor (`k(3) + Y_25(24)`).
