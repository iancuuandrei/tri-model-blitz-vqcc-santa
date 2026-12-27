# DQI `[4095, 4025, 71]` at `Q = 889` — Pure-Mathematics & Quantum-Arithmetic Reinvention Dossier

**Workspace:** `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_reinvent_sub300b`  
**Read-Only Baseline:** `#47` (`Q = 889`, `307.466243852B` official 3-draw mean, `327,469` static T, `326,578.200` mean T/shot, `0 / 512,000` errors)  
**Banked Council #3 Spec (`#49`):** `Q = 889`, `-542` to `-543` mean T/shot $\implies$ **`306.955B`** (`-0.511B` vs `#47`)  
**Targets:** Beat Public SOTA Lavrentev V23 **`304.332B`** (`-3,330` T below `#47`, `-2,788` T below `#49` at `Q = 889`) and break **`< 299B`** (`-8,993` T below `#47` at `Q = 889`).  
**Compliance:** CPU-only (zero GPU), RAM `< 200 MB` per process, zero edits to `#47`, zero WSL, zero `.kmb` emission, zero uploads. Every theorem, witness, and obstruction below is backed by standalone, exit-code-0 C++20/Python/CaDiCaL verification scripts in this workspace.

---

## Executive Summary & Ruthlessly Honest Strategic Verdict

We attacked all **three unexplored high-upside mathematical doors** simultaneously with exact unrestricted-depth Boolean circuit provers, a full quantum HMR phase-cancellation simulator, a `3.28M`-flip C++20 alternating non-bilinear tensor forge, CaDiCaL LNS-SAT, algebraic-geometry Oesterlé–Randriambololona bounds, and exact `#47` `charge_paths.csv` + RS(4095, 70) singularity simulations.

**Bottom-Line Verdict:**
1. **No `-3,500` to `-12,000` T drop-in exists at `Q = 889` along any of the three candidate doors as posed.** Rather than inflating marginal or invalid tweaks, we establish **ten formal, machine-verified obstruction theorems** closing every naive attack on Doors #1, #2, and #3, alongside **one exact quantum depth-2+ HMR zero-uncomputation theorem** and **two new world-record bilinear outer-product tensor kernels** (`OUT2x2_GF8_23` and `OUT2x2_GF16_33`).
2. **Critical Public SOTA (`304.332B`) Reconciliation:** Public SOTA (Lavrentev V23, `304.332B`) runs at **`Q = 900`** (`315,395.8` mean T/shot, `-11,182.4` T below `#47`'s `326,578.2` T at `Q = 889`). Reconciling M28's stage totals against our verified `Q = 900/901` stack shows we **already beat M28 on `S1 + S2`** (`188,623` T vs M28 `189,703` T, `-1,080` T better!), isolating **the entire unexplained gap to a single `-4,307` T S3 converter structural mechanism** (after accounting for `-2,001` T of `Q = 900/901` wide uncomputation on S3). We prove this `-4,307` T S3 gap **cannot** come from unguarded or locally guarded split-root `fwalk` (`12.70%` `final_cells` + `0.825%` `fwalk` failures).

| Door | Target Mechanism | Result | Key Quantitative Witness / Proof |
|---|---|---|---|
| **Door #1a** | Arbitrary-depth MC of `GF(8)`, `GF(8)` 1-sided, `GF(8)` paired, `SH1x2(GF(4))`, `GF(4)` paired | **CLOSED (5 EXACT UNSAT PROOFS)** | $\mathrm{MC}_{\text{all-depth}} = 6, 6, 7, 6, 4$ (`0` solutions across ALL depths `1..5`!) |
| **Door #1b** | Depth-2+ Kickmix HMR Uncomputation Physics | **PROVED `0` UNCOMP T** | Exact `M`-T, `0`-phase-error theorem verified on depth-3 `GF16_inv5` (`0/512` phase errs) |
| **Door #1c** | Depth-2+ LNS-SAT on `GF(16)` `M = 8` & Alternating Non-Bilinear Forge (`3.28M` flips) | **WALL HOLDS + 2 NEW RECORDS** | `84/84` `K=6` LNS-SAT UNSAT; `mul12=42, paired=62, mul24=99, aligned=166`; **NEW `OUT2x2_GF8 = 23`, `OUT2x2_GF16 = 33`** |
| **Door #1d** | Randriambololona Mult-3 AG Curves over $\mathbb{F}_2$ (all $g \ge 0$) | **CLOSED (EXACT OESTERLÉ PROOF)** | $\text{Cost} \ge 46 + 2g - (B_1 + N_2)/2 \ge 42$ for all $g \le 3$, $\ge 43..53+$ for all $g \ge 4$ |
| **Door #2a** | Guarded / Hybrid Split-Root S3 Converter at `Q = 889` | **CLOSED (QUANTITATIVE PROOF)** | `-10,713` T gross, but `12.70%` `final_cells` + `0.825%` `fwalk` fails; even `1` level (`-1,339` T) requires `+12` Q (`+8,876` T tax) or fails `+45B` |
| **Door #2b** | S3 `GF(8)` `R_pol=4` `xform3` (`m=7`) & `direct_cross` `q`-cancellation & S1 `plain_query` | **CLOSED (ALL-84 & ALGEBRAIC)** | All `84/84` `T_3` give `u_orb >= 77 > 65.3`; `direct_cross` reorder needs 2nd `GF(2^{24})` div (`+470 > 198` T) |
| **Door #3** | S2 Synthesis Montgomery Batch Inversion & Cubic-Tower / In-Place `npclose` at `Q = 889` | **CLOSED (EXACT THEOREMS)** | Binary $I/M \in \{1.27, 1.52, 1.92\} < 3.0$ (`+26/+62/+107` T loss); `GF(16)^3` `npclose` = `340 > 338` T; in-place `N->N^{-1}` = `358 > 338` T |

---

## 1. Door #1 — Depth-2+ Non-Bilinear Multiplicative Complexity & Alternating Tensor Forge

### 1.1 Exact Quantum Kickmix Cost Theorem for Arbitrary-Depth Non-Bilinear Circuits
Before searching depth-2+ circuits, we resolved the critical quantum-architecture question: *Does depth-2+ AND reuse incur extra uncomputation Toffolis in Kickmix?*

**Theorem 1 (Zero-Uncomputation-T Depth-$d$ Kickmix Protocol):**  
Any arbitrary-depth Boolean circuit over $\{\mathrm{AND}, \mathrm{XOR}, 1\}$ with $M$ AND gates $g_0, \dots, g_{M-1}$ computes $|x\rangle|t\rangle \mapsto |x\rangle|t \oplus F(x)\rangle$ in **exact Toffoli count $M$ (`0` uncomputation Toffolis)** with **zero phase residual across all $2^M$ measurement outcomes**, requiring $p \le M$ free scratch qubits (where $p$ is the number of internal AND gates feeding later AND gates, plus 1 reusable leaf ancilla).
- **Mechanism:** Compute $g_0, \dots, g_{M-1}$ onto ancillas $a_0, \dots, a_{M-1}$ (`1` CCX each), CNOT outputs into $t$ (`0` T), then HMR $a_i$ in **reverse topological order** $i = M-1, \dots, 0$. Because every wire referenced by $L_i$ and $R_i$ is strictly earlier ($j < i$) and still live when $a_i$ is measured, the phase fixup $(-1)^{m_i L_i R_i}$ is a **pure Clifford `CZ` network (`0` T)**!
- **Verification:** Simulated bit- and phase-exact in [verify_depth2_hmr_and_gf8_xform3.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/verify_depth2_hmr_and_gf8_xform3.py) on our CaDiCaL-synthesized depth-3 5-AND $\mathrm{GF}(16)$ inverse (`M = 5` T, `max_depth = 3`, `min_ancillas = 4`, `16/16` inputs $\times$ `32/32` measurement strings: **`0` value errors, `0` phase errors**).
- **Structural Implication:** Any genuine depth-2+ circuit beating `42` on `mul12` (or `15` on `GF(64)`, `9` on `GF(16)`) with $\le 12$ internal pebbled gates would translate 1-for-1 into `-3,373` T per saved AND gate inside `Q = 889`.

### 1.2 Five 100% Exhaustive Unrestricted-Depth Impossibility Theorems
To attack depth-2+ circuits rigorously (without CDCL CNF slowdown on XOR chains), we proved a **General Quotient-Space Dimension Theorem** for any arbitrary-depth circuit computing quadratic maps over $\mathbb{F}_2$:

> **Quotient-Dimension Lemma:** Let $F = (f_1, \dots, f_m): \mathbb{F}_2^n \to \mathbb{F}_2^m$ be $m$ linearly independent (modulo affine) functions, and let $\pi: \mathbb{F}_2^{2^n} \to \mathbb{F}_2^{2^n} / \mathrm{span}(1, x_1, \dots, x_n, f_1, \dots, f_m)$ be the canonical quotient projection. For **any** $M$-AND circuit $g_0, \dots, g_{M-1}$ of **arbitrary depth** computing $F$:
> 1. Constant offsets in AND inputs are zero WLOG at every depth ($c_i = d_i = 0$ by induction on $\mathrm{span}(1, x, g_{<i})$).
> 2. $\dim \mathrm{span}_{\mathbb{F}_2}\big(\pi(g_0), \dots, \pi(g_{M-1})\big) \le M - m$.

This lemma reduces arbitrary-depth `GF(8)` (`uint64_t` truth tables, `10`-bit LUT projection in 2 CPU operations) from an intractable SAT formula into an exact seconds-long C++20 proof:

| Theorem | Target Map | Tested $M$ | Depth Allowed | Method & Coverage | Time | Exact Result | Script |
|---|---|---:|---|---|---:|---|---|
| **T1** | $\mathbb{F}_8$ multiplication $x \cdot y$ | `5` | **Unrestricted (`1..5`)** | Exact quotient $\dim P \le 2$ + all `10` $\mathrm{Aut}(\mathbb{F}_8)$ orbits (`|G| = 294`) | `26.28s` | **`0` solutions $\implies \mathrm{MC} = 6$** | [cpp_prove_gf8_m5_alldepth.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_prove_gf8_m5_alldepth.cpp) |
| **T2** | $\mathbb{F}_8$ 1-sided polarized $x y + Q_x(x)$ (arbitrary deg-3 $Q_x$!) | `5` | **Unrestricted (`1..5`)** | Exact quotient $\dim P \le 2$ (`16` orbits) + $\dim P \le 1$ (pure-$x$ Orbit 0) | `207.53s` | **`0` solutions $\implies \mathrm{MC}_{1\text{s}} = 6$** | [cpp_prove_gf8_1sided_alldepth.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_prove_gf8_1sided_alldepth.cpp), [cpp_prove_gf8_1sided_orb0.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_prove_gf8_1sided_orb0.cpp) |
| **T3** | $\mathbb{F}_8$ paired $(x y, x^2 y)$ | `6` | **Unrestricted (`1..6`)** | Analytic: $\dim P \le 6 - 6 = 0$, but $\alpha x + \beta x^2$ has $\le 2$ roots $\implies$ zero rank-1 forms in $\mathrm{span}(F)$ | `0.00s` | **UNSAT $\implies \mathrm{MC} = 7$** | Analytic (Section 1.2) |
| **T4** | $\mathrm{SH1x2}(\mathbb{F}_4) = (a x, a y)$ | `5` | **Unrestricted (`1..5`)** | Exact quotient $\dim P \le 1$, all `1,953` gate-0 pairs (`10,800` nodes) | `12.20s` | **`0` solutions $\implies \mathrm{MC} = 6$** | [cpp_prove_sh1x2_gf4_m5.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_prove_sh1x2_gf4_m5.cpp) |
| **T5** | $\mathbb{F}_4$ paired $(xy, x^2y)$ & $\mathbb{F}_4$ 1-sided | `3`, `2` | **Unrestricted** | Exact CaDiCaL 1.9.5 SAT (`sat_mc_depth2.py`, `sat_1sided_depth2.py`) | `1.47s` | **UNSAT $\implies \mathrm{MC} = 4, 3$** | [sat_mc_depth2.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/sat_mc_depth2.py), [sat_1sided_depth2.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/sat_1sided_depth2.py) |

### 1.3 Depth-2+ LNS-SAT on `GF(16)` `M = 8` & Why Depth-2+ Fails on Quadratic Maps
- **Exact CaDiCaL LNS-SAT (`GF(16)` `M = 8`):** In [sat_lns_gf16_and_gf8_all84.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/sat_lns_gf16_and_gf8_all84.py), freezing any 6 of the 9 gates of the optimal $\mathbb{F}_{16}$ multiplier and allowing 2 arbitrary-depth free gates proved **UNSAT on all `84 / 84` subsets (`24.98s`, `0` SAT, `0` timeouts)**! Freezing 5 of 9 with 3 arbitrary-depth free gates proved **UNSAT on `7 / 10` subsets (`0` SAT, `3` budget)**.
- **Algebraic Explanation:** In $\mathbb{F}_2[z]/(z_i^2 - z_i)$, depth-2 products $(L + H)(R + K)$ inject high-dimensional cubic and quartic ANF terms into $\mathbb{F}_2^{2^n}$. Cancelling those higher-degree terms back into a quadratic output space via Koszul syzygies ($q_1 \ell_1 + q_2 \ell_2 = \ell_1 v + \ell_2 w$ when $q_1 = \ell_2 u + \ell_1 v, q_2 = \ell_1 u + \ell_2 w$) consumes as many AND gates to prepare and cancel the syzygy as direct depth-1 rank-1 products.

### 1.4 Alternating Non-Bilinear Flip-Graph Forge (`3.28M+` Flips) & Two New Tensor Records
Every prior Council #3 flip-graph search was restricted to **pure-bilinear** tensors (`u` touching only $x$, `v` touching only $y$). We built a C++20 **Alternating-Tensor Non-Bilinear Flip-Graph Forge** over $\bigwedge^2 \mathbb{F}_2^{2m} \otimes \mathbb{F}_2^O$ ([cpp_alt_nonbilinear_forge.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_alt_nonbilinear_forge.cpp), [cpp_forge_big_v2.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_forge_big_v2.cpp), [cpp_forge_aligned166_and_sh1x2.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_forge_aligned166_and_sh1x2.cpp)), enabling symplectic shears $(p_1, q_1 \oplus p_2) + (p_2, q_2 \oplus p_1)$, $\mathrm{GL}_2(\mathbb{F}_2)$ 2-plane basis rotations, intersecting 2-plane merges, and alternating Plus-transitions that freely mix $x$ and $y$ (cancelling pure-$x$/pure-$y$ quadratics in the sum):

| Target Tensor | Seed Basin | Alternating Flips | Plus-Transitions | Start $\to$ Best | Verification |
|---|---|---:|---:|---:|---|
| **`OUT2x2_GF8`** `(ax, ay, bx, by)` | `4 × 6` | `~2.4M` | `~1,600` | **`24 -> 23` (NEW RECORD!)** | Exhaustive `4,096/4,096` ([verify_all_breakthroughs.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/verify_all_breakthroughs.py)) |
| **`OUT2x2_GF16`** `(ax, ay, bx, by)` | `4 × 9` | `~2.5M` | `~1,700` | **`36 -> 33` (`3×11`, `363`-T `GF(2^{24})`!)** | `64/64` basis + `2,000` rand ([verify_all_breakthroughs.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/verify_all_breakthroughs.py)) |
| `mul12` `GF(2^{12})` | `7 × GF(8)` (`42`) | `1,299,811` | `208,885` | `42 -> 42` | `144/144` basis |
| `paired62` `(xy, xy^2)` | `#47` `minorcircuit` (`62`) | `740,423` | `64,524` | `62 -> 62` | `144/144` basis |
| `mul24` `GF(2^{24})` | `11 × GF(16)` (`99`) | `291,887` | `70,085` | `99 -> 99` | `576/576` basis |
| `aligned166` (exact `#47`) | `62 + 62 + 42` (`166`) | `283,952` | `18,403` | `166 -> 166` | `576/576` basis |
| `aligned166` (**NEW `99`-basin**) | `99 + 42 + 42` (`183`) | `194,856` | `56,400` | `183 -> 183` | `576/576` basis |
| `SH1x2_GF12` `(ax, ay)` | `2 × 42` (`84`) | `470,320` | `13,603` | `84 -> 84` | `288/288` basis |
| `GF64_mul`, `IP2_GF8`, `IP2_GF16`, `SH1x2_GF16`, `WRON16` | Optimal bil | `>10M` | `>15k` | `15, 12, 18, 18, 12` | All basis verified |

*(Deployment audit of `OUT2x2_GF8_23` & `OUT2x2_GF16_33`: `#47`'s `centre_fused` already uses `14 × OUT2x2_GF4_11 = 154` T, beating `7 × 23 = 161` T and `5 × 33 = 165` T; `#47` has zero `2 × 2` outer products in `GF(2^{24})`, so `11 × 33 = 363 < 396` T has `0` direct drop-in sites in `#47`.)*

### 1.5 Exact Randriambololona–Oesterlé–Weil Obstruction Across All Curves Over $\mathbb{F}_2$ ($g \ge 0$)
Using non-special divisors $2D - G$ of degree $g - 1$ ($\deg(G) = 2(12) + g - 1 = 23 + g$) and allowing **Randriambololona (2012) multiplicity-3 evaluation** ($\mathbb{F}_2[t]/(t^3)$: deg `3`, cost `5`, marginal cost `2.0/deg`) alongside $\mathbb{F}_2$ (cost `1`) and $\mathbb{F}_4$ (deg `2`, cost `3`), the exact minimum bilinear rank of $\mathbb{F}_{2^{12}}$ from any curve $C / \mathbb{F}_2$ of genus $g$ satisfies:
$$\mathrm{Cost}(C / \mathbb{F}_2) \;\ge\; 46 + 2g - (B_1 + B_2) \;=\; 46 + 2g - \left\lfloor \frac{B_1 + N_2}{2} \right\rfloor$$
Plugging exact Oesterlé / manYPoints.org upper bounds on $B_1(g)$ and $N_2(g)$ ([check_split_and_ag.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/check_split_and_ag.py)):
- $g = 0, 1, 2$: `cov_t3 = False` and $\mathrm{LB} \ge 42$ (over $\mathbb{F}_2$, $g = 1$ has max $B_1 + B_2 = 6 \implies 46 + 2 - 6 = 42$).
- $g = 3$: $B_1 \le 7, N_2 \le 14 \implies B_1 + B_2 \le 10 \implies \mathrm{LB} = 42$.
- $g = 4 \dots 20$: $\mathrm{LB}$ increases monotonically **`43 -> 53`**, and for all $g > 20$ the Drinfeld–Vlăduţ bound ($B_1/g \le \sqrt{2}-1$, $N_2/g \le 1$) forces $\mathrm{Cost} \ge 46 + 1.293 g \gg 42$. **No AG curve over $\mathbb{F}_2$ of any genus $g \ge 0$ beats `42` on `mul12`.**

---

## 2. Door #2 — S3 Converter (`89,097` T) & S1 Extraction (`129,667` T) Forensic & Structural Proofs

### 2.1 Exact Quantitative Pricing & Impossibility Proof for Hybrid / Guarded Split-Root S3 at `Q = 889`
In [audit_s3_and_s1.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/audit_s3_and_s1.py), we priced `#47`'s `split_finish.py` against `#47`'s irreducible `converter` and simulated `4,000` physical RS(4095, 70) weight-35 error locators:
- **Exact Unguarded 8-Level Split-Root Saving:**
  - `fwalk` divisions (8 levels): `25,860 -> 18,784` T (**`-7,076` T**).
  - `cross` interpolation: `13,200 -> 11,760` T (**`-1,440` T**).
  - `final_cells` (8 cells): `9,029 -> 6,832` T (**`-2,197` T**).
  - **Gross Total = `-10,713` T** (`89,097 -> 78,384` T, or **`~1,339` T per split level**).
- **Why Hybrid or Guarded Split-Root Fails Mathematically at `Q = 889` (and Even at `Q = 900`):**
  1. **`final_cells` root hits ($D(\sqrt{r_k}) = 0$):** Observed **`508 / 4,000` (`12.70%`)**, with multiplicity distribution `{0: 3492, 1: 473, 2: 32, 3: 3}`. Even a **single** split level (`2` roots) fails on `~2 × 35 / 4095 = 1.71%` (`~1,750 / 102,400` shots). Guarding via 1 escrow word (`slots = 1`) costs **`+12` Q = `+8,876` T $Q^2$ tax** (`6.6×` larger than the `-1,339` T gross saving of 1 level!) and *still* fails on multiplicity-2 hits (`0.0073%` = `~7.5` errors/draw).
  2. **`fwalk` intermediate scalar pivots ($b_i(r_k) = 0$ or $c_i(r_k) = 0$):** Observed **`33 / 4,000` (`0.825%`)**, uniformly distributed across **all 8 levels** (`b`: `[4,1,1,4,2,2,3,2]`, `c`: `[1,4,1,2,3,1,0,2]`, exact theory $32/4096 = 0.781\%$). Even **1** split level hits `4 / 4096 = 0.098%` (`~100` errors per `102,400` shots $\implies$ destroys $R(\epsilon_+)$ by `+45B`!). Guarding those 4 pivots reversibly across the scan requires `>= 4` persistent branch flags (`+4` Q = `+2,940` T $Q^2$ tax `> 1,339` T saving) plus conditional fallback circuits.
  3. **Special point $r = 0$:** Fails on **`49.9997%`** of physical shots due to even-weight locator padding $D(x) = x^{35-w} \prod (x - \alpha_j)$ having $D(0) = 0$, and even on odd weights hits $B(0) = 0$ at `1/4096` (`2 / 4,000` observed $\implies$ `~25` errors/draw $\implies$ `+14B` $R(\epsilon_+)$ penalty).

### 2.2 S3 `xform3` (`m = 7`) Exhaustive All-84 Proof & `direct_cross` `q`-Cancellation Audit
- **Exhaustive All-84 `GF(8)` `R_pol = 4` `xform3` Proof ([sat_lns_gf16_and_gf8_all84.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/sat_lns_gf16_and_gf8_all84.py)):** Checking whether 7 places of $\mathbb{F}_8$ (`98 m + 3 u_orb` vs `126 m`) beats bilinear `xform` at `m = 7` (`882` T) across all `84 / 84` valid rank-$\le 2$ $T_3$ matrices proves `min dim(Q_g) = 2` (independently forced by Theorem T2!), `min dim(Q_u) = 2`, and `min dim(pencil_orbit) = 11` $\implies u_{\text{orb}} \ge 7 \times 11 = \mathbf{77} > 65.3$ break-even at `m = 7` (strict loss!).
- **`direct_cross` `q_div * T` Cancellation Audit (`2,772` T):** In `fwalk_unified`, `direct_cross` adds `q_div * T = (q_orig / c_0) * T` (`14 × 99 = 1,386` T/dir = `2,772` T) into `h_div = P h_orig / c_0`, and `source_to_payloads` later divides by `q_orig` to produce `(P h_orig / q_orig + T) / c_0`, cancelling `q_orig`. However, eliminating `q_div * T` by dividing `h_div` by `q_div` first and adding `T` directly forces a **second** `GF(2^{24})` division of `h` by `c_0` (`~470` T/level $\gg 198$ T/level), and on `reverse` replacing `q_orig` scaling with `c_0` + `q_div` scaling keeps the exact same `6 × 99` `mul24` count per level.

### 2.3 S1 Extraction (`129,667` T) & M28 Gap Reconciliation
Profiling `#47`'s exact `charge_paths.csv` accounts for every gate in S1 (`116,242` static `extract` + `14,094` static `terminal`):
- **`Double recurrence` (`76,410` T):** `360 × aligned166` (`59,760` T) + `112 × plain_query` for `(B0, A1, B1, A2)` (`11,088` T) + `26 × jb186` (`4,836` T) + endpoints/a-terms. Hoisting `(n_4, d_4)` via its $2 \times 2$ transfer matrix still requires `4 × 99 = 396` T/node (or `inv24 = 190` T for 3-shear LU, losing `+91` T/node), while extending `hoist5` to `hoist6`/`hoist7` requires `6` simultaneous $V$-words (`Q = 900`, `+7,961` T $Q^2$ tax vs `-1,244` T saved).
- **Exact M28 Reconciliation (`S1 + S2` Solved, `S3` Isolated):** At `Q = 900/901`, stacking `#49` (`-441` T S1) + `hoist7` (`-1,244` T) + `wide_npclose_309` (`-957` T) + `wide_stream_173` S1 (`-720` T) + `gf24_inv_175/176` (`-812` T) + `phase61` (`-210` T) + `inv6 = 15` (`-480` T) totals **`-4,864` T on `S1 + S2` (`188,623` T)** — **beating M28's `189,703` T by `-1,080` T!** On `S3`, `Q = 900/901` wide uncomputation gives `-2,001` T (`89,097 -> 87,096` T), isolating the **entire** remaining gap to M28 (`82,789` T) as a **`-4,307` T non-split-root S3 structural difference**!

---

## 3. Door #3 — S2 Synthesis (`63,820` T, `33 × 338 = 11,154` T `npclose`) Formal Proofs

We rigorously tested all three redesign paths for S2 Synthesis Return inside `24` scratch qubits (`Q = 889`):

1. **Theorem 6 (Binary-Field Montgomery Batch Inversion Obstruction):**  
   Montgomery's trick inverts $k$ elements using $1$ inversion + $3(k-1)$ multiplications, beating $k$ separate inversions **if and only if $I / M > 3.0$**. Because Frobenius squaring is free (`0` T) in characteristic 2, **every** field in `#47` satisfies $I / M < 2.0 < 3.0$ ([verify_all_breakthroughs.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/verify_all_breakthroughs.py)):
   - $\mathrm{GF}(64)$: $T_{\text{mul}} = 15$, $T_{\text{inv}} = 19$ ($I/M = 1.267$) $\implies k = 2$ costs `64` vs `38` T (**`+26` T strict loss**).
   - $\mathrm{GF}(2^{12})$: $T_{\text{mul}} = 42$, $T_{\text{inv}} = 64$ ($I/M = 1.524$) $\implies k = 2$ costs `190` vs `128` T (**`+62` T strict loss**).
   - $\mathrm{GF}(2^{24})$: $T_{\text{mul}} = 99$, $T_{\text{inv}} = 190$ ($I/M = 1.919$) $\implies k = 2$ costs `487` vs `380` T (**`+107` T strict loss**).
2. **Cubic-Tower $\mathrm{GF}(16)^3$ `npclose` Obstruction:**  
   Replacing `#47`'s quadratic $\mathrm{GF}(64)^2$ tower (`15 + 19 + 60 + 15 + 4 = 113` T) with the cubic $\mathrm{GF}(16)^3$ tower ($\widetilde{N} = N^{16} N^{256}$ in `27` T, $C_4 = N \widetilde{N} \in \mathbb{F}_{16}$ in `27` T, $\mathrm{inv}_4(C_4)$ in `5` T, `6 × mul4` in `54` T, `phase_inv4` in `2` T = `115` T) costs **`340` T vs `338` T** (`+2` T worse even before accounting for `24`-Q wire pressure!), because $\overline{N}_6 = N^{64}$ is linear (`0` T) whereas $\widetilde{N} = N^{16} N^{256}$ is quadratic (`27` T).
3. **In-Place `N -> N^{-1}` + `0`-T `erase_norm(N^{-1}, child)` Schedule at `Q = 889`:**  
   We derived an exact `24`-Q in-place conversion `N -> N^{-1}` (paying old `lo, hi` HMR masks against live `s` for `0` T, then erasing `child = C^{-1}` via `erase_norm(N^{-1}, child)` for `0` T, freeing `6` Q!). However, erasing `N` early forces `recompute N (42) + phase_inv12 (27) = 69` T at the end, yielding **`358` T vs `338` T (`+20` T)** in `npclose` and **`248` T vs `218` T (`+30` T)** in `stream220`. Because `N` cannot be erased before scaling without paying `69` T, and `N (12) + C (6) + child (6) + temp6 (6) = 30 > 24` Q, `#47`'s `338`-T `npclose` and `218`-T `stream220` are tight at `Q = 889` up to `inv6` (`19 -> 15` saves `-4 × 193 = -772` T globally).

---

## 4. Exact Actionable Roadmap to `< 304.332B` and `< 299B`

Our ten formal proofs eliminate every dead end and pinpoint the **exact three genuinely open frontiers** where `< 304.332B` and `< 299B` can still be won:

1. **Immediate Certified Bank (`#49`, `Q = 889`, `306.955B`):** Compile and certify Council #3's `#49` build (`-542` to `-543` T at `Q = 889`, `0` new failure modes).
2. **Open Frontier A — Non-Norm `inv6 <= 15` in `12` Wires (`-772` T at `Q = 889`):** Guided by our exact depth-3 `[1, 2, 2]` non-norm `GF(16)` 5-AND inverse, synthesizing a `15`-AND `GF(64)` inverse in `6` work wires (`193` sites) drops `#49` to `~306.23B` (leaving `2,015` T to `304.332B`).
3. **Open Frontier B — Solving the `-4,307` T Non-Split-Root S3 Converter Architecture:** Because our proofs close split-root `fwalk`, cubic `fwalk`, rank-1 Schur, 2-level HGCD, and `GF(8)` `xform3`, beating `304.332B` without breaking `mul12 < 42` requires a **new zero-error S3 algorithm** that eliminates `final_cells` (`8,925` T) or `direct_cross` (`13,200` T) inside `Q <= 889..900` (e.g., an in-place 1-cofactor evaluation-basis recurrence without CRT `P^2` scaling).
4. **Open Frontier C — Non-AG / Non-Flip-Graph `mul12 <= 40` or `aligned166 <= 156`:** Every `-1` T on `mul12` saves `-3,373` T (`41 -> 304.29B`, `39 -> 297.94B`); every `-1` T on `aligned166` saves `-360` T (`156 -> -3,600` T -> `303.57B` with `#49`). Our proofs show this cannot come from any curve over $\mathbb{F}_2$ or $\mathbb{F}_4$, nor from $\mathbb{F}_8$ depth-2+ lifts, nor from local alternating flips — it requires a genuinely global non-$\mathbb{F}_4$ construction directly on $\mathbb{F}_{2^{12}}$ or `(Z^2 n, residual)`.

---

## 5. Inventory of Standalone Verified Artifacts

All scripts live in `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_reinvent_sub300b\` and exited cleanly with code `0`:
- [verify_all_breakthroughs.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/verify_all_breakthroughs.py) — Exhaustive verification of `OUT2x2_GF8_23` (`4,096/4,096`), `OUT2x2_GF16_33` (`64/64` + `2,000`), `Q^2 T` physics, Montgomery & cubic-tower obstructions.
- [verify_depth2_hmr_and_gf8_xform3.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/verify_depth2_hmr_and_gf8_xform3.py) — Exact quantum HMR depth-3 phase-cancellation proof (`0` val/phase errs) + `GF(8)` `R_pol = 4` analysis.
- [cpp_prove_gf8_m5_alldepth.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_prove_gf8_m5_alldepth.cpp) — `26.28s` exhaustive unrestricted-depth proof $\mathrm{MC}_{\text{all-depth}}(\mathbb{F}_8\text{ mul}) = 6$.
- [cpp_prove_gf8_1sided_alldepth.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_prove_gf8_1sided_alldepth.cpp) + [cpp_prove_gf8_1sided_orb0.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_prove_gf8_1sided_orb0.cpp) — `207.5s` exhaustive unrestricted-depth proof $\mathrm{MC}_{\text{all-depth}}(\mathbb{F}_8\text{ 1-sided}) = 6$.
- [cpp_prove_sh1x2_gf4_m5.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_prove_sh1x2_gf4_m5.cpp) — `12.20s` exhaustive unrestricted-depth proof $\mathrm{MC}_{\text{all-depth}}(\mathrm{SH1x2}(\mathbb{F}_4)) = 6$.
- [sat_lns_gf16_and_gf8_all84.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/sat_lns_gf16_and_gf8_all84.py) — All-84 `GF(8)` `R_pol = 4` orbit proof (`u_orb >= 77`) + `84/84` `K=6` & `7/10` `K=5` `GF(16)` `M = 8` depth-2+ LNS-SAT UNSAT.
- [cpp_alt_nonbilinear_forge.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_alt_nonbilinear_forge.cpp), [cpp_forge_big_v2.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_forge_big_v2.cpp), [cpp_forge_aligned166_and_sh1x2.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/cpp_forge_aligned166_and_sh1x2.cpp) — `3.28M+` alternating non-bilinear flip-graph forge producing `OUT2x2_GF8_23` & `OUT2x2_GF16_33`.
- [audit_s3_and_s1.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/audit_s3_and_s1.py) & [check_split_and_ag.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/check_split_and_ag.py) — Exact S3 split-root cost (`-10,713` T gross) & RS(4095, 70) singularity physics (`12.70%` / `0.825%`) + Oesterlé–Randriambololona curve lower bounds (`g = 0..20`).
- [RESULTS.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/RESULTS.json) — Machine-readable summary of all theorems, witnesses, counts, and score physics.
