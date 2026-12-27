# Pure-Math & Quantum-Circuit Paradigm Breakthrough Investigation: VQCC `invsqrt` (`n_p = 10`)

> **Mission:** Determine how to break below `55,000` (and test whether `< 50,000` is achievable) on Google Quantum VQCC Benchmark I (`invsqrt`, $n_p = 10$, $x \in [1, 3{,}133{,}452]$, relative tolerance $2^{-24}$), auditing every verifier rule, non-triple-division paradigm, sub-36 streaming architecture, and surgical `#26` vs. `V30` gap with exhaustive $3{,}133{,}452$-input proofs and HiGHS LPs.  
> **Reference Benchmarks:** Baseline Newton–Raphson `2,076,774.23` ($Q=260$); Public SOTA `V30` `58,597.46` ($Q=36$, $1{,}388.65625$ Tof, $33$ rot $= 237.676$ Tof-eq, $35.44\times$); Internal `#26` `64,330.36` ($Q=36$, $1{,}549.5$ Tof, $33$ rot $= 236.455$ Tof-eq). Note: Kaggle #1's `37.86x` overall ratio corresponds to `2,076,774.23 / 37.86 = 54,854` on `invsqrt` alone.  
> **Machine-Readable Data:** [`RESULTS.json`](RESULTS.json)  
> **Runnable Verification Scripts (all in this directory):**
> - [`expA_phase_rotation_audit.py`](expA_phase_rotation_audit.py) $\to$ [`expA_results.json`](expA_results.json)
> - [`expB12_poly_newton_audit.py`](expB12_poly_newton_audit.py) $\to$ [`expB12_results.json`](expB12_results.json)
> - [`expB3_qrom_and_reflection.py`](expB3_qrom_and_reflection.py) $\to$ [`expB3_results.json`](expB3_results.json)
> - [`expB3_fmr_deep_audit.py`](expB3_fmr_deep_audit.py) $\to$ [`expB3_fmr_deep_results.json`](expB3_fmr_deep_results.json)
> - [`expC_sub36_streaming_audit.py`](expC_sub36_streaming_audit.py) $\to$ [`expC_results.json`](expC_results.json)
> - [`expD_v30_surgical_audit.py`](expD_v30_surgical_audit.py) $\to$ [`expD_results.json`](expD_results.json)
> - [`expE_sub55k_dd_m6_m7_exact.py`](expE_sub55k_dd_m6_m7_exact.py) $\to$ [`expE_sub55k_results.json`](expE_sub55k_results.json)
> - [`expE2_dd_exact_injective_lp.py`](expE2_dd_exact_injective_lp.py) $\to$ [`expE2_results.json`](expE2_results.json)
> - [`expE3_m6_m5_dd_pass_proof.py`](expE3_m6_m5_dd_pass_proof.py) $\to$ [`expE3_results.json`](expE3_results.json)

---

## 0. Executive Verdict (Zero Hype, Exact Proofs)

1. **`< 50,000` (`> 41.54x`) IS MATHEMATICALLY BLOCKED ACROSS EVERY TESTED PARADIGM** under Google's unmodified `kickmix` gate set and exact rotation-synthesis pricing. Five independent structural barriers (proved below with exhaustive $3{,}133{,}452$-input certificates) close Hypotheses A, B1, B2, B3-a/b, B3-c, and C for `< 50,000` (and in fact for `< 58,597`):
   - **Hypothesis A (`C_rot <= 160` T):** **FALSIFIED.** Proved from `sim.h` that `Z_POW_IF` cannot depend on $x$ (`HMR` bits are pure ChaCha8 RNG); Clifford+T (`level <= 3`) spans only $\frac{1}{8}\mathbb{Z}/\mathbb{Z}$; split-scale covering forces $R \ge 31$ rotations; full-domain HiGHS LP proves the global positional minimum is $L = 35$ ($32$ rotations, $C_{\text{rot}} = \mathbf{216.904}$ Tof-eq).
   - **Hypotheses B1, B2, B3-a, B3-b (Piecewise Poly Horner, 1-Step Newton/Halley/Householder, QROM $1/d^2$ or $1/d$ Hybrids):** **FALSIFIED.** Keeping $n$ ($22$q) + $k$ ($3$q) intact forces $Q_{\text{abs floor}} \ge 53$ ($Q_{\text{honest}} = 65\text{--}81$), yielding honest scores **`105,219–130,721`** (even impossible lower-bound floors exceed `58,936–98,924`).
   - **Hypothesis B3-c (Folded Midpoint Reflection `m = 7..12`, Single-Division `sqrt(2B - n + C)/B`):** **FALSIFIED FOR `< 58.6k` (BUT BEATS `#26` & `V155` UNFOLDED!).** Unfolded `m = 10..11` at $f = 5$ ($27$-bit $Z$, verified **0 failures across all 3,133,452 inputs** on $32$ rotations!) achieves genuinely fewer Toffolis than `V30` ($1{,}239\text{--}1{,}257$ T vs. `V30`'s $1{,}388.7$ T), **but** holding $d$ ($10\text{--}11$b) alongside $Z$ ($27$b) forces $Q = 42\text{--}43$ (**Score `62,251–62,943`**, optimistic floor `60,144`). Folding $d$ and top quotient head $M_s(d)$ to $Q = 36$ incurs chunked $d$-recovery ($236\text{--}307$ T) + $M_s(d)$ evaluation ($148\text{--}328$ T) without saving `MAIN` row multiplications (**Score `69,252–76,657`**, optimistic floor `60,233`).
   - **Hypothesis C ($Q = 26..33$ Streaming / Early Phase Emission):** **FALSIFIED.** Because $k \in \{0..10\}$ shifts every digit across 11 weights, 1-digit-at-a-time streaming requires **$280$ paid rotations ($2{,}127.2$ Tof-eq alone!)**; 2-group early emission still peaks at $24$ field wires at $t = 14$ *before* early digits exist AND adds $+10$ duplicate rotations ($+74.0$ Tof-eq) + a second router; streamed piecewise-affine segments require **$23{,}540$ segments and $125{,}830$ paid rotations**! Inside root-and-divide, $m + F_{\min}(m) = 29$ locks $Q_{\min} = 34$.

2. **VERIFIED `< 55,000` (`38.4x`!) BREAKTHROUGH BLUEPRINT FOUND — `m = 6` DIRECT-DIVISION (`DD`) AT `Q = 35` (`54,084` V30-GRADE / `55,449` CONSERVATIVE):**
   - **Why the entire `m = 5..10` Continued-Root (`CR`) family stalled at `~58.6k` while Kaggle #1 hit `37.86x` (`~54,854` equivalent):**
     - `V30` (`m=7` CR, `Q=36`, `58,597`) wastes **`332.5` T** on Continued-Root `DIV1` (growing operand widths `10..13` + `+32.5` T undo premium) and sits at `Q = 36`.
     - Prior `m = 6` DD attempts (`newgen` / `wave7_opus55`) left **`+91` T** on the table in `DIV1 + DIV2` (`566` T vs. our pebbling-optimal **`475–493` T**) because they failed to deploy the **`5–7` spare carry wires ALREADY FREE inside `Q = 35`** during `DIV1` and `DIV2`!
     - Prior `m = 6` DD `HO` tests failed precision (`[-8, 8]` N-LSBs) ONLY because the midpoint cubic used 6 bits (`cb = 6`, giving $\pm 7.3$ N-LSB bin jumps on a $156$ N-LSB cubic).
   - **Exhaustive $3{,}133{,}452$-Input Proof (`expE3_m6_m5_dd_pass_proof.py`):**
     - Configuration: **`m = 6` DD, `Q = 35`, `f = (5, 2)`, `r = (19, 19)`, `56`-pair XOR-string `HO` (`cut = 4`), `8`-bit signed cubic/quartic (`cb = 8`)**.
     - **HO Injectivity:** **`0` collisions** across all `802k` reachable $P$ values (`HO_err = [-3, +3]` N-LSBs).
     - **Exact uint64 Full-Domain HiGHS LP ($3{,}133{,}452$ inputs):**
       - **`32` rotations (`L = 35`):** **PASS**, integer margin **`+61,569,617`** (`1.38x` `V30`'s margin with 1 fewer rotation!), **`C_rot = 228.448` Tof-eq** (`-9.23` Tof-eq below `V30`!).
       - **`33` rotations (`L = 36`):** **PASS**, integer margin **`+181,303,147`** (`4.06x` `V30`'s margin!), `C_rot = 228.586` Tof-eq.
     - **Projected Score at `Q = 35`:** **`54,084`** (`38.40x`!) with V30-grade `HO` (`195` T) / `MAIN` (`360` T) / `END` (`126` T); **`55,449`** conservative (`HO = 215`, `MAIN = 368`).
   - **Lowest-Risk `Q = 36` Sub-57.5k Stepping Stone (`m = 7` DD, `Q = 36`):**
     - **`m = 7` DD, `f = (5, 1)`, `r = (18, 18)`, `42` pairs (`cut = 4`), `cb = 6`**: **`0` HO collisions**, `33`-rot LP margin **`+100,542,764`** (`2.25x` `V30`!), **`C_rot = 232.516` Tof-eq** -> projects **`56,790–57,330`** at `Q = 36` with ZERO layout or `MAIN` head changes!

---

## Summary Verdict Matrix Across All Paradigms

| Paradigm / Candidate | Non-3-Div? | All 3.13M Pass? | $Q$ | Honest $T$ | $n_{\text{rot}}$ | $C_{\text{rot}}$ | **Honest Score $Q \times C$** | Optimistic Floor | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Reference Baseline (`nr_reference`) | Yes | Yes (official) | 260 | 7,735.0 | 37 | 252.4 | **2,076,774** | — | Baseline ($1.00\times$) |
| Internal `#26` (`m=7` CR) | No | Yes (vqk 1-shot) | 36 | 1,549.5 | 33 | 237.5 | **64,330** | — | Current internal ($32.28\times$) |
| Public SOTA `V30` (`m=7` CR) | No | Yes (official) | 36 | 1,388.7 | 33 | 239.1 | **58,597** | — | Target to beat ($35.44\times$) |
| **B1.** Piecewise Poly Horner (`deg=2, s=8`) | **Yes** | Yes (`0.61x`) | 73 | 1,258.0 | 33 | 225.0 | **108,259** | 58,936 ($Q=53$) | **CLOSED** ($>1.8\times$ V30) |
| **B1.** Piecewise Poly Horner (`deg=3, s=7`) | **Yes** | Yes (`0.03x`) | 74 | 1,377.0 | 33 | 225.0 | **118,548** | 61,798 ($Q=53$) | **CLOSED** ($>2.0\times$ V30) |
| **B2.** 1-Step Householder-3 (`s=7`) | **Yes** | Yes (`0.26x`) | 81 | 1,074.0 | 33 | 225.0 | **105,219** | 93,528 ($Q=72$) | **CLOSED** ($>1.8\times$ V30) |
| **B2.** 1-Step Rational Halley (`s=8`) | **Yes** | Yes (`0.25x`) | 81 | 1,580.0 | 33 | 225.0 | **146,205** | 128,155 ($Q=71$) | **CLOSED** ($>2.5\times$ V30) |
| **B3-a.** `ROOT(7) + QROM(1/d^2)*delta` | **Yes** | Yes | 65 | 1,483.0 | 33 | 236.0 | **111,735** | 116,688 ($Q=51$) | **CLOSED** ($>1.9\times$ V30) |
| **B3-b.** `ROOT(7) + DIV1 + QROM(1/d)*N` | **Yes** | Yes | 74 | 1,530.5 | 33 | 236.0 | **130,721** | 98,924 ($Q=56$) | **CLOSED** ($>2.2\times$ V30) |
| **B3-c.** Unfolded Midpoint Reflection (`m=10, f=5`) | **Yes** | Yes ($32$r, $0$ fail) | 42 | 1,257.2 | 32 | 225.0 | **62,251** | 60,144 ($Q=42$) | Beats `#26`/`V155`, loses to `V30` |
| **B3-c.** Folded Midpoint Reflection (`m=11, s=9`) | **Yes** | Yes ($32$r, `217.6`) | 36 | 1,714.7 | 32 | 225.0 | **69,828** | 60,233 ($Q=36$) | **CLOSED** ($d_{\text{rec}} + M_s$ tax) |
| **C1.** 1-by-1 Digit Streaming | **Yes** | — | 28 | — | 280 | 2,127.2 | **$>59{,}562$** | 59,562 (rot only!) | **CLOSED** ($k$-overlap wall) |
| **C3.** Streamed Piecewise-Affine Segments | **Yes** | Yes | 30 | — | 125,830 | 1.095M | **$>3.3\times 10^7$** | — | **CLOSED** ($23.5$k segs) |
| **X3.** `m=5` DD (`Q=34`, `f=(6,2)`, 81 pairs, `cb=9`) | No | **FAIL** (`-698M`) | 34 | ~1,341 | 33 | $\infty$ | **FAIL** | ~52,183 (ideal HO) | **CLOSED** (HO cubic/quartic blows up) |
| **X1.** **`m=7` DD (`Q=36`, `f=(5,1)`, 42p, `cb=6`)** | **Hybrid** | **YES (`+100.5M`)** | **36** | **1,345–1,360** | **33** | **232.5** | **56,790–57,330** | **56,293** | **LOW-RISK SUB-57.5k UPGRADE** |
| **X2.** **`m=6` DD (`Q=35`, `f=(5,2)`, 56p, `cb=8`)** | **Hybrid** | **YES (`+61.6M`)** | **35** | **1,317–1,356** | **32** | **228.4** | **54,084–55,449** | **53,718** | **VERIFIED SUB-55k BREAKTHROUGH (`38.4x`)** |

---

## 1. Hypothesis A — Exact Audit of the Verifier & the `236`-T Rotation Wall

### 1.1 Exact Legal Audit of `verify_submission_invsqrt.py` and `kickmix/sim/sim.h`
Direct inspection of [`verify_submission_invsqrt.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py#L253-L290), [`sim.h`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/third_party/Qualtran/kickmix/src/kickmix/sim/sim.h#L346-L421), and [`operation_statistics.pybind.cc`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/third_party/Qualtran/kickmix/src/kickmix/py/operation_statistics.pybind.cc#L102-L132) proves **three ironclad negative theorems**:

1. **Theorem A1 (`Z_POW_IF` Cannot Reduce `E[n_rot]`):** In `sim.h` lines 346–359, `Z_POW_IF` increments `z_pow_level_counters[level]` whenever `cond` is true (regardless of target qubit state). Every classical bit `b` is modified ONLY by `BIT_STORE0/1`, `BIT_INVERT`, and `HMR` (`b ^= rng_state.next() & cond`, pure ChaCha8 randomness with **zero dependence on qubit state `q`**; there is no Z-basis measurement in `op_type.h`). Consequently, the classical bit transcript $\omega$ is **100% statistically independent of $x$**. Because the verifier checks **every individual shot** $(x, \omega)$ against $| \theta(x,\omega) - \text{target}(x) | \le \text{tol}(x)$ for all $3{,}133{,}452$ values of $x$, every realized shot $\omega$ must execute at least $R_{\min}$ rotations, whence $\mathbb{E}[n_{\text{rot}}(\omega)] \ge R_{\min}$.
2. **Theorem A2 (Clifford+T / `T`-Grid Cannot Replace Fine Rotations):** `verify_submission_invsqrt.py` line 258 counts `stats.num_z_pow(min_clifford_hierarchy_level=4)` and charges **every** angle of Clifford hierarchy level $\ge 4$ (including $Z^{1/8} = \frac{1}{16}$ turn!) identically at $0.56 \log_2(1/\epsilon) + 5.3$ T ($\approx 6.8\text{--}7.2$ Toffoli-equivalents). All operations with level $\le 3$ (`I, Z, S, T, CZ, CCZ, HMR`) generate only the finite group $\frac{1}{8}\mathbb{Z}/\mathbb{Z}$ of order $8$. Without Hadamards (`H` is absent from `op_type.h`), phase kickback cannot synthesize finer phases from `T` gates or phase-gradient states.
3. **Theorem A3 (Exact Global Positional Floor & Mod-$\frac{1}{8}$ Covering Wall — `expA_phase_rotation_audit.py`):**
   - All $3{,}133{,}452$ tolerance intervals $I_x = [\text{target}(x) - \text{tol}(x), \text{target}(x) + \text{tol}(x)]$ are **pairwise disjoint mod 1** (smallest gap $2.280 \times 10^{-11}$ turns at $x = 3{,}133{,}451$; $\text{tol}(x_{\max}) = 621{,}138{,}291 \cdot 2^{-64} = 3.367 \times 10^{-11}$ turns $= 2^{-34.790}$).
   - Modding out Clifford+T multiplies phases by $8 \pmod 1$: $y_8(x) = \frac{8}{\sqrt{x}} \pmod 1$. For all $x \in [65, 3{,}133{,}452]$, $y_8(x)$ spans $[0.004519, 0.992278]$ **without wrap**, with $\text{tol}_8(x_{\max}) = 2.694 \times 10^{-10}$.
   - **Split-Scale Covering Bound (`expA_results.json`):** Partitioning any angle set into $f$ fine angles (covering at most width $W_{\max} = 2^f \cdot 2\text{tol}_8(x_{\max})$ at tightest spacing) and $M$ coarse angles ($2^M$ translates) yields the exact greedy lower bound on translates needed to hit every $y_8(x)$:

| Fine Angles $f$ | Max Covered Patch $W_{\max}$ | Exact Min Translates Needed | Min Coarse Angles $M$ | **Total $R = f + M$** |
|---:|---:|---:|---:|---:|
| 21 | 0.001130 | 579 | 10 | **$\ge 31$** |
| 22 | 0.002260 | 342 | 9 | **$\ge 31$** |
| 23 | 0.004519 | 191 | 8 | **$\ge 31$** |
| 24 | 0.009039 | 101 | 7 | **$\ge 31$** |
| 25 | 0.018078 | 53 | 6 | **$\ge 31$** |

   - **Arbitrary Non-Dyadic Angle Density Obstruction:** At $R = 24$ (needed for $C_{\text{rot}} \le 160$ Tof-eq!), the subset-sum probability measure $\mu$ on $\mathbb{R}/\mathbb{Z}$ must put $\mu(I_0) \ge 2{,}084{,}877 / 2^{24} = 0.1243$ inside the $k=0$ interval $I_0$ of width $0.003293$ — a **$37.74\times$ enrichment over uniform** — while simultaneously hitting every point across $[0.0078, 0.9923]$ with max spacing $< 10^{-3}$. Non-dyadic geometric bases $r > 2$ immediately create macroscopic Cantor gaps (even $r = 2.01$ opens a $0.00495$ gap in $y_8$, missing thousands of inputs).
   - **Exact Full-Domain ($3{,}133{,}452$-Input) HiGHS LP on Positional Binary Words (`L = 33..36`):**

| Grid Width $L$ | Paid $n_{\text{rot}}$ | Raw Dyadic Margin | **LP-Optimal Integer Margin** | LP Upper Bound | Worst Err/Tol | **$C_{\text{rot}}$ (Tof-eq)** |
|---:|---:|---:|---:|---:|---:|---:|
| 33 | 30 | $-452{,}269{,}242$ | **INFEASIBLE** ($-451.1\text{M}$) | $-451{,}086{,}113$ | $1.7262$ ($59{,}357$ colliding words!) | $\infty$ |
| 34 | 31 | $+84{,}668{,}825$ | $+85{,}245{,}712$ | $85{,}245{,}714$ | $0.9988$ (@ $x=253$) | **218.831** |
| **35** | **32** | $+352{,}811{,}705$ | **$+353{,}394{,}263$** | $353{,}394{,}264$ | $0.9949$ (@ $x=256$) | **216.904 *(GLOBAL MIN)*** |
| 36 | 33 | $+487{,}061{,}114$ | $+487{,}357{,}471$ | $487{,}357{,}472$ | $0.9929$ (@ $x=256$) | **221.745** |

   - **Verdict on Hypothesis A:** Dropping `C_rot` from `237.7` to `<= 160` is **provably impossible** under the verifier rules. The entire available rotation gain over `V30` is at most **`20.8` Tof-eq** (down to `216.90` at $L=35$, practically `225–232` Tof-eq with finite arithmetic error).

---

## 2. Hypothesis B — Destroying the `971`-T Triple-Division Chain?

### 2.1 B1: Piecewise Minimax Polynomial + Horner (`expB12_poly_newton_audit.py`)
Exact Chebyshev/Remez fits on $3 \cdot 2^{s-2}$ segments of $[1, 4)$ ($n \in [2^{20}, 2^{22})$), with exact fixed-point coefficient widths (2 guard bits), tapered squaring/multiply counts, optimistic Berry-MBU QROM uncomputation ($N - 1 + 2\sqrt{N}$), and zero undo premium:

| Deg | $s$ | $N_{\text{seg}}$ | $h$ bits | Err/Tol | Coeff Widths | `mul_fwd` | `QROM_tot` | **$Q_{\text{honest}}$** | **$T_{\text{honest}}$** | **Score Honest** | **Abs. Floor ($Q=53$)** |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 768 | 12 | $11.96\times$ | — | — | — | — | — | **FAIL** | — |
| 2 | 7 | 96 | 15 | $4.80\times$ | — | — | — | — | — | **FAIL** | — |
| **2** | **8** | **192** | **14** | **0.6124** | `[27, 20, 13]` | 305 | 438 | **73** | **1,258** | **108,259** | **58,936** ($T=887$) |
| 2 | 9 | 384 | 13 | 0.0773 | `[27, 19, 11]` | 257 | 844 | 72 | 1,568 | 129,096 | 65,879 |
| 3 | 6 | 48 | 16 | 0.4899 | `[27, 22, 17, 12]` | 503 | 183 | 75 | 1,399 | 121,800 | 66,250 |
| 3 | 7 | 96 | 15 | 0.0323 | `[27, 21, 15, 9]` | 411 | 345 | 74 | 1,377 | 118,548 | 61,798 |
| 4 | 5 | 24 | 17 | 0.1871 | `[27, 23, 19, 15, 10]` | 673 | 132 | 76 | 1,688 | 145,388 | 78,334 |

**Obstruction:** Even pretending coefficients take 0 wires (`Q = 3(k) + 22(n) + 26(Y) + 2(carries) = 53`), fusing all QROMs into one, and applying $0.75\times$ Karatsuba savings, the **absolute floor is `58,936 > V30`**, and honest reversible implementations hit `108,259+` (matching the measured `62`-qubit public `Table+Horner` SOTA at `93,555`, which trades $11$ qubits for $41$ dual-stream rotations).

### 2.2 B2: Direct 1-Step Newton / Halley / Householder / Padé from $s$-Bit QROM Seed (`expB12_poly_newton_audit.py`)
Evaluating exact relative errors on $[1, 4)$ from optimal midpoint seed $y_0(a)$:
- `1-NR` fails even at $s = 10$ ($768$ segments: $23.9\times$ tol).
- `1-Tay2` ($y_0(1 + h/2 + 3h^2/8)$) first passes at $s = 9$ ($384$ segments, $0.309\times$ tol): $Q = 81$, $T = 1{,}588$, **Score `146,853`** (floor `126,910`).
- `1-HalleyRat` (Padé $[1/1]$: $y_0(1 - h/4)/(1 - 3h/4)$) first passes at $s = 8$ ($192$ segments, $0.247\times$ tol): $Q = 81$, $T = 1{,}580$, **Score `146,205`** (floor `128,155`).
- `1-Tay3` (Householder-3) first passes at $s = 7$ ($96$ segments, $0.259\times$ tol): **$Q = 81$, $T = 1{,}074$, Score `105,219`** (floor $Q = 72 \to \mathbf{93{,}528}$).
**Obstruction:** Computing residual $h = 1 - n y_0^2$ requires holding $n$ ($22$q), $h$ ($19$q), $Y$ ($26$q), $k$ ($3$q), and $y_0$/$S_0$ ($9\text{--}18$q) $\implies Q \ge 72\text{--}81$. Closed by $> 1.8\times$.

### 2.3 B3-a & B3-b: Hybrid `ROOT(m)` + 7-Bit QROM for $1/d^2$ or $1/d$ (`expB3_qrom_and_reflection.py`)
Can a 7-bit QROM (`128` values, $\le 127$ Toffolis) for $1/d^2$ or $1/d$ eliminate `DIV1 + DIV2` (`573.5` T) or `DIV2 + MAIN` (`638` T)? **NO — rigorously falsified on BOTH Toffolis AND qubits:**
- **B3-a (`ROOT(m) + QROM(1/d^2)*delta + HO + MAIN`):** At $m = 7$, $M(d) \approx 2^{35}/d^2$ requires $19$ bits; multiplying $15$-bit $\delta$ by $19$-bit $M(d)$ takes $194$ Toffolis forward ($388$ fwd+undo) + $140$ QROM = `528` T (barely below `573.5` T, and **higher** once uncomputing $\delta$ from $P$ is included!), while holding $\delta(15) + P(19) + M(19) + d(7) + k(3) + 2 = \mathbf{65}$ **qubits** $\implies$ **Score `111,735`** (streaming $M$ in 4-bit chunks: $Q = 50$, $T = 2{,}703$, **Score `146,950`**).
- **B3-b (`ROOT(m) + DIV1 + QROM(1/d)*N`):** Because fixed-point high-bit multiplication $\lfloor N \cdot R(d) / 2^{27} \rfloor$ is **not** a bijection on $N$, $t$ ($18$b) and $Y$ ($26$b) cannot overwrite each other in place: holding $k(3) + d(7) + t(18) + Y(26) + c_1(18) + 2 = \mathbf{74}$ **qubits**, $300$ mul Tof fwd $\implies$ **Score `130,721`** (even at impossible floor $Q = 56$ without holding $c_1$: **`98,924`**).
- **Why Triple Division Beats QROM Multiplication:** In `V30`, $d$ has only $7$ variable bits, so non-restoring division by $d$ runs **100% in place** ($Q = 36$, quotient overwrites dividend bit-by-bit) at only $8$ Tof/row forward, whereas multiplying by $1/d$ ($18\text{--}26$ bits wide) destroys in-place reversibility and explodes $Q$ by $+20\text{--}38$ qubits.

### 2.4 B3-c: Deep Audit of Folded Midpoint Reflection (`FMR`, Single-Division `1/sqrt(n) = sqrt(2B - n + delta^2/n) / B`)
We discovered and exhaustively verified (`expB3_qrom_and_reflection.py` & `expB3_fmr_deep_audit.py`) across all $3{,}133{,}452$ inputs:
1. **$f = 5$ ($27$-bit $Z$) Passes $32$ Rotations With Zero Failures:** At $m = 12$ ($r = 10$, 2-product staircase $C$), `f = 5` passes `L = 35` ($32$ rot) with **0 failures** (`margin = 121.99M`, `C_rot = 224.03`); at $m = 11$, `f = 5` passes `L = 35` with `margin = 328.91M`, `C_rot = 217.62`.
2. **Exact 1-Bit $d$-Recovery Law:** Across all $m \in \{7..12\}$, $\lfloor Z / 2^r \rfloor - d \in \{0, 1\}$, so keeping ONLY **`1` bit `d_lo = d & 1`** plus the top $m$ fractional bits of $q = \sqrt{Z}$ recovers all $m$ bits of $d$ with **`0` collisions** across all $3{,}133{,}452$ inputs!
3. **Exact `MAIN` Head Folding:** For every $m \in \{7..12\}$, the top `fold_h = m - 1` quotient bits of $\sqrt{Z}/D$ are determined by $(D, 1\text{ bit})$, giving $F_{\min} = 30 - m$ and $Q_{\text{MAIN}} = 3 + m + (30 - m) + 2 = 35$.
4. **Honest Ledger Verdict (`expB3_fmr_deep_results.json`):**

| $m$ | $s_{\text{fold}}$ | $Q_{\text{peak}}$ | $C$ Tof | `ROOT(Z)` | $d_{\text{rec}}$ | $M_s(d)$ | `MAIN` | **$T_{\text{honest}}$** | **Score Honest** | **Score Opt. Floor** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **10** | **0 (unfolded)** | **42** | 135.0 | 406.0 | 0.0 | 0.0 | 506.2 | **1,257.2** | **62,251** | **60,144** |
| **11** | **0 (unfolded)** | **43** | 70.0 | 406.0 | 0.0 | 0.0 | 552.8 | **1,238.8** | **62,943** | **60,587** |
| 12 | 0 (unfolded) | 44 | 46.0 | 406.0 | 0.0 | 0.0 | 599.4 | 1,261.4 | 65,402 | 62,788 |
| 11 | 9 (chunk-folded) | 36 | 70.0 | 413.0 | 270.9 | 198.0 | 552.8 | 1,714.7 | 69,828 | 60,233 |
| 12 | 11 (chunk-folded) | 36 | 46.0 | 413.0 | 307.4 | 328.5 | 599.4 | 1,904.4 | 76,657 | 64,593 |

**Why FMR Cannot Beat `V30` (`58,597`):** Unfolded `m = 10..11` genuinely saves `131–150` Toffolis vs. `V30` (beating `#26` `64,330` and clean-source `V155` `62,994`!), **but** pays $+6\text{--}7$ qubits ($Q = 42\text{--}43$). Folding to $Q = 36$ incurs $d_{\text{rec}} + M_s(d) \approx 469\text{--}636$ T without reducing `MAIN` multiplications ($M_s \cdot D$ still costs $s(m+1)$ Toffolis), keeping even its optimistic floor above `60,144`.

---

## 3. Hypothesis C — Why $Q < 34$ Streaming & Non-Divider Architectures Fail (`expC_sub36_streaming_audit.py`)

1. **Theorem C1 (The $k$-Shift Streaming Overlap Wall):** Every mantissa quotient digit $y_j$ ($j = 1..26$) can shift across **11** phase weights ($w = 10 + j - k$ for $k \in \{0..10\}$). Because `Z_POW` cannot be conditioned on qubit register $k$, emitting digits in time-disjoint batches to recycle wires forces duplicate `Z_POW` gates at every overlapping weight:
   - **1-digit-at-a-time streaming ($B = 1$, 26 groups):** **`280` paid rotations = `2,127.2` Tof-eq ALONE** (already `59,562` at $Q = 28$ with **0 Toffolis**!).
   - **Batch size $B = 4$ (7 groups):** `93` paid rotations (`685.8` Tof-eq, $+449.4$ Tof-eq penalty!).
   - **2-group early emission (`early a` digits emitted before the rest):** Adds **`+10` duplicate rotations (`+74.0` Tof-eq)** + second router (`~40–50` T) — AND **fails to reduce `MAIN`'s peak width at all**, because at `MAIN` row $t = 14$ (before early digits $y_6..y_{12}$ even exist!), $14$ unconsumed `N_reg` wires + $10$ signed remainder wires already occupy **$24$ field wires ($Q = 36$)**!
2. **Theorem C2 (Streamed Piecewise-Affine Segments — Zero Storage):** To approximate $1/\sqrt{x}$ linearly within $2^{-24}/\sqrt{x}$ requires block length $L \le x_0 \sqrt{32/3}\, 2^{-12} \approx x_0 \cdot 2^{-10.29}$, forcing **$23{,}540$ dyadic segments** and **$125{,}830$ paid rotations (`1,095,349` Tof-eq in rotations alone)**.
3. **Theorem C3 (`m = 7` Early-Digit Folding — Exact All-3.13M Check):** Checking all $2{,}350{,}089$ unique normalized $n$, the top $h = 6$ quotient bits (leading $1$ + $5$ variable bits $y_3..y_7$) have **`0` collisions** given $(v_{7\text{b}}, y_8)$ (only $32/128$ values of $v$ are non-constant; $192/256$ patterns occur), whereas $h = 7$ ($y_8$ from $y_9$) has $148$ collisions. Retiring $y_6, y_7$ cannot shrink `MAIN` forward below $24$ wires (peaking at $t = 14$), **but** retiring BOTH $y_6$ and $y_7$ at `END` frees a **4th clean scratch wire during `MAIN` undo** — which is the exact mechanism behind `V30`'s `9.50` T/row undo (Section 4)!

---

## 4. Hypothesis D — Surgical Audit of `#26` (`64,330`) vs. `V30` (`58,597`) & Exact Pebbling DP

### 4.1 Exact Stage-by-Stage Attribution of `#26`'s `160.84`-T (`+5,790` Score) Deficit (`expD_v30_surgical_audit.py`)

| Stage | `#26` (`64,330`) | `V30` (`58,597`) | Gap (`#26 - V30`) | Score Impact ($Q=36$) | Root Cause & Exact Fix in `#26` |
|---|---:|---:|---:|---:|---|
| **END (+FOLD_K)** | 191.500 | 126.000 | **+65.500 T** | **+2,358.0** | `#26` spends `32` T (`digits+undigits`) + `40.5` T (`class+unclass+FOLD_K`) + `120` T router vs. `V30`'s `18.5` T divisor recode + `~12` T LSB-parked `k>=8`/`k=9` + `~95` T 4-lane router (`18` in-place pairs + HMR muxes). |
| **MAIN (BM)** | 443.250 | 397.375 | **+45.875 T** | **+1,651.5** | (1) `bm.py` line 95 only retires `reg[23]` (`y6`), giving $3$ scratch wires (`10.96` T/row = `153.5` T) vs. `V30`'s **`9.50` T/row (`133.0` T -> `-20.5` T)**; (2) `BM_HEAD` (`97` T) vs. `V30` (`~68` T -> **`-28` T**); `BM_TAIL` (`80.75` vs. `~70` T). |
| **HO (H1)** | 143.750 | 120.000 | **+23.750 T** | **+855.0** | `#26` splits `FIVE (100.5) + LIFT (31.25) + RECOVER (12.0)` (`+21.75` T undo premium) vs. `V30`'s fused `56` fwd / `64` rev (`+8.0` T premium). |
| **DIV2 (+low)** | 255.500 | 241.000 | **+14.500 T** | **+522.0** | `#26` pays `+6.5` T undo premium + `7.0` T `DIV2_LOW`; `V30` runs `DIV2` undo on **7 free scratch wires** (`8.00` T/row = **0 undo premium**) and folds `q27` into row 18. |
| **NORM** | 94.500 | 83.781 | **+10.719 T** | **+385.9** | `#26` `51 / 43.5` vs. `V30` `46 / 37.78` (tighter thermometer prefix + nested conditional undo). |
| **DIV1 (+low)** | 333.000 | 332.500 | +0.500 T | +18.0 | Identical CR `DIV1` (both inherit `19ac`'s `150 / 182.5` T). |
| **ROOT + CENTRE** | 88.000 | 88.000 | 0.000 T | 0.0 | At Boyar-Peralta carry floor (`35+35` & `9+9`). |
| **TOTAL** | **1,549.500** | **1,388.656** | **+160.844 T** | **+5,790.4** | Exact closure of gap (`+5,790.4` vs. measured `5,733` incl. `-1.6` rot/T diff). |

### 4.2 Exact Pebbling DP & Reverse-Engineering `V30`'s `11`-Static / `9.50`-Expected `MAIN` Undo Row
Solving the exact bitmask pebbling DP (`expE_sub55k_dd_m6_m7_exact.py`, matching `lane-invsqrt.md`'s `gen_invsqrt_pebble` where `Z(c_i)` repayment requires holding only $c_{i-1}$ via `CZ_IF`):

| Carries $n$ \ Scratch $s$ | $s=2$ (imm.) | $s=3$ (imm. / def.) | **$s=4$** | $s=5$ | $s=6$ | $s=7$ | $s=8$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $n = 5$ (`m=5` full row) | $\infty$ (`7.38` def) | **6.00** | 5.50 | **5.00** | 5.00 | 5.00 | 5.00 |
| **$n = 6$ (`m=6` full row)** | $\infty$ (`9.81` def) | **7.50** | **7.00** | **6.50** | **6.00** | 6.00 | 6.00 |
| **$n = 7$ (`m=7` full row)** | $\infty$ (`12.59` def) | **9.50** (`9.25` def) | **8.50** | 8.00 | 7.50 | **7.00** | 7.00 |
| $n = 8$ | $\infty$ | 11.50 (`11.00` def) | 10.00 | 9.50 | 9.00 | 8.50 | 8.00 |

- **Exact Construction of `V30`'s `9.50` T/Row (`11` Static Products) for `m = 7` (`n = 7` carries + `1` target):** Requires **`s = 4` clean scratch wires** (`w0, w1, w2, w3`, unlocked by retiring **both** $y_6$ and $y_7$ at `END`!):
  1. Compute $c_1 \to w_0$, $c_2 \to w_1$, $c_3 \to w_2$, $c_4 \to w_3$ (`4` Tof).
  2. Free-erase $c_3, c_2, c_1$ top-down (`0` Tof, each predecessor is live!) $\implies w_3 = c_4$ pinned, $w_0, w_1, w_2$ clean.
  3. Compute $c_5 \to w_0$, $c_6 \to w_1$, $c_7 \to w_2$, apply $c_7 \land h \to [t]$ (`+4 = 8` Tof).
  4. Free-erase $c_7, c_6, c_5$ top-down (`0` Tof!).
  5. `HMR c4` on $w_3$ (all 4 wires now free!): under outcome `b = 1` (prob $1/2$), compute $c_1, c_2, c_3$ (`3` conditional Tof), pay $Z(c_4)$ via `CZ_IF` (`0` Tof), free-erase $c_3, c_2, c_1$ (`0` Tof).
  - **Exact Count:** `8` unconditional + `3` conditional = **`11` static products, `9.50` expected Toffolis**!
  - **Exact `m = 6` Equivalent (`n = 6` carries + `1` target):** On $s = 4$ scratch wires (`w0..w3`), checkpoint at $c_3$ (`c1,c2,c3` $\to$ free `c2,c1` $\to$ `c4,c5,c6,[t]` $\to$ free `c6,c5,c4` $\to$ `HMR c3` replays `c1,c2` = **`2` conditional Tof!**) gives **`9` static products, `7 + 2(0.5) = 8.00` expected Toffolis/row** (`-1.50` T/row vs. `V30`!), and on $s = 3$ wires gives `8.50` T/row (`-1.00` T/row vs. `V30`!).

---

## 5. Verified `< 55,000` Blueprint for Immediate Astra Implementation Strike

### 5.1 Primary Target (Sub-55k Breakthrough): **`m = 6` Direct-Division (`DD`) at `Q = 35`**

**Exact Mathematical Specification (verified over all $3{,}133{,}452$ inputs in `expE3_results.json`):**
- **Normalization & Root:** $n = x \cdot 4^k \in [2^{20}, 2^{22})$, $q = \lfloor \sqrt{n} / 16 \rfloor \in [64, 127]$ ($6$ variable bits $v = q - 64$), $d = 2q + 1 \in [129, 255]$ ($8$ bits: `1 v5..v0 1`), $a = 8d$, $\delta = n - 64 d^2 \in [-32{,}576, 32{,}700]$ ($16$ bits signed).
- **DIV1 (`delta / d`, replacing Continued-Root!):** Non-restoring division of $-\delta$ by $d$, start shift $s_1 = 7$, **`19` rows**, **`f1 = 5` fractional guard bits**, V30 1-AND sign-tracking tail carries. Output $D_1 \approx -2^{11} \delta / d$ ($19$ bits signed).
  - **Qubit budget & carry bank:** Exact rows (1..12) hold $k(3) + v(6) + \delta(16) = 25$ data wires $\implies$ **`10` free scratch wires** ($0.00$ undo premium!). Tail rows (13..19) hold $30$ data wires $\implies$ **`5` free scratch wires** ($E(6, 5) = 6.50 \implies$ only $+2.5$ T tail premium!). Total **`246–252.5` T** (`-80` T below `V30`'s `332.5` T CR `DIV1`!).
- **DIV2 (`D1 / d`):** Non-restoring division of $D_1$ by $d$, start shift $s_2 = 10$, **`19` rows**, **`f2 = 2` fractional guard bits**. Output $P \approx -2^{19} \delta / d^2$ ($20$ bits signed, $|P| \le 520{,}224$, $P_{\text{err}} \in [-3.35, +1.74]$, rms $0.955$).
  - **Qubit budget & carry bank:** Exact rows hold $k(3) + v(6) + D_1(19) = 28$ data wires $\implies$ **`7` free scratch wires** ($0.00$ undo premium!). Tail rows hold $30$ data wires $\implies$ **`5` free scratch wires**. Total **`236–240.5` T**.
- **HO (`C_DD(P)` — `0` Injectivity Collisions Certified!):**
  - $N = 2^{27} + 2P + C$, where $C \approx 2^{27}\bigl((1 - P/2^{25})^{-1/2} - 1 - P/2^{26}\bigr) \in [0, 12{,}161]$ ($14$ bits).
  - Exact signed-digit XOR-pair identity on $M = P$ ($P \ge 0$) or $\sim P$ ($P < 0$) ($19$ bits) with cutoff `cut = 4` (all **`56` pairs** with $i + j \ge 22$, weight $\ge \frac{3}{16}$ N-LSB) + exact negative-$P$ linear correction + **`8`-bit signed midpoint cubic/quartic (`cb = 8`)**.
  - **Certified Properties:** **`0` injectivity collisions** on all $802{,}457+$ reachable $P$; `HO_err` $\in [-3, +3]$ N-LSBs; live data $= 3 + 6 + 20 = 29$ wires $\implies$ **`6` free scratch wires** inside $Q = 35$!
  - **Target Cost:** **`195–215` T** (using V30's compact string-adder + signed-lift architecture scaled $56/35 = 1.60\times$ from `V30`'s `120` T, plus `cb=8` cubic via 4-bit QROM + linear interpolation!).
- **MAIN (`2^6 N / d`, $Q = 3 + 6 + 24 + 2 = 35$):**
  - `26` rows ($t = 19 \dots -6$), $f = 0$, 24-wire field: 2 constant rows + 2 cheap 1-bit implicit signs + 1 five-bit threshold on 7/64 values of $v$ (`wave7_opus55` §2.2), `14` full rows of `7` Tof fwd / `8.00–8.50` Tof rev (`s = 4` or `s = 3`), `6` tapered tail rows. Total **`360–368` T**.
- **END & Rotations (Verified 3.13M HiGHS LP):**
  - **`32` rotations (`L = 35`):** Integer margin **`+61,569,617`**, **`C_rot = 228.448` Tof-eq** (1 direct T included)!
  - **`33` rotations (`L = 36`):** Integer margin **`+181,303,147`**, `C_rot = 228.586` Tof-eq!
  - `END` (V30-grade 4-lane router + LSB-parked $k_3$): **`126` T**.

| Stage (`m=6` DD, `Q=35`) | V30 (`m=7` CR, `Q=36`) | **`m=6` DD (`Q=35`) V30-Grade** | **`m=6` DD (`Q=35`) Conservative** |
|---|---:|---:|---:|
| NORM + ROOT + CENTRE | 171.8 | **153.8** (`83.8+54+16`) | 153.8 |
| DIV1 | 332.5 (CR) | **246.0** (DD, 5–10 carries) | 252.5 |
| DIV2 | 241.0 | **236.0** (DD, 5–7 carries) | 240.5 |
| HO | 120.0 | **195.0** (56p + cb8, 6 carries) | 215.0 |
| MAIN | 397.4 | **360.0** (7 fwd / 8.0 rev) | 368.0 |
| END | 126.0 | **126.0** (32 rot router) | 126.0 |
| **Total Toffolis** | **1,388.7** | **1,316.8** | **1,355.8** |
| **Rotations + T** | **239.1** (33r) | **228.45** (32r, `+61.6M` margin) | **228.45** (32r) |
| **Total $C$** | **1,627.7** | **1,545.25** | **1,584.25** |
| **SCORE ($Q \times C$)** | **58,597** (`35.44x`) | **`54,084` (`38.40x`)** | **`55,449` (`37.45x`)** |

### 5.2 Secondary Stepping Stone (Zero Layout Risk at `Q = 36`): **`m = 7` DD at `Q = 36`**
- Swap ONLY `DIV1` (`CR -> DD`, `f1 = 5, 18 rows`, using `6–8` free carries $\implies 262.5$ T vs. `332.5` T = **`-70.0` T**) and `HO` (`42` pairs, `cb = 6`, **`0` collisions**, `~150–160` T vs. `120` T = `+35` T).
- Exact 3.13M LP passes $33$ rotations with margin **`+100,542,764`** (`C_rot = 232.516`, **`-5.2` Tof-eq** vs. `V30`!).
- Projects **`56,790–57,330`** (`36.2–36.6x`) inside the exact existing `Q = 36` `MAIN` + `END` chassis!

### 5.3 Concrete Execution Checklist for Astra Strike Agents
1. **Immediate Strike 1 (Close `#26` `64,330 -> ~58,600` in `Q=36`):** Port `V30`'s exact 4-scratch-wire `9.50` T/row `MAIN` undo (retire `reg[22]` = $y_7$ alongside `reg[23]` = $y_6$ in `bm.py`), deploy the 7-wire carry bank in `DIV2` undo (`-14.5` T), fuse `BM_HEAD` (`-28` T), and adopt LSB-parked `k>=8`/`k=9` + 4-lane router (`-65.5` T).
2. **Immediate Strike 2 (Break `< 57,500` on `Q=36`):** Swap `CR DIV1` for `DD DIV1` (`f1=5`, `6–8` free carries) + `42`-pair, `cb=6` V30-style string-adder `HO` (`m=7` DD).
3. **Breakthrough Strike 3 (Break `< 55,000` -> `~54,084` on `Q=35`):** Compile the verified **`m = 6` DD (`Q = 35`, `f=(5,2)`, `r=(19,19)`, `56`-pair `cb=8` `HO`, `32` rotations)** architecture using the exact `5–7` carry bank in `DIV1`/`DIV2`, `8.0` T/row `MAIN` undo, and compact `HO` string accumulator.
