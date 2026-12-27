# Google Quantum AI — Verifiable Quantum Circuit Compilation (VQCC) Technical Specification

> **Compiled by:** Agent D3 (Antigravity / Gemini Neon)  
> **Competition:** Kaggle — *Google Quantum AI: Verifiable Quantum Circuit Compilation* ($150,000 prize pool, deadline Jan 20, 2027)  
> **Primary Sources:**  
> 1. T. Khattar, N. C. Rubin, C. Gidney, M. Broughton, G. H. Low, and R. Babbush, *"Leveraging verifiable structure in quantum circuits to find more efficient compilations with agentic AI"*, **arXiv:2610.23832v2** (Oct 2026).  
> 2. Google Quantum AI `kickmix` v2 Format Specifications (inside `quantumlib/Qualtran`): `kickmix_format.md` (`.kmx`), `kickmix_instructions.md`, and `kickmix_binary_format.md` (`.kmb`).  
> 3. G. Longoni, *"Agentic AI Optimization of a Verifiable $1/\sqrt{x}$ Quantum Circuit"*, **arXiv:2612.20052v1** (Dec 2026).  
> 4. Supporting references cited in arXiv:2610.23832v2: Kliuchnikov et al. (*Quantum* 7, 1208, 2023), Rubin et al. (*PNAS* 121, e2317772121, 2024), Jordan et al. (DQI, 2025), Khattar et al. (Optimized DQI, 2025), Low et al. (DF-THC SOSSA).
>
> Parameters that are only visible inside the private Kaggle competition data archive are explicitly tagged **`[VERIFY AGAINST KAGGLE ZIP]`**.

---

## 1. Overall Competition Scoring Formula

Submissions are evaluated across three independent quantum compilation benchmarks: **`invsqrt`** (Fusion / Coulomb $1/\sqrt{x}$), **`dqi`** (Combinatorial Optimization / Reed-Solomon Decoder), and **`dfthcsos`** (Quantum Chemistry / FeMoCo DF-THC Block Encoding).

The overall leaderboard score is the **geometric mean of speedup ratios** over the official reference implementations (higher is better; reference baseline $= 1.000$):

$$\text{Score} = \left( \frac{S_{\text{ref,invsqrt}}}{S_{\text{sub,invsqrt}}} \times \frac{S_{\text{ref,dqi}}}{S_{\text{sub,dqi}}} \times \frac{S_{\text{ref,dfthcsos}}}{S_{\text{sub,dfthcsos}}} \right)^{1/3}$$

- Any benchmark submission failing verification receives $S_{\text{sub}} = +\infty$ (disqualified / ratio $0$).
- Exact Kaggle leaderboard `Reference Cost` constants for `dqi` and `dfthcsos`, exact rounding, and missing-benchmark fallback handling: **`[VERIFY AGAINST KAGGLE ZIP]`** (see §3–§5 for exact reference values derived from `arXiv:2610.23832v2`).

---

## 2. `kickmix` v2 Architecture, Gate Set, File Formats & Cost Model

### 2.1 Verifiable Circuit Model & Fiat–Shamir Fuzz Testing

A **kickmix circuit** is built exclusively from:
1. Reversible classical logic gates (computational-basis permutations),
2. Diagonal phase gates, and
3. Measurement-based uncomputation (`HMR` + classically controlled diagonal phase fixups).

Every instruction maps a computational basis state $|x\rangle$ to a single computational basis state $|y\rangle$ times a scalar phase (never creating superpositions over distinct computational basis states). Thus classical simulation runs in linear time in gate count ($6.0 \times 10^{10}$ instructions/s on 1 CPU core via 64–512-way SIMD bit-packing in C++20 `kickmix`).

**Coherent State Fidelity Guarantee (`arXiv:2610.23832v2` §2.3, Eq. 3):**  
If a kickmix circuit fails on a random computational basis input $x \sim |\alpha_x|^2$ with probability $\varepsilon$ (averaged over uniform `HMR`/`R` outcomes), then on the coherent superposition $|\psi\rangle = \sum_x \alpha_x |x\rangle$ the output state is within **trace distance** $\le 2\sqrt{\varepsilon}$ (and purified fidelity $\ge (1 - 2\varepsilon)^2$) of the ideal unitary $U|\psi\rangle$.

**Non-Interactive Fiat–Shamir Verification:**  
The verifier hashes the raw bytes of the canonical `.kmb` submission with **SHA-256**, combines that digest with a private competition salt (preventing seed grinding), and uses the resulting seed to generate deterministic challenge inputs and measurement outcomes.

**One-Sided Clopper–Pearson UCB (`arXiv:2610.23832v2` Eq. 4):**  
With $k$ failed shots out of $N$, the upper confidence bound $\varepsilon^+$ at confidence level $1 - \delta = 1 - 2^{-128}$ solves:
$$\sum_{j=0}^{k} \binom{N}{j} (\varepsilon^+)^j (1 - \varepsilon^+)^{N-j} = 2^{-128}$$
For $k = 0$, $\varepsilon^+ = 1 - 2^{-128/N} \approx \frac{128 \ln 2}{N} \approx \frac{88.72}{N}$.

### 2.2 Complete `kickmix` v2 Instruction Set (21 Instructions)

Source: `kickmix_format.md` & `kickmix_instructions.md` (Version 2, released for Kaggle VQCC).

| Category | Instruction | Arguments | Semantics | Cost Weight (VQCC) |
|---|---|---|---|---|
| **Reversible Classical** | `X` | `q [if b]` | Bit flip: $|0\rangle \leftrightarrow |1\rangle$ | **0** (Clifford) |
| | `CX` | `q0 q1 [if b]` | CNOT: $q_1 \leftarrow q_1 \oplus q_0$ | **0** (Clifford) |
| | `SWAP` | `q0 q1 [if b]` | Swap $q_0 \leftrightarrow q_1$ | **0** (Clifford) |
| | `CCX` | `q0 q1 q2 [if b]` | Toffoli: $q_2 \leftarrow q_2 \oplus (q_0 \land q_1)$ | **1 Toffoli** |
| | `CSWAP` | `q0 q1 q2 [if b]` | Fredkin: swap $q_1, q_2$ if $q_0 = 1$ | **1 Toffoli** |
| **Diagonal Phase** | `Z` | `q [if b]` | Phase $(-1)^q$ ($1/2$ turn) | **0** (Clifford) |
| | `CZ` | `q0 q1 [if b]` | Phase $(-1)^{q_0 q_1}$ | **0** (Clifford) |
| | `NEG` | `[if b]` | Global phase $-1$ (cancels benign `HMR` kickback) | **0** (Free) |
| | `CCZ` | `q0 q1 q2 [if b]` | Phase $(-1)^{q_0 q_1 q_2}$ | **1 Toffoli** |
| | `Z_POW` | `q <t> [if b]` | Phase $|1\rangle$ by $\exp(i\pi t)$ ($t/2$ turns) | See §2.3 below |
| **Measurement / Reset** | `HMR` | `q b_out [if b]` | $X$-basis demolition measure $q \to b_{\text{out}}$ + reset $q \to |0\rangle$; adds phase kickback $(-1)^{b_{\text{out}} \cdot q}$ | **0** (Clifford + meas.) |
| | `R` | `q [if b]` | Reset $q \to |0\rangle$. **Anti-cheat trap:** if $q = 1$, simulator applies a random sign flip $(-1)^r$ ($r \sim U\{0,1\}$), failing verification with prob. $1/2$! | **0** (Assertion/reset) |
| **Classical Bits** | `BIT_INVERT` | `b [if c]` | $b \leftarrow \neg b$ | **0** |
| | `BIT_STORE0` | `b [if c]` | $b \leftarrow 0$ | **0** |
| | `BIT_STORE1` | `b [if c]` | $b \leftarrow 1$ | **0** |
| **Control Flow** | `PUSH_CONDITION` | `if b` | Push current value of `b` onto condition stack (ignores stack) | **0** |
| | `POP_CONDITION` | *(none)* | Pop condition stack (ignores stack) | **0** |
| **Metadata** | `REGISTER` | `r ["name"]` | Declare / name register (ignores stack) | **0** |
| | `APPEND_TO_REGISTER` | `(q\|b) r` | Append qubit/bit to register, LSB first (ignores stack) | **0** |
| | `INFO_TAG` | `"text"` | Debug/flamegraph marker (`@enter:...`, `@exit:...`; ignores stack) | **0** |
| | `DEBUG_PRINT` | `[q\|b\|r]` | Optional simulator debug output | **0** |

> **Subtle Convention Warning (`Z_POW` exponent vs. turns):**  
> In `.kmx` (`kickmix_instructions.md`), `Z_POW q t` raises $Z$ to the power $t$, applying $\exp(i \pi t)$ to $|1\rangle$ (so $t = 1.0 \equiv Z$, $t = 0.5 \equiv S$, $t = 0.25 \equiv T$). In `arXiv:2610.23832v2`, phases are also written in **turns** $\theta \in [0, 1)$, applying $\exp(2\pi i \theta)$, so $t = 2\theta \pmod 2$.

### 2.3 Exact Non-Clifford Cost Weights (`Toffoli`, `AND`, `T`, `Z_POW`, `PhaseGradient`)

1. **Toffoli-class gates (`1.0 Toffoli` each):**
   - `CCX` $= 1$ Toffoli, `CCZ` $= 1$ Toffoli, `CSWAP` $= 1$ Toffoli.
   - Confirmed directly in `arXiv:2610.23832v2` Appendix B.2 (*"controlled-SWAP (`CSWAP`) gates, each costing 1 Toffoli in `kickmix`"*) and `arXiv:2612.20052v1` Tables 1 & 6 ($n_p=6$ ref: $6{,}029\ \text{CCX} + 444\ \text{CSWAP} = 6{,}473$ Toffolis exact; $n_p=6$ tabu: $5{,}451\ \text{CCX} + 420\ \text{CSWAP} = 5{,}871$ Toffolis exact).
2. **Temporary `AND` vs. Measurement-Based Uncompute (`AND_DAG` / `del_and`):**
   - In Qualtran/`kickmix`, `init_and(c1, c2, t)` compiles to `R t; CCX c1 c2 t` $\implies$ **1 Toffoli**.
   - `del_and(c1, c2, t)` compiles to `HMR t b; CZ c1 c2 if b` $\implies$ **0 Toffolis** (saves the uncomputation Toffoli completely!).
3. **$T$-gates and Arbitrary `Z_POW` Rotations (`arXiv:2610.23832v2` §3.1.3):**
   - **Clifford angles** ($t \in \{0, 0.5, 1.0, 1.5\} \pmod 2$, i.e. multiples of $1/4$ turn): **0 $T$-gates** (free).
   - **$T$-angles** ($t \in \{0.25, 0.75, 1.25, 1.75\} \pmod 2$, i.e. odd multiples of $1/8$ turn): **1 $T$-gate** ($= 0.25$ Toffoli-equivalent).
   - **Finer non-Clifford `Z_POW` rotations** ($n_{\text{rot}}$ rotations, allowed in `invsqrt`, **forbidden in `dfthcsos`**): priced analytically via Kliuchnikov et al. (*Quantum* 7, 1208, 2023) mixed fallback synthesis at:
     $$T_{\text{per\_rot}}(\epsilon) = 0.56 \log_2\!\left(\frac{1}{\epsilon}\right) + 5.3 \quad T\text{-gates}$$
     where the per-rotation synthesis budget splits the worst-case remaining phase headroom evenly across all $n_{\text{rot}}$ finer rotations:
     $$\epsilon = \frac{\pi \cdot \min_{x \in [1, \max x]} \bigl(\text{tol}(x) - |\text{error}(x)|\bigr)}{n_{\text{rot}}}$$
     *(Cross-check on $n_p = 10$ reference: $Q=260$, $\text{Toffolis}=7{,}735$, $T_{\text{direct}}=1$, $n_{\text{rot}}=37$, $S = 2{,}076{,}774 \implies C = 7{,}987.59$, leaving $252.34$ Toffoli-equiv $= 1{,}009.37$ $T$-gates across 37 rotations $= 27.28$ $T$/rot $\implies \epsilon \approx 1.53 \times 10^{-12}$, matching $\pi \cdot (\text{tol}(x_{\max}) - |\text{err}|)/37$!)*
   - **Toffoli-equivalent conversion:** $C = N_{\text{Toffoli}} + \frac{N_T}{4}$ (mean per shot; dynamically skipped conditionally-controlled gates: **`[VERIFY AGAINST KAGGLE ZIP]`** for exact per-shot vs. static counting in `verify_submission_*.py`).
4. **Why `PhaseGradient` is NOT a primitive in `kickmix`:**
   - Initializing a phase-gradient resource state $|\phi_{\text{PG}}\rangle = 2^{-b/2}\sum_k e^{-2\pi i k/2^b}|k\rangle$ requires creating superpositions (`H` gates without demolition measurement), which lies outside the computational-basis `kickmix` gate set. Consequently, `invsqrt` uses direct bit-wise `Z_POW` phase kickback priced analytically via mixed fallback synthesis.

### 2.4 `.kmx` (Text) and `.kmb` (Binary v2) File Formats

- **`.kmx` (UTF-8 Text):** Line-oriented assembly (`<NAME> <TARGETS> [if b<ID>] ["quoted"]`), `#` comments. Exponents in `Z_POW` are exact decimals without scientific notation (must be parsed within $2^{-128}$ turns). Escape sequences in quoted strings: `\B` (`\`), `\Q` (`"`), `\P` (`#`), `\n`, `\r`.
- **`.kmb` (Binary v2, Little-Endian Struct-of-Arrays):**
  - **Magic (16 bytes):** `d7 50 c7 d5 c3 29 d3 26 e3 cc 9f 68 34 f2 b8 bf`, followed by `uint32 version = 2`, `num_qubits`, `num_bits`, `num_registers`, and `uint64` counts (`num_ops`, `num_ops_with_3/2/1_target_qubits`, `num_ops_with_1_target_bit`, `num_ops_with_1_condition_bit`, `num_ops_with_angle`, `num_info_tags`, `num_info_tag_chars`).
  - **Strict Packet Order (12 packet types `0..11`):** `num_registers` packets of `KMB_REGISTER_TARGETS` (0; qubit IDs set high bit `0x80000000`, bit IDs clear it), then exactly one packet each of `KMB_OPERATION_TYPES` (1), 3q targets `q0,q1,q2` (2–4), 2q targets `q0,q1` (5–6), 1q target `q0` (7), 1b target (8), 1b condition (9), `KMB_ANGLE_DATA_FOR_ROTATION_GATES` (10; 128-bit `FixedPrecisionAngle128`), and `KMB_INFO_TAG_DATA` (11).
  - **Mandatory Structural Validation:** `num_qubits == max_qubit_id + 1 <= 500,000,000`; `num_bits == max_bit_id + 1 <= 500,000,000`; all multi-qubit gate targets MUST be pairwise disjoint; `info_tag_end_offsets` monotonically non-decreasing.
  - *Doc Quirk Note:* `kickmix_binary_format.md` comments `FixedPrecisionAngle128` as `(words[0]/2**128 + words[1]/2**64) half turns` while `kickmix_instructions.md` specifies `Z_POW` modulo 2 half-turns (= 1 full turn); **`[VERIFY AGAINST KAGGLE ZIP]`** exact scaling in `kickmix.so` when writing raw `.kmb` directly.

---

## 3. Benchmark I: `invsqrt` (Fusion Energy — Coulomb $1/\sqrt{x}$ Phasing)

### 3.1 Exact Problem Specification (`ProblemSpecInvSqrt.for_n_p(10)`)

Source: `arXiv:2610.23832v2` §3.1 & Appendix B; `arXiv:2612.20052v1` §2–5.

- **Target Unitary:**
  $$|x\rangle |0\rangle_{\text{scratch}} \longmapsto \exp\!\left(\frac{2\pi i \beta}{\sqrt{x}}\right) |x\rangle |0\rangle_{\text{scratch}}$$
- **Parameters:**
  - Competition scale: `ProblemSpecInvSqrt.for_n_p(10)` $\implies n_p = 10$ ($\eta = 218$ electrons), $\beta = 1$.
    - Input width: $2 n_p + 2 = \mathbf{22\text{ qubits}}$ (unsigned little-endian integer).
    - Input domain: $x \in \bigl[1,\ 3(2^{10} - 2)^2\bigr] = \mathbf{[1,\ 3{,}133{,}452]}$ ($x = 0$ excluded by antisymmetrization).
  - Reduced proxy scale: `ProblemSpecInvSqrt.for_n_p(6)` $\implies n_p = 6$, $\beta = 1$, width $= 14$ qubits, domain $x \in [1, 11{,}532]$. *(Warning from Longoni `arXiv:2612.20052v1`: $n_p = 6$ precision optima do NOT safely transfer to $n_p = 10$!)*
- **Register Contract:**
  - Circuit MUST declare **exactly one** named quantum register `"x"` of $22$ distinct qubits.
  - All remaining qubits are unnamed scratch that MUST start in $|0\rangle$ and return cleanly to $|0\rangle$.
  - Register `"x"` MUST be restored identically to $|x\rangle$.

### 3.2 Exact Verification Protocol & Accuracy Tolerance

- **Exhaustive Fuzz Verification:** Every single $x \in [1, 3{,}133{,}452]$ is simulated for **`shots_per_x = 64`** shots ($200{,}540{,}928$ total shots), PRNG seeded by SHA-256 of canonical `.kmb` + private salt.
- **Zero-Failure Requirement:** **$k = 0$ failures** across all $200{,}540{,}928$ shots.
- **Ground-Truth Phase Arithmetic:** Checked in 64-bit fixed-point turns (`uint64` units of $2^{-64}$ turns, mod 1) via exact integer square root:
  $$\left\lfloor \frac{2^{65}\beta}{\sqrt{x}} \right\rfloor = \operatorname{isqrt}\!\left(\left\lfloor \frac{2^{130}\beta^2}{x} \right\rfloor\right)$$
  *(Exact rounding tie-break from 65 bits to `uint64` and whether any global phase offset is allowed — expected NO — **`[VERIFY AGAINST KAGGLE ZIP]`**.)*
- **Tolerance Threshold (24-bit relative accuracy):**
  $$\text{tol}(x) = \frac{2^{-24} \beta}{\sqrt{x}} \text{ turns} \qquad \Longleftrightarrow \qquad \left|\theta_{\text{circ}}(x) - \frac{\beta}{\sqrt{x}}\right|_{\bmod 1} \le \frac{2^{-24}\beta}{\sqrt{x}}$$
  *(Note: at $x = 1$, $\text{tol}(1) = 2^{-24} \approx 5.96 \times 10^{-8}$ turns; at $x_{\max} = 3{,}133{,}452$, $\text{tol}(x_{\max}) \approx 3.37 \times 10^{-11}$ turns!)*

### 3.3 Cost Formula, Reference Architecture & Published Baselines

- **Score Formula:**
  $$S_{\text{invsqrt}} = Q \times C, \qquad C = N_{\text{Toffoli}} + \frac{N_{T,\text{direct}} + n_{\text{rot}}\bigl(0.56 \log_2(1/\epsilon) + 5.3\bigr)}{4}$$
  with $\epsilon = \pi \min_{x \in [1, \max x]}(\text{tol}(x) - |\text{error}(x)|) / n_{\text{rot}}$.
- **Reference Pipeline (`arXiv:2610.23832v2` Appendix B):**
  1. *Normalize:* Shift leading zero pairs $s$ into unary register $|f\rangle$ ($n_p$ qubits) via truncated-loop even/odd lane cyclic `CSWAP` rotations $\implies x_{\text{norm}} = x \cdot 2^{2s} \in [1, 4)$. Forward cost: $n_p(n_p+2) = 120$ Toffolis at $n_p=10$; uncompute: $110$ `CSWAP`s.
  2. *Piecewise Cubic QROM + Horner:* 4 sub-intervals $[1, 1.5), [1.5, 2), [2, 3), [3, 4)$ selected by top 3 bits of $x_{\text{norm}}$ (2 Toffolis QROM decode + 1 AND for $\Delta x_{11} = b_{13}\land b_{11}$). Reference coefficients (rescaled by $2^{-(2k+1)/2}$ on $[2, 4)$):
     - $P_a$ on $[1, 1.5]$: $a_0 = 0.99994132489119882162,\ a_1 = 0.49609891915903542303,\ a_2 = 0.33261112772430493331,\ a_3 = 0.14876762006038398086$
     - $P_b$ on $[1.5, 2]$: $b_0 = 0.81648515205385221995,\ b_1 = 0.27136515484240234115,\ b_2 = 0.12756148214815175348,\ b_3 = 0.044753028579153842218$
     - Reference bit-widths: `delta=14, coef=17, square=28, product=28, result=29` (plus integer bits).
     - In-place Horner: $1{,}071$ Toffolis ($n_p=10$).
  3. *Single Newton–Raphson Step:* $y_0^2$ ($442$ Toffolis), $z = x_{\text{norm}} y_0^2$ ($1{,}043$ Toffolis), $3 - z$ ($28$ Toffolis), $p = y_0(3-z)$ ($867$ Toffolis), unary-controlled denormalize $y_1 = p \ll s$ ($30 n_p = 300$ `CSWAP`s).
  4. *Phase & Reverse Uncompute:* $F = 30 + n_p = 40$ bit-wise `Z_POW` gates ($2^{j-F}$ turns), then exact reverse uncompute.

- **Published Baselines & Benchmarks:**

| Implementation | Scale | $Q$ | Toffolis | Direct $T$ | Non-Clifford `Z_POW` | $C$ (Tof-eq) | Score $S = Q \times C$ | $\Delta$ vs Ref | Max Rel Err / Headroom |
|---|---|---|---|---|---|---|---|---|---|
| **Official Reference** (`arXiv:2610.23832v2`) | $n_p = 10$ | **260** | **7,735** | **1** | **37** | **7,987.59** | **2,076,774** | — | $2.84 \times 10^{-8} = 2^{-25.07}$ (at $x=2{,}588{,}411$) |
| Longoni Hybrid Champ (`arXiv:2612.20052v1`) | $n_p = 10$ | 256 | 7,327 | — | — | ~7,577.46 | 1,939,830 | $-6.6\%$ | `err/tol = 0.734` |
| Longoni Tabu Champ (`arXiv:2612.20052v1`) | $n_p = 10$ | 251 | 6,989 | — | — | ~7,247.51 | 1,819,124 | $-12.4\%$ | `err/tol = 0.952` |
| **Official Reference** (`arXiv:2610.23832v2`) | $n_p = 6$ | 244 | 6,473 | — | 36 | 6,677.52 | 1,629,315 | — | — |
| Longoni Tabu Champ (`arXiv:2612.20052v1`) | $n_p = 6$ | 231 | 5,871 | — | 34 | 6,071.11 | 1,402,426 | $-14.0\%$ | `err/tol = 0.851` |
| Google Internal Commitment | $n_p = 10$ | — | — | — | — | — | *Withheld* | — | SHA-256: `4b98f38a52a01fc125da7fc2847f9698abe192519dccf894fd758eccc8f37cea` |

> **Key Architectural Insight for D1 & D2:** Longoni only tuned 5 bit-widths & 8 cubic coefficients (keeping Google's fixed pipeline), achieving $-12.4\%$. Far larger wins ($2\times$–$5\times$!) are available via structural re-compilation:
> - **Degree-2 (quadratic) or piecewise-linear / minimax QROM table lookup** (e.g., 64–256-entry QROM table of $y_0$ or linear $(c_0, c_1)$ coefficients eliminates ALL 3 cubic Horner multipliers $\approx 2{,}142$ Toffolis forward+reverse, plus shrinks $Q$ by releasing 3 of the 4 coefficient registers!).
> - **Karatsuba / schoolbook asymmetric truncation** & **fused NR-to-phase** (phase directly from intermediate partial products without materializing full 40-qubit $y_1$ register, avoiding the 300+300 `CSWAP` denormalizer and 40 qubits!).
> - **Signed-digit / CSD / Booth recoding** on multipliers and **tighter rounding-bias offsets** to shave 1–2 bits off every register while retaining ample $\log_2(1/\epsilon)$ headroom for `Z_POW` synthesis.

---

## 4. Benchmark II: `dqi` (Decoded Quantum Interferometry — Reed–Solomon Decoder)

Source: `arXiv:2610.23832v2` §3.2.

- **Parameters:** Optimal Polynomial Intersection (OPI) over $\mathbb{F}_{2^{12}}$:
  $$(m, n, b, r) = (4095,\ 70,\ 12,\ 2016)$$
  - Dual Reed–Solomon code: $[4095, 4025, 71]$ over $\mathbb{F}_{2^{12}} \cong \mathbb{F}_2[\alpha]/(\alpha^{12} + \alpha^6 + \alpha^4 + \alpha + 1)$ (little-endian basis $1, \alpha, \dots, \alpha^{11}$).
  - Max correctable errors: $\ell = n / 2 = \mathbf{35}$.
  - Evaluation points: $\alpha_j = \alpha^j$ ($j = 0, \dots, 4094$); syndromes $s_i = \sum_{j=0}^{4094} e_j \alpha^{(i+1)j}$ ($i = 0, \dots, 69$).
  - Input registers: syndrome $s$ ($70 \times 12 = \mathbf{840\text{ qubits}}$) + classical measurement record $c$ ($4095 \times 12 = \mathbf{49{,}140\text{ classical bits}}$). Exact register names: **`[VERIFY AGAINST KAGGLE ZIP]`**.
- **Contract:**
  $$U_c |s\rangle |0\rangle_W = (-1)^{c \cdot \operatorname{bin}(e(s))} |s\rangle |0\rangle_W, \qquad s = B^T e(s),\ \operatorname{wt}(e(s)) \le 35$$
- **Verification Distribution & Statistical Certification:**
  - $N = \mathbf{102{,}400}$ Fiat–Shamir seeded random shots.
  - Symbol weight $w = \operatorname{wt}(e) \in \{0, \dots, 35\}$ drawn with $\Pr[\operatorname{wt}(e)=w] = v_w^2$, where $v$ is the unit principal eigenvector of the $36 \times 36$ symmetric tridiagonal matrix $A$:
    $$A_{w,w} = \frac{w(q - 2r)}{\sqrt{r(q - r)}}, \qquad A_{w-1,w} = A_{w,w-1} = \sqrt{w(m - w + 1)}$$
    (yielding $\mathbb{E}[\operatorname{wt}(e)] \approx 31.05$, $\Pr[\operatorname{wt}(e)=35] \approx 2.8\%$).
  - Conditioned on $w$: uniform $w$ distinct positions in $\{0,\dots,4094\}$, uniform nonzero symbols in $\mathbb{F}_{2^{12}}\setminus\{0\}$, uniform $c \in \{0,1\}^{49140}$.
  - Allows $k \ge 0$ failed shots; computes Clopper–Pearson UCB $\varepsilon^+$ at $1 - 2^{-128}$ confidence. **Cutoff:** $\varepsilon^+ \ge 1/16$ gives $S = +\infty$.
- **Score Formula (`arXiv:2610.23832v2` Eq. 12):**
  $$S_{\text{dqi}} = R(\varepsilon^+) \cdot Q^2 \cdot T, \qquad R(\varepsilon) = \frac{\ln 2}{-\ln\!\left(\tfrac{1}{2} + 2\sqrt{\varepsilon}\right)}$$
  *(Note: $Q$ is squared — a 1% qubit reduction equals a 2% Toffoli reduction! At $k=0, N=102{,}400$: $\varepsilon^+ \approx 8.66 \times 10^{-4}$, floor $R(\varepsilon^+) \approx 1.19$. Exact treatment of $T$-gates / `Z_POW` if present in `dqi`: **`[VERIFY AGAINST KAGGLE ZIP]`**.)*
- **Published Baseline (`arXiv:2610.23832v2` §3.2.2):**
  - Synchronized Proos–Zalka EEA (222 steps, 63-Toffoli Karatsuba $\mathbb{F}_{2^{12}}$ mult, 315-Toffoli Itoh–Tsujii inversion) + Chien/Forney search:
    - $Q = \mathbf{1{,}893\text{ qubits}}$, $T = \mathbf{5{,}725{,}461\text{ Toffolis}}$.
    - Single-run $Q^2 T = 2.0517 \times 10^{13}$; with $R(\varepsilon^+) \approx 1.19 \implies S_{\text{ref,dqi}} \approx 2.44 \times 10^{13}$ (**`[VERIFY AGAINST KAGGLE ZIP]`** for exact Kaggle reference constant).
  - Google Internal Commitment SHA-256: `0701f553a9ac4e8af100f66acfccf2fc82cf5a44c2e5aa765b1d4ace01cbaadb`.

---

## 5. Benchmark III: `dfthcsos` (Quantum Chemistry — FeMoCo DF-THC SOSSA Block Encoding)

Source: `arXiv:2610.23832v2` §3.3, `GH_notes/*.tex`, and Appendix A.

- **System:** FeMoCo electronic-structure active space: $N = \mathbf{76}$ spatial orbitals, $\eta = \mathbf{113}$ electrons, fixed core-inclusive variational upper bound $E_{\text{upper}} = \mathbf{-22140.27335\text{ Ha}}$, fixed symmetry shift $(S_0, \beta_{1,0})$ from baseline (submitted shifts are ignored).
- **Optimizable Artifacts:**
  1. DF-THC factorization ranks $(R, B, C)$, real unit vectors $u_b^{(\rho)} \in \mathbb{R}^{76}$, weights $w_b^{(\rho c)}, W^{(\rho c)}$ (encoded via the angles below).
  2. Rooted, child-ordered Givens tree $\mathcal{T}$ on $[76]$ ($N-1 = 75$ oriented edges $e_t = (p_t \to q_t)$ in parent-before-child order).
  3. Angle precision $b_{\text{rot}} = \beta$ bits (fixed-point in $[0, 2)$ representing $\theta/\pi$: 1 integer bit + $\beta-1$ mantissa bits) and batch size $1 \le J \le 75$, $K = \lceil 75 / J \rceil$.
  4. $K$ explicit `kickmix` `.kmb` circuits $\{\textsc{Angles}_k\}_{k=0}^{K-1}$ implementing XOR-differential streaming:
     $$\textsc{Angles}_k : |a\rangle |\bm{z}\rangle \longmapsto |a\rangle |\bm{z} \oplus \Delta \bm{\vartheta}_a^{[k]}\rangle$$
     where $\Delta \bm{\vartheta}_a^{[0]} = \bm{\vartheta}_a^{[0]}$ and $\Delta \bm{\vartheta}_a^{[k]} = \bm{\vartheta}_a^{[k]} \oplus \bm{\vartheta}_a^{[k-1]}$ for $k > 0$.
- **Circuit & Verification Constraints:**
  - Each `Angles_k` must declare named registers `selection` ($\lceil \log_2(N + RB) \rceil$ qubits; addresses $a \in [0, N+RB)$) and `word_0`, ..., `word_{J-1}` ($\beta$ qubits each).
  - **No `Z_POW` instructions allowed** (all phases must be multiples of $\pi$).
  - **Hard per-oracle qubit cap:** Each `Angles_k` circuit MUST use **$\le 128$ qubits total** (all other qubits are workspace returning cleanly to $|0\rangle$).
  - Simulated exhaustively on every valid address $a < N + RB$, **forward and reverse**, with **`64` shots per address**.
- **Frobenius Error Bounds & Anti-Gaming Floors:**
  - One-body residual: $\epsilon_1 = \|\widetilde{h}^{(1)\prime} - h^{(1)\prime}\|_F \le \mathbf{0.020\text{ Ha}}$ ($20\text{ mHa}$).
  - Two-body residual: $\epsilon_2 = \left\|\sum_{\rho,c} X^{(\rho c)} \otimes X^{(\rho c)} - h^{(2)} - \frac{1}{2}(S_0 \otimes I + I \otimes S_0)\right\|_F \le \mathbf{0.020\text{ Ha}}$ ($20\text{ mHa}$).
  - Strict anti-gaming floors (failed checks yield $S = +\infty$, no clamping):
    $$\Lambda > 49.0\text{ Ha}, \qquad E_{\text{gap}} = E_{\text{upper}} - E_{\text{SOS}} > 3.914898\text{ Ha}, \qquad 0 < E_{\text{gap}} < 2\Lambda$$
- **Score Formula (`arXiv:2610.23832v2` §3.3.2 & Eq. 19):**
  $$\mathcal{S}_{\text{dfthcsos}} = \lambda_{\text{eff}} \times T_{\text{tot}} \times Q_{\text{tot}}, \qquad \lambda_{\text{eff}} = \sqrt{E_{\text{gap}}(2\Lambda - E_{\text{gap}})}$$
  - $T_{\text{tot}} = 2 \sum_{k=0}^{K-1} C_{\text{ang},k}(J) + \nu_{\text{out}} C_{\text{out}} + \nu_{\text{in}} C_{\text{in}} + C_{\text{fixed}}(\mathcal{T}, N, J, b_{\text{rot}})$, where each $b_t$-bit controlled Givens adder costs $2b_t - 1$ Toffolis and `Outer`/`Inner` use black-box heuristic functions from Table 3 of Low et al. (`pb2g-j9cw`).
  - $Q_{\text{tot}} = Q_{\text{persistent}} + \max\bigl(W_{\text{out}},\ W_{\text{in}},\ \max_k W_{\text{ang},k}\bigr)$ (total modeled qubits; not capped at 128).
  - Exact heuristic cost formulas for `Outer`/`Inner`, multipliers $\nu_{\text{out}}, \nu_{\text{in}}$, and baseline score $S_{\text{ref,dfthcsos}}$: **`[VERIFY AGAINST KAGGLE ZIP]`**.
  - Google Internal Commitment SHA-256: `9b8d070f41dd3b6e10a69dbbae9b047847646d1540de30c7b75799f15692f644`.

---

## 6. Consolidated `[VERIFY AGAINST KAGGLE ZIP]` Checklist

Every item below cannot be confirmed solely from public papers and MUST be verified immediately once the private Kaggle competition data zip is inspected:

| Item | Component | What to Verify in Kaggle Zip |
|---|---|---|
| 1 | Leaderboard Scoring | Exact hard-coded `Reference Cost` constants ($S_{\text{ref,invsqrt}}$, $S_{\text{ref,dqi}}$, $S_{\text{ref,dfthcsos}}$) and handling of partial submissions. |
| 2 | `verify_submission_invsqrt.py` | Exact 65-bit $\to$ 64-bit rounding tie-break for $\lfloor 2^{65}\beta/\sqrt{x}\rfloor$, whether any global phase offset is permitted (assume NO), and exact dynamic-vs-static per-shot cost averaging for conditionally-controlled gates. |
| 3 | `kickmix.so` / `.kmb` | Exact scaling of `FixedPrecisionAngle128` (`words[0]/2**128 + words[1]/2**64` in half-turns vs. full turns) and exact canonical `.kmb` serialization rules for SHA-256 hashing. |
| 4 | `verify_submission_dqi.py` | Exact register names for syndrome $s$ and measurement record $c$, exact `T`/`Z_POW` pricing (if permitted in `dqi`), and exact reference baseline score constant. |
| 5 | `verify_submission_dfthcsos.py` | Exact heuristic functions $C_{\text{out}}, C_{\text{in}}, W_{\text{out}}, W_{\text{in}}, Q_{\text{persistent}}$, multipliers $\nu_{\text{out}}, \nu_{\text{in}}$, FeMoCo raw integral files (`h1, h2, S0, beta1_0`), and exact reference baseline score constant. |
| 6 | Submission Packaging | Exact zip/CSV submission directory layout and file naming conventions expected by Kaggle's evaluation notebook. |
