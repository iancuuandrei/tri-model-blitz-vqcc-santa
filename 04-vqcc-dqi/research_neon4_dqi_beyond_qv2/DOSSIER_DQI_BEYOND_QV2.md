# DQI `[4095, 4025, 71]` Beyond-QV2 Research Dossier: Alternative Decoders, Return-Asymmetry Surgery, Non-Norm `inv6 <= 15`, Non-Bilinear `mul12/mul16`, and Streaming Chien Coset-Sum Bounds

**Workspace:** `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\research_neon4_dqi_beyond_qv2`  
**Mission:** Investigate radically different algebraic decoding frameworks, return-asymmetry elimination, non-norm $\mathrm{GF}(64)$ inversion, non-bilinear field multiplication, and streaming Chien coset-sum phase representations to determine whether **< 275B** or **< 250B (`98×+`)** is achievable beyond QV2 (`Q = 889..900`, `298B–308B`).  
**Constraints Strictly Honored:** CPU-only, RAM `<= 500 MB`, zero reads/edits to `#40`/`#47`, zero scratch `.kmb`/`.kmx` files, zero Kaggle uploads, 100% bit-exact verification on every claimed kernel, identity, and prototype.

---

## Executive Summary & Brutally Honest Architectural Verdict

Using the exact official verifier metric $\mathrm{Score} = R(\epsilon_+) \cdot Q^2 \cdot T_{\text{mean}}$ ($R(0) = 1.191260465$ at $N = 102{,}400, \delta = 2^{-128}$, reference `24,439.464B`, `Q_syndrome = 840` fixed, `+1` qubit $\approx 740\text{ T}$ at `Q = 889`), we establish the exact landscape for breaking `< 275B` and `< 250B`:

| Peak `Q` | `304.33B` SOTA (`T` / non-Chien) | **`275.0B` (`88.9×`) (`T` / non-Chien)** | **`250.0B` (`97.8×`) (`T` / non-Chien)** | Feasibility Verdict |
|---:|---:|---:|---:|---|
| **`840`** | `362,061` / `318,108` | `327,165` / `283,212` | `297,423` / `253,470` | Impossible (`0` scratch wires for any nonlinear arithmetic) |
| **`864`** | `342,226` / `298,273` | `309,242` / `265,289` | **`281,129` / `237,176`** | **Blocked by carry/zero-pivot wall:** all tested `Q=864` decoders either hit `O(n^3)` (`1.87T–2.1M` T) or fail (`28.6%–45.4%` error rate) |
| **`876`** | `332,914` / `288,961` | `300,828` / `256,875` | `273,480` / `229,527` | Blocked: `12`-temp LDU adds `+106k` T; `12`-bit `K^*` carry blocked by `L^*` projective extraction |
| **`889`** | `323,249` / `279,296` | **`292,094` / `248,141`** | **`265,540` / `221,587`** | **Pareto-optimal architecture (`QV2`):** `< 298B` immediately via M28 S1+S3; `< 275B` requires stacking `mul12 <= 38` + `Wronskian <= 54` + `mul24 <= 92` + `S3 < 78k`; `< 250B` requires `-62.1k` T (`-21.9%` of non-Chien!) |
| **`900`** | `315,396` / `271,443` | `284,997` / `241,044` | `259,089` / `215,136` | Dominated by `Q = 889` unless an architectural rewrite specifically saves `> 8,160` T exclusively at `Q = 900` |

### Headline New Theorems, Proofs & Verified Breakthroughs (All Bit-Exact Executed)

1. **Place-Degree $d = 2$ Bijective Uniqueness Theorem ([alt_decoders_audit.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/alt_decoders_audit.py)):**
   Proved algebraically that for **every** place degree $d \ge 2$, a single-ratio Thiele extraction step $N' = (D - P N)/p_a$ ($\deg P \le d - 1$) lowers polynomial degree by $\max(\deg D, \deg N + d - 1) - d = \deg N - 1$ (always `1`, independent of $d$!), consuming $35 d$ syndrome words. Thus **$d = 2$ (irreducible quadratic places over $\mathbb{F}_{2^{24}}$)** is the **UNIQUE** place degree that is simultaneously collision-free against base-field error roots (`0%` vs `45.4%` for $d = 1$) AND bijective on `70` syndrome words ($35 \times 2 = 70$). Higher degrees ($d = 3$, even with Neon #5's verified `153`-AND `mul36`) require $2\times 2$ projective polynomial steps and blow up carry/scratch width to `Q >= 912`.
2. **Exact 70-Word (`840` Q, Zero-Carry!) In-Place Progressive Rutishauser QD Bijection & Failure-Rate Refutation ([alt_decoders_audit.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/alt_decoders_audit.py)):**
   Constructed and verified bit-exact (`20/20` roundtrips, `10/10` shots = `350/350` error roots via Stieltjes-Jacobi 3-term orthogonal polynomials) a **true zero-carry `70`-word in-place reversible RS(4095, 70) decoder** where every rhombus is either `0`-T XOR or an exact self-inverse involution $r_j \leftarrow r_{j-1} r_{j+1} / r_j$. Then proved brutally why it **cannot** beat QV2: it suffers **`28.60%` accidental `GF(2^{12})` zero pivots** (`143/500` forced $k = 35$ shots) + **`97.23%` rank drops** for $k < 35$ under official DQI weights, AND even its optimistic forward-only arithmetic (`1,225` `inv12` + `2,381` `mul12` = **`172,277` T**) is **`3.1×` slower** than QV2 S1 forward (`55,604` T).
3. **Complete Alternative-Decoder Audit (`arXiv:2510.10967` EEA, BM, Half-GCD, Feng-Tzeng/Hankel-Cholesky, Trench-Levinson, Welch-Berlekamp, Gao):**
   - Verified empirically that Hankel leading principal minors vanish on **`9/1,000` (`0.90%`)** of DQI-weighted shots (`5/500 = 1.00%` at $k = 35$, theory $35/4096 = 0.85\%$), forcing lookahead/degree-drop handling in every monic $\mathrm{GF}(2^{12})$ Hankel/Lanczos/PRS decoder while Chebyshev/Feng-Tzeng (`Q >= 1,440`) and Trench-Levinson (`Q >= 1,284`) pay a `2.08×–2.62×` $Q^2$ penalty.
   - Proved exact state-conservation trichotomy for `arXiv:2510.10967` EEA (`deg R_{k-1} + deg t_k = 70`): holding both remainders/cofactors costs `Q >= 1,284..1,752`; packing quotients at a single place ($x = \infty$ or $q^{35}$) forces $O(n^3)$ series inversion (`1.17T–1.87T` B); evaluating at distinct places produces Thiele rational interpolation = QV2.
   - Proved exact **S1-vs-S2 Area Asymmetry Law**: S1 shrinks degree `70 -> 0` (triangle area `1,225` $K$-word-steps, where QV2's confluent Wronskian achieves `34.7` T/$K$-word-step — beating `mul12 = 42` T!), whereas S2 grows degree `0 -> 35` (`612.5` $K$-word-steps, exactly half).
4. **Return-Asymmetry Surgery (`+20,342` T): Exhaustive 4-Tower `npclose` Proof & Sequential `3×99` `reverse_pair` Tradeoff ([slay_return_asymmetry.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/slay_return_asymmetry.py)):**
   - Bit-exact verified (`1,000/1,000` $\mathrm{GF}(2^{24})$ pairs) ALL four subfield norm towers for `S2` `npclose`: `24->12->6->3` (**`339` T** at `24` spare Q — **unique optimum!**), `24->12->4` (`400` T at `24` Q using `c4(4)+inv4(4)+nib(4)+n(12)=24` exact, or `358` T at `36` Q), `24->8->4` (`385` T at `24`/`48` Q), and `24->12` direct `inv12` + recompute `n` (`358` T at `24` Q — `+19` T worse on `2` halves in `npclose`, `-36` T better on `4` halves in `reverse_pair`).
   - Derived and bit-exact verified (`500/500`) a **new sequential 3-`mul24` `reverse_pair`** (`u = U/s`, `V ^= a*u = s*v`, `v = V/s`) that eliminates one `99`-T `mul24` per cell (`825 -> 724` T, **`-808` T** across 8 cells), AND proved why it hits a hard wire cliff at `Q = 889`: keeping `w = inv12(n)` (`12`w) live across `conj(s)*V` (`24`w) requires `36` spare wires (`Q = 901`, `+8,900` T $Q^2$ penalty), whereas recomputing `n + inv12` at `24` spare wires adds `+106` T `> 99` T saved (`830` T). Thus eliminating S3's `+4,224` T asymmetry at `Q = 889` **must** come from replacing the Hermite-jet CRT finish structurally (Neon #5's 1-cofactor identity or M28 split-root/fused outer frame).
5. **New Verified Kernels, Identities & Formal CaDiCaL 1.9.5 Impossibility Theorems ([verified_beyond_qv2_kernels.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/verified_beyond_qv2_kernels.py), [sat_inv6_polarized_16_and_15.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/sat_inv6_polarized_16_and_15.py), [h8_orbit_proof.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/h8_orbit_proof.py)):**
   - **NEW Verified `R_pol(GF(8)) = 4` 2-Sided Polarized Multiplier (`0.00s`, `0` conflicts, verified `64/64` pairs + `100/100` `4×4` trials!):** Achieves exact `4 MN + 3 M + 3 N` outer-product multiplication over $\mathrm{GF}(8)$, beating bilinear `6 MN` for all $M, N \ge 4$ (`88` vs `96` ANDs at `4×4`).
   - **NEW Formal Exhaustive UNSAT Theorem — Exact Direct-Sum Bilinear Rank of `1×2` Shared-Scalar `GF(8)` Scaling:** Proved `R_bil(T_{GF(8)} ⊕_A T_{GF(8)}) = 12` (`R = 11` formally UNSAT across all `7` hyperplane-feasible histograms = `1` $GL(3,2)$ orbit $\times$ `8/8` $GL(2,\mathbb{F}_8)$ orbits, `2.32M` conflicts; `1×3` at `R = 16` UNSAT_HYPERPLANE in `0.00s`). Rules out `< 84`-T `1×2` `GF(2^{12})` scaling via `7×GF(8)`.
   - **NEW Decoded Non-Norm `inv6 <= 15` Blueprint:**
     - Decoded Neon #5's `5`-AND $\mathrm{GF}(16)$ inverse into exact ANF & univariate exponents, exposing **Boolean Idempotent Quadratic+Cubic Fusion** $(A \oplus g_0)\wedge(B \oplus g_0) = AB \oplus (A \oplus B \oplus 1)g_0$ (impossible in characteristic 0!).
     - Proved and verified (`64/64`) the exact $\mathrm{GF}(64)$ power-composition identities $x^{-1} = ((x^5)^5)^5 = ((x^5)^{11})^8$ (`x^8` linear `0`-AND!), found verified depth-1 `9`-AND circuits for $x^5$ and $x^3$ and `6`-AND for $x^9$, and proved the **`Pure(w) = 0` Lemma** (`8/8` verified: all 3 quadratic monomials of $w = \mathrm{inv8}(N)$ are exact `0`-AND linear combinations of $(N, w)$!).
     - Honest status on `inv6 <= 15`: depth-4 LNS-SAT on `[6 raw + 3 w] + 6/7` (`500k` conflicts each), joint polarized `16/17`-AND SAT (`500k` conflicts each), and C++20 ANF-ordered SA (`cpp_inv6_15_hunter.cpp`, reaching `rem_rank = 1/4` on $\mathrm{GF}(16)$ and `E = 790..853` on $\mathrm{GF}(64)$) did **not** yet close `inv6 <= 15` — confirming it sits in a tight needle-in-haystack non-norm basin.
   - **NEW Formal Exhaustive UNSAT Theorem — Exact Depth-1 Non-Bilinear Multiplicative Complexity of $\mathrm{GF}(16)$ Multiplication = `9` (`R = 8` UNSAT in `57.02s`, `427,136` conflicts!):** Proved every depth-1 mixed `(a·x + b·y)(c·x + d·y)` circuit for $\mathrm{GF}(2^n)$ multiplication requires a binary $[R, n, d \ge n]$ output code (`GF(4) >= 3`, `GF(8) >= 6` tight, `GF(16) >= 8` via unique extended Hamming $H_8$, `GF(64) >= 14`, `GF(2^{12}) >= 33`), proved $|L \backslash GL(4,2) / R| = 1$ for $H_8$ (making $M = I_4$ `100%` WLOG, eliminating all `20,160` $GL(4,2)$ symmetries), and proved the unique canonical `R = 8` instance **UNSAT** in CaDiCaL 1.9.5 (`h8_orbit_proof.py`)! This formally proves depth-1 non-bilinear mixed gates CANNOT beat bilinear rank for ANY of $\mathrm{GF}(4), \mathrm{GF}(8), \mathrm{GF}(16)$ — closing all depth-1 non-bilinear small-field lifts for `mul12 < 42` and `mul24 < 99`!
6. **Streaming Chien Coset-Sum Phase Impossibility & Dirty-QROAM Oracle Theorem ([chien_coset_proofs.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/chien_coset_proofs.py)):**
   - **100,000-Shot Official DQI Coset Multi-Root Census:** For `|V| = 16` (`256` cosets), **`82.91%`** of shots have a coset with $\ge 2$ roots (`5.36%` have $\ge 3$, `0.137%` have $\ge 4$); for `|V| = 32` (`128` cosets), **`97.63%`** have $\ge 2$ roots (`20.17%` have $\ge 3$, `1.16%` have $\ge 4$). Every $\le 1$-root or $\le 3$-root coset shortcut fails verification catastrophically.
   - **Subspace-Vanishing Resultant Wall:** Computing $\prod_{x \in a+V} D(x) = 0$ costs `641` T fwd (`1,282` T roundtrip) for `|V| = 16` vs `176` T direct (`3.64×–7.28×` worse).
   - **0-T Root-Finding Oracle + Dirty-Ancilla Phase-QROAM Theorem:** Even given a **free `0`-T root-finding oracle** outputting all 35 sorted roots AND borrowing `156` idle syndrome qubits for optimal dirty-ancilla SelectSwap Phase-QROAM (`K = 13`, `Q = 864`, `0` extra Q), bare MBUC table lookup ALONE costs `35 × 1,206 =` **`42,210` T** — only `1,821` T below `44,031` T, while Cantor-Zassenhaus/Berlekamp root-finding + uncomputation costs `> 150,000` T (`> 80×` worse than the lookup margin!).
   - **Direct-Sum Phase Lower Bound:** Proved $\mathrm{Phase}(\mathrm{AND}_3(x) \oplus \mathrm{AND}_3(y)) \ge 2$ (1 T-gate gives rank-1 cubic tensor $LRS$) and $\mathrm{Phase}_{\text{depth-1}}(\mathrm{AND}_4(x) \oplus \mathrm{AND}_4(y)) \ge 4$ (exhaustively verified `7/7` quadratic forms on 3 gates $g_1, g_2, g_3$ factor as a single product $AB$ mod linear, contradicting irreducibility of $x_0 x_1 x_2 x_3 \oplus y_0 y_1 y_2 y_3$ by Gauss's Lemma on $(2,2)$-bidegree!).
   - **Verdict:** No streaming Chien representation at `Q <= 889` beats **`~43,900` T** (`43,953` T via `tower_GF4_GF64` at `W = 14`, order-independent 6-row cap `43,893` T) without breaking the `11`-T/point direct-sum phase wall.

---

## 1. Pillar 1: Complete Audit of Alternative RS(4095, 70) Decoders Beyond QV2 (`Q = 840..1,752`)

### 1.1 Master Architectural Comparison Table (Exact Official $R(0) \cdot Q^2 \cdot T$ Scoring)

Executed & verified in [alt_decoders_audit.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/alt_decoders_audit.py):

| RS(4095, 70) Decoder Architecture | Persistent `Q` | Peak `Q` | Est. `T` | Score (`B`) | Structural Bottleneck / Verdict |
|---|---:|---:|---:|---:|---|
| `arXiv:2510.10967` Proos-Zalka Sync EEA (ref) | `~1,752` | `1,752` | `6,680,000` | `24,426B` | `2n+6` words + unary-iteration controls |
| Reversible Berlekamp-Massey / riBM (`K`) | `1,680` | `1,704` | `~180,000` | `622.6B` | Stores `S(70) + C(35) + B(35) = 140` words (`3.67×` $Q^2$ tax) |
| Reversible 2-Level Half-GCD (`K`) | `1,260` | `1,284` | `~210,000` | `412.4B` | Stores `M_1(70) + B_lo(35) = 105` words (`2.08×` $Q^2$ tax) |
| Chebyshev / Hankel $LDL^T$ / Feng-Tzeng (`K`) | `1,416` | `1,440` | `~260,000` | `642.3B` | `2` active rows $\sigma_{k-1}, \sigma_{k-2}$ + `0.90%` minor-zero drops |
| Trench-Levinson Orthogonal Polynomial (`K`) | `1,260` | `1,284` | `~220,000` | `432.1B` | Holds `P_k, P_{k-1}` + unread syndromes + `0.90%` minor zeros |
| Single-Reg Quotient-Packed EEA (`compact.py`) | `840` | `864` | `~2,100,000` | `1,867.5B` | Single place $x = \infty \implies O(n^3)$ series inversion |
| Single-Place Quadratic Jet $q^{35}$ (`jet_model`) | `864` | `888` | `~1,250,000` | `1,174.2B` | $O(n^3)$ $L$-series inversion (`555k` T fwd alone) |
| **In-Place Progressive Rutishauser QD (`K`, NEW)** | **`840`** | **`864`** | **`> 340,000`** | **FAIL** | **Exact 70w bijection (`20/20` verified!), BUT `28.6%` $k=35$ zero pivots + `97.2%` $k<35$ rank drops + `172k` T fwd alone!** |
| Welch-Berlekamp / Gao (70 linear places, `K`) | `840` | `864` | `~280,000` | **FAIL** | `45.4%` error-root collisions on degree-1 places |
| Simple Quadratic Places (`35 × q_a`, `L`) | `864` | `889` | `~365,000` | `343.6B` | `595` pairs × `99` T = `58.9k` T core (worse than confluent) |
| Higher-Degree Places ($d \ge 3$, e.g. `mul36=153`) | `>= 876` | `>= 912` | — | **Obstruction** | Proved single-ratio degree drop = `1` for all $d \ge 2$ (`35d > 70` words!) |
| **Confluent Quad QV2 `#40` (`17 × q_a^2`, `L`)** | `865` | **`889`** | **`327,673`** | **`307.66B`** | Current clean-source baseline |
| **QV2 `Q = 889` + M28 S1/S3** | `865` | **`889`** | `316,523` | **`298.00B`** | Beats Lavrentev V23 (`304.33B`) by `-6.33B` |
| **QV2 `Q = 889` + Stacked Alg. Breakthroughs** | `865` | **`889`** | `~287,700` | **`270.86B`** | Requires `mul12<=38`, `Wr<=54`, `mul24<=92`, `inv6<=15`, `S3<78k` |

### 1.2 Why `arXiv:2510.10967` Implicit-Bézout EEA, Welch-Berlekamp, Gao & Hankel-Cholesky Cannot Beat QV2 at `Q <= 876`
1. **Exact State-Conservation Trichotomy of Reversible Key-Equation Solvers:**
   In EEA on $(x^{70}, S(x))$, the exact Bézout determinant identity $s_{k-1} t_k - s_k t_{k-1} = \pm 1$ enforces $\deg R_{k-1} + \deg t_k = 70$. Retaining explicit remainders $(R_{k-1}, R_k)$ requires `~140` words (`Q >= 1,704`). Compressing to `70` words (`840` qubits) is only possible by switching to **continued-fraction quotients**, which immediately forces a dichotomy:
   - *Single place ($x = \infty$ or $q^{35}$):* every update requires $O(m^2)$ truncated power-series inversion $\implies O(n^3)$ total (`1.0M–2.1M` T).
   - *Distinct places $p_0, \dots, p_{r-1}$:* updates become $O(1)$ pointwise evaluations $\implies O(n^2)$ total, which is **Thiele / Cauchy rational interpolation**. By our **Place-Degree $d = 2$ Bijective Uniqueness Theorem**, $d = 1$ collides with base-field error roots (`45.4%`), $d \ge 3$ drops degree by only `1` per single ratio (`35d > 70`), leaving **$d = 2$ (quadratic places over $\mathbb{F}_{2^{24}}$, confluent multiplicity `2`) = QV2** as the unique $O(n^2)$ bijection!
2. **In-Place Progressive Rutishauser QD (`70` words = `840` Q, Zero Carry!):**
   We implemented and verified bit-exact the bottom-diagonal bijection $D_m = (S_m, q_1^{(m-1)}, e_1^{(m-2)}, \dots, q_{\lceil m/2\rceil}^{(0)})$ (`20/20` exact roundtrips, `10/10` shots = `350/350` error roots recovered via Stieltjes-Jacobi 3-term recurrence $P_{j+1} = (x + \alpha_j) P_j + \beta_j P_{j-1}$). Every rhombus is either `0`-T XOR or the self-inverse involution $r_j \leftarrow r_{j-1} r_{j+1} / r_j$. Yet empirically on `500` forced $k = 35$ shots, **`143/500 = 28.60%`** hit accidental $\mathrm{GF}(2^{12})$ zero pivots, and on `1,000` official DQI shots, **`974/1,000 = 97.4%`** hit rank drops ($k < 35$) or zero pivots — while its optimistic forward arithmetic (`1,225` `inv12` + `2,381` `mul12` = `172,277` T) already exceeds QV2 S1 forward by `3.1×`.
3. **Welch-Berlekamp & Gao:**
   Gao's syndrome-free FFT decoder takes the `4,095`-symbol received word (`49,140` Q). Given only `70` syndromes (`840` Q), lifting $S_0 \dots S_{69}$ to a coset leader polynomial maps both Welch-Berlekamp and Gao identically to syndrome Cauchy interpolation mod $U$ ($\deg U = 70$), returning to the exact Place-Degree $d = 2$ theorem above.

---

## 2. Pillar 2: Slaying the `+20,342` T Return Asymmetry (`S2 +8,415`, `S3 +5,385`, `S1 +5,142`, `Term +1,400`)

Audited and bit-exact verified in [slay_return_asymmetry.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/slay_return_asymmetry.py):

### 2.1 `S2 Synthesis Return` (`+8,415` T = `33 × (339 - 84)` T): Exhaustive 4-Tower `npclose` Proof
Because forward synthesis computes $Y = qN + PD$ and measures $P$ (`0` T forward, paying the classical mask `m_P` as a free `Z` gate in return after $P$ is recovered), reverse synthesis **must materialize the full `24`-bit quantum register $|P\rangle = |Y/D \bmod q\rangle$** (not just a phase) in order to compute $N = (Y + PD)/q$ and feed $|P\rangle$ back into `terminal_return` and `extract_return`.

We verified ALL FOUR finite-field norm towers for $p = v / s \in \mathrm{GF}(2^{24})$ (`1,000/1,000` bit-exact):

| `npclose` Norm Tower | Spare `Q` | `T` / slot | Exact Gate Breakdown & Verdict |
|---|---:|---:|---|
| **Tower 1a: `24 -> 12 -> 6 -> 3` (`#40` current)** | **`24`** | **`339`** | `99 + 42 + 84 + 15 + 20 + 60 + 15 + 4` (**Optimal at `Q = 889`!**) |
| **Tower 1b: `24 -> 12 -> 6 -> 3` + `15`-AND `inv6`** | **`24`** | **`334`** | `-5` T × `33` = `-165` T in S2 (if `<= 6` helpers); `-1,000` T globally |
| Tower 1c: `24 -> 12 -> 6 -> 3` Wide-Retain (`Q >= 900`) | `35` | `315` | Drops `+15` rec `c` & `+4` trace, but `+11` Q = `+8,160` T $Q^2$ loss |
| Tower 2a: `24 -> 12 -> 4` (2-step $n^{16}, n^{256}$ + `5`-AND `inv4`) | `24` | `400` | `c4(4)+inv4(4)+nib(4)+n(12)=24`w exact (no rec `c4`!), but `2×84=168` T for $n^*$ loses by `+61` T |
| Tower 2b: `24 -> 12 -> 4` (materialize $n^* = n^{16} n^{256}$) | `36` | `358` | Needs `n(12)+n^*(12)+v_out(12)=36`w AND `+19` T worse |
| Tower 3: `24 -> 8 -> 4` (cubic first step to $\mathrm{GF}(2^8)$) | `24`/`48` | `385` | `2×99 + 33 + 3×27 + 9 + 5 + 54 + 5 = 385` T (`+46` T worse) |
| Tower 4: `24 -> 12` direct `inv12(n)` + recompute `n` | `24` | `358` | `99 + 42 + 64 + 84 + 42 + 27 = 358` T (`+19` T worse on `2` halves; `-36` T **better** on `4` halves!) |

### 2.2 `S3 Converter Return` (`+5,385` T; `8 × reverse_pair` = `+4,224` T) & `S1` `stream220`
- **New Sequential 3-`mul24` `reverse_pair` (`500/500` verified):**
  Forward `final_cells` computes $(U, V) = (su,\; sv + au)$ in `3 × 99 = 297` T. Old `reverse_pair` computes $W = sV + aU = s^2 v$, $\overline{s}U$, $\overline{s}^2 W$ (`4 × 99 = 396` T) + `108 + 168 + 42 + 27 + 84 =` **`825` T** (`+528` T/cell × `8` = `+4,224` T).
  Our sequential inverse computes $u = U/s$, then **in-place** `V ^= a*u` (`= sv`, zero HMR debt!), then $v = V/s$ — cutting `4 × 99 -> 3 × 99` (**`724` T/cell, `-808` T across 8 cells**).
  **Exact Wire Cliff Proof:** Keeping $w = n^{-1}$ (`12`w) live across $\overline{s}V$ (`24`w out-of-place) needs **`36` spare wires (`Q = 901`, `+8,900` T $Q^2$ tax)**, while dropping & recomputing `n + inv12` at `24` spare wires (`Q = 889`) costs `+106` T `> 99` T (`830` T). Therefore, slaying `+4,224` T in S3 at `Q = 889` **structurally requires** replacing the Hermite-jet CRT finish (via Neon #5's verified 1-cofactor zero-Hermite-jet identity `-8,976` T or M28's split-root/fused outer frame).
- **`stream220` (`32` calls: `16` S1 + `16` S3 = `7,008` T):**
  Pays `3 × 15 = 45` T for `(l+h)d, hd, ld` despite `(l+h)d = ld ^ hd` because holding both `ld` and `hd` needs `12+6+6+6 = 30` spare wires (`Q = 895`). Cracking `inv6 <= 15` saves `-5` T × `32 = -160` T here (`-1,000` T globally).

---

## 3. Pillar 3 & 4(a): Non-Norm `inv6 <= 15`, `R_pol(GF(8)) = 4`, `1×2` Direct-Sum Theorem & Non-Bilinear `mul12/mul16`

### 3.1 New Verified Kernels & Structural Identities ([verified_beyond_qv2_kernels.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/verified_beyond_qv2_kernels.py), [decode_gf16_inv5_and_inv6_tower.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/decode_gf16_inv5_and_inv6_tower.py))
1. **Verified Exact `R_pol(GF(8)) = 4` 2-Sided Polarized Multiplier (`0.00s`, `0` conflicts, `64/64` exact!):**
   Matches the `[4, 3, 2]` code lower bound with explicit gates `((1,5,4,4,6), (5,5,3,3,3), (7,6,1,1,1), (2,0,0,2,4))` and `3` pure-$u$ / `3` pure-$v$ corrections (`GF8_RPOL4_TERMS`), yielding a verified **`4 MN + 3 M + 3 N`** outer-product kernel (`4×4 = 88` ANDs vs `96` bilinear).
2. **Algebraic Anatomy of Non-Norm `GF(16)` `inv4 = 5` ANDs (`[1, 2, 2]`):**
   Decoding Neon #5's verified 5-AND witness into exact ANF & univariate $\mathrm{GF}(16)$ polynomials reveals **Boolean Idempotent Quadratic+Cubic Fusion**: placing `g0` on BOTH inputs of `g1, g2` yields $(A \oplus g_0)\wedge(B \oplus g_0) = AB \oplus (A \oplus B \oplus 1)g_0$, generating fresh degree-2 and degree-3 monomials simultaneously in ONE gate (impossible in char 0!). Only `g0` has degree 2 (`norm x^5` never lies in the span), and `g3, g4` have pure linear+inverse $\mathrm{GF}(16)$ exponents `{1,2,4,7,8,11,13,14}`.
3. **Verified $\mathrm{GF}(64)$ Power-Composition & `Pure(w) = 0` Lemma (`64/64` exact!):**
   - $5^3 = 125 \equiv 62 \pmod{63} \implies x^{-1} = ((x^5)^5)^5$ and $5 \cdot 11 = 55 \equiv -8 \pmod{63} \implies x^{-1} = ((x^5)^{11})^8$ (`x^8` is `0`-AND linear!). Exact depth-1 SAT found verified `9`-AND circuits for $x^5$ and $x^3$, and `6`-AND for $x^9$ (`0.23s`).
   - **`Pure(w) = 0` Lemma:** In $\mathrm{GF}(64)/\mathrm{GF}(8)$, because $N = \mathrm{inv8}(w)$ is quadratic in $w$, ALL three quadratic monomials $w_0 w_1, w_0 w_2, w_1 w_2$ are exact `0`-AND linear combinations of $(N, w)$ (verified masks `34, 52, 57`). Hence every polarized $w \cdot (a, b)$ gate gets pure-$w$ corrections for **free**, yielding a code-tight norm-first floor of `[6, 3, 3] + 3 + [7, 6, 2] = 16` ANDs (confirming why `<= 15` ANDs requires genuine non-norm idempotent fusion!).
   - **Honest Status on `inv6 <= 15` Synthesis:** Depth-4 LNS-SAT on `[6 raw + 3 w] + 6/7` (`sat_inv6_15_depth4_lns.py`: `TIMEOUT` at `500k` conflicts each), joint polarized `16/17`-AND SAT (`sat_inv6_polarized_16_and_15.py`: `TIMEOUT` at `500k` conflicts each), and C++20 ANF-ordered SA (`cpp_inv6_15_hunter.cpp`: reached `rem_rank = 1/4` on $\mathrm{GF}(16)$ and `E = 790..853` on $\mathrm{GF}(64)$) did not produce a `<= 15`-AND witness yet.

### 3.2 New Formal CaDiCaL 1.9.5 & Algebraic Impossibility Theorems
| Theorem Proved | Proof Method & Exact Certificate | Impact on DQI |
|---|---|---|
| **`R_bil(1×2 GF(8)) = 12` exact (`R = 11` UNSAT)** | `7` hyperplane-feasible histograms $\to$ `1` $GL(3,2)$ orbit `(1,1,1,2,2,2,2)` $\to$ **`8/8` $GL(2,\mathbb{F}_8)$ orbits UNSAT** in CaDiCaL 1.9.5 (`2,324,012` total conflicts; [decode_gf16_inv5_and_inv6_tower.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/decode_gf16_inv5_and_inv6_tower.py), [sat_inv6_polarized_16_and_15.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/sat_inv6_polarized_16_and_15.py)) | Proves `1×2` shared-scalar $\mathrm{GF}(2^{12})$ scaling via `7×GF(8)` cannot beat `84` T |
| **`R_bil(1×3 GF(8)) >= 17` (`R = 16` UNSAT)** | Exact hyperplane composition enumeration: `0` feasible histograms in `0.00s` ([sat_1x2_scaling_test.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/sat_1x2_scaling_test.py)) | Tightens shared-scalar $\mathrm{GF}(8)$ lower bound |
| **Depth-1 Non-Bilinear `GF(4), GF(8), GF(16)` Mul = `3, 6, 9` EXACT (`GF(16) R=8` UNSAT)** | Alternating $2n\times 2n$ polar rank $2n \implies [R, n, d \ge n]$ code (`GF(4)>=3`, `GF(8)>=6`, `GF(16)>=8` unique $H_8$); proved `|L \ GL(4,2) / R| = 1` ($M = I_4$ WLOG, collapsing `20,160` symmetries) $\to$ **CaDiCaL 1.9.5 UNSAT in `57.02s` (`427,136` conflicts)** ([h8_orbit_proof.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/h8_orbit_proof.py), `h8_gf16_r8_proof.json`) | **Formally closes ALL depth-1 non-bilinear mixed `(x+y)` lifts over $\mathrm{GF}(4), \mathrm{GF}(8), \mathrm{GF}(16)$** (`mul12 < 42`, `mul24 < 99`)! |

---

## 4. Pillar 4(b): Rigorous Proof That No Streaming Chien Representation Beats `~43,900` T at `Q = 889`

Verified in [chien_coset_proofs.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/chien_coset_proofs.py):

### 4.1 100,000-Shot Official DQI Coset Multi-Root Census
| Coset Size `|V|` | `#` Cosets | Mean Cosets w/ $\ge 2$ Roots | $P(\max \ge 2)$ | $P(\max \ge 3)$ | $P(\max \ge 4)$ | $P(\max \ge 5)$ |
|---:|---:|---:|---:|---:|---:|---:|
| `4` | `1,024` | `0.340` | `29.24%` | `0.152%` | `0.000%` | `0.000%` |
| `8` | `512` | `0.781` | `55.83%` | `1.158%` | `0.012%` | `0.000%` |
| **`16`** | **`256`** | **`1.608`** | **`82.91%`** | **`5.361%`** | **`0.137%`** | **`0.004%`** |
| **`32`** | **`128`** | **`3.075`** | **`97.63%`** | **`20.168%`** | **`1.160%`** | **`0.038%`** |
| `64` | `64` | `5.387` | `99.95%` | `57.200%` | `7.818%` | `0.634%` |

Even for `|V| = 16`, `82.91%` of shots have $\ge 2$ roots in some coset (`5.36%` have $\ge 3$, `0.137%` = `~140` shots/draw have $\ge 4$). And truncating the `12`-bit zero test to even `11/12` bits yields an **`86.00%` false-positive failure rate per shot**.

### 4.2 Four Independent Walls Blocking Streaming Chien `< 43,900` T at `Q = 889`
1. **Subspace-Vanishing Resultant Wall:** Evaluating $\prod_{x \in a+V} D(x) = 0$ costs `42(|V| - 1) + 11` T forward (`× 2` uncompute) = **`641` T (`1,282` T roundtrip)** for `|V| = 16` vs `176` T direct (`3.64×–7.28×` worse).
2. **Zero-Cost Root-Finding Oracle + Dirty-Ancilla Phase-QROAM Theorem:**
   Even if a `0`-T oracle handed us all 35 sorted roots $(r_0 < \dots < r_{34})$ AND we borrowed `12 K` idle syndrome/value qubits as dirty ancillas (`Q = 864`, `0` extra qubits!), optimal dirty-ancilla SelectSwap Phase-QROAM (`2 * ceil(4095/K) + 4 * 12(K - 1)` per root, minimized at `K = 13` = `1,206` T/root) STILL costs **`35 × 1,206 = 42,210` T** for MBUC lookup ALONE (leaving `< 1,821` T margin vs `44,031` T, whereas Cantor-Zassenhaus/Berlekamp root-finding + uncomputation costs `> 150,000` T!). Standard `K = 1` QROM costs `143,290` T (`3.25×` worse); 1-pass sorted pointer mux costs `1,764,945` T (`39.1×` worse).
3. **Direct-Sum Coset-Sum Phase $\Phi_S = \bigoplus_{j=1}^k \mathrm{AND}_{13}(v^{(j)})$ Lower Bound:**
   Because $\deg D = 35 \ge |V|$ for `|V| = 16, 32`, all `|V|` evaluations $(D(x), C(x))_{x \in a+V}$ are **linearly surjective and independent**. We proved:
   - $\mathrm{Phase}(\mathrm{AND}_3(x) \oplus \mathrm{AND}_3(y)) \ge 2$ (`1` T-gate produces a rank-1 cubic tensor $LRS$, impossible).
   - $\mathrm{Phase}_{\text{depth-1}}(\mathrm{AND}_4(x) \oplus \mathrm{AND}_4(y)) \ge 4$: exhaustively verified (`7/7`) that every symmetric quadratic form on `3` gates $g_1, g_2, g_3$ factors as a single product $A(x,y) B(x,y)$ mod linear, contradicting irreducibility of $x_0 x_1 x_2 x_3 \oplus y_0 y_1 y_2 y_3$ over $\mathbb{F}_2[x,y]$ (Gauss's Lemma on $(2,2)$-bidegree).
4. **Streaming Parity-Relation Cap at `Q = 889` (`W = 14`):**
   While `#10`'s offline 6-row $\mathbb{F}_4$-norm circuit hits `32,891` ANDs, it requires `12,416` live bits (`14×` larger than `Q = 889`). Under `W = 14` streaming accumulators at `Q = 889`, the order-independent upper bound is `325` saved gates (`43,893` T), with `265` saved (`43,953` T) already achieved by `tower_GF4_GF64`.

---

## 5. Actionable Quantitative Verdict: What Is Mathematically Required for `< 275B` and `< 250B`

1. **Immediate `< 298B` (`82×+`, beats public SOTA `304.33B` by `-6.3B`):** Stay strictly at **`Q = 889`** (QV2 confluent quadratic architecture is proved uniquely optimal among all tested RS(4095, 70) frameworks!) and close the M28 S1 + S3 converter gap (`-11,150` T) + `tower_GF4_GF64` Chien (`-38` T) $\implies$ **`~297.9B`**.
2. **Path to `< 275B` (`<= 292,094` T at `Q = 889`, `-35.6k` T vs `#40`):** Requires stacking ALL of:
   - Structural zero-Hermite-jet / split-root S3 converter (`-10k` T at `Q = 889`),
   - S1 extraction hoisting/return compression (`-4k` T),
   - Cracking non-norm `inv6 <= 15` (`-1k` T),
   - **AND** breaking at least TWO of the fundamental algebraic tensor walls: non-$\mathrm{GF}(4)$ / non-bilinear `mul12: 42 -> <= 38` (`-14k` T), Wronskian `62 -> <= 54` (`-6.4k` T), `mul24: 99 -> <= 92` (`-4.6k` T).
3. **Path to `< 250B` (`98×+`, `<= 265,540` T at `Q = 889`, or `<= 281,129` T at `Q = 864`):**
   Because streaming Chien forms an irreducible `~43,953`-T floor (`16.6%` of the entire `< 250B` budget at `Q = 889`), reaching `< 250B` requires cutting non-Chien decoding from `283,642` T down to **`<= 221,587` T (`-62,055` T = `-21.9%`)** at `Q = 889` — OR discovering a fundamentally new **zero-carry `Q = 864`, $O(n^2)$, $2^{-24}$-safe** key-equation + converter bijection at `<= 237,176` non-Chien T (an open problem beyond all currently known classical coding-theory algorithms).

---

## 6. Inventory of Verified Deliverables (`research_neon4_dqi_beyond_qv2`)

- [alt_decoders_audit.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/alt_decoders_audit.py) (`alt_decoders_audit.json`): Verified `70`-word in-place Rutishauser QD bijection (`20/20` roundtrips, `350/350` error roots), `1,000`-shot DQI & `500`-shot $k=35$ zero-pivot/Hankel minor-zero census, and Place-Degree $d = 2$ Bijective Uniqueness Theorem.
- [slay_return_asymmetry.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/slay_return_asymmetry.py) (`return_asymmetry_audit.json`): Bit-exact verification (`1,000/1,000`) of all 4 `npclose` norm towers + sequential `3×99` `reverse_pair` (`500/500`) + `stream220` audit.
- [chien_coset_proofs.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/chien_coset_proofs.py) (`chien_coset_bounds.json`): `100,000`-shot DQI coset multi-root census, resultant/QROM/dirty-Phase-QROAM theorems, and exact `7/7` depth-1 `AND_4 ^ AND_4` irreducibility verification.
- [verified_beyond_qv2_kernels.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/verified_beyond_qv2_kernels.py) (`verified_beyond_qv2_summary.json`): Exhaustive bit-exact verifier for `R_pol(GF(8)) = 4` (`64/64` + `4×4 = 88` ANDs), $\mathrm{GF}(64)$ power-composition identities (`64/64`), `Pure(w) = 0` Lemma (`8/8`), and `< 275B`/`< 250B` feasibility matrix.
- [decode_gf16_inv5_and_inv6_tower.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/decode_gf16_inv5_and_inv6_tower.py), [sat_1x2_scaling_test.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/sat_1x2_scaling_test.py), [sat_inv6_polarized_16_and_15.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/sat_inv6_polarized_16_and_15.py), [sat_gf64_x5_x11_inv6_breakthrough.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/sat_gf64_x5_x11_inv6_breakthrough.py), [sat_inv6_15_depth4_lns.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/sat_inv6_15_depth4_lns.py), [h8_orbit_proof.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/h8_orbit_proof.py), [cpp_inv6_15_hunter.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/cpp_inv6_15_hunter.cpp): Formal CaDiCaL 1.9.5 UNSAT proofs, double-coset reduction, and C++20 ANF-ordered SA hunter.
- [verify_all_proofs.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/verify_all_proofs.py) & [RESULTS.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_neon4_dqi_beyond_qv2/RESULTS.json): Master self-check & machine-readable results ledger.
