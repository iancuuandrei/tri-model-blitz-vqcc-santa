# Track 6 Research Report: arXiv, Academic Literature & Public Participant Intelligence for Sub-280B DQI (`[4095, 4025, 71]` RS over `GF(2^12)`)

**Scope & Provenance:** 100% clean-room Apache-2.0 literature and public-benchmark research (no paywall/CAPTCHA bypass, zero GPU). All numbers distinguish **Verified / Published Facts** from **Unverified / Missing Public Details** and **Actionable Testable Hypotheses**.

**Scoring Anchor (`kickmix` VQCC DQI Benchmark):**
$$\text{Cost}_{\text{DQI}} = R(\varepsilon_+) \cdot Q^2 \cdot \text{mean\_T}, \qquad R(\varepsilon_+) = \frac{\ln 2}{-\ln\!\left(\tfrac{1}{2} + 2\sqrt{\varepsilon_+}\right)}$$
where $\varepsilon_+ = \text{ClopperPearsonUpper}(k,\, N=102{,}400,\, \delta=2^{-128})$ with hard rejection if $\varepsilon_+ \ge 1/16$ (so local verification with $N < 1{,}375$ shots automatically fails even at $k=0$).
- **Zero-error floor ($k=0, N=102{,}400$):** $\varepsilon_+ \approx 0.000866 \implies R(0) \approx 1.19126$.
- **Single-error penalty ($k: 0 \to 1 \to 2$):** $\approx +0.46\%$ DQI cost ($\approx -0.153\%$ overall 3-task geometric mean).
- **Exact $\le 280\text{ B}$ operating envelope at $k=0$ ($R(0)=1.19126$):**

| Peak Qubits $Q$ | $R(0)\cdot Q^2$ | $Q^2$ Savings vs. $900$ | Max $\text{mean\_T}$ for $<300\text{ B}$ | Max $\text{mean\_T}$ for $\le 280\text{ B}$ |
|---:|---:|---:|---:|---:|
| **900** | 964,921 | baseline | 310,906 | **290,179** |
| **892** | 947,843 | $-1.77\%$ | 316,508 | **295,408** |
| **890** | 943,597 | $-2.21\%$ | 317,932 | **296,737** |
| **888** | 939,361 | $-2.65\%$ | 319,366 | **298,075** |
| **880** | 922,512 | $-4.40\%$ | 325,199 | **303,519** |

---

## Pillar 1: Public VQCC Competition Participants, Lineages, Repos & Discussions

### 1.1 Critical Discovery: Two Unmerged Public DQI Lineages

Public Kaggle VQCC discussions, notebooks, GitHub repositories, and community trackers (`researchforgehq.com`, `ajuarez93.com`, `kickmix-engine`) reveal that public DQI circuits split cleanly into **two distinct architectural lineages**—one winning on $\text{mean\_T}$ at $Q=900$, and the other winning on $Q=888\text{–}893$ with a much heavier $\text{mean\_T}$:

| Lineage | Key Contributors / Handles | Qubits ($Q$) | Verified $\text{mean\_T}$ | Verified DQI Cost ($k=0$) | Dominant Techniques |
|---|---|---:|---:|---:|---|
| **Lineage A (Low-T, 900Q)** | Entangled Team (`tonylica` / Tony Li `4b572141`, Areeb Ali `areebbb`), `maoxin123` (`M15`/`M28`), `konradbhopenottaken` ("The Loose Goose" `3fb3bafb`), Atakan Aldemir, Vladislav Lavrentev (`lightningv08` V22/V23), Youichi Wada (`youichwada` `52c16613`), `goodpjw2008`, Svanik Kolli (`OpenSalt v11`), Ertuğrul Özer (`ozertuu`) | **900** | **304k–316.1k** *(316,097 verified SOTA public; 307,618 / ~304k cited in top variants)* | **~293B–305.0B** *(304.6B–305.0B verified public)* | 6-anchor $\mu$-selector, 20-coord phase-check truncation, `M15/M28/M15` streaming hybrid, distributed `Z`/`CZ` repayment, early pre-reset reuse + 4-wire cache, two-window GF(2) carrier-reuse, priced 24-bit zero-test cuts |
| **Lineage B (Low-Q, 888–893Q)** | Syed Asad Ali (`syed3000`) $\to$ Agniv Banerjee (`SomeJoint`, 892Q) & `wahyurahmaniar` (892Q) & Ali Haydar Özdağ (893Q) $\to$ `yoyobar` (889Q) $\to$ `manwithacat` ("Quantum Voodoo", 888Q) | **888–893** | **~427.5k** *(raw equivalent cited for 888Q before full MBU)* | $> 390\text{ B}$ *(unless grafted onto Lineage A)* | Flag-carry bank reconstructing homogeneous groups 6–16, narrow-return paths, X-basis MBUC replacing reverse-rippling uncomputes, release-and-recompute & fence pruning on trailing chains |

> **Verification Note (Scientific Discipline):** Public web indexing did **not** surface any GitHub repository or public writeup matching `jakedamico`, `kit-convert.md`, `headroom.md`, or explicit `S3 = 81.5k–82.7k T` breakdowns. Similarly, exact private DQI costs of the #1/#2 Kaggle teams (**Cat with 2 Qubits** and **Entangled Team**, whose overall 3-task geometric-mean scores reached `34.84` in late Nov 2026 and `35–38+` in Dec 2026) are not publicly decomposed into exact DQI sub-scores (e.g., whether either team crossed `< 290 B` or `< 280 B` on DQI alone is **unverified** publicly).

### 1.2 Verified Participant Techniques & Repositories

1. **`konradbhopenottaken` ("The Loose Goose" / `qcc-light-mu-selector-dqi`, hash `3fb3bafb`)** — *Kaggle dataset & discussions* (`kaggle.com/datasets/konradbhopenottaken/qcc-light-mu-selector-dqi`, built on Tony Li's 900Q `4b572141`):
   - **Six-Anchor Classical $\mu$-Selector:** Replaced heavier 3-anchor selector setups with a 6-anchor classical selector configuration (`selector.py`), shaving Toffoli overhead in selector routing (bringing mean Toffolis down to `~316,111 T` at $Q=900$).
   - **20-Coordinate Phase-Check Truncation:** Retains 20 phase-check coordinates and drops redundant parity products mathematically invisible within those coordinates, repaying measurement signs in surrounding XOR/Clifford networks.
   - **Byte-Level Hash / Salt Caution:** Commuting CX swaps change `.kmb` SHA-256 and thus the verifier's pseudo-random test draw; this does **not** change true expected cost on hidden private salts.

2. **`maoxin123` (`vqcc-open-challenge-33794-bundle`: `M15` & `M28`) & Atakan Aldemir (*Cost Surface*, *Phase Checks and Shorter XOR Networks*)** — *Kaggle notebooks/discussions*:
   - **`M15` vs. `M28` Hybrid (`M15/M28/M15`):** `maoxin123`'s `M28` achieved a stronger quantum core than `M15`, but shipped with a 3.4B-instruction classical prelude exceeding submission limits. Aldemir built a streaming compiler combining `M15`'s compact mask-prep/restore prelude with `M28`'s quantum core.
   - **Shared-Control Toffoli Fanout & Distributed `Z`/`CZ` Phase Repayment:** Dropped repeated Toffoli pairs sharing controls by fanning out products via CNOT trees, cancelled commuting CNOTs, and replaced measurement-controlled CCZ/Toffolis with distributed `Z`/`CZ` phase corrections.

3. **Vladislav Lavrentev (`lightningv08`, V22 & V23)** — *Kaggle notebooks*:
   - **Early Pre-Reset Value Reuse (V23):** Rewrote 4 core intervals in the DQI hybrid so values scheduled for reset are consumed *one step earlier*, bypassing subsequent multiplications.
   - **4-Wire Local Memory Cache:** Reallocated 4 idle physical wires inside the 900Q budget as a local scratch cache coupled with conditional multi-wire phase schedules, shortening thousands of sub-multiplications (reported saving `~266` static Toffolis directly inside the core path on top of Aldemir's hybrid).

4. **Areeb Ali (`areebbb`), Moran Zavdi (`V20`), & Youichi Wada (`youichwada`, `52c16613`, *Two-Window DQI*)** — *Kaggle notebooks*:
   - **GF(2) Carrier Reuse:** Instead of uncomputing and freshly allocating carry ancillas between arithmetic blocks, saved carry states map directly onto freed slots in the next block.
   - **Two-Window Coset Minimum-Weight Search:** Wada ran coset minimum-weight search across two windows of Areeb Ali's GF(2) carrier-reuse network (trimming `1` and `9` static Toffolis per window) and restricted phase-sign rewrites strictly to **Region 2** to eliminate edge-case sign bugs on low-weight inputs.

5. **`goodpjw2008` ("Priced Zero-Test Cuts") & `shreyanshcode-web` ("DQI Failed-Shot Lotteries")** — *Kaggle discussions*:
   - **Priced 24-Bit Zero-Test `CCX -> CX` Cuts:** In a 24-bit zero-test executed every shot (or three 20-bit checks in the Entangled Team lineage), `goodpjw2008` replaced `CCX` with `CX` at positions 17–24. Because earlier bits being zero implies low conditional probability ($2^{-17}$ to $2^{-24}$), this saves static Toffolis per shot in exchange for a minuscule failure probability $\epsilon$.
   - **Critical Statistical Warning:** Because each failed shot costs $+0.46\%$ on $R(\varepsilon_+)$ over $N=102{,}400$ shots (and risks rejection/private-salt variance), a cut saving $\Delta T$ Toffolis out of $T \approx 300{,}000$ is only EV-positive across private salts if $\Delta T / T > 0.0046 \cdot \mathbb{E}[k_{\text{new}}]$, i.e., **each single expected extra failed shot requires $> 1{,}380$ Toffolis saved**! Cutting 9 Toffolis for $\mathbb{E}[k] \sim 0.1$ is actually *negative EV* unless the true collision probability is $\ll 10^{-7}$ (e.g., $\ge 24$-bit checks or provably zero-error reachability invariants!).

6. **Sub-900Q Compression Lineage (`Ali Haydar Özdağ` 893Q $\to$ `SomeJoint`/`wahyurahmaniar` 892Q $\to$ `yoyobar` 889Q $\to$ `manwithacat` 888Q):**
   - **840 syndrome qubits + 48–60 ancillas:**
     - *900 $\to$ 893Q (Özdağ):* Restructured homogeneous groups 6–16 by retaining explicit single-pole flags and reconstructing higher-order group flags through a shared **carry bank** with X-basis measurement + `CZ` repayment.
     - *893 $\to$ 892Q (Banerjee / `wahyurahmaniar`, `github.com/wahyurahmaniar/Verifiable-Quantum-Circuit-Compilation`):* "Narrow return" paths + streamlined flag-carry scratch allocation.
     - *892 $\to$ 889Q (`yoyobar`):* Replaced reverse-rippling multi-Toffoli uncomputations that borrowed active wires with direct X-basis **MBUC** + conditional phase corrections.
     - *889 $\to$ 888Q (`manwithacat`, "Quantum Voodoo"; Rust verifier `github.com/manwithacat/kickmix-engine`):* **Release-and-recompute** + **fence pruning** on trailing chains (rebuilding specific groups as homogeneous chains with dropped poles and deleting auxiliary ladder wires).

7. **Additional Relevant Public Repositories:**
   - `github.com/jday96314/QuantumAI` — continued-fraction **Schur** DQI decoder (agent-discovered alternative to EEA/BM).
   - `github.com/andigu/uncompute` & `github.com/tatra-labs/kickmix-arena` — LLM-discovered DQI Reed–Solomon & divsteps compiler/evaluator accompanying `arXiv:2610.22367`.
   - `github.com/manwithacat/kickmix-engine` — fast Rust CPU simulator/verifier matching official VQCC semantics.
   - `github.com/quantumlib/Qualtran` — official Google Quantum AI `kickmix` library.
   - `github.com/noetl/noetl`, `github.com/priyanshuanubis/Google-Quantum-AI---Verifiable-Quantum-Circuit-Compilation`, `github.com/lfd/dqi-kit`, `github.com/lfd/qce2026-dqi-tutorial`, `github.com/BankNatchapol/DQI-Circuit`, `github.com/BCG-X-Official/dqi`.
   - Community trackers/blogs: `researchforgehq.com`, `ajuarez93.com`, `qarena.ai`.

---

## Pillar 2: arXiv Papers on Reversible / Quantum Reed–Solomon Decoding & DQI (2024–2026)

### 2.1 Foundational & Circuit-Optimization Papers

1. **Khattar, Shutty, Gidney, Zalcman, Yosri, Maslov, Babbush, Jordan (Google Quantum AI), *"Verifiable Quantum Advantage via Optimized DQI Circuits"*, `arXiv:2510.10967` (Oct 2025; v2 revised Nov 2026, *Phys. Rev. X*).**
   - **Baseline Resource Count ($m=4095, n=70, b=12$):** **1,885 logical qubits**, **$5.72 \times 10^6$ Toffolis/shot**.
   - **Key Mechanisms:**
     - *Space-Optimal Reversible EEA ($2nb + O(\log^2 n)$ qubits):* Uses the **Dialog representation**—a compact execution trace of a constant-time, division-free EEA (Bernstein–Yang style) that shares a fixed-size quantum register with the shrinking remainder polynomials under the invariant $\text{len}(\text{poly}) + \text{len}(\text{dialog}) = 2n$.
     - *Explicit vs. Implicit Access Tradeoff:* Explicit Bézout access uses **Quantum-Classical (QC = 0 Toffoli)** multiplications in Chien/Forney ($O(mn)$ QC, $O(n^2)$ QQ in EEA); Implicit Dialog playback incurs $2mn$ **QQ** multiplications.
     - *Appendix C.1 (PCTOF / PCNOT):* Parity-control Toffoli & Parity CNOT primitives for binary field arithmetic (`~51 PCTOF` for $\text{GF}(2^{12})$ in their baseline).
     - *Appendix C.3 (MBUC for $\text{GF}(2^b)$):* Reuses a single $b$-qubit error register across decoding steps via X-basis measurement + classical feedforward phase corrections instead of gate-for-gate reverse uncomputation.

2. **Gu, Kemeny, Yelin, Lukin (Harvard), *"Discovering state-of-the-art quantum circuits with large language models"*, `arXiv:2610.22367` (Oct 2026); code: `github.com/andigu/uncompute`, evaluator: `github.com/tatra-labs/kickmix-arena`.**
   - **Headline DQI Result:** Reduced Reed–Solomon DQI decoder from **5,100,000 $\to$ 440,000 Toffolis** ($11.6\times$) and **1,938 $\to$ 1,837 qubits** (optimizing $T\cdot Q$).
   - **Four High-Value Transferable Tricks:**
     1. **Truncated Fixed-Latency Berlekamp–Massey:** Replaces synchronized EEA with a fixed-iteration truncated BM recurrence tailored to the exact error bound $t$.
     2. **Global Pre-Built Forney Inverse $\Psi(x) \equiv (\sigma'(x))^{-1} \pmod{\sigma(x)}$ Built Once Per Shot:** Because $\sigma(x)$ is square-free (distinct roots), $\gcd(\sigma, \sigma') = 1$ and $1/\sigma'(x) = \Psi(x)$ at every error root! Computing $\Psi(x)$ (or $E(x) = \Omega(x)\Psi(x) \bmod \sigma(x)$) **once per shot** eliminates up to $t=35$ separate $\text{GF}(2^{12})$ field inversions in Forney.
     3. **Forney Contracted with Locator Masks & Shared `MADD` Routing:** Fuses Forney evaluation with error-position masks and routes conditional swaps around a single shared `MADD` block instead of duplicating multipliers.
     4. **Post-Decoded Reversible Divsteps (Section II.1, Lean-verified in `lean/divsteps`):** For prime-field modular inversion, eliminates the massive branch-history qubit stack of Bernstein–Yang divsteps by **algebraically recovering branch choices directly from the state values during uncomputation**, plus step-dependent qubit reuse and bounded history-stack truncation. **Key Hypothesis:** Apply the exact same *post-decoded branch recovery* principle to reversible polynomial EEA / BM / projective-chain steps over $\text{GF}(2^{12})$ to shed history/flag ancillas below $888\text{ Q}$!

3. **Ancilla-Free Quantum $\text{GF}(2^m)$ Arithmetic (2025–2026):**
   - **Vandaele, *"Quantum binary field multiplication with subquadratic Toffoli gate count and low space-time cost"*, `arXiv:2501.16136` (Jan 2025):** $\mathcal{O}(m^{\log_2 3})$ Toffolis with linear depth (logarithmic depth for trinomials) and $\mathcal{O}(m\log m)$ ancillas.
   - **Yosri, Gavinsky, Maslov, *"Asymptotic yet practical optimization of quantum circuits implementing $\text{GF}(2^m)$ multiplication and division operations"*, `arXiv:2511.20618` (Nov 2025 / Mar 2026):** Ancilla-free $\mathcal{O}(m^{\log_2 3})$ $\text{GF}(2^m)$ multiplication (cutting CNOTs by $100\times$ via $\mathcal{O}(m)$ multiplication by $1 + x^{\lceil m/2\rceil}$ in Van Hoof's recursion) and FLT division in $\mathcal{O}(m^2 \log\log m / \log m)$.

4. **Broader 2025–2026 DQI Theory Literature (Context):**
   - `arXiv:2510.06603` (*Algebraic Geometry Codes and DQI*, Hermitian codes), `arXiv:2508.10725` (*DQI Under Noise*, Bu et al.), `arXiv:2509.14509` (*Spin Glass Transitions Obstruct DQI*, Anschuetz-Gamarnik-Lu), `arXiv:2511.20016` (*Kernelized DQI*), `arXiv:2606.04843` (*DQI Beyond Hamming*), `arXiv:2610.02145` (*Provable Quantum Advantage for Approximate Optimization via DQI*), `arXiv:2610.06753` (*Discovering New Problems for DQI*, Mazumder-Niroula et al.).

---

## Pillar 3: Multiplicative Complexity & Finite-Field Circuit Literature

### 3.1 Verified Table of Bilinear Complexity $\mu_2(n)$ for $\mathbb{F}_{2^n}/\mathbb{F}_2$ Multiplication

Compiled strictly from **Ballet, Chaumine, Pieltant, Rambaud, Randriambololona, Rolland** (*Russian Mathematical Surveys*, 2021, Table 2), **Cenk & Özbudak** (2010), **Barbulescu, Detrey, Estibals, Zimmermann** (WAIFI 2012 / IACR ePrint 2012/110 / `arXiv:1705.07728`), **Khoruzhii, Gelß, Pokutta** (`arXiv:2602.15285`, Feb 2026), and **Khoruzhii, Moosbauer, Wood** (`lemmata:2612.00023`, Dec 2026):

| Field $\mathbb{F}_{2^n}$ | Best Published Bilinear Bound $\mu_2(n)$ | Source / Construction | Full Polynomial Product $M_2(n)$ (Montgomery 2005 / Chen–Kauers `2502.06264`) |
|---|---:|---|---:|
| $\text{GF}(2^2)$ | **3** *(exact)* | Karatsuba | 3 |
| $\text{GF}(2^3)$ | **6** *(exact)* | Optimal CRT / $\mathbb{P}^1(\mathbb{F}_2)$ | 6 |
| $\text{GF}(2^4)$ | **9** *(exact)* | $\mathbb{F}_{4^2}$ ($3 \times 3$) | 9 |
| $\text{GF}(2^5)$ | **13** *(exact)* | Barbulescu et al. / AlphaTensor-Quantum | 13 |
| $\text{GF}(2^6)$ | **15** | Cenk–Özbudak (2010) / `polytof` (`2602.15285`) | 17 |
| $\text{GF}(2^7)$ | **21** *(NEW Dec 2026!)* | **Khoruzhii–Moosbauer–Wood (`lemmata:2612.00023`)** — broke 22 $\to$ 21 (21 AND, 71 XOR; 21 Toffoli, 82 CNOT ancilla-free!) | 22 |
| $\text{GF}(2^8)$ | **24** | $\mathbb{F}_{4^4}$ via $\mathbb{P}^1(\mathbb{F}_4)$ ($8 \times 3$) / `polytof` | 26 |
| $\text{GF}(2^9)$ | **30** | Ballet et al. (2021) | 34 |
| $\text{GF}(2^{10})$ | **33** | Ballet et al. (2021) | — |
| $\text{GF}(2^{11})$ | **39** | Ballet et al. (2021) | — |
| **$\text{GF}(2^{12})$** | **42** | $\mathbb{F}_{4^6}$ via $\mathbb{P}^1(\mathbb{F}_4)$ ($5\text{ deg-1} + 3\text{ deg-2} = 14\ \mathbb{F}_4$-mults $\times 3 = 42$) / `polytof` (`2602.15285`) | 50 |
| $\text{GF}(2^{14})$ | **51** | Ballet et al. (2021) | — |
| $\text{GF}(2^{18})$ | **69** | Ballet et al. (2021) | — |
| **$\text{GF}(2^{24})$** | **99** *(constructive via $\mathbb{F}_{16^6}$)* | Lagrange on $\mathbb{P}^1(\mathbb{F}_{16})$: $\mu_{16}(6) = 2(6)-1 = 11$, $11 \times \mu_2(4) = 11 \times 9 = \mathbf{99}$ *(vs. $7\times 15=105$ via $\mathbb{F}_{64^4}$ and $3\times 42=126$ via Karatsuba)* | ~141 |

### 3.2 Breakthrough 2025–2026 Tensor-Search Toolkits to Beat `mul12 < 42`, `mul24 < 99`, and Wronskian `< 62`

1. **`ZIB-IOL/polytof` — Khoruzhii, Gelß, Pokutta (`arXiv:2602.15285`, Feb 2026, `github.com/khoruzhii/polytof`):**
   - **Key Idea:** Concentrates non-Clifford gates into a single phase polynomial $f(x)$ over $\mathbb{F}_2$. Minimizing **CCZ / Toffoli count** maps directly to **CP decomposition of the symmetric cubic tensor $f_3(x)$ over $\mathbb{F}_2$**; minimizing $T$-count maps to **Waring decomposition** (with CP decomposition initializing Waring/FastTODD). Also includes CNOT minimization at fixed Toffoli count.
   - **Speed & Benchmarks:** Runs in **$< 1$ minute on a single CPU**; already attains $\text{GF}(2^6)=15$, $\text{GF}(2^8)=24$, $\text{GF}(2^{12})=42$ Toffolis ancilla-free!
   - **CRITICAL PHASE-POLYNOMIAL INSIGHT FOR `kickmix`/MBUC:** A standard bilinear multiplier `c ^= a * b` restricts each AND/Toffoli gate to $(u \cdot a)(v \cdot b)$. In a phase-kickback or X-measured MBUC circuit, the cubic phase polynomial $\langle c, a\cdot b\rangle$ allows **tripartite / symmetric CP mixing** across $(a, b, c)$! Combining multiple consecutive algebraic operations (e.g., Wronskian `(xy, xy^2)`, or `a*b + c*d` inner products in S3!) into a **single cubic phase polynomial** and running `polytof` can directly undercut the sum of individual bilinear ranks!

2. **Flip Graphs & Meta Flip Graphs (`2025–2026`):**
   - **Khoruzhii, Moosbauer, Wood (`lemmata:2612.00023`, Dec 2026):** Proved flip-graph search can crack decades-old algebraic-geometry finite-field bounds ($\text{GF}(2^7): 22 \to 21$)!
   - **Chen & Kauers (`arXiv:2502.06264`, Feb 2025):** *"Flip Graphs for Polynomial Multiplication"* over $\mathbb{F}_2$.
   - **Kauers & Wood (`arXiv:2510.19787`, Oct 2025):** *"Exploring the meta flip graph for matrix multiplication"* (~30 new $\mathbb{F}_2$ rank bounds).
   - **Perminov (`arXiv:2511.20317`, `arXiv:2603.02398`, `arXiv:2606.02480`, 2025–2026):** Open-source CPU/GPU meta flip-graph + SAT + serendipitous products (30+ binary improvements, 200+ rectangular formats).
   - **Hexagon (`hexagonmath.org`, Dec 2026):** *"Certified Primal-Dual Bounds for Clifford+T Phase-Polynomial Synthesis"* — Lean 4 certified lower bound of $7k$ $T$-gates ($7k+1$ for $k\ge 16$) for $\text{GF}(2^k)$ multiplication, plus multi-island Reed-Muller + TODD solver beating 12/60 `AlphaTensor-Quantum` (`arXiv:2402.14396`) benchmarks.

3. **Can Non-Bilinear Circuits (AND-Depth $\ge 2$) Beat Bilinear Complexity $\mu_2(12) = 42$?**
   - **Exact Literature Status (Mirwald–Schnorr 1992; Kaminski; Boyar–Peralta 2000–2008):**
     - For a single or pair of quadratic forms ($m \in \{1,2\}$), Mirwald & Schnorr proved quadratic circuits are strictly optimal ($C_\land = \text{rank}(M)/2$).
     - For general multi-output bilinear maps ($m = n = 12$) over $\mathbb{F}_2$, unrestricted XOR-AND circuits can exploit $x^2 = x$ so that intermediate degree-$\ge 3$ terms cancel out—meaning $C_\land(\text{mul}_{12}) \le \mu_2(12)$ is theoretically possible (bounded below by $\Omega(\mu_2)$), **but no published non-bilinear circuit currently beats $\mu_2(12) = 42$**.
   - **More Promising Near-Term Target:** **Asymmetric direct-$\mathbb{F}_2$ flip-graph search** on the $12\times 12\times 12$ $\text{GF}(2^{12})$ multiplication tensor (breaking out of the $\mathbb{F}_4$-tower symmetry that locks algebraic-geometry constructions at $14 \times 3 = 42$) and on the $24\times 24\times 24$ $\text{GF}(2^{24})$ tensor (breaking $11 \times 9 = 99$)!

### 3.3 `GF(2^6)` (`GF(64)`) Inversion (`inv6`) — Verified Literature Gap & Greenfield Opportunity

- **Verified Published Facts:**
  - $\text{GF}(2^3)$ inversion ($x^6 = (x\cdot x^2)^2$): **3 ANDs** *(exact; only $\binom{3}{2}=3$ quadratic monomials exist in 3 vars)*.
  - $\text{GF}(2^4)$ inversion: **5 ANDs, 11 XORs** *(exact optimum; Boyar–Peralta SEA 2010 / NIST CSRC)*.
  - $\text{GF}(2^8)$ AES inversion: **32 ANDs** *(Boyar–Peralta 2010 via $\text{GF}((2^4)^2)$: $3\mu_2(4) + C_\land(\text{inv}_4) = 3(9)+5 = 32$; **unbeaten through 2026**, despite Maximov–Ekdahl 2019 & Stoffelen 2016 cutting total/XOR gates)*.
  - **$\text{GF}(2^6)$ inversion:** **NO published circuit with $\le 15$–$20$ ANDs exists** in IACR ePrint, arXiv, CHES, ToSC, or NIST CSRC! *(Warning against a common literature/search misattribution: NIST CSRC's `27 AND, 57 gates, depth 5` entry for `x^6 + x^3 + 1` is a polynomial-basis **multiplication** circuit, NOT inversion!)*
- **Exact Tower Baseline & Why `inv6` Matters for `inv12`:**
  - Inside $\text{GF}(2^{12}) \cong \text{GF}((2^6)^2)$, inversion costs $3\mu_2(6) + C_\land(\text{inv}_6) = \mathbf{45 + C_\land(\text{inv}_6)}$ ANDs (strictly beating $\text{GF}((2^4)^3)$).
  - Naive $\text{GF}((2^3)^2)$ tower for `inv6`: $3\mu_2(3) + C_\land(\text{inv}_3) = 3(6) + 3 = \mathbf{21\text{ ANDs}}$ ($\implies 66$ ANDs for `inv12`).
  - **Greenfield Target (`inv6 <= 15` ANDs):** Because symmetric cryptography jumped straight from 4-bit to 8-bit S-boxes (while automated SAT/MITM tools like Stoffelen/LIGHTER/PEIGEN stalled at 5 bits), 6-bit inversion is an **under-explored blind spot**! Note that Çalık, Turan & Peralta (NIST, 2019) proved every single 6-variable Boolean function has $C_\land \le 6$, and the algebraic degree of $x^{62}$ is 5 (single-output lower bound $\ge 4$). Combining:
    1. **Norm-identity elimination** in $\text{GF}((2^3)^2)$ (exploiting $d \cdot (a^2 + ab + cb^2) = 1$ to share products across $ab$, $d(a+b)$, $db$),
    2. **Fermat-chain / $\text{GF}((2^2)^3)$ normal-basis sharing** ($x^{-1} = x^{20} \cdot (x^{21})^2$ where inversion in $\text{GF}(4)$ is $u \mapsto u^2$ = **0 ANDs**!), and
    3. **Direct Boyar–Peralta / SAT / evolutionary SLP synthesis** on the 6-bit bijection $x^{62}$ (with `MBUC` / wire-budget tracking for reversible implementation)
    is a high-ROI clean-room target to push `inv6` from $21 \to \mathbf{15\text{–}17\text{ ANDs}}$ (cutting `inv12` from $66 \to 60\text{–}62$ ANDs).

### 3.4 Wronskian / Coupled Multiplication `(xy, xy^2)` (`< 62` ANDs)

- **Key Mathematical Observation:** In characteristic 2, $y \mapsto y^2$ is $\mathbb{F}_2$-linear, so $(x, y) \mapsto (xy, xy^2)$ is a **single bilinear map** $\mathbb{F}_2^{12} \times \mathbb{F}_2^{12} \to \mathbb{F}_2^{24}$ (a $12 \times 12 \times 24$ binary 3-tensor).
- **Exact Small-Field Proof of Huge Savings over $2\mu_2(n)$:**
  - Over $\text{GF}(2^2)$: independent evaluation takes $2\mu_2(2) = 6$ ANDs, whereas ALL $2\times 2 = \mathbf{4\text{ ANDs}}$ ($x_0y_0, x_0y_1, x_1y_0, x_1y_1$) span both $xy$ and $xy^2$ (**$-33.3\%$**)!
  - Over $\text{GF}(2^3)$: independent takes $2\mu_2(3) = 12$ ANDs, whereas full bilinear basis takes $\le \mathbf{9\text{ ANDs}}$ (**$-25\%$**)!
  - Over $\text{GF}(2^{12})$: using $\mathbb{F}_{4^6}$ with 5 degree-1 places of $\mathbb{P}^1(\mathbb{F}_4)$ ($5 \times 4 = 20$ ANDs if evaluated in $\mathbb{F}_4$ with $(xy, xy^2)$ sharing!) + degree-2 places yields substantial compression directly toward $\approx 60$ ANDs, and running **direct $\mathbb{F}_2$ Meta Flip Graph / `polytof` CP search on the $12\times 12\times 24$ tensor** (which is *only* $2\times$ the output size of `mul12`!) is a prime candidate to break **$< 60$ ANDs** (e.g., `54–58` ANDs).

### 3.5 Zero-Testing (`OR_12` / `NOR_12`) & Batched Zero-Testing

- **Exact Lower Bound (Single Vector):** A single 12-bit zero-test $\text{NOR}_{12}(v) = \prod_{i=0}^{11}(1 \oplus v_i)$ has algebraic degree $12 \implies$ exact multiplicative complexity is **$11$ AND gates** (cannot be beaten for an isolated exact 12-bit zero-test).
- **Why Field-Product Batching Fails for Chien:** Testing whether any of $k$ field elements $v_1,\dots,v_k \in \text{GF}(2^{12})$ is zero via $P = \prod v_i$ costs $(k-1)\cdot 42 + 11$ Toffolis $\gg 11k$.
- **Three Legitimate Ways to Reduce Zero-Test Cost in DQI:**
  1. **MBUC Phase-Kickback Zero-Testing (`arXiv:2510.10967` App. C.3):** Compute the 11-AND binary tree with *relative-phase / X-measurement uncomputation* (using Gidney's logical-AND gadgets: 1 Toffoli per AND to compute, **0 Toffolis** via X-measurement + `CZ` to uncompute!), eliminating the $2\times$ uncomputation penalty on all 4,095 Chien checks!
  2. **Multi-Output Shared-Prefix / Correlated-Evaluation Sharing:** If consecutive Chien points share common linear combinations or low-degree affine relations (e.g., evaluating $\sigma(x)$ and $\sigma(x+\Delta)$ where $\sigma(x) \oplus \sigma(x+\Delta)$ has structured sparsity), shared intermediate AND pairs can occasionally shave ANDs across pairs (worth SAT-testing on 2–4 correlated vectors).
  3. **Priced Truncation ONLY on $\ge 20\text{–}24$-bit Zero-Tests / Phase Checks (Never on 12-bit Chien):** Truncating a 12-bit Chien check to 11 bits causes $4095 \cdot 2^{-11} \approx 2$ false hits *per shot* (catastrophic). By contrast, truncating a 24-bit guard/phase-check to $b \in [20, 22]$ bits (Aldemir / `konradbhopenottaken` / `goodpjw2008`) has collision probability $2^{-b}$ per shot—strictly auditable via the $+0.46\%$-per-failed-shot EV threshold ($\Delta T > 1{,}380 \cdot 102{,}400 \cdot 2^{-b}$).

---

## Pillar 4: Algebraic Coding Theory Tricks for `[4095, 4025, 71]` over `GF(2^12)` ($t = 35$)

### 4.1 Additive FFT (Cantor 1989 / Gao–Mateer 2010 / Lin–Chung–Han FOCS 2014 & IEEE TIT 2016) & Fedorenko Cyclotomic DFT (2002, 2019)

- **Literature Gap:** Zero 2024–2026 arXiv papers apply Additive FFTs to quantum Reed–Solomon / DQI circuits!
- **Precise Quantum Cost Audit (Honest Distinction!):**
  - When $\sigma(x)$ (degree $\le 35$) is held explicitly in quantum registers, evaluating $\sigma(\alpha^i)$ at fixed classical points $\alpha^i \in \mathbb{F}_{2^{12}}^*$ is a **linear map over $\mathbb{F}_2$ (Quantum-Classical = 0 Toffolis, pure CNOTs)** regardless of whether Horner, Chien shift-registers, LCH Additive FFT, or Fedorenko's Cyclotomic Coset DFT is used!
  - **Where Additive FFT / Cyclotomic Coset DFT *DOES* Win for VQCC:**
    1. **Instruction / CNOT & Depth Compression:** LCH-FFT / Gao–Mateer drops Chien evaluation CNOTs from $O(n \cdot t)$ to $O(n \log n)$ with sparse fixed twiddle matrices—crucial if CNOT/instruction count hits verifier caps (as happened to `maoxin123`'s raw `M28`).
    2. **In-Place Width Compression ($Q \le 888$):** Streaming Chien evaluation over $\mathbb{F}_2$-affine cosets of size $2^k$ (e.g., $k=4, 6$) or cyclotomic cosets of size 12 lets the circuit compute evaluations in small, tightly recycled scratch windows (directly aiding sub-890Q scheduling) while **reusing Frobenius squaring** ($\sigma(x^2) = (\sigma^{(1/2)}(x))^2$ if paired with conjugate evaluations!).

### 4.2 "Forney-Less" & Inversion-Free Error Evaluation (`Wu 2015` & `Gu et al. arXiv:2610.22367`)

Two independent algebraic breakthroughs directly attack Forney / S3 cost:
1. **Yingquan Wu's Generalized Horiguchi–Koetter Forney-Less Formula (*IEEE Trans. Comm.*, 2015, ePIBMA / SPIBA):**
   - Eliminates the error-evaluator polynomial $\Omega(x)$ and Forney's derivative $\Lambda'(x)$ completely, computing error magnitudes directly from $\Lambda(x)$ and the auxiliary BM polynomial $B(x)$:
     $$e_l = \frac{\gamma^{(2t)}\,\Lambda_0^{(2t)}\,X_l^{-(2t-1)}}{B^{(2t)}(X_l)}$$
   - **Quantum Benefit:** Saves storing and updating $\Omega(x)$ (35 $\times$ 12 = 420 bits of state/scratch pressure in the key-equation solver!) and eliminates $\Omega$ evaluation in Chien/Forney!
2. **Pre-Built Single-Shot Forney Inverse $\Psi(x) \equiv (\sigma'(x))^{-1} \pmod{\sigma(x)}$ (`arXiv:2610.22367` / `andigu/uncompute`):**
   - Eliminates all per-error $\text{GF}(2^{12})$ inversions in Forney by precomputing $\Psi(x)$ once per shot (or fusing $E(x) = \Omega(x)\Psi(x) \bmod \sigma(x)$ so Forney becomes a single linear/QC polynomial evaluation at each Chien root!).

### 4.3 Sub-Quadratic Hankel / Toeplitz / Padé / Projective Half-Degree Euclidean at $t = 35$

- **Verified Negative Result on Full Recursive Half-GCD:** Full $O(t \log^2 t)$ divide-and-conquer Half-GCD / FFT-Hankel solvers have crossover points at $t \approx 250\text{–}500$; at $t=35$ ($t^2 = 1{,}225$), deep recursion bloats both Toffolis and ancilla qubits.
- **Verified Positive Result on Shallow / Fixed-Iteration Variants at $t = 35$:**
  - **Fixed-Iteration / Inversionless Solvers (Sarwate–Shanbhag RiBM, *IEEE TVLSI* 2001; Bernstein–Yang divsteps; Projective / Monic Half-Degree Euclidean):** Remove dynamic degree checks and inner-loop inversions.
  - **Short-Hankel Close / Split-Stage Key Equation:** Running a projective/Euclidean chain down to a small residual degree (e.g., closing the last $k \in \{2,3,4\}$ degrees via a direct closed-form $k\times k$ Hankel/Padé formula or dot-product) avoids worst-case tail iterations and trims both control ancillas and `S3` Toffolis.
  - **Post-Decoded Branch Recovery (`arXiv:2610.22367` Sec. II.1):** The single biggest unexplored crossover from 2026 arXiv into DQI: recovering Euclidean/BM/divstep branch flags algebraically from the active polynomial state during uncomputation instead of carrying a branch-history ancilla register!

---

## Consolidated Concrete Hypotheses & Roadmap to Break `< 300 B` and `<= 280 B`

| # | Hypothesis / Actionable Idea | Primary Sources | Target Axis | Estimated Impact | Verification Test |
|---|---|---|---|---|---|
| **H1** | **Unify Lineage B Width Compression ($Q \le 888$, or $< 885$) with Lineage A Low-T Core ($\sim 300\text{k T}$):** Port Özdağ's carry-bank flag reconstruction, `yoyobar`'s X-basis MBUC scratch removal, `manwithacat`'s release-and-recompute fence pruning, AND `arXiv:2610.22367`'s post-decoded branch recovery onto a monic/projective low-T decoder. | `manwithacat` (888Q), `yoyobar` (889Q), Özdağ (893Q), `arXiv:2610.22367` Sec. II.1 | **$Q$** ($900 \to 888$ or $880$) | **$-2.65\%$ to $-4.40\%$** instantly from $Q^2$ ($304\text{ B} \to 291\text{–}296\text{ B}$ before any $T$ cuts!) | Wire-liveness profiler + `kickmix` verifier at $N=102{,}400$. |
| **H2** | **Flip-Graph / `polytof` CP Tensor Search for `mul12 < 42`, `mul24 < 99`, and Wronskian `(xy, xy^2) < 62`:** Run `ZIB-IOL/polytof` + Meta Flip Graph directly over $\mathbb{F}_2$ on the $12\times 12\times 12$, $24\times 24\times 24$, and $12\times 12\times 24$ tensors—plus fused cubic phase-polynomial synthesis (`a*b + c*d`) for MBUC blocks. | `arXiv:2602.15285` (`polytof`), `lemmata:2612.00023` ($\text{GF}(2^7): 22\to 21$), `arXiv:2510.19787`, `arXiv:2606.02480` | **$\text{mean\_T}$** (S1/S2/S3 arithmetic) | Every $-1$ AND on `mul12` saves $\sim 2.4\%$ across all $\text{GF}(2^{12})$ QQ mults ($\sim 3\text{k–}8\text{k T}$ total); Wronskian $< 58$ saves $\sim 2\text{k–}4\text{k T}$. | CPU-only flip-graph search ($<1\text{ min}$ to hours), verify bilinear identity over $\mathbb{F}_2$. |
| **H3** | **Clean-Room Synthesis of `inv6 <= 15–17` ANDs (for `inv12 <= 60–62` ANDs):** Attack the unstudied 6-bit inversion blind spot using $\text{GF}((2^3)^2)$ norm-identity sharing, $\text{GF}((2^2)^3)$ zero-AND $\text{GF}(4)$ inversion, and SAT/Boyar–Peralta SLP search. | Boyar–Peralta (2010), Çalık–Turan–Peralta (2019), NIST CSRC gap | **$\text{mean\_T}$** (every `inv12` call) | Cuts `inv12` from $66 \to 60$ ANDs ($-9\%$ per inversion) with tiny 6-bit ancilla footprint. | Exhaustive 64-input verification + reversible MBUC ancilla audit. |
| **H4** | **Forney-Less / Single-Shot Inverse Evaluation ($\Psi = 1/\sigma' \bmod \sigma$ or Wu's Horiguchi–Koetter Formula) + Lavrentev V23 Early-Reuse Caching:** Eliminate per-error field inversions and/or $\Omega(x)$ tracking entirely; pair with pre-reset value capture and 4-wire local cache. | `arXiv:2610.22367` (`andigu/uncompute`), Wu (*IEEE TCOMM* 2015), Lavrentev V23, Wada `52c16613` | **$\text{mean\_T}$** & **$Q$** (S3 & Forney/Chien) | Cuts up to $35\times$ field inversions + eliminates $\Omega$ register/updates ($\sim 5\text{k–}15\text{k T}$ depending on baseline Forney share). | Classical RS `[4095,4025,71]` equivalence check + `kickmix` fuzz test. |
| **H5** | **Strict EV-Gated Phase-Check / 20–24-Bit Zero-Test Pruning + Gidney MBUC Logical-AND Trees on Chien:** Keep all 4,095 12-bit Chien checks 100% exact (0-Toffoli MBUC uncompute via X-measurement + `CZ`), and only apply Aldemir/`konradbhopenottaken`/`goodpjw2008` truncation to $\ge 20$-bit checks where $\Delta T > 1{,}380 \cdot \mathbb{E}[\Delta k]$. | `arXiv:2510.10967` App. C.3, `konradbhopenottaken` (`3fb3bafb`), Aldemir, `goodpjw2008` | **$\text{mean\_T}$** & **$R(\varepsilon_+)$** | Eliminates uncompute cost on Chien zero-tests while guaranteeing $k=0$ ($R = 1.19126$) across hidden private salts! | Multi-salt Monte Carlo ($10\times 102{,}400$ shots) verifying $k=0$ stability. |

---

## Reference Index (Verified Citations & Public URLs)

1. **Khattar, Shutty, Gidney, Zalcman, Yosri, Maslov, Babbush, Jordan**, *"Verifiable Quantum Advantage via Optimized DQI Circuits"*, `arXiv:2510.10967` (Oct 2025; v2 Nov 2026, *Phys. Rev. X*) — `https://arxiv.org/abs/2510.10967`
2. **Gu, Kemeny, Yelin, Lukin**, *"Discovering state-of-the-art quantum circuits with large language models"*, `arXiv:2610.22367` (Oct 2026) — `https://arxiv.org/abs/2610.22367` | Code: `https://github.com/andigu/uncompute` | Evaluator: `https://github.com/tatra-labs/kickmix-arena`
3. **Khoruzhii, Gelß, Pokutta**, *"Tensor Decomposition for Non-Clifford Gate Minimization"*, `arXiv:2602.15285` (Feb 2026) — `https://arxiv.org/abs/2602.15285` | Code: `https://github.com/khoruzhii/polytof` (`ZIB-IOL/polytof`)
4. **Khoruzhii, Moosbauer, Wood**, *"Bilinear Complexity of $\text{GF}(2^7)$ Multiplication Is 21"*, `lemmata:2612.00023` (Dec 2026) — `https://khoruzhii.github.io/` / `https://lemmata.org/`
5. **Yosri, Gavinsky, Maslov**, *"Asymptotic yet practical optimization of quantum circuits implementing $\text{GF}(2^m)$ multiplication and division operations"*, `arXiv:2511.20618` (Nov 2025 / Mar 2026) — `https://arxiv.org/abs/2511.20618`
6. **Vandaele**, *"Quantum binary field multiplication with subquadratic Toffoli gate count and low space-time cost"*, `arXiv:2501.16136` (Jan 2025) — `https://arxiv.org/abs/2501.16136`
7. **Chen & Kauers**, *"Flip Graphs for Polynomial Multiplication"*, `arXiv:2502.06264` (Feb 2025) — `https://arxiv.org/abs/2502.06264`
8. **Kauers & Wood**, *"Exploring the meta flip graph for matrix multiplication"*, `arXiv:2510.19787` (Oct 2025) — `https://arxiv.org/abs/2510.19787`
9. **Perminov**, *"Fast Matrix Multiplication via Ternary Meta Flip Graphs"* (`arXiv:2511.20317`), *"Discovering New Schemes with an Open-Source Flip Graph Framework"* (`arXiv:2603.02398`), *"Meta Flip Graph meets Serendipitous Product"* (`arXiv:2606.02480`)
10. **Ruiz et al. (Google DeepMind)**, *"Quantum Circuit Optimization with AlphaTensor"*, `arXiv:2402.14396` (2024) — `https://arxiv.org/abs/2402.14396`
11. **Hexagon Preprint**, *"Certified Primal-Dual Bounds for Clifford+T Phase-Polynomial Synthesis"* (Dec 2026) — `https://hexagonmath.org/`
12. **Ballet, Chaumine, Pieltant, Rambaud, Randriambololona, Rolland**, *"On the tensor rank of multiplication in finite extensions of finite fields and related issues in algebraic geometry"*, *Russian Mathematical Surveys*, 2021 (Table 2)
13. **Bărbulescu, Detrey, Estibals, Zimmermann**, *"Finding Optimal Formulae for Bilinear Maps"*, WAIFI 2012 / IACR ePrint `2012/110`; extended `arXiv:1705.07728`
14. **Boyar & Peralta**, *"A new combinational logic minimization technique with applications to cryptology"*, SEA 2010; **Çalık, Turan & Peralta**, *"The Multiplicative Complexity of 6-variable Boolean Functions"*, NIST 2019
15. **Sarwate & Shanbhag**, *"High-speed architectures for Reed–Solomon decoders"*, *IEEE TVLSI*, 9(5):641–655, 2001 (RiBM)
16. **Wu**, *"New Scalable Decoder Architectures for Reed–Solomon Codes"*, *IEEE Trans. Comm.*, 63(8):2741–2761, 2015 (ePIBMA / SPIBA / Horiguchi–Koetter Forney-less)
17. **Lin, Chung, Han**, *"Novel polynomial basis and its application to Reed-Solomon erasure codes"*, FOCS 2014; **Lin, Al-Naffouri, Han**, *IEEE Trans. Inf. Theory*, 62(10):5343–5358, 2016 (LCH-FFT)
18. **Fedorenko & Trifonov**, *IEEE Trans. Comm.* 50(11):1709–1711, 2002; **Fedorenko**, *IEEE Signal Process. Lett.* 26(9):1320–1324, 2019 (Cyclotomic DFT)
19. **Public VQCC Community Tools & Hubs:** `https://github.com/manwithacat/kickmix-engine`, `https://github.com/wahyurahmaniar/Verifiable-Quantum-Circuit-Compilation`, `https://github.com/jday96314/QuantumAI`, `https://github.com/quantumlib/Qualtran`, `https://qarena.ai/`, `https://researchforgehq.com/`, `https://kaggle.com/competitions/google-verifiable-quantum-circuit-compilation`.
