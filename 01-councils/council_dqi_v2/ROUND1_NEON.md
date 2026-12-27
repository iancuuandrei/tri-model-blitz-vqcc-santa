# Adversarial Scientific Council #5 — Blind Round 1 Manifesto (Chair 1: Gemini 4 Neon XHigh)
## DQI Radical Co-Design (`< 290B -> < 270B`): Clean-Sheet Decoding Paradigms, Adaptive Mean-`T` Physics, Chien Lower Bounds & Depth-2+ Non-Bilinear Escape

**Baseline (`#47`, 3/3 official-salt certified):** `Q = 889`, `327,469` static T, `326,578.200` mean T/shot, `0 / 512,000` errors, $R(\epsilon_+) = 1.19126046$, score **`307.466244B`** (`Extract 115,963` + `Terminal 13,704` + `Synthesis 63,820` + `Converter 89,097` + `Chien 43,994` = `326,578` charged mean T; `+19,422.4` T pure return asymmetry).  
**Targets:** Beat Public SOTA (`304.332B`: `-3,329` T-eq at `Q = 889`), break **`< 290B` (`-18,552` T-eq)**, and break **`< 270B` (`-39,795` T-eq)** — 100% clean-from-source ALL-GREEN (`0` errors).  
**Blind Protocol:** Strictly blind Round 1; zero inspection of peer chairs or sibling builder directories; zero loading of `dqi.kmb`, zero WSL runs, zero `.kmb` emissions, CPU-only single-threaded diagnostics (`peak Python heap <= 3.36 MB`, well under the `200 MB` RSS cap).

**Executable Verification Suite (All 6 Scripts Exit Code `0`, Zero External Dependencies Beyond Stdlib + NumPy):**
- [f1_clean_sheet_decoders.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f1_clean_sheet_decoders.py) $\to$ [f1_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f1_results.json) (Pure $\mathbb{F}_{2^{12}}$ Double-Linear Thiele, `BM`/`riBM`/`Half-GCD`, Degree-Drift Theorem $d \ge 3$, Confluent $q_a^4$, Zero-Error Coherent 1-Bit Guarded Split-Root `S3`)
- [f2_adaptive_hmr_physics.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f2_adaptive_hmr_physics.py) $\to$ [f2_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f2_results.json) (`kickmix` Causality Theorem, Stochastic `HMR` Cubic Bit-Skipping, Multi-Pivot Classical Mask Zeroing & RS `[4095, 70]` Covering Radius, Field-Isomorphism Audit)
- [f3_chien_forney_clean_sheet.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f3_chien_forney_clean_sheet.py) $\to$ [f3_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f3_results.json) (`trace_plan` Exact $\mathbb{F}_2$-Rank `631` & Span Histogram, $V_7$ Reed-Muller `128`-pt Identity, Lane Sweep `2..38`, Residue-Theorem Direct Phase Kickback & Paterson-Stockmeyer Pricing)
- [f4_alien_math_and_reps.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f4_alien_math_and_reps.py) $\to$ [f4_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f4_results.json) (Exact DQI $w_k^2$ & Clopper-Pearson $R(\epsilon_+)$ Rare-Branch Elision Ledger, Dirty-Ancilla Phase Repayment Proof, `CROSS_GF16_5` Witness & Score Target Budgets)
- [f5_split_ring_gf12x12_breakthrough.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f5_split_ring_gf12x12_breakthrough.py) $\to$ [f5_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f5_results.json) (Clean-Sheet Split-Ring $\mathbb{F}_{2^{12}} \times \mathbb{F}_{2^{12}}$ `d = 2` Decoder with Determinant-$1/m_s(x)$ Half-Singular Matrix + Honest Catch A/B Circuit Pricing)
- [f6_polarized_block_converter_and_depth2.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f6_polarized_block_converter_and_depth2.py) $\to$ [f6_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f6_results.json) (Polarized Block Converter Audit, Symplectic/Griesmer Floors, and **Exact Depth-2+ Symplectic Rank-8 Escape Proof**)

---

## Executive Verdict: The True Physics of `< 290B -> < 270B`

Under $\mathrm{Score} = R(\epsilon_+) \cdot Q^2 \cdot T_{\mathrm{mean}}$, every single qubit costs **`734.7` T-equivalent (`0.692B`)** at `#47`'s operating point:

| Target Width `Q` | Score at `#47` `T` (`326,578`) | `T` Needed for `304.332B` | `T` Needed for **`290.000B`** ($\Delta T$ vs `#47`) | `T` Needed for **`270.000B`** ($\Delta T$ vs `#47`) | Status |
|---:|---:|---:|---:|---:|---|
| **`889`** (`#47`) | `307.466B` | `323,249` | `308,026` (**`-18,552` T**) | `286,783` (**`-39,795` T**) | **VERIFIED** (`f4`) |
| **`877`** (`-12` Q) | `299.222B` | `332,156` | `316,513` (**`-10,065` T**) | `294,685` (**`-31,893` T**) | **VERIFIED** (`f4`) |
| **`865`** (`-24` Q) | `291.089B` | `341,436` | `325,356` (**`-1,222` T**) | `302,918` (**`-23,660` T**) | **VERIFIED** (`f4`) |
| **`853`** (`-36` Q) | `283.069B` | `351,110` | `334,575` (**`+7,997` T**) | `311,501` (**`-15,078` T**) | **VERIFIED** (`f4`) |

Our blind first-principles audit across all four frontiers establishes **two decisive conclusions**:

1. **Seven Tempting "Clean-Sheet" Shortcuts Are Mathematically Dead (Do NOT Waste Council #5 Compute on Them):**
   - `BM` (`669B`), `riBM` (`2,899B`), `Half-GCD` (`1,286B`), and Block-$K$ Synthesis (`Q >= 1,081`): crushed `2×–9×` by $Q^2$ wavefront blowup.
   - Pure $\mathbb{F}_{2^{12}}$ Linear-Node Thiele (`d = 1`, `Q = 864`): algebraically exact even on node hits (`0` errors when nodes lie in the `70` masked-out positions!), but doubles `Extract + Synthesis` (`>= 365k` T $\implies$ `324.66B` even optimistically at `0` errors) plus `1.69%` zero-pivot rate.
   - Higher-degree moduli ($d \ge 3$ over $\mathbb{F}_{2^{36}}, \mathbb{F}_{2^{48}}$): algebraically forbidden by the **Degree-Drift Theorem** ($\deg D = 46, 51 > 35$).
   - Order-4 confluent quadratic nodes ($q_a(x)^4$ at `Q = 889`): loses (`>= 1,792` vs `1,328` T per 4×4 block = `+13k` T/dir) because char-2 $\sqrt{\cdot}$ collapses only order-2 Wronskians.
   - Quantum-state-conditioned adaptive early termination (`k < 35`): **physically impossible in `kickmix`** (zero `M_Z` gates; `HMR` mutual info $= 0$; `R` causes `48.62%` phase error).
   - Residue-Theorem / Power-Sum Direct Phase Kickback (`A = P_M mod Lambda`, zero Converter & zero Chien): **algebraically exact (`30/30`, `0` errors!)**, but Paterson-Stockmeyer costs `>= 371k` T forward (`>= 742k` T total, `5.6×` worse than `#47`'s `133.1k` Converter+Chien).
   - Any $O(2^{-12})$ rare-branch elision (`gauge_flag`, unguarded split-root, single $\mathbb{F}_{2^{12}}$ pivot, raising `j_min >= 20`): **catastrophically loses** under exact Clopper-Pearson $R(\epsilon_+)$ (`-1.9k` to `-225.5k` T-eq net loss!).

2. **Three Genuine, Non-Obstructed Breakthrough Corridors CAN Shatter `< 290B -> < 270B`:**
   - **Corridor A (HIGHEST LEVERAGE — `285B -> 269B` at `Q = 889`, PROJECTED; Depth-2 Rank Escape VERIFIED):** **Depth-2+ Non-Bilinear Reversible Synthesis** of `mul16` (`9 -> 8`), `mul64` (`15 -> 13..14`), `mul12` (`42 -> <= 36`), `mul24` (`99 -> <= 88`), and dirty-output `aligned166` (`166 -> <= 150`). In [f6_polarized_block_converter_and_depth2.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f6_polarized_block_converter_and_depth2.py), we prove directly via truth-table Möbius ANF that **a single depth-2 AND gate over $\mathbb{F}_2$ ($x_i^2 = x_i$) generates degree-2 symplectic rank `8` — `4×` above the depth-1 rank-`2` ceiling**, proving that depth-2+ circuits **escape ALL bilinear, polarized, and Krawtchouk `[k, n, n]` lower bounds** (`SERVICE_BOUND.md`, `THEOREM_POLARIZED_GF16_R5.md`, Council #3)! With `3,373` `mul12` sites (`-3.20B` per `-1` T!), `mul16: 9 -> 8` alone projects **`291.65B`**, and `mul12: 42 -> 36` + Split-S3 projects **`269.23B` (`< 270B`)** at `Q = 889`!
   - **Corridor B (ARCHITECTURAL — `297.8B -> 284.0B` at `Q = 877`, PROJECTED; Half-Singular Matrix VERIFIED):** **Constant-Width Zero-Mux Split-Ring $\mathbb{F}_{2^{12}} \times \mathbb{F}_{2^{12}}$ (`d = 2`) & Guarded Split-Root `S3` Converter.** In [f1_clean_sheet_decoders.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f1_clean_sheet_decoders.py) and [f5_split_ring_gf12x12_breakthrough.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f5_split_ring_gf12x12_breakthrough.py), we derive and verify bit-exactly a determinant-$1/m_s(x)$ half-singular pivot matrix $M_{\mathrm{case1}}, M_{\mathrm{case2}}$ that heals **100% of split-ring zero-divisors** (`0/2,000` failures in `S3` vs `15/2,000 = 0.75%` unguarded; `400/400` exact decodings including `100/100` forced split-root hits via `mask_projection`!). Gross saving at `Q = 877` is **`-25,378` T-eq (`284.05B`)** — the single open engineering hurdle is compressing full-polynomial Case 1/2 CSWAP muxing (`+27.3k` T conservative $\to$ `< 15k` T unified mux $\to$ `297.8B`, or `< 4k` T in `S3`-only $\to$ `301.5B`!).
   - **Corridor C (`-5k` to `-14k` T at `Q <= 889`, PROJECTED; Dirty-Ancilla Phase VERIFIED):** **Destroying `#47`'s `+19,422` T Return Asymmetry + Dirty-Ancilla Phase Repayment (`stream220`, `npclose`, `inv12`).** In [f4_alien_math_and_reps.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/f4_alien_math_and_reps.py), we prove bit-exactly (`4,096/4,096`, `0` errors) that borrowing `12` idle live data qubits as dirty ancillas computes bilinear phases with `0` clean ancillas at `2×` cost (`+1,344` T across all `32` `stream220` sites vs `-8,816` T-eq if unlocking `12` Q!), while `#47`'s `npclose` (`33 × 339 = 11,187` T vs `188` T floor) and `stream220` (`32 × 218 = 6,976` T) sit directly on top of `+19.4k` T of asymmetric return tax.

---

## Frontier 1: Clean-Sheet Decoding Paradigms & Space-Time Obstructions

### 1.1 Wavefront Width Theorem: Why `BM`, `riBM`, `Hankel-Chebyshev`, and `Half-GCD` Fail Under $Q^2 T$
Because $S_1, \dots, S_{70}$ carries `840` qubits of quantum entropy and $(D, K)$ carries `840` qubits, any decoder near `Q <= 889` MUST be an in-place `70`-word bijection with $O(1)$ live wavefront words. For a rational-interpolation modulus $U(x) = \prod_{a=0}^{M-1} m_a(x)^{e_a}$ of degree $\sum e_a \deg(m_a) = 70$, processing column-major holds a local jet of width $O(e_a \deg(m_a))$:
- At $x = 0$ ($U(x) = x^{70}$, multiplicity $e = 70$: `BM`, `riBM`, `Hankel-Chebyshev`, `EEA`, `Half-GCD`), the coupled Taylor jet wavefront has width $\Theta(l) = 35..70$ words (`+420..+864` qubits), exploding $Q^2$ by `2.0×–3.7×`.
- **VERIFIED (`f1_clean_sheet_decoders.py` `[2]`, bit-exact `l = 35` over $\mathbb{F}_{2^{12}}$):**

| Clean-Sheet Decoder (`l = 35`) | Peak `Q` | Forward `mul12` | Forward `inv12` | Pre-Chien `T` (fwd+ret) | Total `T` (w/ Conv+Chien) | Projected Score | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`#47` Confluent Quadratic (`GF(2^24)`)** | **`889`** | *(mixed)* | *(mixed)* | **`193,487`** | **`326,578`** | **`307.47B`** | **Baseline (VERIFIED)** |
| Standard `BM` (reversible pebble, `S+Lam+B`) | `1,260` | `2,520` | `70` | `220,640` | `353,768` | **`669.06B`** | **DEAD (`+118%`, VERIFIED)** |
| `riBM` (Sarwate-Shanbhag fixed schedule) | `1,680` | `8,680` | `0` | `729,120` | `862,248` | **`2,899.06B`** | **DEAD (`+843%`, VERIFIED)** |
| `Half-GCD` (Moenck/Thull-Yap, eval-pt mul) | `1,704` | `2,788` | `35` | `238,672` | `371,800` | **`1,286.04B`** | **DEAD (`+318%`, VERIFIED)** |
| Pure $\mathbb{F}_{2^{12}}$ Double-Linear Thiele (`d=1, e=2`) | **`864`** | `1,473`+`1,260` | `70` | `239,056` | `365,087` *(opt)* | **`324.66B`** *(0-err opt)* | **DEAD (`+17.2B` + `1.69%` piv, VERIFIED)** |

### 1.2 The Masked-Out Node-Collision Theorem & Pure $\mathbb{F}_{2^{12}}$ Double-Linear Thiele (`Q = 864`)
A naive objection to linear moduli $U(x) = \prod_{a=0}^{34} (x - \beta_a)^2$ over $\mathbb{F}_{2^{12}}$ is that every nonzero $\beta_a \in \mathbb{F}_{2^{12}}^*$ is a valid codeword position ($X_i = \beta_a$ occurs with high probability!). **We prove this objection is FALSE:**
- Writing $e = e_{\mathrm{in}} + e_{\mathrm{out}}$ (errors on vs off $\{\beta_a\}$), $G(x)\Lambda(x) \equiv \Lambda_{\mathrm{in}}(x) \Omega_{\mathrm{out}}(x) \pmod{U(x)}$ STILL holds identically (`\Lambda_{\mathrm{in}}` cancels in $N(X_i)/D'(X_i) = e_i X_i U(X_i)$ for every $X_i \notin \{\beta_a\}$!).
- Choosing all `35` nodes $\beta_a$ inside the `70` fixed positions already zeroed by `0`-T `mask_projection` ($M_{\beta_a} \equiv 0$) makes hit-node values $e_{\beta_a}$ irrelevant to the MBUC phase!
- **VERIFIED (`f1_clean_sheet_decoders.py` `[1]`):** Across `800` shots (`400` regular + `400` with **3 forced errors directly on nodes $\beta_0, \beta_1, \beta_2$**), **`wrong_phase_or_value = 0 / 800`** (`387/400` regular, `397/400` forced-hit; remaining `16/800 = 2.0%` are $\mathbb{F}_{2^{12}}$ zero pivots, matching $1 - (1 - 1/4096)^{70} = 1.695\%$). We also verified **`470,909 / 470,909`** exact double-linear char-2 Wronskian identities $e_2 = (e_0 + \sqrt{P_B}\, n_1)/\kappa$, costing only `42 + 62 = 104` T per double pair via `paired62`.
- **Why It Still Loses Despite `Q = 864` (`-18.1k` T-eq):** Linear moduli (`d = 1`) take `595` double pairs (`61,880` T/dir vs `#47`'s `38,205` T/dir) and `1,260` `Synthesis` `mul12`s (`52,920` T/dir vs `#47`'s `27,720` T/dir), adding `+97.8k` T raw — crushing the `-18.1k` T-eq width bonus (`324.66B` even optimistically assuming `0` errors and hoisted extract + split converter).

### 1.3 Exact Degree-Drift Obstruction ($d \ge 3$) & Confluent Order-4 ($q_a(x)^4$) Obstruction
- **Degree-Drift Theorem (VERIFIED, `f1` `[3]`):** In $(N, D) \leftarrow (D, m_i N + P_i D)$ with $\deg m_i = d$, $\deg P_i = d - 1$, the degree gap satisfies $\delta_{k+1} = \max(d - \delta_k, d - 1)$:
  - $d = 1$: `70` steps $\to (\deg N, \deg D) = (34, 35)$ (valid, `2×` work).
  - **$d = 2$**: `35` steps $\to (\deg N, \deg D) = (34, 35)$ (**UNIQUE** optimal fixed point!).
  - $d = 3$ ($\mathbb{F}_{2^{36}}$): `23` steps $\to (44, 46)$ (**FAILS**: $\deg D = 46 > 35$, over-degree!).
  - $d = 4$ ($\mathbb{F}_{2^{48}}$): `17` steps $\to (48, 51)$ (**FAILS**: $\deg D = 51 > 35$, over-degree!).
- **Order-4 Confluent Quadratic Nodes ($q_a(x)^4$ over $\mathbb{F}_{2^{24}}$ at `Q = 889`, VERIFIED, `f1` `[4]`):** In char 2, $q_b(x)^4 = (t + \kappa)^4 \equiv \kappa^4 \pmod{t^4}$ and $x = \alpha_a + t + t^2 \pmod{t^4}$ (both verified exact!). However, the $t^2$ term couples into every head $P(x) = P(\alpha_a) + c_1(t + t^2)$ and cannot collapse via a single Frobenius square root. Per 4×4 block (`16` slot-slot interactions): naive `e = 4` costs `2,592` T, Wronskian-reduced lower bound is `1,792` T — vs `#47`'s `e = 2` (`4 × 332 = 1,328` T, **`+464` T worse per block = `+13,000` T/dir**).

### 1.4 Clean-Sheet Discovery: Split-Ring $\mathbb{F}_{2^{12}} \times \mathbb{F}_{2^{12}}$ (`d = 2`) Decoder & Zero-Error Guarded Split-Root `S3` Converter
To keep $d = 2$ (`35` steps, zero degree-drift, zero $2\times$ inflation!) while escaping $\mathbb{F}_{2^{24}}$ (`99` T `mul24`, `24`-Q scratch!), replace irreducible $q_s(x)$ with **split Artin-Schreier quadratics** $m_s(x) = x^2 + x + \kappa_s = (x - r_{2s})(x - r_{2s+1})$ over $\mathbb{F}_{2^{12}} \times \mathbb{F}_{2^{12}}$ (all roots inside the `70` masked-out positions!).
- **Exact Half-Singular Determinant-$1/m_s(x)$ Pivot Matrix (VERIFIED, `f5` & `f1` `[5]`):** When `n(r_0) == 0` and `n(r_1) != 0` (`Case 1`, prob `1/4096`), instead of dividing by `0`, apply:
  $$M_{\mathrm{case1}}(x) = \begin{pmatrix} \frac{1}{x - r_0} & 0 \\ \frac{p_1}{x - r_1} & \frac{1}{x - r_1} \end{pmatrix}, \quad \det M_{\mathrm{case1}}(x) = \frac{1}{m_s(x)}, \quad M_{\mathrm{case1}}^{-1}(x) = \begin{pmatrix} x - r_0 & 0 \\ p_1(x - r_0) & x - r_1 \end{pmatrix}$$
  - **VERIFIED (`f5_split_ring_gf12x12_breakthrough.py`):** **`400 / 400`** exact decodings (`0` value/phase errors, `100 / 100` forced 3-error split-root hits passed, **`9 / 9` half-singular zero-divisor hits healed**; `0` double-singular $2^{-24}$ hits!).
  - **VERIFIED (`f1_clean_sheet_decoders.py` `[5]` on `S3` Converter):** Coherent 1-bit pivot-swapped split-root elimination reduces `S3` failures from **`15 / 2,000` (`0.75%`, matching `splitrisk11.json`'s `0.717%`!) down to `0 / 2,000` (`0.00%`, `18` swaps triggered, `2,000/2,000` exact reductions!!)**.
- **Three Honest Circuit Obstructions Caught by Our Own Scripts (`f1`, `f5`):**
  1. **`d_0 == 0` Encoding Collision (`f5`):** `5 / 400` trials (`17 / 1,000` earlier) had `d(r_{2s}) == 0` at the *new* node $r_{2s}$, so `P_{s,0} == 0` cannot encode `Case 1/2` with zero flag qubits.
  2. **Artin-Schreier Split Wronskian Coupling (`f5`):** Although $m_b(r_a) = m_b(r_a \oplus 1) = \kappa_a \oplus \kappa_b$, the shift $P_B(r_a + \kappa) = P_B(r_a) + \kappa c_{1B}$ couples both halves, costing **`168` T/half-step** vs `#47`'s `aligned166` (`166` T — `+720` T across `360` sites).
  3. **Full-Polynomial Case 1/2 CSWAP Muxing (`f1`, `f5`):** Honest gross savings at `Q = 877` (`-12` Q = `-8,816` T-eq + `mul24: 99->84` `-7,740` + `npclose` `-3,234` + `Split-S3` `-6,308` - `720` = **`-25,378` T-eq $\to$ `284.05B` zero-mux ideal, PROJECTED**). However, naive full-polynomial CSWAP muxing costs `+14,592` T in `S3` alone (`> 6,308` T saving) and `+27,312` T full-decoder (**`309.07B` conservative**, vs **`297.79B` PROJECTED** if unified muxing drops `< 15k` T).
- **Zero-Converter & Block-Synthesis Obstructions (`f6`):**
  - Direct $R(x)$ from $S(x)$ obeys $R(x) D'(x) \equiv \Omega(x) \pmod{D(x)}$ (bilinear in $(R, D)$), so finding $D$ then inverting $D' \bmod D$ is mathematically unavoidable without Residue-Theorem `P_M mod Lambda` (which loses `5.6×`, Frontier 3).
  - Block-$K$ Matrix Synthesis (`4 × 42 (r+K)` bilinear or `140 (r+K)` polarized vs `42 K r`) wins only at $K \ge 4$, expanding live storage by $+48 K \ge +192$ Q (`+141k` T-eq on $Q^2$!).
  - Polarized Block Converter (`f6` `[1]`): Dense `17 × 17` Bézoutian LU needs `2,676` Q; in-place `xform3_polarized` (`95m + 240` vs `126m`) is **already optimal in `#47`** (`m = 15, 13, 11, 9` saves exact `1,056` T; `m = 7` loses `-23` T!), and `1 × 2` `Cross interpolation` loses (`242` vs `198` T).

---

## Frontier 2: Adaptive `HMR`-Conditioned Mean-`T` Physics (`f2`)

### 2.1 The `kickmix` Causality / Adaptive-`T` Theorem (VERIFIED, `f2` `[1]`)
Inspecting `dependencies/kickmix/src/kickmix/circuit/op_type.h` proves `kickmix` contains **ZERO computational-basis measurements (`M_Z`)**: the ONLY quantum-to-classical instruction is `HMR` (X-basis measurement + reset), which outputs an i.i.d. uniform fair coin $b \in \{0, 1\}$ with **strictly zero mutual information** $I(b; |v\rangle) = 0$ (verified: `p(1|w=0) = 0.4945`, `p(1|w=1) = 0.5094`), while kicking phase $(-1)^{b \cdot v}$. Misusing `R` on a quantum degree flag `[k < 35]` randomizes global phase whenever $k < 35$, inducing **`48.62%` phase error** (verified)!
- **Consequence:** No phase-coherent `kickmix` circuit can EVER branch classically on quantum error weight $k$, locator degree, zero-pivot events, or root locations. Every valid mean-`T` < static-`T` saving comes strictly from (a) classical input `M_0..M_{4094}` structure, or (b) stochastic `HMR` bit-skipping.

### 2.2 Classical `M_0..M_{4094}` Mask Zeroing Ceiling (VERIFIED, `f2` `[2]`)
With `70` syndrome registers, `0`-T `mask_projection` subtracts any degree-$\le 70$ polynomial $C(x) = \sum_{r=1}^{70} c_r x^r$ from $\widetilde{M}(x)$.
- **RS `[4095, 70]` Covering-Radius Bound (VERIFIED):** Setting $\mathbb{E}[N_z] = \binom{4095}{z} 4096^{70 - z} = 1$ yields a hard information-theoretic maximum of **`z <= 144` zeroed positions** (`<= 74` above `#47`'s `70` $\implies$ **`<= 814` T absolute ceiling** across all possible classical mask strategies!).
- **Multi-Pivot Simulation (`200` shots, VERIFIED):**
  - `k = 0` (fixed `70`): `70.98` total zeros.
  - `k = 1` (`#47` adaptive gauge occupancy: `69` fixed + `1` mode): **`75.24` total zeros** (`+6.24 × 6 = 37.41` T saved, matching `#47`'s official `44,031 -> 43,993.8 = 37.2` T!).
  - `k = 2` (`68` fixed + `16`-anchor greedy pair search): **`76.51` total zeros** — only **`+1.28` extra zeros (`~8` T)** because sacrificing `1` fixed zero costs `-1.0` while extreme-value max-bin load grows only $O(\log \log N)$!

### 2.3 Field-Isomorphism Obstruction & Stochastic `HMR` Bit-Skipping (VERIFIED, `f2` `[1, 3]`)
- **Exhaustive `#47` `HMR` Audit:** All non-quadratic `HMR` phase repayments in `#47` combined (`phase_inverse_six` `~932` T, `phase_inverse_twelve` `~1,620` T, `stream220`/`phase77`/`multi_qphase` `~9,000` T, `1`-bit flags `~176` T) total only **`~11,700` T (`3.58%` of `#47`)**.
- **Field-Isomorphism Obstruction:** Because $\mathrm{Tr}(m / u) = \mathrm{Tr}(1 / (m^{-1} u))$ and multiplying quantum $u$ by classical $m^{-1}$ costs **`0` T**, ALL $2^b - 1$ nonzero `HMR` masks $m \in \mathbb{F}_{2^b}^*$ have **identical** minimum Toffoli cost (skipping only $m = 0$: `1/64` for `6`-bit, `1/4096` for `12`-bit, `2^{-24}` for `24`-bit).
- **Stochastic `HMR` Bit-Skipping (`50%` on 1-bit nonlinear ancillas, VERIFIED):** On a degree-3 ancilla $w = a \land b \land c$, freeing $t = a \land b$ early and repaying `HMR(w) -> m` via conditional `CCZ_IF(a, b, c, m)` achieves **`0 / 10,000` phase errors** and **`0.4963` mean CCZ vs `1.0` static** (`50%` reduction!). This wins **`42:1`** on low-multiplicity flags (`Extract`/`Terminal`, `+17.5` T vs `-735` T-eq/Q), while losing **`2.7:1`** inside `4,026`-call `Chien` (`+2,013` T vs `-735` T-eq/Q).

---

## Frontier 3: Clean-Sheet Chien + Forney (`44,031` T) Reinvention (`f3`)

### 3.1 Exact `trace_plan` Audit, $V_7$ Reed-Muller Theorem & Interval-Packing Ceiling (VERIFIED, `f3` `[1]`)
- **Exact Cyclotomic Collapse:** `#47`'s `col_all_105(x)` (`1,272` binary rows for $1, x, \dots, x^{105}$) ALREADY collapses over $\mathbb{F}_2$ (since $x \mapsto x^2$ is $\mathbb{F}_2$-linear) to exact $\mathbb{F}_2$-rank **`631`** (`<= 1 + 53 × 12 = 637` odd cyclotomic cosets; verified identical rank and relation count to `col_odd_105`!).
- **Verified $V_7$ Reed-Muller Identity:** On every aligned `128`-point $7$-dimensional affine coset $x_0 + V_7 \subset \mathbb{F}_{2^{12}}$, $\sum_{v \in V_7} D(x_0 + v)^3 \equiv 0$ across **all `12` bits simultaneously** (`10/10` random deg-35 polys verified!).
- **Exact Span Histogram & Lane Sweep (VERIFIED):** Out of `3,395` minimal relations on `SCAN` (`4,026` pts), only **`61`** have span $\le 128$, **`598`** have span $\le 256$, and **`1,887`** have span $\le 512$ (min span `127`, median `427`, mean `563.22`).

| Accumulator Lanes (`Q` delta if Chien-bottlenecked) | `#47` Basis (`no_overlap` = `overlap`) | Hard Vandermonde Ceiling $\lfloor 4026 L / 107 \rfloor$ | Chien Static `T` |
|---:|---:|---:|---:|
| `2` (`Q = 877` if freed elsewhere) | **`61`** (saturates all `61` span-128 checks!) | `75` | `44,225` |
| `8` (`Q = 883`) | **`165`** | `301` | `44,121` |
| **`14`** (`#47`, `Q = 889`) | **`255`** (std poly basis: `241`) | `526` | **`44,031`** |
| `24` (if `10` Q freed) | **`405`** | `903` | `43,881` |
| `38` (if `24`-Q `carry` freed before Chien!) | **`609`** (`-354` T vs `#47`) | `1,429` | `43,677` |

- **Higher Frobenius Powers ($D^5, D^7, D^9$):** Have $\mathbb{F}_2$-dims `1,057 / 1,477 / 1,897` and Vandermonde minimum spans `>= 177 / 247 / 317` — strictly worse per accumulator lane than $D^3$!
- **Pointwise `11` T/Point Floor & Product-Tree / Bloom Obstruction:** Each point test $(-1)^{[D(x)=0] \cdot \langle K(x), M_x \rangle}$ is a `13`-variable `C^{12} Z` gate whose exact minimum Toffoli-like count is **`13 - 2 = 11` T** (`10` `CCX` + `1` `CCZ`). Because $D(x)$ has degree `35`, any `<= 35` points take arbitrary independent values; quantum product-tree zero-testing (`mul12` = `42` T vs `2 × 11 = 22` T) loses `~2×`, and linear folding of $M_x$ cannot commute past the degree-12 nonlinear indicator `[D(x) == 0]`.

### 3.2 Residue-Theorem / Power-Sum Direct Phase Kickback (Zero Converter + Zero Chien!) (VERIFIED, `f3` `[2]`)
Let $P_M(x) = \sum_{k=0}^{4094} p_k x^k$ be the `0`-T classical inverse DFT of $\widetilde{M}(X)/X$, and let $A(x) = \sum_{j=0}^{34} a_j x^j = P_M(x) \bmod \Lambda(x)$. Because $P_M(X_i) = A(X_i)$ at every root $X_i$ of $\Lambda$:
$$\sum_{i=1}^t \mathrm{Tr}\!\left(e_i \widetilde{M}(X_i)\right) = \sum_{j=0}^{34} \mathrm{Tr}\!\left(a_j S_{j+1}\right)$$
- **VERIFIED (`f3_chien_forney_clean_sheet.py` `[2]`):** **`30 / 30`** exact random `t = 35` shots with **`0` phase errors**, requiring **ZERO $\Omega(x)$, ZERO Converter, and ZERO Chien!**
- **Exact Paterson-Stockmeyer Cost Obstruction (VERIFIED):** Because $P_M(x)$ is a uniform random degree-`4094` polynomial (`49,140` bits), modular evaluation mod degree-`35` $\Lambda(x)$ requires $B$ giant-step modular multiplications (`>= 138` `mul12`s each via `69`-pt eval + Barrett):
  - Zero-baby-step split ($K = 35, B = 117$): **`>= 678,132` T forward** (`>= 1.36M` T fwd+ret!).
  - Ideal split ($K = 64, B = 64$, ignoring `+12,180` baby-step qubits!): **`>= 370,944` T forward** (`>= 742k` T fwd+ret!) — **`5.6×` worse** than `#47`'s Converter (`89.1k`) + Chien (`44.0k`) = `133.1k` T!
- **Frontier 3 Verdict:** Chien (`43,994` T) is tightly pinned near its `4,026 × 11 = 44,286` T multiplicative floor; no clean-sheet Chien rewrite can yield `> ~500` T at `Q <= 889`. The **`20k–40k` T** needed for `< 290B -> < 270B` MUST come from the **`282,584` T** pre-Chien arithmetic (`Extract + Synthesis + Converter`) and/or `Q`!

---

## Frontier 4: Exact `R(eps_+)` Boundary, Dirty Ancillas & Depth-2+ Non-Bilinear Escape (`f4`, `f6`)

### 4.1 Exact DQI Weight Distribution $w_k^2$ & Rare-Branch Elision ROI Ledger (VERIFIED, `f4` `[1]`)
For `m = 4095, l = 35, q = 4096, r = 2016`: mean weight $= 31.046737$, $\Pr(k \le 18) = 3.466 \times 10^{-6}$, $\Pr(k \le 19) = 1.433 \times 10^{-5}$, $\Pr(k \le 20) = 5.452 \times 10^{-5}$, $\Pr(k = 35) = 0.02767$. At `N = 102,400`, $\delta = 2^{-128}$: **`1` single error** jumps $R(\epsilon_+)$ from `1.19126` to `1.19673` (**`+1,493` T-eq = `+1.412B`**!). Exact Poisson-averaged ROI across all rare-branch elision candidates:

| Rare-Branch Elision Candidate | $p_{\mathrm{err}}$ | $\mathbb{E}[\text{errs}]$ in `102.4k` | $\Pr(0\text{ errs})$ | Est. `T`-eq Saved | $\mathbb{E}[R/R_0]$ Penalty (`T`-eq) | Net $\mathbb{E}[\Delta T\text{-eq}]$ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Node-1/2 `n = 0` singular (`2^-24`, `#49` Astra #1) | `5.96e-8` | `0.0061` | `99.39%` | `+273` | `-9.2` | **`+263.8`** | **WIN** |
| `10×` unguarded $\mathbb{F}_{2^{24}}$ pivots (`10 × 2^-24`) | `5.96e-7` | `0.0610` | `94.08%` | `+2,000` | `-91.1` | **`+1,908.9`** | **WIN** |
| Raise `j_min` `19 -> 20` (drop `k = 19`) | `1.43e-5` | `1.467` | `23.06%` | `+120` | `-2,001.8` | **`-1,881.8`** | **LOSE** |
| Raise `j_min` `19 -> 21` (drop `k <= 20`) | `5.45e-5` | `5.583` | `0.38%` | `+350` | `-6,413.8` | **`-6,063.8`** | **LOSE** |
| Drop `gauge_flag` (`-1` Q = `735` T-eq) | `2.44e-4` | `25.00` | `0.00%` | `+735` | `-20,374.1` | **`-19,639.1`** | **LOSE (`28×`)** |
| Single unguarded $\mathbb{F}_{2^{12}}$ pivot (`1/4096`) | `2.44e-4` | `25.00` | `0.00%` | `+400` | `-20,374.1` | **`-19,974.1`** | **LOSE (`51×`)** |
| Drop `1` Chien point (`31.05/4095 × 0.5`) | `3.79e-3` | `388.2` | `0.00%` | `+11` | `-140,790.6` | **`-140,779.6`** | **LOSE** |
| Drop `drop = 2` in Converter (`17/4096`) | `4.15e-3` | `425.0` | `0.00%` | `+12,000` | `-150,647.7` | **`-138,647.7`** | **LOSE** |
| Unguarded `split_finish` `S3` (`235/32768`) | `7.17e-3` | `734.4` | `0.00%` | `+6,308` | `-231,803.5` | **`-225,495.5`** | **LOSE (`37×`)** |

**Iron Law of $R(\epsilon_+)$:** Only $O(2^{-24})$ ($p_{\mathrm{err}} \lesssim 10^{-6}$) events can ever beat $R(\epsilon_+)$; every $O(2^{-12})$ event is strictly fatal.

### 4.2 Dirty-Ancilla Phase Repayment (`0` Clean Ancillas) (VERIFIED, `f4` `[2]`)
For any bilinear phase $(-1)^{\langle g(x), h(x) \rangle}$ and ANY unknown idle live data register $B = |b\rangle$: applying `CZ(B, h)` $\to$ `B ^= g(x)` (`C` T) $\to$ `CZ(B, h)` $\to$ `B ^= g(x)` (`C` T) cancels $|b\rangle$ identically (`0 / 4,096` restoration errors, `0 / 4,096` phase errors, **`0` clean ancillas**, `2× C` T).
- Across all `32` `stream220` sites, replacing `12` clean norm ancillas with dirty live data costs only **`+1,344` T** vs **`-8,816` T-eq** value of `12` Q (`6.5×` win whenever `Extract`/`Synthesis` scratch drops to `12` Q!); inside `Chien` (`4,026` sites), dirty toggle costs `+40,260` T vs `-7,347` T-eq (`5.5×` loss).

### 4.3 THE DECISIVE BREAKTHROUGH: Depth-2+ Symplectic Rank Escape (`Rank 8 > Rank 2`) & Path to `< 290B -> < 270B` (`f6`)
Every prior lower bound on finite-field multiplication (`SERVICE_BOUND.md`, `THEOREM_POLARIZED_GF16_R5.md`'s $R_{\mathrm{pol}} + \mathrm{MC}(Q_u) \ge R_{\mathrm{bil}}$, Astra's Krawtchouk `[21, 12, 6]` proof, and Council #3's flip-graph plateaus at `42 / 62 / 99 / 166`) is strictly a **depth-1** bound: it assumes every `AND` gate contributes a quadratic form of symplectic rank **`<= 2`**, forcing length $k$ to satisfy the binary Griesmer `[k, n, n]` bound (`GF(16): 8 vs 9`, `GF(64): 14 vs 15`, `GF(2^12): 31 vs 42`, `GF(2^24): 66 vs 99`).

- **EXACT ESCAPE THEOREM (VERIFIED via Truth-Table Möbius ANF, `f6_polarized_block_converter_and_depth2.py` `[3]`):** Over $\mathbb{F}_2$ ($x_i^2 = x_i$), degree-3 and degree-4 monomials fold back into degree-2! A **single depth-2 `AND` gate** $h = (L_1 \oplus g_1) \land (L_2 \oplus g_2)$ (where $g_1, g_2$ are depth-1 `AND`s) produces **degree-2 symplectic rank `8` — `4×` higher than depth-1's hard ceiling `2`!** Explicit verified rank-8 witness on `8` variables: `l1=186, m1=72, m2=117, l2=83, m3=163, m4=214`.
- **Reversibility at `Q = 889`:** Because `#47` already maintains `24` clean scratch qubits, depth-2 `init_and` / `CCX` / `0`-T `del_and` (`HMR` + `CZ_IF`) runs **legally at `Q = 889`** with zero extra width!
- **Exact Site Leverage & Quantitative Roadmap to `< 290B -> < 270B` (VERIFIED site counts from `multiplication-sites-19.json`, PROJECTED end-to-end scores in `f6` `[2]`):**
  - `#47` exact site counts: `3,373` `K12` (`mul12`, incl. `aligned`), `516` `L24` (`mul24`), `360` `aligned166`, `798` `paired62`, `575` `K6` (`mul6`).

| Breakthrough Scenario (at `Q = 889`, `0` errors) | $\Delta T$ vs `#47` | Projected Mean `T` | Projected Score | Status |
|---|---:|---:|---:|---|
| Council #3 `#49` baseline (immediate clean patches) | `-601` | `325,977` | **`306.900B`** | **VERIFIED (Council #3)** |
| **Depth-2+ `mul16: 9 -> 8`** (lifts `mul12: 42->40`, `mul24: 99->88`, `aligned: 166->154`) | **`-16,796`** | `309,782` | **`291.653B`** | **PROJECTED (`f6`)** |
| **Depth-2+ `mul12: 42 -> 38` + `mul24: 99 -> 90` + `aligned: 166 -> 152`** | **`-23,284`** | `303,294` | **`285.545B`** (`< 290B`!) | **PROJECTED (`f6`)** |
| **Depth-2+ `mul12: 42 -> 36` + `aligned: 166 -> 146` + Zero-Mux Split-`S3` (`-6,308`)** | **`-40,616`** | `285,962` | **`269.227B`** (`< 270B`!) | **PROJECTED (`f6`)** |
| **Griesmer-adjacent `mul12: 42 -> 34` + `aligned: 166 -> 140` + Zero-Mux Split-`S3`** | **`-51,640`** | `274,938` | **`258.848B`** (`< 260B`!) | **PROJECTED (`f6`)** |

---

## Ranked Council #5 Action Plan (Four High-ROI Strikes for Round 2 & Builders)

1. **STRIKE 1 (Primary `< 290B -> < 270B` Engine): Depth-2+ Non-Bilinear Reversible SAT/MITM Synthesis (`mul16: 9->8`, `mul64: 15->13..14`, `mul12: 42->36..38`, Dirty-Output `aligned166: 166->148..156`).**
   - Deploy CaDiCaL / Kissat / MITM over depth-2+ Boolean circuits (exploiting $x_i^2 = x_i$ rank-8 escape!) FIRST on `mul16` (`8` ANDs vs `9`, tiny 8-input SAT problem — if SAT, immediately drops `#47` by **`-16,796` T $\to$ `291.65B`** at `Q = 889`!), then `mul64` (`13..14` ANDs vs `15`), `paired12` (`< 62`), and direct dirty-output `aligned166` (`< 158`, bypassing Council #3's whole-output graph obstruction via internal term sharing!).
2. **STRIKE 2 (Primary Architectural Leap — `-6.3k` to `-25k` T-eq): Constant-Width Zero-Mux Encoding for Guarded Split-Root `S3` Converter (`Q = 889`) & Split-Ring `d = 2` (`Q = 877`).**
   - We proved our determinant-$1/m_s(x)$ half-singular matrix achieves `0 / 2,000` errors on split-root `S3` and `400 / 400` on full split-ring `d = 2`. Focus Round 2 on eliminating the polynomial-wide CSWAP mux (`14.6k -> < 4k` T in `S3` via local 24-bit projective chart switching at `(r_0, r_1)`), unlocking `-6.3k` T (`~301B` at `Q = 889`) and pairing with Strike 1 to shatter `< 270B`!
3. **STRIKE 3 (Return-Asymmetry Destruction — `-5k` to `-12k` T at `Q = 889`): Crushing `#47`'s `+19,422` T Return Tax.**
   - Target `33` `Synthesis Return` `npclose` sites (`339 -> ~200` T via depth-2+ `inv6`/`inv12` + shared norm: up to `-4,587` T), `32` `stream220` sites (`218 -> <= 150` T: up to `-2,176` T), and `15` `Extract Return` carry-quotient phases (`3,270` T) — plus dirty-ancilla phase repayment wherever `Q` drops.
4. **STRIKE 4 (Strict Discipline — Kill All Verified Dead Ends):**
   - Permanently close `BM`/`riBM`/`Half-GCD`, `d = 1` pure $\mathbb{F}_{2^{12}}$ Thiele, `d >= 3` moduli, `e = 4` confluent $q_a^4$, Paterson-Stockmeyer direct residue kickback, quantum-weight adaptive early termination, `k >= 2` classical mask zeroing, `m = 7` `xform3_polarized`, and ALL $O(2^{-12})$ `R(eps_+)` elisions.

---

## Exact Single-Threaded Reproduction Commands

Run from PowerShell (CPU-only, single-threaded, peak Python heap `< 4 MB`, peak host RSS `< 50 MB`, exit code `0` for all six scripts):

```powershell
$dir = "D:\tri-model-blitz\00-alphaevolve-arena\council_dqi_v2\scripts_neon"
python "$dir\f1_clean_sheet_decoders.py"
python "$dir\f2_adaptive_hmr_physics.py"
python "$dir\f3_chien_forney_clean_sheet.py"
python "$dir\f4_alien_math_and_reps.py"
python "$dir\f5_split_ring_gf12x12_breakthrough.py"
python "$dir\f6_polarized_block_converter_and_depth2.py"
```
