# Deep-Research Moonshot Dossier: Radical Cross-Disciplinary Hypotheses for VQCC `invsqrt` ($n_p = 10$)

> **Top-Line Summary:** A 37-directory forensic autopsy reveals that our `61,604.7` (`Q=36`) and public `V30` (`58,584`, `Q=36`) circuits are pinned not by the `kickmix` laws of physics ($Q_{\min} = 22$, $R_{\min} \ge 24$), but by eight unchallenged architectural dogmas inside the 3-division family. Cross-mining lattice QCD, astrophysics, number theory, catalytic computing, and measurement-based pebbling yields **12 cross-filtered, mathematically concrete hypotheses** (including cross-track fusions targeting `26k–48k`), each paired with a `< 10`-minute Python falsification test for Fable or Astra.

**Scope:** Hypothesis-only deep research (no circuits built, no files modified in the project tree). All hypotheses are cross-filtered against the unmodified official verifier ([verify_submission_invsqrt.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py)) and all 37 prior `invsqrt` attempts ([DOSSIER_SUB52K.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/DOSSIER_SUB52K.md), [ROUND3_NEON.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND3_NEON.md), [ROUND3_ASTRA.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND3_ASTRA.md), [ROUND3_FABLE.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND3_FABLE.md), [DOSSIER_FABLE52_INVSQRT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_fable52_invsqrt_math/DOSSIER_FABLE52_INVSQRT.md)).

---

## Part 1 — Forensic Boundary Map: Proved Hard Laws vs. Breakable Dogmas

### 1.1 Hard Laws of `kickmix` (Cannot Be Bypassed)

| Hard Law | Quantitative Statement | Primary Source |
|---|---|---|
| **Diagonal-reversible only** | No arbitrary `H`, QFT, QSVT, amplitude amplification, or `Z`-measurement; `HMR` outcomes $\omega$ are pure RNG independent of $x$. Every fixed $\omega$ must pass all `3,133,452` inputs. | [verify_submission_invsqrt.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py) |
| **Exact cost asymmetry** | `X, CX, SWAP, Z, S, CZ` and classically controlled Cliffords (`*_IF`) cost `0`; `T` costs `0.25` T-eq (`CS = 0.75`); `CCX/CCZ/CSWAP` cost **`1.0 × mean execution probability`** across random `HMR` shots; arbitrary `Z_POW` costs `(0.56 log2(1/eps) + 5.3)/4 ≈ 6.8–7.2` T-eq. | [verify_submission_invsqrt.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py#L149-L150) |
| **True rotation floor** | Unconditional arbitrary-angle floor is **$R \ge 24$, $C_{\text{rot}} \ge 158.55$ T-eq** (via Sperner antichain + disjoint intervals). *Note: $R \in [24, 28]$ is still OPEN; $R = 29$ (`196.49` T-eq) is already achieved.* | [ROUND1_ASTRA.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND1_ASTRA.md), [ROUND1_NEON.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND1_NEON.md) |
| **True wire floor** | $3{,}133{,}452 > 2^{21}$ ($\log_2 = 21.58$), so every time-cut must injectively encode $x$ on **$Q \ge 22$ wires**. `x[21] & x[20] == 0` identically (`1,060,852` illegal `22`-bit strings = `25.3%` don't-cares). | [verify_submission_invsqrt.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py#L76-L86) |
| **Clifford+T ceiling** | Hierarchy level $\le 3$ generates only $\frac{1}{8}\mathbb{Z}/\mathbb{Z}$; $99.998\%$ of inputs ($x > 64$) have $1/\sqrt{x} < 1/8$, so `mod 1` saves nothing globally. | [verify_submission_invsqrt.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py#L140-L147) |

### 1.2 The 8 Hidden Shared Dogmas Broken by Our New Hypotheses

Every single one of the 37 prior `invsqrt` attempts kept all eight of these assumptions intact — creating **soft walls** that looked like physics only inside the `NORM -> ROOT -> DIV1 -> DIV2 -> HO -> MAIN -> END` family:

1. **"Normalize `x -> (k, n)` first, compute mantissa, barrel-shift by `k` at `END`"** — costs `210–240` T (`NORM + END`), holds `3–4` persistent `k` wires (`+5k–6.8k` pts), and caused the `280`-rotation streaming failure. Yet the un-normalized word $W_{34}(x) = \lfloor 2^{34}/\sqrt{x} \rfloor$ has $|\frac{dW_{34}}{dx}| \ge 1.548 > 1$ everywhere — **100% injective with `0` `k` wires**!
2. **"Symmetric `U† · D_phase · U` with all `Z_POW`s at one midpoint"** — forces `2×` payment on every arithmetic gate and simultaneous coexistence of all 25 output bits.
3. **"Only use clean `|0>` ancillas; never borrow idle live wires or delete ghosts via `HMR`"** — starved `m <= 6` `HO` at `C = 2` and bloated Midpoint Reflection (`1,149.5` T!) to `Q = 47–67`.
4. **"Non-redundant ripple binary at every cut (carry propagation everywhere)"** — caused the degree-17 2-row bound, the `HO` carry-lift cliff (`83 -> 249 -> 1,204 -> 2,400+` T), and the `Q = 55–82` polynomial output-register wall.
5. **"`HO` must be invertible without reading live `d`"** — created every single "collision wall" (`2,120` on `CR7 Q=35`, `6,022` on `DD6 RPS`, `15,262` on `DD4`), even though given live `d`, reachable `P` values are spaced by $\ge 2^{20}/d^2 \ge 16$ at `m = 6` (`0` collisions — [invsqrt_opus55_newgen_q35/README.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_opus55_newgen_q35/README.md)).
6. **"Keep `x` intact in every non-divider scheme (polynomials/Newton/QROM)"** — immediately forced `Q >= 22 + 26 = 48+` before ancillas ([DOSSIER_INVSQRT_SUB50K.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_paradigm_sub50k/DOSSIER_INVSQRT_SUB50K.md)).
7. **"Factor `1/sqrt(n)` only around a variable odd divisor `d` or variable midpoint `B`"** — never tested sparse power-of-2 preconditioning ($M^2 n \approx 2^{2K}$), elliptic Zolotarev partial fractions, exact 11-bit in-place `isqrt`, or CRT/RNS phase folding.
8. **"Patch `HMR` onto classical circuits at the end instead of designing `HMR`-native / mean-cost-first arithmetic"** — misses Luongo et al. (2024) MBU (`0.5`-T degree-3 `HMR`, leading-zero carry-skip) and `25.3%` don't-care bit-algebra.

---

## Part 2 — Master Triage of the 12 Cross-Filtered "Crazy" Hypotheses

| Tier | ID | Hypothesis (Origin Domains) | Hidden Dogma(s) Shattered | Target `Q` | Target `T_eq` | Projected Score | Main Killer Risk |
|---|---|---|---|---:|---:|---:|---|
| **S** | **M1** | **Spooky-Pebbled & Power-of-2-Preconditioned Midpoint Reflection** *(Quantum Pebbling + Sparse Precond. + Buried `1,149.5`-T Nugget)* | #3, #7 | `30–34` | `1,320–1,480` | **`40k–49k`** | Sparse $M^2 n$ round-trip cost or ghost-exorcism recompute of `B` |
| **S** | **M2** | **Zolotarev/Cayley–Möbius Elliptic Poles + 2-Adic Clock-Delayed `R -> 2^r R mod D`** *(Lattice QCD + Elliptic Approx. + 2-Adic NT)* | #1, #4, #7 | `26–31` | `1,150–1,550` | **`31k–46k`** | Per-step cost (`3k–5k` T/bit) of modular doubling on `k=7..11`-bit poles |
| **S** | **M3** | **Exact In-Place 11-Bit `isqrt` Bijection `M -> (s, r)` + Pure Rational `1/s`** *(Number Theory + Wavelet Lifting)* | #6, #7 | `27–31` | `1,150–1,550` | **`31k–46k`** | Round-trip 11-bit `isqrt` (`~380` T) + 13-bit `-r/(2s^3)` routing |
| **S** | **M4** | **CRT / RNS Phase-Folding Polynomial Oracle (7-Bit Pseudo-Mersenne Moduli)** *(Analytic NT + Residue Number Systems)* | #4, #7 | `29–32` | `1,450–1,800` | **`42k–55k`** | `49–63` `Z_POW`s (`350–447` T-eq) + 7–9 repeated 7-bit QROM/mul passes |
| **S** | **M5** | **Carry-Free Block-Windowed Phase Accumulation + In-Place `x = T(v) + r` Bijection** *(Avizienis / $\Sigma\Delta$ + Reciprocal-Root Lifting)* | #4, #6 | `27–31` | `1,200–1,550` | **`33k–47k`** | Per-window uncompute doubling + `c_1(v)` streaming width |
| **A** | **M6** | **Spooky Pebbling ILP + Khattar–Gidney Conditionally Clean Ancillas + `d`-Assisted `HO` + Montgomery `rem` Erasure** *(Catalytic Computing + Quantum Pebbling + 2-Adic Duality)* | #3, #5 | `28–34` | `1,350–1,580` | **`39k–52k`** | Dirty-wire `2x` adder factor vs `Q`-drop; invertibility of spooky-deleted `v` |
| **A** | **M7** | **Un-Normalized `W_{34}(x)` Direct Bijection & Asymmetric Uncomputation (`U_back ≠ U_fwd†`)** *(Information Theory + Feistel Cryptography)* | #1, #2 | `25–30` | `1,300–1,650` | **`34k–48k`** | Finding a genuinely cheaper inverse (`x = round(2^{68}/W^2)`) or low-T Feistel |
| **A** | **M8** | **Native Base-3 / `3^L`-Scaled Co-Designed Recurrence + Coupled `R ∈ [24, 28]` Phase Lattices** *(Diophantine Approx. + Erdős–Littlewood–Offord)* | #8 | `34–36` | `1,350–1,530` | **`46k–54k`** | Tripled root excursion width vs `-29..-50` T-eq rotation gain |
| **B** | **M9** | **Luongo et al. (2024) MBU + Degree-3/4 `0.5`-T `HMR` + Leading-Zero $k^*$ Skip** *(Measurement-Based Uncomputation)* | #8 | `+0` | `-80 to -220` | **Stacks on all** | `kickmix` classical-expression syntax on `CCX_IF` / `CCZ_IF` |
| **B** | **M10** | **Bipolar `m × n` Zero-AND Multiply (`A ^ b_j`) + Persistent Carry-Save / `(3:2)` Phase Bit-Heap** *(Walsh Arithmetic + FloPoCo)* | #4 | `+0..+1` | `-60 to -180` | **Stacks on all** | Extra carry wires inside `(3:2)` heap unless paired with M6 |
| **B** | **M11** | **`25.3%` Don't-Care Bit-Algebra (`x_21 \| x_20 = x_21 ^ x_20`) + ESOP/SAT Prefix + `[1, 2)` Normalization** *(Reversible Don't-Care Synthesis + GRAPE)* | #8 | `-0..-1` | `-40 to -120` | **Stacks on all** | `e[0]` `1/sqrt(2)` factor must be folded into `v` (not double `Z_POW`s) |
| **B** | **M12** | **Partition-Bounded Surgical `HO` Walsh + `CS`/`CZ` Top-Bit Phasing + `eps`-Slack Co-Design** *(Braess–Hackbusch + Kliuchnikov 2023)* | #4, #8 | `+0` | `-20 to -90` | **Stacks on all** | `(k, q)` coupling on surgical `HO` Walsh; `eps`-slack already tight on Cut 9 |

---

## Part 3 — Detailed Formulation of the 12 Hypotheses

### Tier S — Paradigm-Breaking Moonshots (Target `< 48k`)

#### M1: Spooky-Pebbled & Power-of-2-Preconditioned Midpoint Reflection (Cross-Track Monster Fusion)
* **Origins:** Kornerup, Sadun & Soloveichik, *"The Spooky Pebble Game"* (`arXiv:2110.08973`, 2021); Khattar & Gidney, *"Rise of conditionally clean ancillae"* (`arXiv:2407.17966`, 2024); Astra's buried **`1,149.5`-T** Midpoint Reflection ([invsqrt_astra_reflection_inplace_sub48k/README.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_reflection_inplace_sub48k/README.md)); Neon's `(w-2)`-T `mul3_inplace` ([ROUND3_NEON.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND3_NEON.md)).
* **Exact Mechanism:** Midpoint Reflection $\frac{1}{\sqrt{n}} = \frac{\sqrt{2B - n + \delta^2/n}}{B}$ **already produced a verified `1,149.5`-Toffoli circuit** (`lowtof.kmb`, `-239` T below `V30`, zero `DIV1`, zero `HO`!), failing solely because holding 12-bit variable `B` alongside the 27-bit root bloated `Q` to `47–67`. Two radical ways to crush `Q` down to `30–34`:
  1. **Power-of-2 Sparse Preconditioning:** Precondition $n$ in-place by a sparse 3–4 factor multiplier $M = \prod_i (1 \pm 2^{-s_i})$ using Neon's generalized **`(w - s)`-T carry-pipelined `W <- (2^s ± 1)W mod 2^w`** primitive so $M^2 n \approx \mathbf{2^{2K}}$ (a **constant power of 2**!). Then dividing by $B = 2^K$ is a **`0`-Toffoli wire shift**, eliminating the 12-bit variable `B` register and the final division completely!
  2. **Spooky-Pebbled `B` / `D` Compression:** Because every `kickmix` gate commutes with scalar `HMR` ghost phases $(-1)^{m_B \cdot B(x)}$, `HMR`-delete `B` (or intermediate `D`) right after computing $2B - n + C$, reclaiming **10–12 clean `|0>` qubits** for the root/division, and exorcise the ghost phase later via $B \approx (q^2 + n)/1024$ (replacing the 5,104 brute-force swaps that killed the prior `Q=35` witness!).
* **Why It Breaks `Q=36`:** Starts from a *proven* `1,150`-T algorithm; `32 × (1,220 + 225) = 46,240`.
* **Brutal Self-Critique:** Exact reversible $M^2 n$ without widening beyond 24–26 wires requires careful handling of low shifted-out bits (`M^2 n` grows in bit-length unless $M$ is small/odd and applied cleanly); and in Spooky Reflection, reconstructing `B` algebraically from `(q, n)` must cost `< 200` T to stay ahead of `V30`.
* **First Falsification Test (`< 10 min`):** (a) Test in Python whether 3–4 sparse factors $(1 \pm 2^{-s_i})$ (`s_i ∈ {2..6}`) map all $n \in [2^{20}, 2^{22})$ into $|M^2 n - 2^{2K}| / 2^{2K} \le \varepsilon$ tight enough that midpoint reflection's $\delta^2/(M^2 n)$ staircase stays `<= 2–4` Toffolis; (b) solve the Spooky Pebbling DAG on `lowtof.kmb`'s exact stage widths to check minimum achievable `Q × T_eq`.

---

#### M2: Zolotarev / Cayley–Möbius Elliptic Partial Fractions + 2-Adic Clock-Delayed `R -> 2^r R mod D` Streaming (Cross-Track Monster Fusion)
* **Origins:** Zolotarev (1877) / Chiu et al., Phys. Rev. D **66**, 114502 (2002) [Lattice QCD]; Gawlik, SIAM J. Matrix Anal. Appl. **40**(2) (2019); 2-adic modular doubling automorphism in $(\mathbb{Z}/D\mathbb{Z})^\times$.
* **Exact Mechanism:** Combines two discoveries that solve each other's fatal flaws:
  1. **Elliptic Partial Fractions Obliterate `HO`:** Relative minimax approximation of $x^{-1/2}$ on $[a, b]$ ($\kappa = \sqrt{b/a}$) has exponential error $\delta_p(\kappa) \approx 4 q_Z(\kappa)^p$ with additive positive poles $R_p(x) = c_0 + \sum_j \frac{w_j}{x + \alpha_j}$:
     * **`m = 0` (`0` LUT, entire `[1, 4)`):** `p = 8` (**4 poles**) gives $1.18 \times 10^{-8} < 2^{-24}$ (**5× margin**); **Gawlik** factors `p = 9 = 3 ∘ 3` ($1.0 \times 10^{-9}$) into two composed 1-pole steps!
     * **`m = 3` (`8` bins):** `p = 4` (**2 poles**) passes ($4.86 \times 10^{-8}$); `p = 5` gives $5.1 \times 10^{-10}$ (**115× margin**, allowing dyadic-constrained weights $w_2 / w_1 = a/2^r$ so both poles share ONE `Z_POW` rail!).
     * **`m = 5` (`32` bins on `[1, 2)`):** **`p = 3` (ONE SINGLE POLE)** passes at $9.8 \times 10^{-9}$ (**6× margin**!). Closed-form Cayley–Padé `p = 3` is literally $\frac{1}{3\sqrt{q}} + \frac{8\sqrt{q}}{3(3x + q)}$ (**ZERO pole LUT!**).
     * Truncating the denominator to top `k ≈ 10–11` bits (`M_hi + alpha_j`) + 1 linear correction `-w_j M_lo / (M_hi + alpha_j)^2` keeps $(M_{\text{lo}}/M_{\text{hi}})^2 \le 2^{-24}$.
  2. **2-Adic Parity-Reversible Modular Doubling + Clock-Delayed `2^(-k)` Rail:** For any **odd** `k`-bit denominator $D$ and $R \in \{0, \dots, D-1\}$, $R_j = 2 R_{j-1} \bmod D$ is a **strictly reversible bijection** because $2 R_{j-1}$ is even and $D$ is odd, forcing the quotient bit to be literally the LSB: **`q_j = R_j[0]`** (**ZERO quotient qubits for ANY precision `B = 35`!**). Even better, **`R = 0` is a fixed point**! Initializing `R = 0`, looping global clock `j = 1..35`, injecting `R ^= a` at tick `j = k + 1`, running `R -> 2R mod D` (or radix-4 `4R mod D` using 1-bit `D[1]`, halving steps `35 -> 18`!) unconditionally, and applying **ONE unconditional `Z_POW(2 c 2^-j)` to `R[0]`** shifts `2^(-k)` in **TIME instead of SPACE**: **0 quotient qubits, 0 `24`-wire field, 0 output barrel-shifter, ONLY `35` `Z_POW`s!** (And for dirty telescoping $\frac{c}{D} = c\frac{y+1}{D} - c\frac{y}{D}$ using input bits `y`, `R` needs only **2 clean ancillas**!).
* **Why It Breaks `Q=36`:** Eliminates `HO`, quotient storage, and the `END` barrel-shifter simultaneously (`Q = 26–31`).
* **Brutal Self-Critique:** Radix-2 modular doubling costs `~5k` T/bit (`~175k` T over 35 ticks = `1,225` T for `k=7`, `1,925` T for `k=11` — too high unless radix-4 + `HMR` cuts per-bit cost to `~2.5k–3k` T/bit, and unless `k` stays `<= 8..10`!). Also `w_j(q)` depends on `q` when `m > 0`, requiring `w_j(q)` to be injected as numerator `a` (not baked into `Z_POW`).
* **First Falsification Test (`< 10 min`):** (a) Fit Remez Zolotarev poles for `m=0 (p=8)`, `m=3 (p=4,5 dyadic weights)`, and `m=5 (p=3)` + `M_hi` truncation (`k=9..12`) over all `3.13M` inputs; (b) count exact `CCX + HMR` Toffolis per step of radix-2 and radix-4 `R -> 2^r R mod D` with clock-delayed `k`-injection for `k = 6..11`.

---

#### M3: Exact In-Place 11-Bit `isqrt` Bijection `M -> (s, r)` + Pure Rational `1/s` Reduction
* **Origins:** Classical quadratic-residue lifting ($M = s^2 + r$, $|r| \le s$); Daubechies & Sweldens (1998); Bhaskar et al. (2016) / Muñoz-Coreas & Thapliyal, ACM JETC **14**(3) (2018).
* **Exact Mechanism:** Transform normalized 22-bit $M \in [2^{20}, 2^{22})$ **in-place** using **only `+1` ancilla (`23` wires total!)** into centered integer root and remainder:
  $$s = \operatorname{round}(\sqrt{M}) \in [1024, 2048] \text{ (10 var. bits)}, \qquad r = M - s^2 \in [-s, +s] \text{ (12 signed bits)}.$$
  Universally across ALL `3,133,452` inputs, $|r / s^2| \le 1/s \le 2^{-10}$! Thus:
  $$\frac{1}{\sqrt{M}} = \underbrace{\frac{1}{s}}_{\text{pure rational, 10b}} - \underbrace{\frac{r}{2 s^3}}_{\text{13 bits only!}} + \underbrace{\frac{3 r^2}{8 s^5}}_{\text{3 bits (32-entry LUT)!}} - \underbrace{\frac{5 r^3}{16 s^7}}_{\le 2^{-31.7}\text{ = ZERO!}}$$
  * `HO` cubic/quartic vanish completely (`200×` below tolerance).
  * Quadratic term is a **3-bit, 32-entry LUT** (`~32` T, zero multipliers).
  * Leading `1/s` is **purely rational** on 10 variable bits (`s = 32 s_hi + s_lo` -> Euler–Goldschmidt $\frac{1}{32 s_{\text{hi}}}(1 - v)(1 + v^2)$ with `5–6`-bit `s_hi` and `5`-bit squaring, OR kicked directly via **M2's clock-delayed `R -> 4R mod s`** if `s` is odd-folded!).
  * Linear `-r/(2s^3)` needs only 13 bits, kicked via **M5's windowed carry-free phase accumulation**.
* **Why It Breaks `Q=36`:** Compresses the nonlinearity *inside `x`'s own 22 wires* (`Q = 27` after `NORM + isqrt`), destroying `HO` and removing all irrational `sqrt(q)` tables (`Q = 27–31`, projected `31k–46k`).
* **Brutal Self-Critique:** Round-trip 11-bit in-place `isqrt` costs `~350–450` T upfront before kicking a single phase bit; if `1/s` + `-r/(2s^3)` + `2^(-k)` routing exceeds `~950` T, total `T` lands around `~1,400`, needing `Q <= 30` to decisively beat `50k`.
* **First Falsification Test (`< 10 min`):** Verify exact error of `1/s` (5/6-bit Chebyshev-tweaked Euler), 13-bit `-r/(2s^3)`, and 3-bit quadratic LUT on all `3.13M` inputs in Python; count exact `HMR` Gidney-adder Toffolis for 11-step in-place `isqrt` at `Q <= 28`.

---

#### M4: CRT / RNS Phase-Folding Polynomial Oracle (Zero Division, Zero `HO`, 7-Bit Pseudo-Mersenne Arithmetic)
* **Origins:** Garner (1959); Szabo & Tanaka (1967); Beauregard (2003); Roetteler et al. (2017). *Note: Track 1's prior dismissal ("CRT cannot divide") is completely bypassed because degree-2 Chebyshev on `m=6` (`[1, 2)`) has ZERO divisions!*
* **Exact Mechanism:** On `m = 6` (`64` bins on `[1, 2)`), degree-2 Chebyshev hits $2^{-24.7} < 2^{-24}$ (**0 divisions, 0 `HO`**). Expressing the scaled exact integer polynomial as $P(x) / M$ with $M = \prod_{i=1}^r m_i$ pairwise-coprime 7-bit pseudo-Mersenne odd moduli (`{127, 125, 121, 119, 113, 109, 107}`, product $2^{48.2}$; or 9 moduli -> $2^{61.4}$):
  $$\exp\left(2\pi i \frac{2^{10-k} P(x)}{M}\right) = \prod_{i=1}^{r} \exp\left(2\pi i \frac{c_i \cdot (2^{10-k} P(x) \bmod m_i)}{m_i}\right).$$
  * Compute **one 7-bit modulus $m_i$ at a time** inside a **single 7-qubit register** (`Q = 29–32`, zero carries above 7 bits!), kick 7 `Z_POW(2 c_i 2^b / m_i)` gates, uncompute to `|0>`, reuse the same 7 qubits for $m_{i+1}$.
  * For $m_i = 127 = 2^7 - 1$, multiplying by $2^{10-k} \bmod 127$ is a **`0`-Toffoli cyclic bit-rotation**!
  * **Hybrid Compression:** Split the tiny 10-bit quadratic term $A_2 \delta_{\text{hi}}^2$ out of RNS into binary so the linear RNS only needs $M \approx 2^{50}$ (**7 moduli**, cutting rotations from `63` to `49` and Toffolis by `25%`!).
* **Why It Breaks `Q=36`:** Completely alien paradigm — zero divisions, zero `HO`, zero 24-bit registers (`Q = 29–32`).
* **Brutal Self-Critique:** `49–63` `Z_POW`s cost `350–447` T-eq (`+115..+210` over `V30`), AND running `7–9` sequential 7-bit QROM + modular multiplies must stay `< 130` T/modulus to beat `50k`.
* **First Falsification Test (`< 10 min`):** Fit exact integer Chebyshev coefficients for the 7-modulus linear-RNS + 10-bit binary-quad split over all `3.13M` inputs; verify zero `mod 1` wraparound and benchmark exact Toffoli cost of `x mod m_i` + Berry `HMR` 64-entry 7-bit QROM + 7-bit modular multiply.

---

#### M5: Carry-Free Block-Windowed Redundant-Radix Phase Accumulation + In-Place `x = T(v) + r` Reciprocal-Root Bijection
* **Origins:** Avizienis (1961); Schreier & Temes, *Delta-Sigma Converters* (2005); Häner et al., `arXiv:1805.12445` (2018); Gidney windowed arithmetic (`arXiv:1905.07682`).
* **Exact Mechanism:** Two synergistic pieces that resurrect division-free polynomials at `Q = 27–31` (bypassing Track 1's `Q = 55–82` polynomial wall and Track 1's bit-by-bit carry-save rotation explosion):
  1. **In-Place Reciprocal-Root Bijection `x = T(v) + r`:** Choose 7–8 bit centered $v = \text{round}(C/\sqrt{x})$ and exact anchor $T(v) = \text{round}(C^2/v^2)$. Subtracting $T(v)$ from `x` in-place via a 128-entry Khattar–Gidney dirty QROM **deterministically zeroes the top 6–7 bits of `x`**, packing `(v, r)` into **`23–24` wires total**, with **ZERO `c_0(v)` table** ($c_0$ IS $v$ itself!) and cubic term $\le 2^{-22.7}$ (`3` bits!).
  2. **Block-Windowed Carry-Free Phase Accumulation:** To kick $\sum_{m=1}^M P_m(x)$ across 35 bit-weights without a 35-bit sum register, split into $B = 6$ sequential windows of width $w = 6$ bits inside **ONE `9–10`-qubit accumulator `A`**. Accumulate only the $w$-bit slice of each $P_m$ falling in window $b$, **kick `Z_POW` on ALL `10` bits of `A`** (top carry bits overlap in weight with window $b+1$ and add *identically* in phase with **ZERO cross-window carry chain!**), uncompute `A`, repeat! Costs only `+15` extra `Z_POW`s (`+106` T-eq total across all 6 windows — NOT per row!) to save **`25` ancilla qubits**!
* **Why It Breaks `Q=36`:** Destroys `DIV1 + DIV2 + HO` AND the `Q = 55–82` output-register wall simultaneously (`Q = 27–31`, projected `33k–47k`).
* **Brutal Self-Critique:** Uncomputing `A` per window doubles local additions unless `HMR` absorbs ~50%, and streaming `c_1(v)` (`17` bits) into 6 windows without holding `c_1(v)` (`+17` qubits) requires 4–6 chunked passes of 128-entry QROM (`~500` T) OR computing `c_1(v) = v^3/(2C^3)` on the fly from 8-bit `v`.
* **First Falsification Test (`< 10 min`):** Sweep window width `w ∈ {4, 5, 6, 8}` and `M ∈ {64, 96, 128}` in a cycle-accurate Python estimator for `x = T(v) + r` + NAF coefficients + Gidney `HMR` adders to check the true `(Q, T_eq, Score)` Pareto frontier.

---

### Tier A — Structural Space/Gate Crushers (Target `39k–54k`)

#### M6: Spooky Pebbling ILP + Khattar–Gidney Conditionally Clean Ancillas + `d`-Assisted `HO` + Montgomery-Dual Remainder Erasure
* **Origins:** Kornerup, Sadun & Soloveichik (`arXiv:2110.08973`, 2021); Khattar & Gidney (`arXiv:2407.17966`, 2024); Takahashi–Tani–Kunihiro (`arXiv:0910.2530`, 0-ancilla adder); Meuli et al. (DAC 2019); Opus 5.5 `d`-assisted `HO` injectivity ([invsqrt_opus55_newgen_q35/README.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_opus55_newgen_q35/README.md)).
* **Exact Mechanism:** Attacks the exact four bottlenecks that killed `m <= 6` (`Q = 33–35`) and `RPS`:
  1. **Spooky Pebbling:** `HMR`-delete temporarily idle registers (e.g. `v` or `DIV1` remainder) to hand `6–11` **genuinely clean `|0>` qubits** to `HO`, exorcising the ghost phase $(-1)^{m_A \cdot A}$ later (`0` T if `A` is reconstructed; `50%` expected T on 1-bit parity otherwise).
  2. **Khattar–Gidney Conditionally Clean / Dirty Borrowing:** Inside `HO`/`DIV`/`MAIN`, pair `1` clean wire with `6–10` idle live data wires (`k`, `v`, untouched `reg`) for `2n - 3`-T laddered comparators/carry-lifts and TTK `0`-ancilla in-place adders into `reg` — ending `C = 2` starvation forever.
  3. **Exact Montgomery-Dual Remainder Erasure:** In any Euclidean division $2^p r_0 = q \cdot s + \text{rem}$ with $0 \le \text{rem} < s < 2^w$ and $p \ge w$, **unconditionally for even AND odd $s$**: $\text{rem} = (-q \cdot s) \bmod 2^w$. One lower-triangular mod-$2^w$ multiply-add (`~25–60` T) deterministically zeroes all `w` qubits of `rem` to `|0...0>`!
  4. **`d`-Assisted `HO` Uncomputation:** Given live `d`, reachable `P` values are spaced by $\ge 2^{20}/d^2 \ge 16$ (`m = 6`), so `round(P + C(P))`, `RPS-1/2`, and `9/4`-scaling all have **`0` collisions** — reopening `m = 6` `Q = 34–35` and `RPS-1/2`!
* **Brutal Self-Critique:** Spooky-deleting `v` requires `v` to be reconstructible from `reg` before `DIV^dagger` (must cost `< 250` T); dirty-wire laddering costs `~2×` clean `HMR` adders; and Montgomery erasure only applies where an explicit `w`-bit `rem` coexists with `q` (must inspect `V30`/`DD6` cuts).
* **First Falsification Test (`< 10 min`):** (a) Solve a 10-node exact Python ILP for Spooky Pebbling on `V30`/`DD6`/`CR6` stages minimizing `Q × T_eq`; (b) test Khattar–Gidney `1`-clean + `4`-dirty carry-lift + `d`-assisted `HO` on the previously failing `m = 6` `HO` subcircuit.

---

#### M7: Un-Normalized `W_{34}(x) = floor(2^{34}/sqrt(x))` Direct Bijection & Asymmetric Uncomputation (`U_back ≠ U_fwd†`)
* **Origins:** Track 1 Blind-Spot Cartography (Assumptions #1 & #2) + Feistel reversible cryptography.
* **Exact Mechanism:**
  1. **Zero-`k` Injective Target:** At $x_{\max} = 3{,}133{,}452$, $|\frac{d}{dx}(2^{34} x^{-1/2})| = 1.548 > 1$, so the un-normalized phase integer $W_{34}(x) = \lfloor 2^{34}/\sqrt{x} \rfloor$ is **strictly decreasing and 100% injective on all `3.13M` inputs with `0` `k` wires and `0` barrel-shifter**. Computing or streaming bits directly in absolute phase-weight coordinates $2^{-w}$ emits each `Z_POW(2^{-w})` **once**, sidestepping the `280`-rotation streaming wall.
  2. **Asymmetric Uncomputation (`U_back ≠ U_fwd†`):** `kickmix` only requires `U_back` to restore `x` on legal inputs — it does **NOT** require `U_back = U_fwd†`! Going *backward* from $Y \approx 2^{26}/\sqrt{n}$ to $n = \operatorname{round}(2^{52}/Y^2)$ needs **NO square root** (only squaring + 1 division, or an inverse-cheap Feistel/Newton verification step!). If a forward approximation computes `(v, Y)` cheaply and a *different* backward map restores `x` cheaper than reversing `DIV1+DIV2+HO`, we break the `2×` symmetry tax.
* **Brutal Self-Critique:** Computing $W_{34}(x)$ without normalizing first still spans 11 octaves (hard to approximate cleanly without `k`), and computing `2^{52}/Y^2` backward has a `26`-bit `Y` (wide divisor unless `v` splits it as `Y = Y_0(v) + delta_Y`, which brings back short division). Still, **0** asymmetric uncomputation designs have ever been tested!
* **First Falsification Test (`< 10 min`):** Check whether reversing `(v, Y) -> (v, n)` via `n = round(2^{52}/Y^2)` expanded around `Y = 2^{19}/d + delta_Y` (polynomial in `delta_Y`, **ZERO divisions** because `n ≈ d^2 - 2 d^3 delta_Y + 3 d^4 delta_Y^2`!!) costs fewer Toffolis than `MAIN^dagger + HO^dagger + DIV2^dagger + DIV1^dagger` (`~736` T)! *(Wait — notice that $n = 1/y^2$ around $y_0 = 1/d$ is a **FINITE POLYNOMIAL / RATIONAL WITH SMALL INTEGER $d^2$** — worth checking immediately!)*

---

#### M8: Native Base-3 / `3^L`-Scaled Co-Designed Recurrence + Open `R ∈ [24, 28]` Phase-Lattice Frontier
* **Origins:** Neon's Erdős–Littlewood–Offord Ternary Pascal Tower ([ROUND1_NEON.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND1_NEON.md)); Astra's exact quadratic-cancelling $\sqrt{a^2 + 3\delta}$ ([ROUND1_ASTRA.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND1_ASTRA.md)) + `5–6`-T `L2` / `15`-T `L3` converters ([ROUND2_CRITIQUE_ASTRA.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND2_CRITIQUE_ASTRA.md)).
* **Exact Mechanism:**
  1. **Native `3^L`-Scaled Arithmetic:** Neon proved `R = 29` (`196.49` T-eq, `-42.6` T-eq below `V30`!), and Fable proved `L1` saves **`-29` T-eq for `1` Toffoli** whenever the arithmetic natively produces a `1/3`-scaled word (as in Astra's $\sqrt{a^2 + 3\delta}$, which ALSO shrinks `HO` by **$130\times$**!). Previously abandoned because Astra used a `58`-T tripler — now `mul3_inplace` cuts tripling in half (`15–23` T!), and `d`-assisted `HO` removes the `9/4`-scaling collision wall!
  2. **Attacking the Open `R ∈ [24, 28]` Gap:** Astra's true lower bound is **`R = 24` (`158.55` T-eq)**, leaving `66–80` T-eq (`2,400–2,900` pts!) between `V30` (`239` T-eq) and the floor. Designing a **coupled `(k, m)` non-positional phase lattice** (mixed radix `2/3/5` or LLL-optimized angles whose subset-sum density tracks $1/\sqrt{x}$'s true $\theta^{-1}$ envelope instead of Ternary Tower's $\theta^{-0.631}$) has NEVER been attempted.
* **Brutal Self-Critique:** Non-positional subset-sum lattices require a cheap reversible encoder (`<= 30` T) or they eat the `30–70` T-eq rotation savings.
* **First Falsification Test (`< 10 min`):** (a) Re-price Astra's $\sqrt{a^2 + 3\delta}$ + non-uniform 96-piece grid + `mul3_inplace` + `L2/L3` tower; (b) run an LLL / mixed-radix `(2, 3, 5)` covering-code LP on `3.13M` inputs to test whether `R = 26..28` (`172–190` T-eq) is achievable with a structured balanced encoder.

---

### Tier B — Universal Force Multipliers (Stack on `V30` AND on Tier S/A)

* **M9 — Luongo et al. (2024) MBU (`arXiv:2407.20167`) + Degree-3/4 `0.5`-T `HMR`:** Uncompute any $k$-input `AND` or degree-3 ANF ancilla via `HMR + C^{k-1}Z_IF(m)` for **`(k-2)/2` expected Toffolis** (`k=3: 0.5` T vs `2.0` T!), exploit exact degree-2 `HMR` (`0.0` T!) on muxes and squaring bits `z_0..z_3` (`z_4 = 0.5` T!), and apply Luongo's **leading-zero $k^*$ carry-skip** (skipping carries above the MSB `1` of random `HMR` transcript `m`). *Test (`< 10 min`):* Audit Cut 9's `.kmx` for every `3+`-control, mux, square, and adder uncomputation block; check `kickmix`'s classical-condition syntax on `CCZ_IF`/`CCX_IF`.
* **M10 — Bipolar `m × n` Zero-AND Multiply (`A ^ b_j`) + Persistent Carry-Save / `(3:2)` Phase Bit-Heap:** Generalize our already-used bipolar squaring to general `m × n` multiply-accumulate (`m` free `CX(b_j, A[i])` + uncontrolled add `acc += (A << j)` + undo `CX`s = **`2×` multiplier cut, `+0` qubits!**), and pass `HO` + `MAIN` cross-terms in persistent carry-save / `(3:2)` Gidney bit-heap form (`1` T fwd, `0` T `HMR` rev) into `MAIN`/`END`. *Test (`< 10 min`):* Count exact Toffoli delta on `DIV1`/`DIV2`/`HO` or M3/M5 multipliers.
* **M11 — `25.3%` Don't-Care Bit-Algebra (`x_21 | x_20 = x_21 ^ x_20`) + ESOP/SAT Prefix + `[1, 2)` Single-Bit Normalization:** Replace `x_21 | x_20` with 1 free `CX`, exploit `x_20 == 0` as a conditionally clean ancilla whenever `x_21 == 1`, run ESOP/SAT synthesis on `NORM` + coarse `ROOT`/`v` with the exact `1,060,852` don't-care mask, and test `[1, 2)` normalization (`m_21 == 1` reclaimed as clean `|0>` ancilla pays for `e[0]`, cutting cubic error `8×`!). *Test (`< 10 min`):* Run PySAT/ESOP minimizer on `NORM` + `v`-seed with vs without don't-cares.
* **M12 — Partition-Bounded Surgical `HO` Walsh + `CS`/`CZ` Direct Top-Bit Phasing + `eps`-Slack Co-Design:** Directly phase weight-$2^{-1}$ products with free `CZ` and weight-$2^{-2}$ products with `0.75`-T `CS` (`0` ancillas); test `L_inf` sparse Walsh *only* on high-`x` / `(k, q)`-decoupled `HO` residuals (integer partition bound: `7` terms @ 9 bits, `27` terms @ 12 bits); and audit `eps`-slack sensitivity (`+4.6` T-eq per lost slack bit across all 33 `Z_POW`s). *Test (`< 10 min`):* Run `L_inf` Walsh count on `m=4,5` decoupled `HO` and inspect Cut 9's top-10 worst-`x` slack profile.

---

## Part 4 — Cross-Filtering Corrections (Dead Ends Explicitly Rejected)

To prevent Fable and Astra from wasting time on already-closed traps surfaced by individual tracks:
1. **Global Braess–Hackbusch Walsh-Hadamard (Track 2 H5 global):** **REJECTED.** Track 1 proved $1/\sqrt{m}$ is non-sparse in $\mathbb{F}_2$ (`800` terms on 10b `[1, 4)` before `2^k`; leading `2^k/(4d)` alone needs $\ge 471$ paid characters). Retained *only* as surgical decoupled `HO` check (M12).
2. **Moroz–Walczyk Magic Constant + Unstored Newton (Track 2 H7):** **DEMOTED / REJECTED.** Track 1 already showed Quake-III magic seed + 1–2 Newton/Halley/Householder steps blows up to `Q >= 47` (`> 90k`), and Track 2's own self-critique confirmed `22 + 4 + 13 = 39 > 36` qubits *before* computing `x * y_1^3`.
3. **Track 3's "`n_rot >= 32` is proved impossible" claim (Track 3 H8 #4):** **CORRECTED.** Track 1 proved `R = 29` (`196.49` T-eq) is already real via Neon's Ternary Tower, and Astra's true lower bound is `R >= 24` (`158.55` T-eq).
4. **Track 2's "`x < 64` stripping cuts `k` from `4 -> 3` wires" (Track 2 H8 #2):** **CORRECTED.** Our certified `Cut 9` ([DOSSIER_SUB52K.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/DOSSIER_SUB52K.md)) *already* runs `3` live `k` wires (`CODE = (0, 1, 2)` + `SMALL_N`) through `DIV2`/`MAIN`/`END`. Only the `x[21] ^ x[20]` don't-care algebra and `[1, 2)` normalization survive into M11.
5. **Track 3's Bipolar Squaring for `m <= 6` `HO` (Track 3 H4):** **REFINED.** `#44` `FIVE` and Neon's Round 3 `Folded Triangular Walsh HO` already used $\sigma_i\sigma_j = 1 - 2(b_i \oplus b_j)$ for squaring — the *genuinely new* piece retained in M10 is **bipolar general `m × n` multiply (`A ^ b_j`)** + **dirty-wire carry-lifts (M6)**.

---

## Part 5 — Recommended Falsification Playbook for Fable & Astra (Zero-Build Sprint)

Every test below takes **`< 10` minutes in Python** and cleanly kills or validates a moonshot before a single `.kmb` gate is emitted:

1. **Wave 1 (Highest Expected Value — 30 min total):**
   * **M1 (`lowtof.kmb` Spooky Pebbling + Power-of-2 Sparse Preconditioning):** Can `1,149.5`-T Midpoint Reflection run at `Q = 30–34`?
   * **M2 (Zolotarev `m=0/3/5` + `M_hi` truncation + radix-4 `R -> 4R mod D` clock-delayed `2^(-k)` cost):** Can 1–2 elliptic poles + zero-quotient streaming beat `45k`?
   * **M6 (Spooky Pebbling ILP on `V30`/`DD6` + Khattar–Gidney dirty `m=6` `HO` + `d`-assisted `HO`):** Immediate test of whether `Q = 28–34` opens inside the proven divider family.
2. **Wave 2 (Alien Paradigms — 30 min total):**
   * **M3 (11-bit in-place `isqrt` `M -> (s, r)` + pure rational `1/s`):** Exact error + `isqrt` round-trip Toffoli count.
   * **M5 (Block-windowed carry-free phase accumulation `w=4..8` + `x = T(v) + r`):** Exact Pareto frontier of `(Q, T_eq)`.
   * **M4 (7-modulus linear RNS + 10-bit binary quad):** Exact per-modulus Toffoli benchmark.
3. **Wave 3 (Asymmetric & Force Multipliers — 20 min total):**
   * **M7 (Asymmetric polynomial inverse `n = 1/y^2` around `1/d` vs `736`-T reverse pass)** + **M8 (`3^L`-scaled `mul3_inplace` + `R ∈ [26, 28]` LLL lattice)** + **M9/M11 (`kickmix` `CCZ_IF` degree-3 `HMR` audit + `25.3%` don't-care ESOP on `NORM`)**.

---

## Part 6 — Unresolved Questions & Open Conflicts

1. **`kickmix` classical-logic expressiveness for Luongo MBU (M9):** Does `kickmix` allow `CCX_IF`/`CCZ_IF` conditioned on arbitrary classical Boolean functions of multiple `HMR` bits (needed for leading-zero $k^*$ carry-skip), or only single `HMR` bits? (Single-bit `HMR` still enables `0.5`-T degree-3 `CCZ_IF` and MSB-bit skip.)
2. **Exact `V30`/`DD6` register entropy at peak `Q` (M6):** Does `V30`'s in-place `DIV` leave an explicit `w`-bit remainder slice erasable by Montgomery duality (`rem = (-q*s) mod 2^w`), or is `rem` already folded into `reg`?
3. **True cost of radix-4 `R -> 4R mod D` in `HMR` gates (M2):** Track 2 estimated `~5k` T/bit for radix-2; whether radix-4 + Gidney `HMR` hits `~2.5k–3k` T/bit decides whether M2 lands at `32k` or `62k`.
4. **Invertibility cost of Spooky-deleting `v` (M1/M6):** Reconstructing `v` (7 bits) or `B` (12 bits) from downstream quotient bits before running `DIV^dagger` has never been priced in gates.
