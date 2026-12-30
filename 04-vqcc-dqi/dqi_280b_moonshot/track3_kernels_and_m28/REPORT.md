# Track 3 Report: M28/3fb3 S1+S3 Audit, Confluent Hoist Limits, and Depth-2+ Non-Bilinear Kernel Forge

**Workspace:** `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_280b_moonshot\track3_kernels_and_m28\`  
**Master Verification Script:** `probe_m28_kernels.py` (executes cleanly, exit 0, writes `verified_summary.json`)  
**Supporting Scripts & C++ Solvers:** `probe_s3_m28.py`, `probe_s1_m28.py`, `probe_inv6_and_kernels.py`, `probe_inv6_construct.py`, `forge_inv6.cpp`, `forge_inv6_chain.cpp`, `forge_inv6_15.cpp`, `forge_inv6_16.cpp`, `forge_depth2_quad_and_gf4.cpp`, `forge_inv6_nonnorm.cpp`  
**Score Formula:** `Score = 1.1912604648115832 * Q^2 * mean_T`

---

## Executive Summary

| Baseline / Evidence | Status | Q | Total `mean_T` | Score (B) | Notes |
|---|---|---:|---:|---:|---|
| **`#76` (`source76`)** | `CERTIFIED` | 889 | 325,266.92 (`325,796` static) | **306.2317 B** | 0 errors / 307,200 official shots |
| `M28` ledger (4-stage sum) | External evidence | 900 | 316,654.39 (315,614.2 implied) | 305.55 B (304.54 B proj.) | 1,024 streaming checks; parser-rejected; `-1,040.2 T` ledger discrepancy |
| `3fb3bafb43fe` (`jakedamico`) | External evidence | — | S3 = 81,484 (`39,177 + 42,307`) | — | Monic 35-word scalar half-deg Euclid (incompatible w/ `#76`'s 36-word projective ABI) |

**Three headline conclusions (all bit-exact verified):**
1. **Mission 1 (S3 `< 82k T`):** Reconciled `#76`'s exact `88,959 T` static S3 gate-for-gate. Proved & verified a brand-new **Two-Sided `{0, inf}` Degree-2 Rank-2 Schur Bezout** converter (`100/100` random bit-exact; `1,982/2,000` RS(4095,4025) `w=35`), then **honestly falsified it** (`39,202 T` forward core vs `#76`'s `37,322 T` + `0.90%` pivot-zero rate). Quantified **Split-Root `fwalk`** (`70,255 T` unguarded at `k=8`, `PROJECTED`), but proved its `0.85%–12.85%` `D(gamma)=0` collisions and `0.10%–0.78%` pivot zeros are unmeasurable quantum predicates whose coherent guards destroy the savings. Verified quadratic-`fwalk` cuts at `Q = 900–910` recover `~2,340 T` (`PROJECTED`), leaving `~3.8k T` of M28's unverified `82,789 T` ledger unaccounted for without an interface/stage-boundary shift or unguarded assumptions.
2. **Mission 2 (S1 + Terminal `-5,852 T` Forward Gap):** First, forensic audit of M28's stage ledger shows `#76` S2 (`63,820 T`) is ALREADY `-3,541 T` cheaper than M28 S2 (`67,361 T`), so the **combined `S1 + S2` gap is only `2,672 T`** (`192,375` vs `189,703 T`) — most of the apparent `~5.85k T` forward S1 gap is a stage-boundary / return-asymmetry trade (`#76`'s S1 return excess `+5,485 T` is `-5,491 T` better than M28's `+10,976 T`!). Second, discovered and bit-exact verified (`100/100`) **`hoist6` (`k = 6: B0, A1, B1, A2, B2, A3`, `deg H_6 = 5`, `deg T_1 = 4`)**, proving it saves `-892 T` net both ways (`VERIFIED` cost model) ONLY at `Q = 936` (`+10.85%` `Q^2` penalty = `+35.3k T`-eq. loss!) — proving **`#76`'s `hoist5` (`k = 4`, `Q = 888`) is the exact optimal hoist depth for `Q <= 900`**. Also proved multiplicity `m >= 3` confluent nodes cannot compress into 1 carry register, and verified Terminal `PB` (`z = inf`) 4-step hoist (`100/100`, `0 T` net).
3. **Mission 3 (Depth-2+ Non-Bilinear Kernels):** Proved **UNCONDITIONALLY AT ARBITRARY DEPTH** (`0/651` alternating rank-2 forms + constant-1 check) that **`MC(Wronskian(GF(8))) == 7`** (closing depth-2+ `Wronskian(GF(8)) < 7` permanently!). Discovered & verified exact **8-AND 1-layer circuits for `x^5`/`x^{20}` and `x^3` in `GF(64)`**, an **8-AND polarized `N_{64/4}(x) = x^{21}`**, a **6-cross-AND polarized `Wronskian(GF(8))` witness with `(self_a, self_b) = (3, 2)`**, `((x^5)^5)^5 = x^{-1}`, and the `GF(8)` theorem `Q_w(w) \subset \text{span}(N, w)`. Exhaustive C++ `2^{15} \times 2^{15}` GF(2) nullspace scans across **15 distinct 6-AND norm bases** proved **`0` zero-residue gates exist** for `6 + 3 + 6 = 15` norm-first `inv6` (`VERIFIED`), and even a hypothetical non-norm `15`-AND `inv6` saves only `-284 T` (71 sites) to `-808 T` (all 209 sites in `#76`).

**Strategic Conclusion for `<= 280 B`:** Incremental kernel cuts and `Q = 900` S1/S3 edits on `#76` **cannot** reach `<= 280 B` (widening `889 -> 900` loses `+2.49%` = `+8,100 T`-eq. in `Q^2` before saving a single gate!). Reaching `< 295 B` and `<= 280 B` **requires combining `Q`-width compression (`Q = 865–876`) with radical S1+S3/Chien algorithmic redesign**.

---

## Mission 1: Cracking the `< 82k T` S3 Converter (`#76`: `88,927 T` mean / `88,959 T` static)

### 1.1 Exact `#76` S3 Gate Reconciliation (`VERIFIED`, 0-diff in `probe_m28_kernels.py` & `probe_s3_m28.py`)

| S3 Component (`fwalk_unified`) | Forward (T) | Return (T) | Total (T) | Status / Mechanism |
|---|---:|---:|---:|---|
| `div_restore` (8 quadratic frames) | 12,440 | 13,424 | 25,864 | `CERTIFIED` (`source76`) |
| `xform_C_E` (`99m` polarized) | 9,324 | 9,324 | 18,648 | `CERTIFIED` (`source76`) |
| `two_rows` (`64m` / 2 rows) | 1,344 | 1,344 | 2,688 | `VERIFIED` (exact `1,344`) |
| `xform3_pol` (`95m + 240` for `m=9,11,13,15`, `99m` for `m=7`) | 5,520 | 5,520 | 11,040 | `VERIFIED` (exact `5,520`) |
| `direct_cross` (`held_pencil`) | 6,600 | 6,600 | 13,200 | `VERIFIED` (exact `6,600`) |
| `centre_leaf` (base case) | 2,094 | 2,106 | 4,200 | `CERTIFIED` (`source76`) |
| `final_cells` (8 Hermite terminal cells) | 2,445 | 6,480 | 8,925 | `VERIFIED` (`8 x 810 = 6,480` ret; `+4,035 T` ret asym!) |
| `border_ext` (`border` + `ext`) | 2,154 | 2,240 | 4,394 | `CERTIFIED` (`source76`) |
| **TOTAL S3 (static)** | **41,921** | **47,038** | **88,959** | `CERTIFIED` (`88,927` dynamic mean) |

### 1.2 New Algebraic Construction & Honest Falsifier: Two-Sided `{0, inf}` Degree-2 Rank-2 Schur Bezout -> `K`

Inspired by `s3_exact_direct_euclid.py` (1-cofactor zero-Hermite-jet identity killing `final_cells` + `reverse_pair`), we derived a **degree-2 drop** two-sided Schur Bezout recursion eliminating both `t = 0` and `t = inf` at each level:
$$C(t) = \frac{A(t) + (r_0 + r_\infty t) B(t)}{t}, \qquad E(t) = \frac{B(t) + (q_0 + q_\infty t) C(t)}{t},$$
$$\operatorname{Bez}(A, B) = r_\infty\, b b^T + q_0\, c c^T + \operatorname{shift}_{1,1}\!\big(\operatorname{Bez}(C, E)\big),$$
where $D(t) = A(t^2) + t B(t^2)$ (degree $35$, $\deg A \le 17$, $\deg B \le 17$) descends 8 levels to produce the exact 1-cofactor zero-Hermite-jet vector $K$ satisfying $D' K \equiv N \pmod D$.

- **Algebraic Verification (`VERIFIED`, `probe_m28_kernels.py` & `probe_s3_m28.py`):** `100/100` random bit-exact (`199/200` in `probe_s3_m28.py`), and `1,982/2,000` (`4,954/5,000`) on genuine RS(4095,4025) `w=35` error locators.
- **Honest Falsifier (DO NOT BUILD):**
  1. **Core T-count loses to `#76`:** Even with optimal `95m + 120` 3-row polarized updates (1 linear + 2 constant), the forward Schur Bezout core alone costs **`39,202 T`** (`PROJECTED`) vs `#76`'s `fwalk` polynomial core **`37,322 T`** (`CERTIFIED`, excluding `final_cells + border`), because computing `b . Z` and `c . Z` dot products costs `11,424 T` vs `#76`'s `direct_cross = 6,600 T` — PLUS in-place `Z -> K` storage overhead!
  2. **Pivot-zero obstruction:** `0.90%–0.92%` (`~940` shots per `102,400`) hit $B_{\text{lead}} = 0$ or $C_0 = 0$ at one of the 8 levels.

### 1.3 Split-Root `fwalk` Audit & Quantum Escrow Obstruction

Replacing `k` irreducible quadratic places $q_i(t)$ in `#76`'s `fwalk` with split places $(t + r_{2i})(t + r_{2i+1})$ replaces each `GF(2^24)` L-div (`~3,530 T` both ways) with two `GF(2^12)` scalar divs (`~1,402 T` both ways), saving `-2,128 T/place` plus `-60 T` per `update_residues` pair (`VERIFIED` algebraic count in `probe_s3_m28.py`):

| Split Places `k` | Unguarded S3 Total (`PROJECTED`) | Delta vs `#76` | `D(gamma) = 0` Root Collision (`VERIFIED`) | Pivot-Zero Rate (`VERIFIED`) |
|---:|---:|---:|---:|---:|
| `k = 0` (`#76`) | `88,959 T` (`CERTIFIED`) | `0 T` | `0.000%` | `0.000%` |
| `k = 1` (`t=0` + 1 nz) | `86,411 T` | `-2,548 T` | **`0.855%`** | `0.098%` |
| `k = 4` (8 nz roots) | `79,127 T` | `-9,832 T` | **`6.64%`** | `0.39%` |
| `k = 8` (16 nz roots) | **`70,255 T`** | **`-18,704 T`** | **`12.855%`** | `0.78%` |

- **Quantum Escrow Obstruction:** Unlike classical decoding, `D(gamma) = 0` is a **quantum predicate** inside the DQI superposition (measuring it collapses the state and breaks interference). Coherent guarded recovery must pay both paths (`s3_scalar_02` already verified even an `n = 3` `pole33.py` coherent guard adds `+132 T` net overhead). Thus split-root `fwalk` is blocked unless DQI's syndrome space restricts roots away from the split places (false for RS(4095,4025)).

### 1.4 Forensic Resolution of `3fb3` (`81,484 T`) and `M28` (`82,789 T`)
- **`3fb3` (`39,177 + 42,307 = 81,484 T`):** Uses a **35-word monic locator** + unguarded scalar half-degree Euclidean conversion; as `dqi_astra_m28_polarized_sub295b/METHOD.md` notes and `s3_scalar_01/02` confirmed, wrapping it into `#76`'s universal 36-word projective zero-error ABI jumps to `145,764 T`.
- **`M28` (`82,789 T` at `Q = 900`, explicitly retains `16 x 154` Hensel updates = `#76`'s 8-frame quadratic `fwalk`):** Verified quadratic-`fwalk` cuts at `Q = 900–910` sum to only **`~2,340 T`** (`PROJECTED`): keeping `1/N(s)` alive across `final_cells` return (`-688 T`, `Q >= 901`), dual-trace phase `218 -> 158` (`-960 T`, `Q = 910`), `fresh57`/`inv6=15` (`~600 T`), and local `i=1` fusion (`-93 T`). The remaining `~3,800 T` of M28's unverified 1,024-shot ledger cannot come from `#76`-ABI quadratic-`fwalk` kernel tweaks alone without stage-boundary reallocation or unguarded shortcuts.

---

## Mission 2: Cracking the `-5,852 T` Forward `S1 + Terminal` Gap (`#76`: `61,535` fwd + `67,020` ret = `128,555 T`)

### 2.1 Forensic Reconciliation: Where Did M28's Apparent `-5,852 T` S1 Gap Actually Go?

| Stage | `#76` (`CERTIFIED`, `Q = 889`) | `M28` Ledger (`Q = 900`) | Delta (`#76 - M28`) |
|---|---:|---:|---:|
| `S1 + Terminal` | `128,555 T` (`61,535` fwd + `67,020` ret; `+5,485` ret asym) | `122,342 T` (`~55,683` fwd + `66,659` ret; `+10,976` ret asym) | `+6,213 T` |
| `S2` (Synthesis) | **`63,820 T`** (`27,720` fwd + `36,100` ret) | `67,361 T` | **`-3,541 T` (`#76` wins!)** |
| **`S1 + S2` Combined** | **`192,375 T`** | **`189,703 T`** | **Only `+2,672 T`!** |
| `S3` (Converter) | `88,927 T` | `82,789 T` | `+6,138 T` |
| `S4` (Chien) | **`43,965 T`** | `44,162.39 T` | **`-197.4 T` (`#76` wins!)** |
| **4-Stage Total** | **`325,266.92 T` (`306.23 B`)** | **`316,654.39 T` (`305.55 B` sum)** | **`+8,612.5 T` (`+0.68 B` ONLY!)** |

**Key Audit Finding:** `#76`'s `S2` is ALREADY **`-3,541 T` cheaper** than M28's `S2`, and `#76`'s `S1` return excess (`+5,485 T`) is **`-5,491 T` better** than M28's `+10,976 T`! Thus M28's `~55,683 T` forward S1 reflects **stage-boundary shifting (`S1 <-> S2`) and forward-to-return debt deferral** rather than a missing `~6,000 T` forward miracle inside `#76`'s `S1`!

### 2.2 New Discovery & Exact Width Obstruction: 6-Step Degree-5 Hoist (`hoist6`: `B0, A1, B1, A2, B2, A3`)

Why did `source76` stop at `hoist5` (`k = 4`: `B0, A1, B1, A2`)? Because `k = 5` (`B2` alone) jumps $\deg(H)$ from `3 -> 5` (`6` interpolation points) for only 1 extra half-step. We discovered and **bit-exact verified (`100/100` in `probe_m28_kernels.py`)** that **`k = 6` (`B2 + A3`) keeps $\deg(H_6) = 5$ (STILL 6 points!)** with exact recurrence:
$$M_2(t) = x_2(t) + s_3 P_4(t)\ (\deg 1), \quad T_2(t) = q_2(t)(s_2+s_3) + M_2 P_3\ (\deg 2),$$
$$M_1(t) = q_2 x_1 + q_1 M_2 + T_2 P_2\ (\deg 3), \quad T_1(t) = q_1 q_2 s_1 + q_1 T_2 + M_1 P_1\ (\deg 4),$$
$$H_6(t) = q_1 q_2 x_0 + q_0 M_1 + T_1 P_0\ (\deg 5), \qquad \Delta e_{\text{pre}}(z) = \frac{T_1(z) + H_6(z)\, Y}{q_1(z)\, q_2(z)}.$$

- **Exact Gate & Qubit Audit (`VERIFIED` against `hoist5.py` where `xor_product = 42 T`, `phase_product = 0 T`, `erase_product = 0 T`):**
  - `hoist6` setup (streaming, exploiting `deg T_1 = 4` so `T_1(5)` is 0-T linear in `T_1(0..4)`): `1,092` fwd + `714` uncompute = `1,806 T/dir` vs `hoist5`'s `630 T/dir` (`+1,176 T/dir` setup delta).
  - Node body savings on `a = 4..16`: `10` aligned nodes $\times (67 + 67) = 1,340$ + `3` unaligned nodes $\times (99 + 84) = 549$ = `1,889 T/dir`, minus unhoisting `a = 3` (`-267 T/dir`) = `1,622 T/dir`.
  - **Net raw T saving (streaming):** `2 * (1,622 - 1,176) = -892 T` both ways (up to `-1,732 T` if `T_2/M_1/T_1` interpolation tables are stored).
  - **Exact Qubit Peak Obstruction:** Holding `H_6(0)` in `p1` (`0` anc), `H_6(1..2)` in `carry` (`0` anc), `H_6(3..5)` (`36` anc) PLUS streaming `(T_2, M_1, T_1)` (`36` anc) peaks at **`864 + 72 = 936 Q`** (`+47 Q` over `#76` = **`+10.85%` `Q^2` score penalty = `+35.3k T`-eq. LOSS!**). Splitting into two 3-pt passes adds `+13 x 99 = +1,287 T/dir` extra K-products (net T loss).
  - **Theorem:** **`#76`'s `hoist5` (`k = 4`, `deg H = 3`, `Q = 888`) is the exact optimal hoist depth for `Q <= 900`!**

### 2.3 Other S1 + Terminal Structural Audits (`VERIFIED` in `probe_s1_m28.py`)
- **Terminal `PB` (`z = inf`) 4-Step Hoist:** Derived & verified bit-exact (`100/100`) $\Delta e = (m_0+m_2+m_3 h_2) S_{68} + ((m_1+m_3)+h_1(m_2+m_3 h_2)) n_1$, but proved **`0 T` net saving** because `PB` reads $\sqrt{c_0}$ rather than `hoist5`'s leading $\sqrt{c_1}$.
- **Multiplicity $m \ge 3$ Confluent Nodes:** Proved algebraically that $m = 2$ (double nodes) is the **unique** confluent multiplicity whose derivative jet compresses into one 24-qubit carry register (`d`); for $m \ge 3$, the 2nd Hasse jet acquires a bilinear term $P_1 n_0 n_1$ (or $P_0 n_1^2$), requiring an extra 24-qubit register `d_1` (`+24 Q`).
- **Global `aligned166` Redesign & Terminal Merge:** `aligned166` (`166 T` per half-step = `2 x 62 + 42`, `360` sites = `59,760 T` both ways) already saves `32 T/half` over unaligned `198 T`, and `direct76_night_01` closed local panel swaps (`+3,184 T` min overhead). Merging `Terminal` (`13,516 T`) into S1 as a 17th double node saves at most `~900 T` (`PROJECTED`), nowhere near `5,852 T`.

---

## Mission 3: Depth-2+ Non-Bilinear Kernel Forge (`inv6 <= 15` / `Wronskian` / `GF(64)`)

### 3.1 UNCONDITIONAL ARBITRARY-DEPTH PROOF: `MC(Wronskian(GF(8))) == 7` (`VERIFIED`)
- **Proof (`forge_depth2_quad_and_gf4.cpp` & `probe_m28_kernels.py`):** In any `6`-AND arbitrary-depth circuit computing the 6 linearly independent nonlinear outputs $Y_0, \dots, Y_5$ of `Wronskian(GF(8))` (the bilinear map $(a, b) \mapsto (ab, a b^2)$ over `GF(8)`), its depth-1 first AND gate $g_1 = (L_1(a,b) \oplus c_1)(L_2(a,b) \oplus c_2)$ MUST have its quadratic part inside $\operatorname{span}(W_0, Y_0, \dots, Y_5)$ (otherwise 5 remaining ANDs cannot cancel $g_1$ and span 6 independent quadratic outputs). Exhaustively enumerating all $2^6 - 1 = 63$ nonzero linear combinations of $Y$ (and checking all $651$ alternating rank-2 forms on 6 variables, including constant-`1` Boolean Idempotent Fusion shifts!) finds **`0/651` rank-2 alternating forms** in $\operatorname{span}(\text{Wronskian}(\text{GF}(8)))$.
- **Consequence:** **`MC(Wronskian(GF(8))) == 7` unconditionally at ARBITRARY DEPTH** — permanently closing depth-2+ non-bilinear `Wronskian(GF(8)) < 7`!

### 3.2 New Verified Circuits & Algebraic Identities (`probe_m28_kernels.py`, `probe_inv6_and_kernels.py`, `probe_inv6_construct.py`)

| Discovery | Status | Exact Gate Count / Witness |
|---|---|---|
| **Exact 1-layer `x -> x^5` & `x^{20}` in `GF(64)`** | `VERIFIED 64/64` | **8 ANDs** (beats naive 9-AND `GF(4)` tower; proved depth-1 min = 8): `[(1,2),(29,46),(30,47),(4,10),(22,34),(24,38),(5,32),(8,55)]` |
| **Exact 1-layer `x -> x^3` in `GF(64)`** | `VERIFIED 64/64` | **8 ANDs** (exact depth-1 minimum) |
| **Polarized `Wronskian(GF(8))` witness** | `VERIFIED` | **6 cross-ANDs** + `(self_a, self_b) = (3, 2)` (beats prior `(3,3)`): `[(9,22),(9,34),(10,19),(10,38),(12,23),(12,37)]` |
| **Polarized `N_{64/4}(x) = x^{21}` in `GF(4)[u]/(u^3+\omega)`** | `VERIFIED 64/64` | **8 ANDs** (polarized `GF(4)` tower norm) |
| **Power-chain `inv6` identities** | `VERIFIED 64/64` | `((x^5)^5)^5 = x^{-1}`, `x^2 ((x^3)^5)^4 = x^{-1}`, `x^6 (x^7)^8 = x^{-1}` |
| **`GF(8)` inverse quadratic collapse theorem** | `VERIFIED 8/8` | All 3 quadratic monomials of `w = N^{-1}` lie in **0-AND** linear `span(N, w)`! |

### 3.3 Exhaustive C++ `inv6 <= 15` Norm-First Obstruction (`VERIFIED`)
Using a `< 32 MB` RSS 2-pass Bloom filter and `~1 us/A` exact GF(2) nullspace solvers (`forge_inv6*.cpp`), we proved:
1. **All 15 distinct 6-AND `GF(64)/GF(8)` norm bases** (all 7 symmetric Karatsuba bases, `inverse20`'s mixed polarized norm, and all 7 field twists $u = 1\dots 7$): full `2^{15} \times 2^{15}` nullspace scan finds **`0` zero-residue gates** across all 15 bases (`forge_inv6_nonnorm.cpp`) -> **`6 + 3 + 6 = 15` norm-first `inv6` is exhaustively impossible across all 15 bases!**
2. **Chained completions:** `inverse17`'s 8 output gates partition into residual equivalence classes `{1,2,3,5}` (size 4), `{0,4,7}` (size 3), `{6}` (size 1); scanning `32,767` `base15` A-masks + `200,000` random 19-dim A-masks after the 4-gate cluster yields **`0` chained zero-residue completions** (`forge_inv6_16.cpp`). Full `14 x 14` nullspace scans from both the 8-AND prefix (`6 norm + 2 inv3`) and the 8-AND `x^5` basis also yield **`0` hits**.
3. **Scale Ceiling (`VERIFIED`):** Even if an unstructured non-norm `15`-AND `inv6` exists (like M28's 71 sites), replacing `inv6` across `#76` (14 wide `17`-AND + 195 narrow `19`-AND sites) saves at most **`-284 T`** (71 sites) to **`-808 T`** (all 209 sites) = **`0.27–0.76 B`**.

---

## Realistic Scoreboard Roadmap to `< 295 B` and `<= 280 B`

Formula: `Score = 1.1912604648115832 * Q^2 * mean_T`. Baseline `#76` (`CERTIFIED`): `Q = 889`, `mean_T = 325,266.92`, **`306.2317 B`**.

| Target Width `Q` | Score at `#76` `T` (`PROJECTED`) | `T` Needed for `< 295 B` (`dT` vs `#76`) | `T` Needed for `<= 280 B` (`dT` vs `#76`) | Verdict |
|---:|---:|---:|---:|---|
| **`Q = 900`** (M28 width) | `313.86 B` (`+7.63 B` penalty!) | `< 305,724.5` (`-19,542.4 T`) | `<= 290,179.2` (`-35,087.7 T`) | **DEAD END:** `+2.49%` `Q^2` eats M28's entire T cut! |
| **`Q = 889`** (`#76` width) | `306.23 B` (`CERTIFIED`) | `< 313,337.1` (`-11,929.9 T`) | `<= 297,404.7` (`-27,862.3 T`) | Kernel/local edits (`~1–3k T`) cannot reach `< 295 B` or `<= 280 B`! |
| **`Q = 876`** (`-13 Q`) | **`297.34 B`** | `< 322,706.0` (**`-2,560.9 T`**) | `<= 306,297.2` (`-18,969.7 T`) | **`< 295 B` IMMEDIATELY REACHABLE** with modest T cuts! |
| **`Q = 865`** (`-24 Q`, 1 register!) | **`289.92 B`** | `< 330,965.8` (**`+5,698.8 T` headroom!**) | `<= 314,137.0` (**`-11,129.9 T`**) | **`< 295 B` FREE; `<= 280 B` REALISTIC** with radical Chien/S1+S3! |
| **`Q = 852`** (`-37 Q`) | **`281.28 B`** | `< 341,143.5` (`+15,876.6 T`) | `<= 323,797.2` (**`-1,469.7 T`**) | **`<= 280 B` NEARLY FREE** at `#76`'s current T-count! |

### Actionable Path Forward for the Strike
1. **STOP chasing `Q = 900` M28/hoist6 tweaks:** Every `+11 Q` (`889 -> 900`) imposes an `+8,100 T`-equivalent `Q^2` tax, and `hoist6` (`Q = 936`) imposes `+35.3k T`-eq. tax. Local kernel improvements (`inv6 = 15`, polarized `GF(8)`/`GF(64)`) are capped at `~1k–2.5k T` (`< 2.5 B`).
2. **To break `< 295 B` (High Confidence):** Pair **Track 2's `Q`-width compression (`Q <= 876`, ideally `Q = 865`)** with zero-width-increase kernel/seam trims (`-2.6k T` at `Q = 876` already hits `< 295 B`; `Q = 865` hits **`289.92 B`** even at `#76`'s exact T!).
3. **To break `<= 280 B` (Moonshot):** Stack **`Q <= 865` (Track 2)** with **Track 1/Track 2 radical algorithmic cuts** (replacing `#76`'s `43,965 T` Chien and/or `88,927 T` 36-word projective S3 with a lower-width, lower-T direct algebraic evaluator / monic-normalized pipeline needing only **`-11.1k T` at `Q = 865`**, or **`-1.5k T` at `Q = 852`**!).
