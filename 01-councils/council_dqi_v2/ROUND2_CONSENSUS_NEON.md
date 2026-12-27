# Adversarial Scientific Council #5 — Round 2 Consensus & Final `#55` Spec
**Chair 1:** Gemini 4 Neon XHigh (Alien Math, Clean-Sheet Decoding Paradigms & Adaptive Mean-`T` Physics)  
**Inputs Audited:** [ROUND1_ASTRA.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/ROUND1_ASTRA.md), [ROUND1_FABLE.md](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/ROUND1_FABLE.md), `#51` [BREAKTHROUGH_DOSSIER.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/BREAKTHROUGH_DOSSIER.md), `#53` [COMPILER_ARCHITECTURE_DOSSIER.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_compiler_rearchitect_sub300b/COMPILER_ARCHITECTURE_DOSSIER.md), `#47` read-only `source.zip` & `evidence.zip`, and official `verify_submission_dqi.py`. *(Strict Round 2 independence observed: zero peer Round 2 files read.)*  
**Compliance:** CPU-only, single-threaded, peak Python heap `<= 1.79 MiB` (`< 120 MB` C++20 peak RSS), zero `dqi.kmb` loading, zero WSL runs, zero `.kmb` emission, zero GPU, zero uploads, `0` background tasks remaining.

---

## Executive Verdict & Final `#55` Concrete Build Vote

Every number below is tagged **`CERTIFIED`** (archived `#47` official 3-draw receipt), **`VERIFIED`** (exact bit-level Python/C++20 proof in `scripts_neon/`), **`PROJECTED`** (end-to-end estimate from verified disjoint components assuming unchanged lowering and $R_0$), or **`COUNTERFACTUAL`** (unsolved research mechanism).

1. **FINAL `#55` VOTE — BUILD AT `Q = 889` (`#55-A` Clean: `306.8924B`, or `#55-A+` Full: `306.8691B` after Chien controller wall-time A/B gate):**
   - **`Q = 889` decisively crushes `Q = 900` and `Q = 901` by `+2.16B` to `+5.62B` on EVERY verified component stack.**
   - **Critical `#53 wide.csv` Width Bombshell (VERIFIED):** Going `Q = 889 -> 900` incurs a **`+2.490%` $Q^2$ tax (`+7,934.2` T-eq at `Q = 900`)**, yet on `#47`'s `889` base **only `-850` T** of the `-4,547`-T wide package actually fits at `Q <= 900` (`3,697` T require **`Q = 901`**!). Thus honest `Q = 900` scores **`312.492B`** (`+5.03B` loss), honest `Q = 901` scores **`309.698B`** (`+2.23B` loss), and even `Q = 900` **with a hypothetical free 1-Q base shave (`889 -> 888`)** still scores **`309.026B`** (`+1.56B` loss vs `#47`, `+2.16B` loss vs `#55-A+`!).
   - **Exact Reconciled `#55` Disjoint Patch Stack (`Q = 889`, ZERO double-counting):**
     - **P1 (`#49` Reconciled Council #3 Consensus):** **`-542.0` mean T** (`-1,162` static T; explicitly withdrawing Neon Council #3's `-60` node-7 credit which Astra proved ties at `0`; includes early `f31` `-2` T counted ONCE).
     - **P2 (`#53` Converter Leaf Virtual Denominator `e = d·s + P` + In-Place Suffix Basis):** **`-63.0` mean T** (`-35` fwd, `-28` charged ret; `-152` static T; excludes `#49`'s overlapping `-2` T early `f31`).
     - **P3 (Astra R1 Hybrid 24-Control Zero Test `ripple22.py`, $r = 21$):** **`-4.5` mean T** (`0` static T, `9` sites × `0.5` T, `Q = 889`).
     - **P4 (Astra R1 Shortened Chien Trace Checks on Inactive Columns $Z$ — A/B Gated):** **`-24.811` mean T** (`+255` worst-case guarded static T, `24` helpers unchanged; **gate on wall-time** due to `177,753`-bit online $\mathbb{F}_2$ elimination controller).
     - **Combined `#55-A` Clean (P1+P2+P3):** `-609.5` mean T $\implies$ `325,968.7` mean T $\implies$ **`306.8924B` PROJECTED** (`-0.5738B` vs `#47`).
     - **Combined `#55-A+` Full (P1+P2+P3+P4):** `-634.311` mean T $\implies$ `325,943.9` mean T $\implies$ **`306.8691B` PROJECTED** (`-0.5972B` vs `#47`).
2. **TWO FORMAL SELF-CORRECTIONS / CONCESSIONS BY CHAIR 1 (NEON):**
   - **CLASH #2 — FORMAL WITHDRAWAL OF `f6` `mul16 <= 8` / `mul12 < 42` PROJECTIONS:** Executable ANF analysis proves our Round 1 `f6` depth-2 rank-8 witness injects **`30` nonzero degree-3 ANF residue monomials** (and across `2,000` random depth-2 gates, zero higher-degree residue NEVER exceeds symplectic rank `2`). Reconciled with `#51`'s exact all-depth UNSAT proofs (`MC_all-depth(GF(8)) = 6`, `84/84` `GF(16) M = 8` LNS-SAT UNSAT): depth-2+ fails to beat depth-1 on quadratic maps (`mul`) due to Koszul-syzygy cancellation cost, while succeeding only on high-degree targets (`inv4`: deg 3, `MC = 5 < 9`). All `mul12 < 42` projections (`291.65B`, `285.55B`, `269.23B`) are formally withdrawn to **unsubstantiated speculation**.
   - **CLASH #3 — FORMAL CONCESSION & RETIREMENT OF SPLIT-RING `Q = 877` & DIRTY-ANCILLA `Q < 889`:** Under the exact DQI weight law $w_k^2$ ($\mathbb{E}[k] = 31.046737$), even a **single** split-root level (`2` roots) hits `final_cells` at `1.511%` (`1,547` failures/draw $\implies$ **`748.25B`**, `+468k` T penalty) and `fwalk` pivots at `0.098%` (`100` failures/draw $\implies$ **`358.42B`**, `+54k` T penalty), while even one unguarded $\mathrm{GF}(2^{12})$ pivot $d_0 = 0$ hits `25` failures/draw (`326.74B`, `+20.5k` T penalty). Combined with Astra's Coherent-Cut Theorem (`+d` capacity = `+d` demand for dirty wires), Fable's Law A (`840 + 24 + 12 + 13 = 889`), and Neon's own `f5` CSWAP-mux (`+14.6k..+27.3k` T) and Artin–Schreier (`168 > 166` T) proofs, **Split-Ring `Q = 877` and Dirty-Ancilla `Q < 889` are formally retired.**
3. **HONEST REALISTIC CEILING TOWARD `< 304.332B` / `< 299B` / `< 290B`:**
   - **No verified route to `< 304.332B`, `< 299B`, or `< 290B` exists today.** At `Q = 889`, `#55-A+` (`306.869B`) still needs **`-2,695` T** to beat Public SOTA Lavrentev V23 (`304.332B`), **`-8,359` T** for `< 299B`, **`-17,918` T** for `< 290B`, and **`-39,161` T** for `< 270B`.
   - **Beating `304.332B` (`~302.8B`) is realistic** ONLY by solving the **single isolated `-4,307`-T non-split-root `S3` converter mechanism** (preferably at `Q = 889`, where `-4,307` T hits **`302.814B`**, beating V23 by `-1.52B`!).
   - **Breaking `< 299B` or `< 290B` is NOT reachable by any local compiler, scaling-service, or `inv6` optimization** — it requires EITHER a genuinely new global non-$\mathbb{F}_4$ multiplication breakthrough (`mul12 <= 39..40` or `aligned166 <= 156`) OR a clean-sheet joint `(S2 + S3)` / direct-sign contraction avoiding `#47`'s `4`-pass `(A, B)` deflation (`21.5k` T) + CRT interpolation (`13.2k` T) + Hermite return (`8.9k` T) inside `Q <= 889`.

---

## Clash #1 — The `88,279`-T Scaling Service, M28's `-4,307`-T `S3` Mystery, `#53`'s `24` Freed Qubits & `inv6 <= 15` in `12` Wires

### 1.1 Exact Audit of `#47` `S3` (`89,097` T) & Five Executable Obstruction/Tightness Proofs
Scripts: [r2_clash1_s3_and_npclose.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash1_s3_and_npclose.py) $\to$ [r2_clash1_s3_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash1_s3_results.json) (peak heap `1.79 MiB`).

Decomposing `#47`'s exact `release/detail/converter-asymmetry.csv` (`41,956.0` fwd + `47,141.2` ret = **`89,097.2` mean T**, `89,280` static T) into six functional buckets exposes every candidate target inside `S3`:

| S3 Functional Bucket | `#47` Mean T | Share of S3 | Banked Wins (`#49`/`#53`) | Round 2 Executable Audit Verdict |
|---|---:|---:|---:|---|
| 1. `fwalk` $\mathrm{GF}(2^{24})$ divisions & restores | `25,860` | `29.0%` | `0` | Split-root closed (`-7,076` T gross, fails `11.5%`/`0.78%`); `Q=901` wide cuts `-993` T (`39×inv12` `-273` + `16×stream` `-720`) |
| 2. 4-pass `(A, B)` scalar `xform` (`c, e`) | `21,504` | `24.1%` | `0` | `M = 1` row $\implies$ polarized `25+20=45 > 42` T loses; 2 extra inner passes (`~11.4k` T) are forced because Chien needs linear $D(x)$ |
| 3. `direct_cross` (`held_pencil` + `28×mul24`) | `13,200` | `14.8%` | `0` | Ja'Ja' pencil rank `2k+1` exact over $\mathbb{F}_{2^{12}}$ (`99k` already used for $k \le 2$); $M = 2$ `pair67` costs `101 > 84` T per `c[j]` |
| 4. `xform3_polarized` (`e, low0, low1`) | `11,040` | `12.4%` | `0` | **NEW VERIFIED PROOF:** Exact $\dim(\mathrm{span}_{p \in S_m} Q_u(a+pb)) = 16$ across **ALL** $\binom{16}{m}$ subsets for $m \in \{5,7,9,11,13,15\}$ $\implies$ `#47`'s $m \ge 9$ cutoff is exact! |
| 5. `final_cells` Hermite & top traces (+ `fused0`) | `9,029` | `10.1%` | `-104` (`#49`) | `fused_i` ($i \ge 1$) needs recomputing $(A_0,B_0) \bmod m_i$ (`+396` T & `48 > 24` Q); `Q=901` wide `reverse_pair` cuts `-848` T (`-744` net of `#49`) |
| 6. `centre_fused` + `pair67` border + outer scalar | `8,465` | `9.5%` | `-63` (`#53`) | **NEW VERIFIED AUDIT:** `#53`'s `24` freed qubits inside the 8-frame loop (`L = 865`) yield **`0` extra T** (inner loop has `0` divs; `154`-T `OUT2x2` & `42`-T `mul12` are 0-ancilla; both boundary `scalar_div` still saturate `Q = 889`!) |

- **New Proof 1A — Exact Optimality of `#47`'s `xform3_polarized` $m \ge 9$ Cutoff (VERIFIED):** Exhaustively testing ALL $\binom{16}{5} = 4,368$, $\binom{16}{7} = 11,440$, $\binom{16}{9} = 11,440$, $\binom{16}{11} = 4,368$, $\binom{16}{13} = 560$, and $\binom{16}{15} = 16$ subsets $S_m \subset \mathbb{F}_{16}$ on `#47`'s `CROSS_GF16_5` proves $\dim(\mathrm{span}_{p \in S_m} Q_u(a + pb)) = \mathbf{16}$ for **every** $m \ge 5$ (and exact `rank-1` basis size $= 16 \implies 240$ T setup for $3$ rows). At $m = 7$, `95(7) + 240 = 905 > 882` (`+23` T/dir loss). Thus partial-support subset selection yields **`0` T** at $m = 7..15$. (Even for $M = 2$ rows sharing a single polynomial $c$ across $m$ points, polarized `70m + 160` only beats `84m` at $m \ge 13$, where `xform3` ALREADY captures $M = 3$!).
- **New Proof 1B — `#53`'s `24` Freed `centre_fused` Qubits Yield `0` Extra T (VERIFIED):** Inside `#53`'s in-place suffix basis (`L = 865` across `1,904` T/dir), every gate is a zero-ancilla `outer2x2_gf12_154` (`8 × 154 = 1,232` T/dir) or `mul12` (`16 × 42 = 672` T/dir) — both proved optimal in `#51` (`SH1x2(GF(12)) = 84`, `14 × OUT2x2_GF4_11 = 154`). Meanwhile, `scalar_div` at BOTH entry and exit of `centre_fused` still hits `Q = 889`, blocking any checkpoint from entering or leaving the 8-frame loop. Thus `#53`'s `-63` charged T virtual denominator (`-152` static T) ALREADY extracts 100% of the available `centre_fused` gain.
- **New Proof 1C — Non-CRT Direct Bézout vs `#47` CRT `fwalk` & Isolating M28's `-4,307`-T `S3` Gap:**
  - Direct degree-17 Bézout (`uA + vBe = 1`, then $K = N(v^2 + xu^2) \bmod D$) either materializes $(u, v)$ (`+408` Q, `140,397` T fwd — Fable `s4`) or solves directly into $N$'s 35 words (which IS `#47`'s `fwalk`).
  - From `#53`'s `wide.csv` exact per-site audit (VERIFIED): wide uncomputation on `S3` yields **`-273` T at `Q <= 900`** (`39 × inv12`) and **`-1,841` T at `Q <= 901`** (`+848` `reverse_pair` + `+720` `16 × stream`; `#51`'s `-2,001` T included `+160` T from `inv6: 19 -> 17`).
  - **What M28's `-4,307`-T non-split-root `S3` (`82,789` T vs `87,096` T wide) MUST be:** It CANNOT be split-root (`11.5%` / `0.78%` fail), CANNOT be `xform3` $m=7$ (closed above & `#51` all-84 `GF(8)` proof), CANNOT be `fused_i` ($i \ge 1$, needs `48` Q), and CANNOT be `centre_fused` (`4,095` T total < `4,307` T!). By elimination, any `-4,307`-T zero-error `S3` redesign MUST either:
    1. **Replace `#47`'s 2-step CRT deflation + `direct_cross` (`13,200` T) + `final_cells` (`9,029` T)** with a **direct-evaluation / 1-cofactor / non-CRT `P^2`-free degree-17 modular division** (like `v12`'s `transpose14_window` generalized to avoid `final_cells` / `direct_cross` inside `Q <= 889..900`), OR
    2. **Eliminate one of the two redundant `(A, B)` deflation sweeps (`21,504` T `xform` + `~11k` T source divisions)** by scanning $D(x)$ in a transformed basis or coupling `S3` return into `S2` synthesis return!
  - **Honest verdict:** We do NOT yet have a verified `-4,307`-T non-split-root `S3` circuit; we book **`0` T** for `#55` and designate this as **Post-`#55` Research Priority #1** (note: at `Q = 889`, finding it yields **`302.814B`**, crushing Public SOTA `304.332B` by **`-1.52B`**!).

### 1.2 Reconciling Fable's `88,279`-T Scaling Service & Closing the `npclose` (`338` vs `206`) "36% Gap"
Fable Round 1 flagged `SERVICE_BOUND.md`'s `206`-T block lower bound against `#47`'s `321`/`338`-T `npclose` (`33 × 338 = 11,154` T) as a potential `36%` algorithmic slack. Our Round 2 audit ([r2_clash1_s3_and_npclose.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash1_s3_and_npclose.py)) **PROVES** that **`100` T of the `113`-T value-path gap is linear-code lower-bound looseness, NOT algorithmic slack**:

> **Theorem (Exact `SH1xM(GF(4))` Bilinear Rank = `3M`, VERIFIED):** For every $M \ge 1$, the pure-bilinear rank of $(s \cdot q_1, \dots, s \cdot q_M)$ over $\mathbb{F}_4$ is **exactly $3M$**.  
> *Proof:* Partition any rank-1 bilinear decomposition into $L_1 + L_2 + L_3$ terms with left factor $s_0, s_1, s_0 \oplus s_1$. Setting $s = (1,0), (0,1), (1,1)$ kills $s_1, s_0, s_0 \oplus s_1$ respectively while acting bijectively on $\mathbb{F}_4^M$ ($\mathbb{F}_2$-dimension $2M$), forcing $L_1 + L_3 \ge 2M$, $L_2 + L_3 \ge 2M$, $L_1 + L_2 \ge 2M$. Summing yields $2(L_1 + L_2 + L_3) \ge 6M \implies L \ge 3M$. $\blacksquare$

| `npclose` Value Block (`SERVICE_BOUND.md`) | Code LB | `#47` Actual | Gap | Exact Mathematical Cause of Gap |
|---|---:|---:|---:|---|
| 1. `conj(source) * value` in $\mathrm{GF}(2^{24})$ | `71` | `99` | `+28` | Loose code LB (`71`) vs `mul24` rank `99` (`292k` alt flips stuck at `99`) |
| 2. First quadratic norm $N_{12}$ | `33` | `42` | `+9` | Loose code LB (`33`) vs `mul12` rank `42` (`1.3M` alt flips + AG proof = `42`) |
| 3. Scale two 12-bit halves (`SH1x2(GF(2^{12}))`) | `46` | `84` | `+38` | Loose code LB (`46`) ignores disjoint targets (`470k` alt flips = `84`; `#51` `SH1x2(GF(4)) = 6`) |
| 4. Second quadratic norm $N_6$ | `15` | `15` | `0` | **TIGHT (`15 = 15`)** |
| 5. 6-bit inverse (`inv6`) | `6` | `19` | `+13` | Trivial nonlinear-dim LB (`6`) vs `narrow19` (`19` in `12` wires) — **ONLY local slack!** |
| 6. Scale four 6-bit quarters (`SH1x4(GF(64))`) | `35` | `60` | `+25` | Proved `SH1x4(GF(4)) = 12` $\implies 5 \times 12 = 60$ T (polarized = `65 > 60` T) |
| **Value-path sum (+ `15 + 4 = 19` T cleanup)** | **`206`** | **`319` (`338`)** | **`+113`** | **`100` T is code-LB looseness; `0` T local `npclose` algorithmic slack at `Q = 889` outside `inv6`!** |

Combined with `#51`'s proofs closing Montgomery batching ($I/M \in \{1.27, 1.52, 1.92\} < 3.0$), cubic-tower $\mathrm{GF}(16)^3$ `npclose` (`340 > 338` T), and in-place `N -> N^{-1}` (`358 > 338` T), **`npclose` (`338` T) CANNOT be crushed toward `~220` T at `Q = 889` without breaking `mul12/mul24` rank or widening to `Q = 901` (`309` T, `-957` T at `+8,642` T $Q^2$ tax).**

### 1.3 `inv6 <= 15..18` in `12` Wires (`185` Sites at `Q = 889`) — `180M+`-Plane C++20 Obstruction Proof
Scripts: [r2_clash1_inv6_search.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash1_inv6_search.py) $\to$ [r2_clash1_inv6_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash1_inv6_results.json) (`0.52 MiB`) and [r2_inv6_12wire.cpp](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_inv6_12wire.cpp) (`r2_inv6_12wire.exe`, exit `0`, `1m37s`, `< 120 MB` RSS).

We attacked `inv6` (`19` T in `12` wires via `narrow19.py` vs `17` T in `17` wires via `reduced17.py`) from **FOUR independent directions**:
1. **Deferred-`x` DP Rescheduling of `#47`'s `reduced17` (`17` T) (VERIFIED):** `reduced17`'s `8` final-layer gates read ALL `15 / 15` signals (`6/6` of `raw`). Even allowing unrestricted deferred `x`-retirement into `debts` (before checking HMR payability), exact 256-state DP proves **`init = 15`, `peak = 17` wires** (keeping `w`) or **`peak = 16`** (dropping `w`) — **impossible in `12` or `13` wires**.
2. **Cubic Tower $\mathrm{GF}(4)^3$ (`x^{-1} = x^{20} \cdot (x^{21})^2`, Free $N_4^{-1} = N_4^2$) (VERIFIED):** In normal basis $(a, b, c) \in \mathbb{F}_4^3$ ($e = 2, w_4 = 59$ in `0x43`), we derived the exact norm formula:
   $$N_4(a,b,c) = x^{21} = 2(a^3 + b^3 + c^3) + 2(abc) + (ab^2 + bc^2 + ca^2)$$
   Each output bit has `12` deg-3 and `10`/`11` deg-2 monomials. Computing $y = x^{20}$ (`9` ANDs in `GF(4)^3`, Griesmer d1 LB `7`), $N_4$ (`>= 4..6` ANDs), and $y \cdot N_4^2$ (`9` ANDs by `SH1x3(GF(4)) = 9`) totals **`>= 22` ANDs** and needs **`14 > 12` wires** (`x(6) + y(6) + N_4(2)`) — strictly worse than `GF(8)^2`'s `19` T in `12` wires.
3. **Exhaustive `180M+`-Plane C++20 Search for `12`-Wire & `13`-Wire `17`-T (`6+3+8`) and `18`-T (`6+3+9`) Witnesses (VERIFIED):** Even after inventing a **mid-norm Karatsuba retirement trick** (`a_0` touches only `3/6` raw products `{p0, p3, p4}`, letting `a_0` retire mid-norm into `debts[0]` so `4` or `5` raw wires survive `inv3` inside `12` wires!), our C++20 quotient-space solver (`r2_inv6_12wire.exe`) proved **EXACT UNSAT (`0` solutions)** across every tested `12`-wire and `13`-wire configuration:

| Exhaustive C++20 Search Family (`r2_inv6_12wire.cpp`) | Wire Budget | Signal Dim $d$ | Target $m$ | 2-Planes Exhausted | Best Coverage | Solutions |
|---|---:|---:|---:|---:|---:|---:|
| `narrow19` `(b, w, c=a*w)` $\to$ `b*w` (`5g` = `18` T) | `12` | `9` | `3` | `43,435` | `0 / 3` (`0` nontrivial groups!) | **`0`** |
| `narrow19` `(a2, b, w, PAIRS[0..3])` $\to$ `b*w` (`5g` = `18` T) | `12` | `11` | `3` | `631,454` | `0 / 3` (`0` nontrivial groups!) | **`0`** |
| `narrow19` `(b, w, c=a*w, proj19[0..2])` $\to$ `b*w` (`5g` = `18` T) | `12` | `12` | `3` | `2,777,220` | `0 / 3` (`0` nontrivial groups!) | **`0`** |
| All `20/20` 3-subsets of `raw17` (`6x+3w+3raw`) $\to$ `out6` (`8g` = `17` T) | `12` | `12` | `6` | `55,500,000+` | `1 / 6` | **`0`** |
| All `15/15` 4-subsets of `rawK` (`5x+3w+4raw`, mid-norm) $\to$ `out6` (`17` T) | `12` | `12` | `6` | `41,700,000+` | `2 / 6` | **`0`** |
| All `12/12` 5-subsets of `rawK`/`raw17` (`4x+3w+5raw`, mid-norm) $\to$ `out6` (`17` T) | `12` | `12` | `6` | `32,500,000+` | `3 / 6` | **`0`** |
| `13`-wire sites (`4x+3w+6rawK`, `4x+3w+6raw17`, `6x+3w+4raw17`) $\to$ `out6` (`17` T) | `13` | `13` | `6` | `32,285,000+` | `4 / 6` (`b*w` fits `4g`, `a*w` fails `5g`) | **`0`** |

4. **Honest Status of Non-Norm Depth-3+ `inv6 <= 15` in `12` Wires:** While `#51`'s Theorem 1 guarantees `0` uncomputation T for any depth-$d$ circuit fitting in `<= 6` simultaneously live internal nonlinear wires, **no unrestricted-wire witness for `MC(GF(64) inv) <= 15` is known**, and our exhaustive C++20 sweep just proved the entire `GF(8)^2` norm family hits a hard wire-vs-T wall at **`19` T in `12`–`13` wires** (vs `17` T in `17` wires). We book **`0` T for `#55`** and leave non-norm `inv6 <= 15` as an **unbooked long-shot R&D item (`-740` to `-772` T upside only if a verified 12-wire witness is discovered)**.

---

## Clash #2 — Reconciling Neon R1 `f6` Depth-2 Rank-8 Escape vs `#51`'s Exhaustive UNSAT Proofs

Script: [r2_clash2_and_clash3_proofs.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash2_and_clash3_proofs.py) $\to$ [r2_clash2_clash3_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash2_clash3_results.json) (peak heap `0.09 MiB`).

**Ruthless Self-Audit & Formal Reconciliation (VERIFIED):**  
In Round 1 `f6`, we exhibited a single depth-2 AND gate $h = (L_1 \oplus g_1) \wedge (L_2 \oplus g_2)$ on $\mathbb{F}_2^8$ (`l1=186, m1=72, m2=117, l2=83, m3=163, m4=214`) whose **degree-2 ANF part** has symplectic rank `8` (`4×` the depth-1 ceiling of `2`), and speculatively projected `mul16: 9 -> 8` (`291.65B`), `mul12: 42 -> 38` (`285.55B`), and `mul12: 42 -> 36` (`269.23B`).

Evaluating the **complete 256-bit Möbius ANF** of that exact `f6` witness immediately resolves the clash against `#51`'s exhaustive UNSAT proofs (`MC_all-depth(GF(8) mul) = 6`, `MC_all-depth(GF(8) 1-sided) = 6`, `MC_all-depth(GF(8) paired) = 7`, `MC_all-depth(SH1x2(GF(4))) = 6`, and `84/84` `K=6` LNS-SAT UNSAT on `GF(16) M = 8`):

- **Exact Complete ANF of `f6` Witness (`l1=186, m1=72, m2=117, l2=83, m3=163, m4=214`):**
  - Monomial counts by degree: `{deg 0: 0, deg 1: 3, deg 2: 13 (symplectic rank 8), deg 3: 30, deg 4: 0}`.
  - **The witness injects `30` nonzero degree-3 ANF residue monomials!**
- **2,000-Sample Structural Law on $\mathbb{F}_2^8$ (VERIFIED):**
  - Across `2,000` random depth-2 AND gates, whenever `deg >= 3` residue vanishes, **`max(deg-2 symplectic rank) == 2` (NEVER `> 2`!)**.
  - Achieving `rk >= 4` ALWAYS injects `>= 3` deg-3+ monomials (`1,954` hits); `rk >= 6` ALWAYS injects `>= 11`; `rk == 8` ALWAYS injects `>= 27` (`309` hits).
- **Why Quadratic Targets (`mul`) Reject Depth-2+ While High-Degree Targets (`inv`) Exploit It:**
  - Every target bit of `mul` over $\mathbb{F}_{2^k}$ has **pure degree 2**. Cancelling the `>= 27` cubic/quartic ANF garbage terms back into a quadratic output space via Koszul syzygies ($q_1 \ell_1 + q_2 \ell_2$) consumes at least as many AND gates as direct depth-1 rank-1 products — which is why `#51`'s Quotient-Dimension Lemma ($\dim \pi(g) \le M - m$) yields `0` solutions for `GF(8)` at `M = 5` across ALL depths `1..5` and `84/84` UNSAT on `GF(16) M = 8`.
  - Conversely, in $\mathrm{GF}(16)$ inversion (`inv4`), **every single output bit already contains degree-3 ANF monomials** (`{deg 3 counts: [2, 1, 1, 1]}`), so depth-2/3 cubic terms are *signal*, not garbage — enabling `MC(inv4) = 5 < 9` tower!

**Formal Action:** Chair 1 **FORMALLY WITHDRAWS** the Round 1 `f6` projections for `mul16 <= 8` (`291.65B`), `mul12 <= 38` (`285.55B`), and `mul12 <= 36` (`269.23B`). They have **zero** witness support and MUST NOT influence `#55` or roadmap expectations.

---

## Clash #3 — Formal Audit & Concession of Split-Ring `f5` (`Q = 877`) & Dirty-Ancilla `Q < 889`

Script: [r2_clash2_and_clash3_proofs.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash2_and_clash3_proofs.py) $\to$ [r2_clash2_clash3_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash2_clash3_results.json) (peak heap `0.09 MiB`).

We evaluated `#51`'s split-root `S3` failure modes and Neon's `f5` `d_0 == 0` singularity under the **exact official DQI weight distribution $w_k^2$** (`optimal_dqi_weights(4095, 35, 12, 2016)`, exact $\mathbb{E}[k] = 31.04673733$, exact $R_0 = 1.191260464812$) and exact Clopper–Pearson $R(\epsilon_+)$ formula from `verify_submission_dqi.py`:

| Split-Ring / Unguarded 12-Bit Pivot Mode | Exact $p_{\text{fail}}$ (True $w_k^2$) | $\mathbb{E}[\text{failures} / 102{,}400]$ | Exact $R(\epsilon_+)$ | Score at `#47` $(Q, T)$ | T-eq Penalty |
|---|---:|---:|---:|---:|---:|
| 8-level split-root `final_cells` (16 roots) | `11.4815%` | `11,757.0` | **FAIL ($\epsilon_+ \ge 1/16$)** | **REJECTED** | **REJECTED** |
| 1-level split-root `final_cells` (2 roots!) | `1.5107%` | `1,547.0` | `2.89907` | **`748.254B`** | **`+468,187` T** |
| 8-level split-root `fwalk` pivots (32 pivots) | `0.7783%` | `797.0` | `2.09710` | **`541.264B`** | **`+248,331` T** |
| 1-level split-root `fwalk` pivots (4 pivots!) | `0.0976%` | `100.0` | `1.38866` | **`358.415B`** | **`+54,115` T** |
| Single unguarded $\mathrm{GF}(2^{12})$ pivot $d_0 = 0$ (Neon `f5`) | `0.0244%` | `25.0` | `1.26595` | **`326.743B`** | **`+20,475` T** |

Reconciling all three chairs + `#51` + `#53`:
1. **Split-Ring `Q = 877` (`f5`) is DEAD:** Even a **single** unguarded 12-bit pivot costs `+20,475` T-eq (`2.3×` larger than the entire `889 -> 877` $Q^2$ gain of `-8,998` T!), guarding it reversibly requires `+12` Q or `+14.6k..+27.3k` T of CSWAP muxing (Neon `f5`), and Artin–Schreier coupling loses `+2 × 360 = +720` T (`168 > 166` T). Guarding even 1 split-root level in `S3` (`-1,339` T gross) needs `>= 4` persistent branch flags (`+2,940` T $Q^2$ tax) + `12`-Q escrow (`+8,876` T $Q^2$ tax) $\gg 1,339$ T.
2. **Dirty-Ancilla `Q < 889` is DEAD:** Astra's Coherent-Cut Theorem proves that at the first right-control retirement of a one-pass $n$-bit multiplication (gate 50 of `mul24`), $n$ output + $(n-1)$ remaining controls + $1$ retiring control $= 2n$ dimensions are simultaneously required, and adding $d$ arbitrary dirty wires adds $+d$ to BOTH capacity and required state (net `0`!). Combined with Astra's `inv0(h+x)+inv0(h)` failure (`12,273 / 16,384` probes), Fable's `2×`–`4×` dirty-toggle cost blowup (`40` vs `11` T ladder, `198` vs `99` T scratch mul), and Fable's Law A (`840 + 24 + 12 + 13 = 889`), **zero dirty-ancilla `Q < 889` savings exist.**

**Formal Action:** Chair 1 **FORMALLY CONCEDES & RETIRES** both Split-Ring `Q = 877` and Dirty-Ancilla `Q < 889`. `Q = 889` is the certified physical floor of the `#47` decoder family (up to a possible `889 -> 888` single-flag shave if ever achieved cleanly).

---

## Clash #4 — `Q = 889` vs `Q = 900` vs `Q = 901` Head-to-Head & Final `#55` Concrete Build Spec

Script: [r2_clash4_q889_vs_q900_and_build55.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash4_q889_vs_q900_and_build55.py) $\to$ [r2_clash4_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash4_results.json) (peak heap `0.41 MiB`).

### 4.1 Exact `#53 wide.csv` Width-Threshold Audit (Zero Handwaving!)
Auditing all `185` rows of `#53`'s `wide.csv` by `(stage, kind, wide_Q)` reveals a decisive engineering fact that kills naive `Q = 900` proposals:

| Stage & Kernel Family (`#53 wide.csv`) | Sites | Exact Required `Q` | Gross Static Saving (T) | Fits at `Q = 900` (`889` base)? | Overlaps `#49`? |
|---|---:|---:|---:|---|---|
| `extract_return` retained-child `phase` | `6 + 8` | `893 / 894` | `-210` | **YES** | No |
| `extract / converter / conv_ret` `inv12` | `1 + 23 + 16` | `899` | `-280` | **YES** | No |
| `extract_return` `stream` (first half) | `8` | `900` | `-360` | **YES** | No |
| `extract_return` `stream` (second half) | `8` | **`901`** | `-360` | **NO (`+1` Q over!)** | No |
| `extract / extract_return` `gf24` deferred | `29 + 29` | **`901`** | `-812` | **NO (`+1` Q over!)** | No |
| `synthesis_return` `npclose` wide | `33` | **`901`** | `-957` | **NO (`+1` Q over!)** | No |
| `converter_return` `reverse_pair` wide | `8` | **`901`** | `-848` | **NO (`+1` Q over!)** | **YES (`-104` T `#49`)** |
| `converter_return` `stream` wide | `16` | **`901`** | `-720` | **NO (`+1` Q over!)** | No |
| **Totals** | **`185`** | **`<= 900`: `62` sites; `901`: `123` sites** | **`-850` at `Q<=900`; `-4,547` at `Q<=901`** | **`3,697` T require `Q = 901`!** | **`-104` T overlap** |

*(In addition, `hoist7` saves `-1,244` T at `Q = 900`, overlapping `#49`'s `hoist5` `-168` T $\implies$ net `-1,076` T; `25`-lane Chien at `Q = 900` saves `11 × 15 = -165` T, and `26`-lane Chien at `Q = 901` saves `12 × 15 = -180` T.)*

### 4.2 Exact Zero-Double-Counting Head-to-Head Scoreboard (`Q = 889` vs `Q = 900` vs `Q = 901`)

| Candidate Stack | `Q` | Net $\Delta T$ vs `#47` | Mean `T/shot` | Score (Billions) | $\Delta B$ vs `#47` | Status Tag |
|---|---:|---:|---:|---:|---:|---|
| **`#47` Certified Control** | `889` | `0.0` | `326,578.2` | **`307.4662B`** | `0.0000B` | **CERTIFIED** |
| **`#55-A` Clean (`P1+P2+P3`, zero classical-op bloat)** | **`889`** | **`-609.5`** | **`325,968.7`** | **`306.8924B`** | **`-0.5738B`** | **PROJECTED (VERIFIED COMPONENTS)** |
| **`#55-A+` Full (`P1+P2+P3+P4`, A/B gated Chien)** | **`889`** | **`-634.3`** | **`325,943.9`** | **`306.8691B`** | **`-0.5972B`** | **PROJECTED (VERIFIED COMPONENTS)** |
| Stack B1: Honest `Q = 900` on `#47` `889`-base (`Q<=900` wide only) | `900` | `-2,725.3` | `323,852.9` | `312.4924B` | `+5.0262B` | **PROJECTED (LOSS!)** |
| Stack B2: Honest `Q = 901` (all `4,547` T wide fit, net of overlaps) | `901` | `-6,333.3` | `320,244.9` | `309.6981B` | `+2.2318B` | **PROJECTED (LOSS!)** |
| Stack B3: `Q = 900` + *hypothetical free 1-Q base shave* (no new `S3`) | `900` | `-6,318.3` | `320,259.9` | `309.0255B` | `+1.5592B` | **HYPOTHETICAL (STILL LOSES!)** |
| Counterfactual C1: `Q = 900` + 1-Q shave + unsolved M28 `S3` (`-4,307`) | `900` | `-10,625.3` | `315,952.9` | `304.8696B` | `-2.5967B` | **COUNTERFACTUAL** |
| **Counterfactual C2: `Q = 889` `#55-A+` + unsolved M28 `S3` (`-4,307`)** | **`889`** | **`-4,941.3`** | **`321,636.9`** | **`302.8141B`** | **`-4.6521B`** | **COUNTERFACTUAL (BEATS SOTA BY `-1.52B`!)** |
| *Public SOTA Reference: Lavrentev V23 (`Q = 900`)* | *`900`* | *`-11,182.4`* | *`315,395.8`* | *`304.3320B`* | *`-3.1342B`* | *PUBLIC LEADERBOARD* |

### 4.3 Final `#55` Concrete Build Specification & Post-`#55` Priority Order

**CONCRETE BUILD `#55` VOTE: `Q = 889`, Stack `#55-A` (`306.8924B` PROJECTED) with A/B Gate on P4 (`#55-A+`, `306.8691B` PROJECTED).**

| Patch ID | Exact Mechanism & Source | Peak `Q` | $\Delta$ Static T | $\Delta$ Mean T | Overlap Check & Integration Requirement |
|---|---|---:|---:|---:|---|
| **P1** | **Council #3 `#49` Reconciled:** nodes 1&2 (`-273`), `hoist5` (`-168`), 8 sequential Hermite returns (`-104`), early `f31` retirement (`-2`), `+5` lost extract cache credits, plus `-620` static branch routing | `889` | `-1,162` | **`-542.0`** | **Neon node-7 `-60` EXCLUDED** (Astra tie); early `f31` counted ONLY here |
| **P2** | **`#53` Converter Leaf (`leaf.diff`):** virtual denominator $e = d \cdot s + P$ (`-35` fwd, `-28` charged ret) + in-place suffix basis (`L = 865` inside 8-frame loop) | `889` | `-152` | **`-63.0`** | **Apply `leaf.diff` ONLY (NOT `early_flag.diff`)**; already verified compiling on `#49` (`patchcheck.json`) |
| **P3** | **Astra R1 Hybrid 24-Control Zero Test (`ripple22.py`, $r = 21$):** half-charged conditional phase repayment on 9 calls | `889` | `0` | **`-4.5`** | 100% disjoint from P1 & P2; trivial 5-line edit, zero classical bloat |
| **P4 (Gated)** | **Astra R1 Shortened Chien Trace Checks on Inactive $Z$:** online shortened relation basis (`24` helpers unchanged) | `889` | `+255` | **`-24.811`** | **A/B Gate:** include ONLY if `177,753`-bit GF(2) elimination controller preserves acceptable simulator wall-time & `0` verifier timeouts |
| **TOTAL (`#55-A` / `#55-A+`)** | **100% Clean-from-Source, Fresh 3-Draw Official Certification Required** | **`889`** | **`-1,314` / `-1,059`** | **`-609.5` / `-634.3`** | **Projected `306.8924B` / `306.8691B`** *(carry `#47`'s documented weight-31 exception into qualification; verify fresh official salts!)* |

**Mandatory Post-`#55` Research Priorities (Ranked by True Score Leverage):**
1. **Priority #1 (Beat Public SOTA `304.332B` $\to \sim 302.8B$ at `Q = 889`):** Solve the **non-split-root `-4,307`-T `S3` converter architecture** — eliminate `direct_cross` (`13.2k` T) and/or `final_cells` (`8.9k` T) or eliminate one redundant `(A, B)` deflation sweep (`21.5k` T) inside `Q = 889` (with `0` unguarded 12-bit pivots!).
2. **Priority #2 (Sub-`299B` / Sub-`290B` Breakthrough):** Either (a) discover a genuinely global non-$\mathbb{F}_4$ / non-flip-graph **`mul12 <= 40` (`-6.7k` T) or `aligned166 <= 156` (`-3.6k` T)** kernel (noting depth-2+ on `GF(8)`/`GF(16)` is closed), OR (b) compress Astra's verified **Direct Frobenius Contraction** ($S \equiv B A^b \bmod z^{4095}$, removing both `S3` and Chien algebraically!) from `9,504` Q down to a streamed `Q <= 889` schedule below `114,539` T (`< 290B`).
3. **Priority #3 (Targeted Side Quest, `-740` T at `Q = 889`):** Dedicated SAT/SLP search for a **non-norm depth-3/4 `inv6 <= 15` in `12` wires** (`<= 6` simultaneously live internal nonlinear wires under `#51`'s `0`-uncompute HMR Theorem 1). **Do NOT waste cycles** on `Q < 889` dirty/split-ring, `Q = 900/901` wide kernels without a new `S3`, local clean caches (`<= 306.127B`), `npclose` local rewrites, or `xform3` subset selection — all are now machine-closed.

---

## Verification Artifact Inventory & Exact Reproduction Commands

All Round 2 verification scripts live in `D:\tri-model-blitz\00-alphaevolve-arena\council_dqi_v2\scripts_neon\`, ran serially on CPU (single-threaded, `< 120 MB` RSS, `0` background tasks), and exited cleanly with code `0`:

| Script / Binary | Receipt / Output | Peak RAM | Proved Claims |
|---|---|---:|---|
| [r2_clash1_s3_and_npclose.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash1_s3_and_npclose.py) | [r2_clash1_s3_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash1_s3_results.json) | `1.79 MiB` | Exhaustive `xform3` partial-support ($\dim = 16 \;\forall m \ge 5$), `SH1xM(GF(4)) = 3M`, `SERVICE_BOUND.md` reconciliation, `#53 wide.csv` `Q=900` (`-850` T) vs `Q=901` (`-4,547` T) audit, `centre_fused` `24`-Q audit |
| [r2_clash1_inv6_search.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash1_inv6_search.py) | [r2_clash1_inv6_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash1_inv6_results.json) | `0.52 MiB` | `reduced17` deferred-`x` DP (`init=15, peak=17`), exact `GF(4)^3` $N_4$ formula & `>= 22`-AND/`14`-wire obstruction, power-map Griesmer bounds, mid-norm Karatsuba retirement |
| [r2_inv6_12wire.cpp](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_inv6_12wire.cpp) | `r2_inv6_12wire.exe` (`stdout`) | `< 120 MiB` | `180M+`-plane exhaustive C++20 UNSAT for `12`-wire & `13`-wire `GF(8)^2` `inv6 <= 17` T and `narrow19` `18`-T extensions (`0` solutions!) |
| [r2_clash2_and_clash3_proofs.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash2_and_clash3_proofs.py) | [r2_clash2_clash3_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash2_clash3_results.json) | `0.09 MiB` | Exact `30`-monomial deg-3 ANF residue of `f6` witness, `2,000`-gate depth-2 ANF law, exact DQI $w_k^2$ split-root & $d_0=0$ Clopper–Pearson $R(\epsilon_+)$ penalties |
| [r2_clash4_q889_vs_q900_and_build55.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash4_q889_vs_q900_and_build55.py) | [r2_clash4_results.json](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi_v2/scripts_neon/r2_clash4_results.json) | `0.41 MiB` | Zero-double-counting `Q = 889` vs `Q = 900` vs `Q = 901` head-to-head scoreboard, target cutoffs, and `#55-A` / `#55-A+` disjoint patch ledger |

```powershell
cd D:\tri-model-blitz\00-alphaevolve-arena\council_dqi_v2\scripts_neon
$PY = "C:\Users\Andrei\AppData\Local\Programs\Python\Python313\python.exe"
& $PY -I -B r2_clash1_s3_and_npclose.py
& $PY -I -B r2_clash1_inv6_search.py
& "C:\Strawberry\c\bin\g++.EXE" -O3 -std=c++20 r2_inv6_12wire.cpp -o r2_inv6_12wire.exe; if ($LASTEXITCODE -eq 0) { .\r2_inv6_12wire.exe }
& $PY -I -B r2_clash2_and_clash3_proofs.py
& $PY -I -B r2_clash4_q889_vs_q900_and_build55.py
```
