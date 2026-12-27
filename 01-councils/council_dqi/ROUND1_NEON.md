# Adversarial Scientific Council #3 — Round 1 Position Paper (Gemini 4 Neon XHigh Chair)

**Target:** Smash public SOTA (`304.332B`) and break **`< 299B`** (`> 81.7×`, 100% ALL-GREEN, zero errors) from `#47` (`Q = 889`, `307.466243852B` official mean / `307.466267135B` engine mean, `327,469` static T, `326,578.225` mean T/shot).  
**Independent Verification Suite:** [verify_all_breakthroughs.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/verify_all_breakthroughs.py) (exit code `0`, `0` value errors, `0` scratch errors, `0` HMR phase residuals across `10,000+` random cases, exhaustive finite-field sweeps, and all edge cases).  
**Compliance:** Blind Round 1 strictly enforced (no Astra files read); `#47` inspected read-only in-memory; CPU-only, RAM `< 150 MB`.

---

## 1. Executive Summary & Exact $Q^2 T$ Score Physics

Before claiming any saving, every proposal must answer to the exact official verifier metric verified to 12 significant digits against `#47`'s [RESULTS.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_wave11_q889_sub303b/RESULTS.md):

$$\mathrm{Score} = R(\epsilon_+) \cdot Q^2 \cdot T_{\text{mean}}, \qquad R(0) = 1.191260464812$$

At `#47` ($Q = 889$, $T_{\text{mean}} = 326{,}578.225186$):
$$1.191260464812 \times 889^2 \times 326{,}578.225186 = \mathbf{307.466267135\text{B}}.$$

| Target Metric | At $Q = 889$ ($+0$ Q) | At $Q = 895$ ($+6$ Q) | At $Q = 901$ ($+12$ Q) |
|---|---:|---:|---:|
| **$Q^2$ Tax vs $Q = 889$** | `0.0` T/shot | `+4,423.1` T/shot | **`+8,876.0` T/shot** |
| **Break-even vs `#47` (`307.466B`)** | `-0` T/shot | `-4,364` T/shot | `-8,641` T/shot |
| **Beat Public SOTA (`304.332B`)** | **`-3,329` T/shot** | `-7,649` T/shot | `-11,882` T/shot |
| **Break `< 300.000B` (`81.5×`)** | **`-7,930` T/shot** | `-12,188` T/shot | `-16,360` T/shot |
| **Break `< 299.000B` (`81.7×`)** | **`-8,993` T/shot** | `-13,237` T/shot | `-17,394` T/shot |

> **Key Structural Reality Check (`+1` Q = `+735.1` T/shot):** Because the score scales as **$Q^2 T$**, every single extra qubit at $Q = 889$ costs **`+735.1` mean T/shot**. Conversely, any architectural drop of even `-1` qubit is worth `-734.3` T/shot.

### M28 vs `#47` True Seam Reconciliation
As logged in `#47`'s [RESULTS.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_wave11_q889_sub303b/RESULTS.md) and prior dossier [DOSSIER_DQI_SUB275B.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_sub275b_alggeom/DOSSIER_DQI_SUB275B.md), M28 shifts `~3.5k` T across the S1/S2 boundary; reconciling the true sums:
- **`#47` S1 + S2 (`Extract + Terminal + Synthesis`, fwd + ret):** `193,487` mean T vs M28 `189,703` T $\implies$ **true gap = `3,784` T**.
- **`#47` S3 (`Converter`, fwd + ret):** `89,097` mean T vs M28 `82,789` T $\implies$ **true gap = `6,308` T**.
- **Combined M28 gap:** `10,092` T. Closing this gap at $Q = 889$ yields `316,486` T = **`297.96B` (`82.0×`)** — smashing public SOTA (`304.332B`) by `-6.37B` and clearing `< 299B` cleanly.

### Summary of Our Round-1 Findings (Zero Hype, 100% Verified)
1. **Immediate `Q = 889` (`+0` Q) Drop-Ins (Breakthrough #1):**
   - **Node-7 Unalignment (`ALIGNED = (8..16)`):** **`-60` mean T/shot** (`307.466B -> 307.410B`), `+0` Q, zero risk. Once `#47` combined `hoist_block5` with `jb186_clean`, `a = 7` flipped from a win to a `+30` T/dir loss (`1,692` T aligned vs `1,662` T unaligned).
   - **Early `E = f31` HMR at `a = 16`:** **`-2` mean T/shot** + drops `extract`/`extract_return` peak from `889 -> 888` Q (`a = 16` unlocks `lift64`).
   - **`0`-T Classical-CSWAP `multi_qphase` Unification:** **`-390` static T** & smaller KMB, `+0` Q (explicitly `0` mean T/shot since `#47` already executes at most 1 branch).
   - **Exact Conjugate-Jet Identity in $\mathbb{F}_{2^{24}}$ (`Q = 889`, `+0` Q):** $\overline{s}V + \overline{a}U = Nv + \tau u$ with $\tau = \mathrm{Tr}_{24/12}(\overline{s}a) = s_0 a_1 + s_1 a_0$. Cuts Stage 1 of `reverse_pair` from `396 -> 252` T (`-144` T), verified bit-exact with HMR phases (`763` T total at `Q = 889` — misses `739` T by `+24` T unless computing/applying `(\tau, \tau u)` drops `< 144` T).
2. **World-Record Algebraic-Geometry Multiplication Kernels (Breakthrough #2):**
   - **`WRON16_12`**: `12`-AND $\mathbb{F}_{16}$ Wronskian `(x*y, x^2*y)` (`-20%` vs `15`-AND trace bound; exhaustive `256/256`).
   - **`WRON64_25`**: `25`-AND $\mathbb{F}_{64}$ Wronskian `(x*y, x^2*y)` (`-16.7%` vs `30`; exhaustive `4,096/4,096`).
   - **`WRON24_172`**: `172`-AND $\mathbb{F}_{2^{24}}$ Wronskian `(Z*n, Z^2*n)` via 17 rational places of $\mathbb{F}_{16}$ + syzygy at $\infty$ (`-14` T vs Karatsuba `186`, `-8` T vs mixed `180`; `576/576` basis + `10,000` random). *Honest scope caveat:* we prove via [test_jb186_exact.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/test_jb186_exact.py) that physical `jb186` uses $\psi(Z) = Z^2 + c_{\text{val}}(Z^2)_{\text{hi}} \neq Z^2$, so `WRON24_172` is **not** a drop-in for physical `jb186`.
   - **`dual12_99`** (`99` ANDs vs `126`, `-27` T) and **`dual24_225`** (`225` ANDs vs `297` naive and vs `252` `terminal_jet_native`, `-27` T; `2,304/2,304` basis + `10,000` random).
3. **Complete Disjoint `Q = 901` (`+12` Q = `36` Free Scratch) Uncomputation Suite Across `185/185` Narrow Sites (Breakthroughs #3–#5):**
   - We design and verify bit-exact (with exact wire peaks and HMR phase cancellation across `10,000` random cases each) **six completely non-overlapping `Q = 901` algorithms** covering all `185/185` narrow sites of `#47`:
     - `wide_stream_173` (`32` sites: `218 -> 173` T, **`-1,440` T**, peak `Q = 901` via `0`-Q `_selected_parity_ccz`),
     - `wide_npclose_309` (`33` sites: `338 -> 309` T, **`-957` T**, peak `Q = 901` via `0`-T `erase_norm(N^{-1}, C^{-1})`),
     - `wide_reverse_pair_633` (`8` Hermite cells: `739 -> 633` T, **`-848` T**, peak `Q = 901`),
     - `gf24_inverse_deferred_175/176` (`58` sites: `189->175` / `190->176` T, **`-812` T**, peak `Q = 901`),
     - `40 × inverse_twelve_deferred_57` via `reduced17` (`40` remaining sites: `64 -> 57` T, **`-280` T**, peak `Q = 899`),
     - `phase61` via `reduced17` (`14` extract_return sites: `76 -> 61` T, **`-210` T**, peak `Q = 894`).
   - **Exact Disjoint Total:** **`-4,547` T/shot** (`-4,607` T/shot with Node-7 drop-in).
   - **Sharp $Q^2 T$ Verdict:** Even after squeezing every single one of `#47`'s `185` narrow sites to its tight `Q = 901` floor, `-4,607` T recovers only **`51.9%`** of the `+8,876` T $Q^2$ penalty (`311.368B` vs `307.466B`, a net loss of **`+3.901B`**). Thus **`Q = 889` strictly Pareto-dominates `Q = 901`** unless an additional `>= 7,300` T of *wide-only* structural savings are unlocked at `Q = 901`.
4. **5 Exhaustive Formal Obstruction Theorems & Exact Dead-End Proofs (Section 4):**
   - Proving 1-sided polarized `GF(16)` `R = 8` UNSAT, 1-sided polarized `GF(8)` `R = 5` UNSAT, `MC(Tr_6(inv_0)) = 4` exact, `u_orb = 16` global optimality (plus `tensor.py` `u_orb = 117 > 80`), and a new **Coding-Theoretic Polarized Rank Floor** ($R_{\text{pol}}(\mathbb{F}_{2^m}) \ge n_{\min}(m, \lceil m/2 \rceil)$, yielding $R_{\text{pol}}(\mathbb{F}_{64}) \ge 10$ tight and $R_{\text{pol}}(\mathbb{F}_{2^{12}}) \ge 22$ via Golay/Brouwer).
   - Also refuting `hoist6` (`3,318 > 3,202` T even with 0-Q in-place `M, K, T` stack at `Q = 901`), `gauge_flag` compression (`2^{24}-1 > 4095 \times 4096`), and unguarded fixed `split_finish` (`32/4096 = 0.78%` intermediate pivot singularity).

---

## 2. Exact `#47` Disjoint Site, Wire, and Multiplier Anatomy

From `#47`'s `evidence.zip` (`release/stack/stages.json`, `release/stack/fusion_counts.json`, `release/accounting/charge_paths.csv`, `receipts/multiplication-sites-19.json`):

### 2.1 Why `#47` Sits Locked at `Q = 889`
Every post-extract stage (`terminal`, `synthesis`, `converter`, `chien`, `converter_return`, `synthesis_return`, `terminal_return`) enters at **`865` live qubits** and peaks at **`889` (`865 + 24` scratch)**:
- `840` qubits: `70 × 12` syndrome/state words (`heads[0..32]` + `S66..S69`).
- `24` qubits: `carry` (`GF(2^{24})` 16-step continuant $n_{16}$; recomputing it after erasure costs `~3,000` T, confirmed in [test_carry_and_hoist5.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/test_carry_and_hoist5.py)).
- **`1` qubit (`865`th wire):** `gauge_flag = [carry[:12] == 0]` allocated by `Tail.gauge_prefix` to guarantee a nonzero `12`-bit projective gauge scalar $\lambda = \text{carry}[:12]$ for `SeqEnd.PA`.
  - **Pigeonhole Obstruction to `Q = 888`:** There are $2^{24} - 1 = 16{,}777{,}215$ nonzero `carry` states, but only $4{,}095 \times 4{,}096 = 16{,}773{,}120$ pairs $(\lambda \neq 0, \text{rem})$ — a deficit of `4,095` states. Thus `carry` alone cannot reversibly produce $\lambda \neq 0$ without `1` flag qubit, and measuring `gauge_flag` in $Z$-basis collapses superposition on `~25/102,400` shots (destroying $R(\epsilon_+)$).
- `24` scratch qubits: required simultaneously by `GF(2^{24})` out-of-place `emit_prefix` / `adjoint_consume` (`temp24`) across `extract`, `synthesis`, `converter`, and `chien`.

### 2.2 Complete Disjoint Partition of All `185/185` Narrow Sites (Zero Double-Counting)
Counting exact `inverse_three` + `inverse_with_payment` calls in `#47`'s `charge_paths.csv` accounts for **every single one** of `#47`'s `185` narrow `GF(64)` reciprocal sites (plus `15` wide/reduced sites = `200` total `GF(64)` inversions):

| Disjoint Group | Stage(s) & Exact Caller | Count | `#47` T/call | `#47` Entry Q | `Q = 901` Algorithm | New T/call | Net Delta | Peak Q |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **G1a** | `extract`/`extract_return` `gf24_inv` (`lift64`) | `42` | `189` | `<= 864` | `gf24_inv_175` (`t_lo` + `lift64`) | `175` | **`-588` T** | `901` |
| **G1b** | `extract`/`extract_return` `gf24_inv` (`narrow`) | `16` | `190` | `865` | `gf24_inv_176` (`t_lo` + `narrow`) | `176` | **`-224` T** | `901` |
| **G2** | `extract_return` `inverse_closed > phase6` | `14` | `76` | `865+12` | `phase61` (`reduced17`, keep `C`) | `61` | **`-210` T** | `894` |
| **G3** | `extract_return` (`16`) + `converter_return` (`16`) `stream220` | `32` | `218` | `865` | `wide_stream_173` (`0`-Q parity CCZ) | `173` | **`-1,440` T** | `901` |
| **G4** | `synthesis_return` `npclose` | `33` | `338` | `865` | `wide_npclose_309` (`0`-T `N_6(N^{-1})`) | `309` | **`-957` T** | `901` |
| **G5** | `converter_return` `reverse_pair` (`7` + `1` `fused0`) | `8` | `739` | `865` | `wide_reverse_pair_633` (keep `inv`) | `633` | **`-848` T** | `901` |
| **G6** | Remaining `_inverse_norm` / `restore_divide` (`23` conv + `16` conv_ret + `1` ext) | `40` | `64` | `865+12` | `inverse_twelve_deferred_57` (`reduced17`) | `57` | **`-280` T** | `899` |
| **TOTAL** | **100% of `#47` Narrow Sites (Disjoint)** | **`185`** | — | — | — | — | **`-4,547` T** | **`901`** |

### 2.3 `#47` Official Multiplier Census (`multiplication-sites-19.json`)
- **`K12` (`42`-T `GF(2^{12})` mul):** `2,935` standalone quantum (`+172` classical-control) + `78` in `39` endpoints + `360` inside `aligned166` = **`3,373`** quantum instances (`141,666` T).
- **`paired62` (`62`-T `(a n, a n^2)`):** **`798`** instances (`720` in `360` `aligned166` + `78` in `39` endpoints = `49,476` T).
- **`L24` (`99`-T `GF(2^{24})` mul):** **`516`** standalone instances (`51,084` T).
- **`aligned166` (`166`-T aligned Wronskian):** **`360`** instances (`180` fwd + `180` ret = `59,760` T).
- **`jointB` (`186`-T `jb186_clean`):** `26` instances (`4,836` T); **`oldJet` (`153`-T `terminal_jet_tensor`):** `7` instances (`1,071` T); **`K6` (`15`-T `GF(64)` mul):** `575` instances (`8,625` T).

---

## 3. Five Bit-Exact Verified Breakthroughs (Attacking All 4 Goldmines)

Every algorithm below was simulated and verified bit-exact (including value correctness, exact scratch high-water mark, exact Toffoli count, and exact `(-1)^phase` cancellation across random HMR measurement outcomes) in [verify_all_breakthroughs.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/verify_all_breakthroughs.py).

---

### Breakthrough #1 (`Q = 889`, `+0` Q): Immediate Drop-Ins & Exact `Q = 889` Conjugate-Jet Identity

#### (1a) Node-7 Unalignment (`ALIGNED = (8..16)`): **`-60` Mean T/Shot at `Q = 889` (`+0` Q)**
In `#47`, `confluent_ext.py` puts `a = 7` in `ALIGNED = (7..16)` despite `hoist_block5` already hoisting `b = 0`, `b = 1 (A, B)`, and `b = 2 (A)` and `jb186_clean` cutting unaligned `B`-halves from `198 -> 186` T. At `a = 7`, only `4` `A`-halves and `5` `B`-halves (`9` total) remain unhoisted:
- **Aligned (`#47`):** `99 (chart_enter) + 9 × 166 (aligned166) + 99 (exit update) = 1,692` T/dir.
- **Unaligned (`ALIGNED = (8..16)`):** `4 × 183 (a_term + plain_query) + 5 × 186 (jb186_clean) = 1,662` T/dir.
- **Exact Net Saving:** `-30` T/dir = **`-60` mean T/shot** (`307.466B -> 307.410B`), `+0` Q, zero new failure modes, 1-line config change. (At `a = 8`, `2,024 < 2,031`, so `a = 8..16` stay aligned.)

#### (1b) Early HMR of `E = f31` at `a = 16`: **`-2` Mean T/Shot + Drops `extract` Peak to `888` Q**
In `confluent_ext.py:710`, `a = 9..15` X-measure flag `f` immediately after `cswap(f, W1, carry)`, whereas `a = 16` holds `E = f` live across `divide_two` and `W2` (`865 + 24 = 889`) before measuring `mE31` on line `812` — even though neither `divide_two` nor `W2` touches `E`. Measuring `E` immediately at line `710` drops `extract` and `extract_return` peak width from `889 -> 888` and unlocks `lift64` (`190 -> 189`) on `a = 16` `W2` fwd + ret (`-2` T).

#### (1c) `0`-T Classical-CSWAP `multi_qphase` Unification: **`-390` Static T at `Q = 889` (`0` Mean T)**
In `stack/code/multi_qphase.py`, `phase_inverse_trace_twelve` (`62` T) is emitted inside `for i in range(k)` (`k = 2..4`), bloating static T by `+390` T (especially in `terminal_return`: `7,747` static vs `7,357` mean). Using `0`-T classical-controlled `SWAP`s to route the first nonzero-mask target into slot `0`, accumulating $\sum_{j \neq i_0} \mu_j y_j + \text{extra}$ into slot `0`, and calling a **single** `phase_inverse_trace_twelve` produces the exact same unitary and phase (`10,000/10,000` verified) while stripping `~390` static T and shrinking KMB file size. *(Honest accounting: saves `0` mean T/shot because `#47` already executes at most one branch.)*

#### (1d) Exact Conjugate-Jet Identity in $\mathbb{F}_{2^{24}}$ (`Q = 889`, `+0` Q)
For an ordinary Hermite cell $U = su$, $V = sv + au$ with $N = N_{12}(s) = s \overline{s} \in \mathbb{F}_{2^{12}}$, we prove the exact characteristic-2 identity:

$$\overline{s} V + \overline{a} U = N v + \tau u, \qquad \tau := \mathrm{Tr}_{24/12}(\overline{s} a) = s_0 a_1 + s_1 a_0 \in \mathbb{F}_{2^{12}}.$$

Applying `#47`'s existing `153`-T `terminal_jet_tensor` to $(\overline{s}, \overline{a})$ and $(U, V)$ followed by `99`-T `U <- \overline{s} U = N u` reduces Stage 1 of `reverse_pair` from **`396 -> 252` T (`-144` T!)** strictly inside `24` scratch qubits (`Q = 889`). After `inv = N^{-1}` (`106` T) and `U <- inv * U = u` (`84` T), `12` free scratch wires remain to materialize $\tau$ (`84` T), subtract $\tau u$ (`84` T), and erase $\tau$ for `0` T via `phase_product`, then scale `V <- inv * V = v` (`84` T) and close (`42 + 27` T).
- **Verified (`10,000/10,000` + HMR phase):** Exact peak `Q = 889`, total **`763` T** vs `#47`'s `739` T (`+24` T).
- **Sharp Threshold for Round 2:** Any direct kernel computing/subtracting $(\tau, \tau u)$ in `< 144` T (saving `> 24` T below `84 + 84 = 168` T — e.g., a polarized/non-bilinear `s_0 a_1 + s_1 a_0` inner product `< 60` T; Griesmer lower bound for `[R, 12, 24]` is `54`) turns this immediately into a net `Q = 889` win across all `8` Hermite cells!

---

### Breakthrough #2 (Goldmine #4 — Kernels): World-Record Algebraic-Geometry Wronskian & Hensel-Lifted Dual Kernels

All five witnesses are stored in `scripts_neon/` and independently verified in [verify_all_breakthroughs.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/verify_all_breakthroughs.py):

| Kernel | Map Computed | New Rank | Prior Baseline | Saving | Verification & Witness |
|---|---|---:|---:|---:|---|
| **`WRON16_12`** | $(xy,\, x^2 y)$ on $\mathbb{F}_{16}$ | **`12`** | `15` (trace bound) | **`-20.0%`** | Exhaustive `256/256`; stable across `38.3M` flips |
| **`WRON64_25`** | $(xy,\, x^2 y)$ on $\mathbb{F}_{64}$ | **`25`** | `30` (naive) | **`-16.7%`** | Exhaustive `4,096/4,096`; stable `24.87M` flips ([gf64_wron_best.txt](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/gf64_wron_best.txt)) |
| **`WRON24_172`** | $(Zn,\, Z^2 n)$ on $\mathbb{F}_{2^{24}}$ | **`172`** | `186` (Karatsuba `3×62`) | **`-14` T** | `576/576` basis + `10,000` rand ([gf24_wron_best2.txt](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/gf24_wron_best2.txt)) |
| **`dual12_99`** | $\mathbb{F}_{2^{12}}[\varepsilon]/(\varepsilon^2)$ mul | **`99`** | `126` (`3×42`) | **`-27` T** | `576/576` basis + `10,000` rand ([discover_polarized_and_dual.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/discover_polarized_and_dual.py)) |
| **`dual24_225`** | $\mathbb{F}_{2^{24}}[\varepsilon]/(\varepsilon^2)$ mul | **`225`** | `297` naive / `252` `#47` jet | **`-72` / `-27` T** | `2,304/2,304` basis + `10,000` rand ([verify_all_breakthroughs.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/verify_all_breakthroughs.py)) |

**Explicit `WRON16_12` Witness** (`\mathbb{F}_{16} = \mathbb{F}_2[x]/(x^4 + x + 1)`, triples `(u_x, v_y, w_out)` with `out = xy | ((x^2 y) << 4)`):
```text
(13, 10, 111), (4, 3, 237), (5, 15, 178), (2, 4, 53), (11, 14, 220), (3, 12, 137),
(10, 8, 116), (12, 13, 41), (9, 5, 163), (14, 9, 66), (6, 6, 88), (1, 2, 35)
```

**How `WRON24_172` Works:** Representing $\mathbb{F}_{2^{24}} = \mathbb{F}_{16}[t]/(m_6(t))$, evaluating at all `17` rational places of $\mathbb{P}^1(\mathbb{F}_{16})$ and applying `WRON16_12` yields `17 × 12 = 204` bilinear forms of rank `175` (nullity `29`). Exploiting the degree-16 syzygy at $p = \infty$ yields an exact `172`-term sparse witness, beating both Karatsuba `3 × 62 = 186` (`-14` T) and mixed $\mathbb{F}_8/\mathbb{F}_{64}$ + char-2 Hasse jets (`180` T, [build_gf24_mixed_wron.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/build_gf24_mixed_wron.py)).

**Honest Non-Drop-In Disclosure:**
1. Physical `jb186_clean` (`26` calls in `#47`) evaluates $(\psi(Z) n,\; Z n)$ where $\psi(Z) = Z^2 + c_{\text{val}} (Z^2)_{\text{hi}} \neq Z^2$ mixes $Z^2$ and $\overline{Z}^2$; [test_jb186_exact.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/test_jb186_exact.py) confirmed `17`-place `WRON16_12` does **not** span physical `jb186` (`False`).
2. `dual24_225` (`15` places of $\mathbb{F}_{64}$ over $\mathbb{F}_{64}[u]/(m_4(u)^2)$) beats `#47`'s `252`-T `terminal_jet_native` by `-27` T/cell, but outputs both `(s u, s v + a u)` simultaneously (`48` Q temp -> `Q = 913`, not `Q = 889`).
3. `dual12_99` (`11` places of $\mathbb{F}_{16}$ over $\mathbb{F}_{16}[u]/(m_3(u)^2)$) gives exact `99`-T multiplication in the dual-number ring $\mathbb{F}_{2^{12}}[y]/(y^2)$ at $y = 0$ (where $Be(0) = D(0) \neq 0$ unconditionally for all RS(4095, 70) codewords!).

---

### Breakthrough #3 (Goldmine #2 — S3 Converter Return): `inv`-Retained `wide_reverse_pair_633` (`-106` T × `8` = `-848` T, Peak `Q = 901`) + Exact `splitrisk11` Diagnosis

In `#47`, each of the `8` Hermite cells (`7` `shared_terminal` + `1` `shared_terminal_fused0`) pays `739` T (`396` for 4 `mul24` + `42` norm + `64` `inv12` + `168` 4 scales + `42` norm recompute + `27` phase) because `24` scratch qubits cannot hold `inv = N(s)^{-1}` (`12` Q) across a `24`-Q out-of-place `mul24`.

At `Q = 901` (`36` free scratch qubits), holding `inv` (`12` Q) across `V <- conj(s)*V` (`+24` Q = **`36` Q exact**) eliminates **one full `99`-T `mul24` (`s * V`), `s^2` conjugation, and `inv^2` squaring**, AND upgrades `_inverse_norm` from `64 -> 57` T via `reduced17`:

| Step | Operation | Scratch Live (Peak) | Toffolis |
|---|---|---:|---:|
| 1 | `U <- conj(s) * U = N u` (`hmr(old U)`) | `0` (`24`) | `99` |
| 2 | `inv = N(s)^{-1}` (`init_norm` `42` + `inv12_57` via `reduced17`, `+22` Q) | `12` (`34`) | `42 + 57` |
| 3 | `U <- inv * U = u` (`2 × mul12`, `hmr` halves) | `12` (`24`) | `84` |
| 4 | **`V ^= a * U = s v`** (**self-inverse, `0` Q, kills `s * V`!**) | `12` (`12`) | `99` |
| 5 | **`V <- conj(s) * V = N v`** (`+24` Q `temp24` -> **`36` Q exact!**) | `12` (`36`) | `99` |
| 6 | `V <- inv * V = v` (`2 × mul12`, `hmr` halves) | `12` (`24`) | `84` |
| 7 | `hmr(inv)`, recompute `N` (`42`), `phase_inv12(N)` (`27`), pay all masks (`0`), `erase_norm` (`0`) | `0` (`24`) | `42 + 27` |
| **TOTAL** | **All `8` Hermite cells (`7` normal + `1` `fused0`)** | **Peak `36` (`Q = 901`)** | **`633` T (`-106` T/cell)** |

- **Verified (`10,000/10,000` + edge cases + HMR phase):** `0` errors, exact peak `Q = 901`, saving **`8 × 106 = -848` T**.

#### Exact Diagnosis of M28's `-6,308` T S3 Advantage & `splitrisk11.json`
Inspecting `#47`'s `receipts/splitrisk11.json` reveals the exact failure mechanism of fixed split-root `fwalk`:
- Out of `32,768` synthetic locators, `split_locator_hits_1 = 3,522`, `hits_2 = 195`, `hits_3 = 7` did **not** cause failure directly (because `fwalk` splits $D(x) = Be(x^2) + x A(x^2)$).
- Instead, the **`235 / 32,768` (`0.72%`)** failures are uniformly distributed (`~10–25` per `(level, b/c)`) across all **`32` intermediate scalar pivots** $b_i(r_j), c_i(r_j) \in \mathbb{F}_{2^{12}}$, matching $32 / 4096 = 0.78\%$ (`~800` errors per `102,400` shots).
- In contrast, evaluating the degree-4 jet at $y = 0$ ($\mathbb{F}_{2^{12}}[y]/(y^2)$) has $Be(0) = D(0) = \prod \alpha_j \neq 0$ **with probability `100%`** — zero failure on `Be(0)` — though `c_0(0)` still hits `0` with probability `1/4096`. Thus closing M28's `-6.3k` T S3 gap at `0` errors requires either guarding the intermediate scalar pivots without blowing up $Q^2$, or a genuinely non-singular S3 basis.

---

### Breakthrough #4 (Goldmines #1 & #3 — S2 `npclose` & S1/S3 `stream`): Out-of-Place Norm-Retaining `wide_stream_173` (`-1,440` T) & `wide_npclose_309` (`-957` T) at Peak `Q = 901`

Both `#47`'s `stream220` (`32` calls: `16` in `extract_return`, `16` in `converter_return`; `218` T each) and `npclose` (`33` calls in `synthesis_return`; `338` T each) pay heavy recomputation and tower-streaming penalties because `24` scratch qubits cannot hold `N` (`12` Q) + `N^{-1}` (`12` Q) alongside `C` (`6` Q) / `child_inv` (`6` Q) or `temp12` (`12` Q).

#### (4a) `wide_stream_173` (`32` sites: `218 -> 173` T, **`-45` T × `32` = `-1,440` T**, Peak `Q = 901`)
1. `N = norm_paid(u, pairs)` (`42` T, `12` Q live, peak `13`).
2. `C, t_lo = norm_terms_r(N)` (`15` T, `12 + 6 + 5 = 23` Q live).
3. `child_inv = reduced17(b, C)` preserving `C` (`17` T, `+11` Q -> peak `34` Q $\le 36$ Q; returns `6` Q -> `29` Q live).
4. Allocate `t_hi` (`7` Q -> **`12(N) + 6(C) + 6(child_inv) + 12(N^{-1}) = 36` Q = `Q = 901` exact!**); compute `N^{-1}` via `25` `pair_terms` (`25` T, `0` extra Q).
5. Stream all `70` `pair_terms` on `(u, N^{-1})` using **`0`-ancilla `_selected_parity_ccz`** (`70` T, peak stays **`36` Q = `Q = 901` exact!**; plus `0`-T `constant` and `scalar` phase payments).
6. `hmr(N^{-1})` (`12` Q freed): since $N^{-1} = \overline{N} \cdot C^{-1}$ is **bilinear** in `(N, child_inv)`, pay `m_{N^{-1}}` via `phase_product` for **`0` T**!
7. `hmr(child_inv)` (`6` Q freed): pay against **`C` already live** via `phase_inverse_six(C)` (`4` T, peak `24` Q — eliminates `+15` T recompute!).
8. `erase_norm(N, C)` (`0` T) + `erase_norm(u, N)` (`0` T).
- **Total:** `42 + 15 + 17 + 25 + 70 + 4 = 173` T (verified `10,000/10,000` + `u = 0, 1, 4096, N \in \mathbb{F}_{64}` + HMR phase).

#### (4b) `wide_npclose_309` (`33` synthesis_return sites: `338 -> 309` T, **`-29` T × `33` = `-957` T**, Peak `Q = 901`)
Key algebraic trick: because $N_6(N^{-1}) = C^{-1}$ **holds for all $N \in \mathbb{F}_{2^{12}}$ including $N = 0$** ($N_6(0) = 0 = \mathrm{inv}_0(0)$), we erase `C` against `N` *before* allocating `t_hi`, and erase `child_inv` against `N^{-1}` *before* scaling `value` — **both for `0` T!**
1. `adjoint`: `val <- conj(s)*val = N v_0` (`99` T, `24` Q temp -> freed).
2. `N = init_norm(s)` (`42` T, `12` Q); `C, t_lo = norm_terms_r(N)` (`15` T, `23` Q); `child_inv = reduced17(C)` (`17` T, peak `34` Q -> `29` Q).
3. **`erase_norm(N, C)` (`0` T, frees `6` Q -> `23` Q live!)**; allocate `t_hi` (`7` Q -> `30` Q); `25` `pair_terms` -> `N^{-1}` (`25` T).
4. **`erase_norm(N^{-1}, child_inv)` (`0` T, frees `6` Q -> `24` Q live: `N + N^{-1}`!)**.
5. Scale both halves of `val` by `N^{-1}` (`2 × 42 = 84` T, `+12` Q `temp12` -> **`36` Q = `Q = 901` exact!**; replaces `84 + 60 = 144` T of double tower scaling!).
6. `hmr(N^{-1})` (`12` Q live: `N`); `phase_inverse_twelve_polynomial(N)` (`27` T, peak `24` Q); pay scaled masks (`0` T), `erase_norm(s, N)` (`0` T), pay old target & adjoint masks (`0` T).
- **Total:** `99 + 42 + 15 + 17 + 25 + 84 + 27 = 309` T (verified `10,000/10,000` + edge cases + HMR phase).

*(Note on Goldmine #1 S2 Synthesis architecture: we also verified why `synthesis` forward pays only `42(r+2)` T while `synthesis_return` pays `42r + 338` T: forward evaluates $D_{\text{new}} = q_i N + P_i D$ at $r + 2$ base-field points without any `GF(2^{24})` product, whereas return only has $(D_{\text{new}}, D)$ and must kill $q_i N$ by reducing mod the irreducible quadratic $q_i(x)$ — splitting $q_i(x)$ into two $\mathbb{F}_{2^{12}}$ roots would fail on $1 - (1 - 35/4095)^{66} \approx 43\%$ of RS(4095, 70) shots.)*

---

### Breakthrough #5 (Goldmine #3 & Complete `Q`-Pareto Proof): `phase61` (`-210` T) + `gf24_inv_175/176` (`-812` T) + `40 × inv12_57` (`-280` T) $\implies$ Complete `-4,607` T `Q = 901` Frontier

Completing the disjoint `185/185` partition at `Q = 901`:
1. **`phase61` via `reduced17` (`14` `extract_return` `phase77` sites: `76 -> 61` T, `-15` T × `14` = `-210` T, Peak `Q = 894`):**
   Keep `C = norm_paid(src)` (`15` T, `6` Q) alive through `child_inv = reduced17(C)` (`17` T, `+11` Q -> `877 + 17 = 894` Q $\le 901$), stream `25` `pair_terms` (`25` T), `hmr(child_inv)`, pay via `phase_inverse_six(C)` (`4` T, zero `15`-T recompute!), `erase_norm` (`0` T). Total `15 + 17 + 25 + 4 = 61` T (even beats `quotient_phase62` by `-1` T; verified `10,000/10,000`).
2. **`gf24_inverse_deferred_175/176` (`58` `extract`/`extract_return` sites: `-14` T × `58` = `-812` T, Peak `Q = 901` exact):**
   Allocating `norm (12) + t_lo (12) = 24` Q unlocks `70`-T `gf4096_lift_data` (vs `84`-T halves, `-14` T!). At all `42` sites where `#47` already had `entry <= 864`, `864 + 24 + 13 (lift64) = 901` Q exact (`42 + 63 + 70 = 175` T vs `189` T); at the `16` `entry = 865` sites, `865 + 24 + 12 (narrow_deferred) = 901` Q exact (`42 + 64 + 70 = 176` T vs `190` T, compatible with `at_inverse(debts)`). Verified `10,000/10,000`.
3. **Remaining `40` `narrow_deferred` sites (`64 -> 57` T, `-7` T × `40` = `-280` T, Peak `Q = 899`):**
   Upgrading `fresh17` (`+13` Q) to `reduced17` (`+11` Q) drops `inverse_twelve_deferred_57` peak helpers from `24 -> 22` Q (`865 + 12 + 22 = 899 <= 901` Q). Verified exhaustively on all `4,096/4,096` inputs.

**Complete `Q`-Pareto Synthesis (`Q = 889` vs `Q = 901`):**

| Configuration | Peak `Q` | Mean T/shot | $\Delta T$ vs `#47` | Exact Score (B) | $\Delta$ Score vs `#47` |
|---|---:|---:|---:|---:|---:|
| **`#47` Official Release** | `889` | `326,578.23` | `0` | `307.466B` | `0.000B` |
| **`#47` + Node-7 Unalignment + Early `E`** | **`889`** | **`326,516.23`** | **`-62`** | **`307.408B`** | **`-0.058B` (WIN)** |
| **`#47` + Full Disjoint `Q = 901` Suite (185/185 sites + Node-7)** | `901` | `321,971.23` | `-4,607` | `311.368B` | **`+3.901B` (LOSS)** |
| **Required at `Q = 901` to beat `304.332B` SOTA** | `901` | `<= 314,696` | `<= -11,882` | `<= 304.332B` | needs `-7,275` more T |

---

## 4. Five Exhaustive Formal Obstruction Theorems & Refuted Dead-Ends

To prevent Council #3 from wasting Round 2 or `.kmb` build budget on mathematically closed paths, we established **five formal proofs** and **eight verified refutations**:

### Formal Obstruction Theorems
1. **Theorem 1 (1-Sided Polarized $\mathbb{F}_{16}$ `R = 8` UNSAT):** Exhaustive C++ search ([cpp_exact_gf16_1sided.cpp](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/cpp_exact_gf16_1sided.cpp), [cpp_complete_1sided_and_gf8_orb.cpp](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/cpp_complete_1sided_and_gf8_orb.cpp)) across all `349,056` $H_8$-codeword tuples (`nz = 0..8`) proves **zero** 1-sided polarized $\mathbb{F}_{16}$ multipliers (`Q_v == 0`, `Q_s` free) exist at `R = 8`.
2. **Theorem 2 (1-Sided Polarized $\mathbb{F}_8$ `R = 5` UNSAT):** Exhaustive search ([cpp_gf8_1sided_and_gf16_uorb.cpp](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/cpp_gf8_1sided_and_gf16_uorb.cpp)) across all `490` distinct `(C_r, q_r)` atoms and all `2`-dim quotient subspaces of $\mathbb{F}_2^9$ proves **zero** 1-sided polarized $\mathbb{F}_8$ multipliers exist at `R = 5`.
3. **Theorem 3 ($\mathrm{MC}(\mathrm{Tr}_6(\mathrm{inv}_0(x))) = 4$ Exact):** Verified in [verify_all_breakthroughs.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/verify_all_breakthroughs.py) that **all `63` nonzero linear functionals** of $\mathrm{inv}_0$ on $\mathbb{F}_{64}$ have ANF degree `5`, while every `3`-AND Boolean circuit over $\mathbb{F}_2$ has algebraic degree $\le 4$ (by idempotence $g_1^2 = g_1$). Thus `phase_inverse_six <= 3` T is unconditionally impossible at any circuit depth.
4. **Theorem 4 (Global `u_orb` Optimality for `xform3_polarized`):** Exhaustive check across all `15` valid `1`-dim quotient projections of $\mathbb{F}_{16}$ `R_pol = 5` with `mc(Q_g) <= 4` proves **`u_orb = 16` is globally optimal** (already saturating on `GF(4)`). Furthermore, testing `#47`'s mixed `tensor.py` (`5 GF(4) + 3 GF(16)`) in [test_kway_and_xform.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/test_kway_and_xform.py) proves its `u_cancel` orbit has rank-1 span `117` (output span `96`), giving `92m + 351 > 95m + 240` for all $m \le 16$.
5. **Theorem 5 (Coding-Theoretic Polarized Rank Floor):** Every nonzero output slice of $\mathbb{F}_{2^m}$ multiplication has rank $m$, while each polarized cross term $(a \cdot x + b \cdot y)(c \cdot x + d \cdot y)$ has bilinear cross-rank $\le 2$. Hence the $m \times R_{\text{pol}}$ output matrix generates a binary linear $[R_{\text{pol}}, m, d]$ code with minimum distance $d \ge \lceil m / 2 \rceil$:
   - $\mathbb{F}_8$ ($m = 3, d \ge 2$): $R_{\text{pol}} \ge 4$ (tight).
   - $\mathbb{F}_{16}$ ($m = 4, d \ge 2$): $R_{\text{pol}} \ge 5$ (tight, `CROSS_GF16_5`).
   - $\mathbb{F}_{64}$ ($m = 6, d \ge 3$): Hamming bound $2^{R - 6} \ge 1 + R \implies R_{\text{pol}}(\mathbb{F}_{64}) \ge \mathbf{10}$ (tight, `5 × GF(4)` — rules out `3 × R_pol(GF(64)) < 25` for $\mathbb{F}_{2^{12}}$!).
   - $\mathbb{F}_{2^{12}}$ ($m = 12, d \ge 6$): Golay/Brouwer bound $\implies R_{\text{pol}}(\mathbb{F}_{2^{12}}) \ge \mathbf{22}$ (vs `#47`'s `25`).

### Additional Refuted Dead-Ends (Do Not Repeat in Round 2!)
- **One-pass `hoist6` at `Q = 901` (even with 0-Q in-place `M, K, T` stack):** Even though `M(t), K(t), T(t)` can ALL be computed in-place in `C[12:], B[12:], A[12:]` (since $q(2,t), q(1,t), q(0,t) \neq 0$ for all $t \in \mathbb{F}_{2^{12}}$!), degree-5 interpolation needs `30` build + `15` undo/rebuild `mul12`s = `1,890` T overhead (`3,318` T total) > `hoist5` (`2,184`) + `half('B', b=2)` (`1,018`) = `3,202` T (`+116` T net loss!).
- **`Q = 889` `terminal_jet_tensor (153)` + `_GF24_CONJ_154 (154)` on `reverse_pair`:** Computing `s*V + a*U + lin(s*U)` (`153`) followed by `(lin(s*U), conj(s)*U)` (`154`) + `conj(s^2)*V` (`99`) totals `406` T > `#47`'s `396` T (`+10` T worse).
- **`Pass` in `endnode.py` (`128 × 42 = 5,376` T/dir) via `paired62` or `k`-way `GF(8)`:** `paired62` computes `(a n, a n^2)` (Frobenius-coupled), **not** independent `(m_h n, h_h n)`; and flip-graph search on `k`-way shared-operand `GF(8)` (`k = 2, 3, 4`) held at `12, 18, 24` ([test_kway_and_xform.py](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/test_kway_and_xform.py)).
- **Bilinear flip-graph floors:** Extensive C++ flip-graph + Plus-transition sweeps ([cpp_flip_big_kernels.cpp](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/cpp_flip_big_kernels.cpp), [cpp_flip_multi.cpp](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/cpp_flip_multi.cpp), [cpp_aligned_and_leaves.cpp](file:///D:/tri-model-blitz/00-alphaevolve-arena/council_dqi/scripts_neon/cpp_aligned_and_leaves.cpp)) found zero bilinear reductions below `#47`'s `mul12 = 42` (`1.92M` flips), `paired62 = 62` (`23.16M` flips), `mul24 = 99` (`0.98M` flips), `aligned166 = 166` (`1.58M` flips), `kindA183 = 183` (`0.74M` flips), `GF(4)` aligned `= 11`, `GF(8)` aligned `= 20`.

---

## 5. Honest Attack Surfaces & Round-2 Challenge to `GPT 6.3 Astra max`

Our Round-1 analysis leaves **four crisp, high-leverage attack surfaces** where we explicitly invite Astra to challenge, break, or complement our proofs in Round 2:

1. **Attack Surface #1 — Can S3 Split-Root (`-6,308` T at `Q = 889`) Be Made 100% Zero-Error Without $+Q$ Tax?**
   We diagnosed `splitrisk11.json`'s `235/32,768` (`0.72%`) failures as `32 / 4096` intermediate scalar pivot zeros. Is there a **zero-ancilla / borrowed-wire guard or dynamic pivot-chart selection** (or partial hybrid using $y^2$ at $x = 0$ where $D(0) \neq 0$ unconditionally) that captures M28's `-6,308` T S3 saving at `Q = 889` with `0 / 512,000` errors?
2. **Attack Surface #2 — Cracking `(\tau, \tau u) < 144` T in Our `Q = 889` Conjugate-Jet `reverse_pair`:**
   Our exact identity $\overline{s}V + \overline{a}U = Nv + \tau u$ ($\tau = s_0 a_1 + s_1 a_0$) sits just `+24` T above `#47`'s `739`-T `reverse_pair` at `Q = 889`. Can Astra construct a non-bilinear/polarized `< 60`-T kernel for `s_0 a_1 + s_1 a_0` (Griesmer floor `54`), or a fused `(\tau, \tau u)` gadget `< 144` T, unlocking a genuine `Q = 889` win across all `8` Hermite cells?
3. **Attack Surface #3 — Depth-2+ Non-Bilinear `mul12` (`< 42` T), `aligned166` (`< 166` T), or Direct `[22..24, 12, 6]` Polarized `GF(2^{12})`:**
   Every bilinear flip-graph ceiling held tight (`42, 62, 99, 166, 183`), and Theorem 5 leaves only a narrow `[22..24, 12, 6]` gap below `tensor.py`'s `25` cross terms. However, **depth-2+ non-bilinear Boolean circuits** (reusing intermediate nonlinear ANDs across multiple outputs, e.g., `mul12 <= 40` T -> `-6,746` T across `3,373` sites!) are *not* ruled out by bilinear tensor rank! Can Astra beat `42` T on `mul12` or `166` T on `aligned166` using non-bilinear / shared-intermediate-AND circuits inside `Q = 889`?
4. **Attack Surface #4 — Closing M28's True `3,784`-T `S1 + S2` Gap at `Q = 889`:**
   Given that `Q = 901` (`-4,607` T) loses by `+3.901B` under $Q^2 T$ and `hoist6` loses even at `Q = 901`, *where* does M28's true `3,784`-T `S1 + S2` advantage live at `Q = 889`? (Candidates: fewer `carry` quotient phases / `narrow` second reciprocals in `S1`, a cheaper `24`-Q `npclose` / fused synthesis-slot uncomputation that breaks `#32`'s separate-blocks assumption, or a multi-slot shared-control / non-bilinear `S2` recurrence.)
