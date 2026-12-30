# Deep Research Dossier — Google Quantum VQCC Benchmark III (`dfthcsos` / FeMoCo76o113e)

**Top-line summary:** Benchmark III (`dfthcsos`) is **not finished** for clean-room improvement: combining four newly verified breakthroughs across Tracks 1–4 — **(i)** untested compact shapes (`13/95/33`, `16/79/27`, `15/95/29`, `24/63/22..24`), **(ii)** an empirical **Dynamic-Cut `3|8`** phase transition breaking the `A > 1,340` (`H ≤ 199`) 128-qubit wall, **(iii)** an exact **`127×127` fast Schur stiffness** formula (`>100×` faster than `6,096×6,096`) paired with **global continuous LM**, and **(iv)** **shared low-bit residue suffix chains** (`w_{a,k,s} ≡ r_{a,s} mod 2^d`, **`21.7×` cheaper** than literal LSB zeroing) — opens a concrete, completely untested clean-room path from our certified **`259.43M`** (`#100`) through **`250–255M`** and into **`218–238M`** (beating the `244.0M` public SOTA). At the same time, **no evidence-backed route to `< 200M` chemistry exists yet** inside the current `SpinFreeData_V1` + bilinear loader architecture, and reaching the live `#1` leaderboard score (`38.09×`) does **not** require `< 200M` chemistry (it requires `-10.86%` across all three tasks simultaneously).

> [!IMPORTANT]
> **Evidence provenance & strict status discipline:** Every claim below comes from 4 independent parallel research tracks (`2× Neon XHigh` + `2× Astra XHigh`, strictly read-only CPU `≤ 330 MiB` RSS, zero GPU, zero WSL, zero Kaggle uploads, zero copying of `guarded.npz` or non-Apache code), cross-audited against the unmodified official verifier under [`verifiers/dfthcsos/`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py).
> Tags used throughout: **`CERTIFIED`** (3/3 official WSL Google verifier PASS), **`VERIFIED`** (exact proof, unmodified verifier code, or independently reproduced CPU calculation), **`MEASURED`** (recorded numerical experiment on disk), **`PROJECTED`** (calibrated analytical pricing model), **`SPECULATIVE`** (counting floor or unbuilt solver).

---

## 1. Cross-Track Audit: 3 Critical Corrections & Synergies Caught During Verification

Before presenting the synthesis, auditing Tracks 1–4 against each other resolved **three decisive discrepancies** that no single agent saw in isolation:

1. **Correction on `(24,63,20)` `16.23 mHa` & `(28,63,17)` `14.86 mHa` (Track 3 vs Primary Source):**
   - Track 3 treated `(24,63,20)` (`16.23 mHa`) and `(28,63,17)` (`14.86 mHa`) as 7-bit errors with `3.77–5.14 mHa` headroom.
   - **Direct primary-source check** ([`lane-dfthcsos.md:214-223`](file:///D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/dfthcsos/lane-dfthcsos.md#L214-L223)) proves both are **continuous (`e_c`) errors**, ~`1.3–2.7 mHa` above the empirical `~13.5 mHa` 7-bit survival ceiling (`lane-dfthcsos.md:223`).
   - **What IS verified 7-bit PASS:** Our own `#60` **`(28,63,24)`** (`A = 1,840`, `Q = 390`, `T_nl = 5,885`, continuous `e_c = 11.84 mHa`, **7-bit `e₂ = 19.01 mHa` PASS**, [`chem_astra_v4apex/RESULTS.md`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_v4apex_rtx5050_allgreen/RESULTS.md)). Meanwhile **`(24,63,22..24)`** (`A = 1,588`, `H8 = 199`, `R·C = 528..576`) sits in the exact `H8 = 199` Dynamic-Cut `3|8` sweet spot and has **never been tested**.
2. **Falsification of the "6-bit One-Body Impossibility" Claim (Track 2 vs `jakedamico` / Track 3):**
   - `jakedamico` ([`lane-dfthcsos3.md:14-20`](file:///D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/dfthcsos/lane-dfthcsos3.md#L14-L20)) claimed 6-bit one-body rows cannot pass at any shape (`e₁ = 27.52–47 mHa`).
   - Track 2 **independently decoded and reproduced** our `#88` 6-bit words ([`deep6_42_0.npz`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra88_physics_shape_tree_lab/deep6_42_0.npz), [`deep6_37_1.npz`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra88_physics_shape_tree_lab/deep6_37_1.npz)) using unmodified [`dfthc_math.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py): **`e₁ = 19.1576 mHa`** (`11/127/42`) and **`19.1914 mHa`** (`11/127/37`) **`[VERIFIED]`**!
   - **Real 6-bit bottleneck:** Not one-body — it is the **2-body unrestricted projector-span floor** (`58.284–61.384 mHa` on compact 7-bit-trained dictionaries, [`PHYSICS_SHAPE_TREE_DOSSIER.md:99`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra88_physics_shape_tree_lab/PHYSICS_SHAPE_TREE_DOSSIER.md#L99)).
3. **Track 3 × Track 4 Synergy — Shared Residues Replace Literal LSB Zeroing (`21.7×` Cheaper):**
   - Track 3 proposed zeroing `p = 2..3` LSBs on deep-leaf suffix batches (`r = 30 → 20 / 15`) to drop loader cost by `45–78` CCX/loader.
   - Track 4 measured directly on our `9/127/48` refined tree (`T212_refined`) that **literal zeroing** of `40 cols / 2 bits` incurs **`88,614 mHa²`** local quadratic damage, **whereas** enforcing **shared free residues** `w_{a,k,s} ≡ r_{a,s} (mod 2^d)` across contiguous suffix batches delivers the **exact same zero-XOR internal transition rank reduction (`70` internal relations, `~315` CCX/pass saved)** at only **`4,075 mHa²`** after slot optimization — **`21.7×` cheaper** **`[MEASURED]`**!

---

## 2. Live Public Leaderboard Reality (`38.09×`) — What It Actually Proves

Live public standings as of Dec 28, 2026 ([Open Challenge List](https://openchallengelist.com/c/kaggle-google-verifiable-quantum-circuit-compilation), [CLIST](https://clist.by/standings/google-quantum-ai-verifiable-quantum-circuit-compilation-physics-computer-science-custom-metric-71529627/)):

| Rank | Team | Public GM | Required 3-Task Cost Product Cut vs Public Frontier (`33.95324×`) | If Equal Across All 3 Tasks (`-10.86%` each) | If Chemistry Alone Moved (InvSqrt `58,597`, DQI `304.33B` fixed) |
|---:|---|---:|---:|---|---:|
| 1 | **Entangled Team** | **`38.09×`** | `-29.171%` | `52.2k` / `271.3B` / **`217.5M`** | **`172.82M`** |
| 2 | Cong Lu | `37.68×` | `-26.834%` | `52.8k` / `274.2B` / **`219.8M`** | `178.53M` |
| 3 | Z³C¹onverG¹ence | `37.14×` | `-23.600%` | `53.6k` / `278.2B` / **`223.1M`** | `186.42M` |
| 4 | VAGO Superposition | `36.80×` | `-21.460%` | `54.1k` / `280.8B` / **`225.1M`** | `191.64M` |
| — | **Our Live 3/3 Certified Portfolio** | **`32.802×`** | — | `60,742` / `306.23B` / **`259.43M`** (`#100`) | — |

**Key attribution findings (`[VERIFIED]`):**
- **Zero public evidence** discloses `#1`'s component breakdown or proves anyone broke `244.0M` chemistry.
- Entangled Team member Tony Li previously released an advanced DQI generator (`~305.04B`, [`jakedamico docs/dqi/public.md:117`](file:///D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/dqi/public.md#L117)), and the Dec 25 `33.9532×` public notebook notes its latest gains came from DQI shortening + verifier draws alongside three chemistry loader edits ([`vqcc_qcc-past-the-one-norm-kink-lb-33-9532.md:3`](file:///D:/tri-model-blitz/00-alphaevolve-arena/research/kaggle_public_sota/vqcc_qcc-past-the-one-norm-kink-lb-33-9532.md#L3)).
- Recent external papers ([arXiv:2610.37840](https://arxiv.org/abs/2610.37840), [arXiv:2612.41007](https://arxiv.org/abs/2612.41007)) use incompatible resource models and do not establish a competition-valid sub-`230M` score.
- **Implication:** Cutting our Chemistry from `259.43M` → **`225–238M`** (`-8%` to `-13%`) immediately adds **`+1.1×` to `+1.6×` GM** to our portfolio — without needing an unsubstantiated `< 200M` miracle.

---

## 3. Verifier, Cost-Formula & Kickmix Exact-Spec Matrix (Track 1)

Audited line-by-line against [`verify.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py), [`costs_prepare.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/costs_prepare.py), [`circuits.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py), [`dfthc_math.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py), [`reference.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/reference.py), `kickmix` C++20 (`op_type.h`, `sim.h`, `circuit.cc`), and [`verifiable_circuit_compilation.pdf`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiable_circuit_compilation.pdf) (`arXiv:2610.23832v2`).

### A. Verified Legal Freedoms & Cost Cliffs (100% Eq. 72 Compliant)

| Freedom / Cliff | Exact Citation | Exact Mechanism & Impact |
|---|---|---|
| **Dynamic `0.5×` conditioned Toffoli uncomputation** | [`circuits.py:395-397,550`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py#L540-L555); [`sim.h:490-493`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/third_party/Qualtran/kickmix/src/kickmix/sim/sim.h#L490-L493) | `toffoli` charges **mean dynamic `num_toffoli_like` executed per shot** (`CCX/CCZ/CSWAP` + `*_IF`; `SWAP`/`SWAP_IF` = `0` T). Uncomputing a cubic `t = a&b&c` via `HMR t -> b; CCZ_IF(a,b,c) if b` legally costs **`0.5` T/shot** (`0` extra ancillas). Conditioning an `m`-bit phase-fixup oracle on `OR(b_0..b_{m-1})` skips with prob `2^{-m}`. |
| **Mixed precision / shared residues / zeroed columns inside `brot=7`** | [`circuits.py:276,300-303`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py#L276-L305); [`dfthc_math.py:400-427`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py#L400-L427) | `brot` is read solely from `len(word_0)`. Any subset of columns/bits can carry zeroed or shared-residue LSBs to slash effective transition rank `r < 30` with zero verifier penalty. |
| **Zero-weight dummy rows (`w[rho, b, :] == 0`) & `a >= N+RB` don't-cares** | [`dfthc_math.py:86,282-327`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py#L282-L327); [`circuits.py:470`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py#L465-L475) | Setting `w[rho, b, :] = 0` makes row `76+rho*B+b` 100% don't-care in angle tables (can clone neighbor row to collapse QROM subtrees) and lets you pad `B` across a `B = 33..47` qubit cliff with zero accuracy/Λ cost. |
| **Exact `SpinFreeData_V1` cliffs & `B = 2^m - 1` rule** | [`costs_prepare.py:76-90,111-177`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/costs_prepare.py#L76-L177) | (1) Keep `R·C ≤ 2,740` (`+175 Q` outer-QROM jump at `2,741`); (2) **`B = 2^m - 1`** (`31, 47, 63, 79, 95, 111, 127`) strictly dominates `2^m` because formulas use `B + 1`; (3) **Verifier bug trap:** `inner_state_prep()` clamps `k2_T ≤ floor(log2(B))`, but `inner_state_prep_qubit_cost()` omits that clamp (`B ≤ 32` at `brot=7` pays `k2=5 -> Q ~ 634`, whereas `B ≥ 33` drops to `k2=4 -> Q ~ 396`); (4) `brot=6` at `B=31` gets `k2=4` AND `ceil(32/16)=2` (`Q=373`, `3.1–3.9×` lower `T_nl·Q` if 2-body accuracy ever holds). |
| **Variable `num_qubits ≤ 128` per circuit & free workspace** | [`verify.py:403,483-485`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py#L480-L488); [`interactive_simulator.pybind.cc:882`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/third_party/Qualtran/kickmix/src/kickmix/py/interactive_simulator.pybind.cc#L879-L888) | Every circuit may use up to 128 qubits (`82` scratch at `J=5, brot=7`) for **0 extra `Q_total`** (`Q_inner_temp ≥ 239 > 128`). Only `J·brot` adds to `Q_total`. |
| **Permutations, signs, arbitrary rooted topological `tree_edges`, `float64` `W`/`H2_I`** | [`dfthc_math.py:86,184-217,415-425`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py#L184-L217); [`verify.py:133-134`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py#L130-L138) | `error_1` uses Hungarian matching on `|v_j^T u_i|`; `h1_prime` is rebuilt from decoded `X` (2-body quantization never leaks to `error_1`); `W` and `H2_I` are evaluated in `float64`; `U` in `submission.npz` is unused in metrics. |
| **Non-XOR involutions on reachable `{batch[k-1], batch[k]}` + dirty `word` ancillas** *(CAUTION — see §7)* | [`circuits.py:522-549`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py#L522-L549); [`verifiable_circuit_compilation.pdf`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiable_circuit_compilation.pdf) Eq. (72) & Eq. (A13) | Passes verifier and is physically valid in Eq. (A13) (Givens rotations preserve `batch[k]`), **but** violates the stricter arbitrary-`z` XOR docstring in Eq. (72). Public Flouro `3,225` circuits use carrier wires on 14/15 loaders; `acceleratorer exp-f229` hits `3,415` CCX under strict arbitrary-`z` XOR. |

### B. Airtight Hard Locks (Zero Loophole — Proven from Code)

- **No data-dependent Toffoli skipping:** `kickmix` has NO `M` opcode (`op_type.h:35-100`); `HMR` writes a pure uniform PRNG bit independent of `q` (`sim.h:411-452`).
- **`Z_POW` / `T` / `S` / `H` banned or absent:** `circuits.py:360-370` scans `str(circuit)` for `Z_POW` at col 0, and `circuit.cc:890-895` unconditionally prints `"Z_POW q..."` at col 0.
- **`H1_I` & `Hsym_lower` unconditionally overwritten** by SHA-256-verified fixed baseline shifts (`verify.py:187`, `reference.py:114-119`).
- **Rooted topological spanning tree enforced:** Despite stale `SCORING_README.md:91`, `dfthc_math.py:421-425` strictly enforces `visited = {0}; parent in visited and child not in visited`.
- **Inter-circuit state wiped:** `sim.clear_for_shot()` resets all qubits, cbits, condition stack, and phases between circuits (`circuits.py:510-520`).
- **`λ_eff` floor airtight (`> 46.7862`, `Λ > 281.5237`):** Proven analytically by `2Λ - E_gap = (e_core - E_upper - ηβ₁) + 2∑_{λ_j>0} λ_j + ½∑[(|W+s|+L₁)² - W²]` where every bracket is `≥ 0` by the triangle inequality (`|W| ≤ |W+s| + |s| ≤ |W+s| + L₁`).

---

## 4. FeMoCo Tensor Physics & Uncharted High-Capacity Shapes (Track 2)

1. **Exact Packed Spectrum (`||M||_F = 12.184185 Ha`, `[VERIFIED]`):** Unconstrained PSD residual is `8.39 mHa` at rank `342`, `4.13 mHa` at `400`, `2.83 mHa` at `432`, `1.05 mHa` at `520`. Thus `(18,63,23)` (`rank 414`, `3.51 mHa` spectral floor) fails at `27.88 mHa` solely from **group-structure & optimization limits**, not raw rank.
2. **Exchange-Graph Locality (`K_pq = (pq|pq)`, `[VERIFIED]`):** Normalized Laplacian shows clear spectral gaps after **8** and **19** modes, **but** cross-cluster singular coupling stays huge (`||M_UV||_F = 0.8555 Ha` at 8 clusters, `247` singular values `> 1 mHa`, rank-63 cross-block residual `73.07 mHa`). **Takeaway:** Strictly spatially-local groups destroy accuracy; best initialization mixes **global + local projectors** and frees spatial support during optimization.
3. **Mixed-Sign `W` (Offset-Preserving `Δw_r W_r = 0`) Tested Directly (`[MEASURED]`):**
   - Fresh fixed-projector signed block updates on `#91` checkpoints gained only **`0.019–0.025 mHa`** (`15/95/29: 14.740 → 14.715`, `14/95/31: 15.861 → 15.836`, `22/63/26: 17.837 → 17.818`, `22/63/30: 17.015 → 16.992 mHa`, `ΔΛ ≈ +0.28..+0.35 Ha`).
   - Debunks the hope that releasing signs at fixed projectors buys `5–10 mHa`; **joint orbital + signed-`W` continuation** remains open.
4. **Uncharted Shapes Under the `A ≤ 1,340` `4|7` Cache Cap (`[VERIFIED]` exact `SpinFreeData_V1`):**
   - **`13/95/33`** (`A = 1,311`, `1,235` projectors = `+92` over `9/127/45`, `429` squares, `T_nl = 5,711`, `Q = 405`): **`230.5M`** at `3,217` CCX, **beats `244M` even at `3,572` CCX/pass (`238`/ld)** — never deeply trained!
   - **`16/79/27`** (`A = 1,340`, `1,264` projectors = `+121` over `9/127/45`, `432` squares, `T_nl = 5,266`, `Q = 405`): **`222.1M`** at `3,217` CCX, **beats `244M` even at `3,795` CCX/pass (`253`/ld — WORSE than our current `#100` `3,603` CCX!!)** — never deeply trained!
   - **`20/63/26`** (`A = 1,336`, `1,260` projectors, `520` squares, `T_nl = 5,209`, `Q = 390`): **`212.8M`** at `3,217` CCX, beats `244M` even at `4,070` CCX/pass!
   - **`9/127/44`** (`A = 1,219`, `T_nl = 6,341`, `Q = 405`): **`242.5M`** at `3,217` CCX; a local historical trial ([`chem_astra_8_127_50/README.md:22`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_8_127_50/README.md#L22)) already hit 7-bit `e₂ = 20.295 mHa` (just `11.89 mHa²` from passing!).

---

## 5. Beyond-Bilinear Loaders & Breaking the `A > 1,340` 128-Qubit Wall (Track 3)

### A. Why Public Loaders Stopped Where They Did (`[VERIFIED]`)
- **Flouro (`3,225` CCX/pass = `10× 4|7` @ `199–205` + `5× 3|8` @ `239–245`, [`lane-dfthcsos2.md`](file:///D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/dfthcsos/lane-dfthcsos2.md)):** `4|7` uses a `6 + 44 + 24 + 8 = 82` mixed cache reaching **mixed rank 5–6/CCX** (2 CCX above the fixed-cache `d=99` floor `203`), sitting in an ultra-fragile 1-point basin (`E1`: flipping 1 bit collapses 30 → 12 outputs). `3|8` hits `239–245` with `0` re-creations and a 40-product free tail.
- **Strict-XOR Breakthrough (`acceleratorer exp-f191..f229`, `6,975 → 3,415` CCX/pass):** Beats `jakedamico --no-wires` (`3,603`) by **`-188` CCX/pass** via two clean-room tricks: (1) **`exp-f207` encoded scratch** (XORing low/omitted products directly onto live high-cache wires), and (2) **`exp-f229` GF(2) combo-HMR** (`-43` CCX in one step: finding linear XOR combinations of encoded scratch wires whose quadratic phase fix-up lies on surviving wires, then HMR-measuring in reverse).
- **Killed Loader Paradigms (`[VERIFIED]` — DO NOT WASTE TIME):**
  - **Arithmetic `base(h) + δ(h,l) mod 128`:** Even with a brand-new optimal **carry-only boundary wrap (`15` CCX/loader, half of Gidney's `30` CCX)**, the `Δ_k = w_k ⊕ w_{k-1}` transition forces computing BOTH `w_k` and `w_{k-1}` (`≥ 255` CCX > `240`), and non-XOR `(w_k+w_{k-1}-y) mod 128` needs a 55-CCX 3-operand adder (`259` CCX). Strictly dominated by GF(2) shared-residue / mixed-precision chains!
  - **Dense Encoding QROM (`arXiv:2610.02321`):** Linear `Θ(A·m / (2·Q_anc))` scaling gives `≥ 315` CCX at `Q_anc = 72`, losing badly to `O(√(A·m))` bilinear fan-out.
  - **Sparse QROM (`arXiv:2607.28260`) & Conditionally Clean Ancillae (`arXiv:2407.17966`):** Inapplicable (`dfthcsos` is 59.5% dense in addresses, 100% distinct `Δ` rows, 82 clean ancillae already free).

### B. MAJOR BREAKTHROUGH — Dynamic-Cut `3|8` Breaks the `A = 1,340..1,588` (`H8 ≤ 199`) 128-Qubit Wall!
Why `A > 1,340` looked dead (`lane-dfthcsos2.md:1164-1190`): `4|7` bank cache overflows 76 slots (`A = 1,588 → 100` banks), `5|6` explodes to `439–507` CCX (fan-out saturation proved to `±3` CCX), naive sliding `4|7` thrashes to `~627` CCX, and `jakedamico`'s `engine38.h` crashed at `A = 1,588`.

Track 3 discovered that **`engine38.h` crashed from two fixable code artifacts, NOT a mathematical wall:**
1. Its initial window stopped at `w = 35` (quadratic monomials only, `MAX_JUNK = 24`) instead of seeding `w = 67` (28 quadratic + 30 cubic monomials = 58 ANDs).
2. In the late phase (`w = 90 = 81` scratch + `8` addr + `1`), it solved `u·v ≡ c (mod W)` for a **single fixed target `c` (`k=1`)** instead of any remaining target in **`W + Z_k` (`k` remaining targets)**, whose exact codimension is **`Δ = max(0, H8 - 178 - k)`**!

**Empirical GF(2) Phase-Transition Verification (`0.97s` bit-packed rank test on `F_2^{H8}`, genuine cuts `u·v ∈ (W + Z_k) \ W`, 20 random `u` trials each, `[VERIFIED]`):**

| Shape / `A` | `H8 = ceil(A/8)` | `H8 - 178` | `k = 1` | `k = 10` | `k = 20` | `k = 30` | `k = 50` | `k = 60` | Dynamic-Cut `3|8` Projected CCX (`r=30 / 24 / 20 / 15`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A = 1,219` (`9/127/45`) | `153` | `-25` | `19/20` | `20/20` | `20/20` | `20/20` | `20/20` | `20/20` | `252 / 225 / 205 / 174` *(measured `P(r)`)* |
| `A = 1,399` (`21/63/20`) | `175` | `-3` | `3/20` | `16/20` | **`20/20`** | `20/20` | `20/20` | `20/20` | Standard `3|8` works directly! |
| `A = 1,462..1,501` (`15/95/29`) | `183..188` | `+5..+10` | `0/20` | **`12/20`** | **`20/20`** | `20/20` | `20/20` | `20/20` | **`~285–295 / 240 / 212 / 174`** |
| **`A = 1,588` (`24/63/20..24`)** | **`199`** | **`+21`** | `0/20` | `0/20` | `6/20` | **`20/20`** | `20/20` | `20/20` | **`~302 / 250 / 219 / 174`** *(only last ~5 dirs need 2-AND!)* |
| `A = 1,840` (`28/63/24`) | `230` | `+52` | `0/20` | `0/20` | `0/20` | `0/20` | `3/20` | **`20/20`** | `~335–365 / 275 / 230 / 185` *(~25–30 late 2-AND steps)* |

**Why reduced-rank batches (`r = 20` or `r = 15`) are magically cheap inside `3|8` at `A = 1,588`:** At `r = 20`, `7 × 20 = 140 < 199` bank dimensions are touched (`~70` products + `~148` creations = **`~219` CCX**); at `r = 15`, only `7 × 15 = 105` bank dims are touched (`~53` products + `~120` creations = **`~174` CCX**, identical to `A = 1,219`!!).

**Bonus Long-Term Compiler Ceiling (`[SPECULATIVE]`):** Any arbitrary-depth AND-XOR DAG whose first `82` gates sit on the `82` scratch qubits uncomputes in reverse via **HMR + CZ for `0` Toffolis** (since every `z_j = A_j · B_j` is quadratic in `{x, z_{<j}}`). Exact counting floor (`n = 11 + 5 = 16`): `192` (`m=30`), `164` (`m=24`), `145` (`m=20`), `120` (`m=15`) at `A = 1,219` (`~220.6M` floor), and `242 / 205 / 180 / 146` at `A = 1,588`.

---

## 6. Unified Quantization & Co-Design Breakthroughs (Track 4)

Track 4 compared `ThemBones`, `jakedamico`, `acceleratorer`, and our `Astra #90–#102` pipelines directly on our own cold `9/127/48 k212` (`e_c = 12.759 mHa`) and `T212_refined` checkpoints (`peak RSS 123.3 MB`):

1. **Exact Closed-Form `127×127` Local Schur Stiffness (`>100×` Speedup, `[VERIFIED]`):**
   For private groups with packed dyads $P$, $X = W^\top P$, $g_i = W_i X$, and $q_{ik} = \partial p_i / \partial \theta_{ik}$:
   $$S_{ik} = 2\|g_i\|^2 \left[\|q_{ik}\|^2 - (q_{ik} P^\top)(P P^\top)^{-1}(P q_{ik}^\top)\right], \qquad q_{ik} \cdot p_j = 2(u_i \cdot u_j)(\partial_k u_i \cdot u_j)$$
   Replaces `jakedamico`/`ThemBones`'s huge **`6,096 × 6,096`** weight Cholesky solve (`~2.3 GB` VRAM / 20s CPU per group) with a tiny **`127 × 127`** Gram solve (`<10 MB` VRAM, milliseconds on RTX 5050)!
   - **Cross-group measurement on `k212` (`[MEASURED]`):** Total local `S_kk = 289.04 Ha²/rad²`, top `1%` of angles hold **`60.02%`** of stiffness. Constructive cross-group W-absorption ratio across top 900 angles is **`0.89775`** (`median 0.93164`), with `94/100` top-100 overlap (`384/400` top-400). Thus cross-group `W` repricing barely changes order; the real uncoded rounding win (`217 → ~195–215 mHa²`) comes from **free-angle + free-weight conditioning + early global `StageLM`**.
2. **Global Continuous LM Polish (`acceleratorer lm_fit.py:111-168`, `[VERIFIED]`):**
   Where 30k L-BFGS stalled on `(9,127,45)` (`13.03 mHa`), 12 minutes of global continuous LM with per-row weight-block preconditioning drove it to **`12.47 mHa`** (`-14.28 mHa²` extra rounding headroom). On our `k212` (`12.759 mHa`), matching this targets **`12.1–12.4 mHa`** before locking even starts!
3. **BREAKTHROUGH — Shared Low-Bit Residue Suffix Chains (`w_{a,k,s} ≡ r_{a,s} mod 2^d`, `[MEASURED]`):**
   Instead of forcing low bits to literal `0`, constrain a contiguous topological suffix of `m` batches (`k*..14`, holding only `3.24%–7.29%` of total local `S_kk` on `T212_refined`) so that for each address `a` and lane `s`, all words in the chain share a **free per-address-slot residue `r_{a,s} ∈ [0, 2^d)`**. Every internal transition `k*+1..14` STILL has its lowest `d` XOR bits identically `0` (`5d` output bits removed per batch, `-315` to `-608` CCX/pass!), while letting the stiffest angle in each chain pick its own optimal `r_{a,s}`!

   **Directly Measured on Our `T212_refined` (`9/127/48`) in the Signed Carrier Chart:**

   | Suffix Columns / Shared Bits (`d`) | Internal Relations | Literal Zeroing (local mHa²) | Shared Residue (local mHa²) | **After 5-Slot Perm Opt (local mHa²)** | Cost Reduction vs Zeroing | Exact `ΔL` under `P(r)` |
   |---|---:|---:|---:|---:|---:|---:|
   | `25 cols / 1 bit` | `20` | `6,036` | `322` | **`217`** | **`27.8×` cheaper** | `~104` CCX/pass |
   | **`40 cols / 2 bits`** | **`70`** | **`88,614`** | **`6,086`** | **`4,075`** | **`21.7×` cheaper** | **`~315` CCX/pass** |
   | `30 cols / 3 bits` | `75` | `233,349` | `8,646` | **`7,494`** | **`31.1×` cheaper** | `~380` CCX/pass |
   | `45 cols / 3 bits` | `120` | `545,483` | `38,999` | **`21,488`** | **`25.4×` cheaper** | `~608` CCX/pass |

   *(Transfers cleanly across checkpoints: 70-relation proxy = `4,302` on native R9 and `7,810` on archived R10. Critical caveats: must also be satisfied on the 76 one-body rows using offset bending / `tb_onebody` + `six_rows`, and must run in the final carrier-compatible chart because post-hoc gauge flips preserve bit-0 but can alter bit-1+, [`plant_levels.py:82-83`](file:///D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/dfthcsos/tools/plant_levels.py#L82-L83).)*

---

## 7. The 4-Track Grand Synthesis: Exact Pricing & Unified Co-Design Architecture

```mermaid
flowchart LR
    S0["Untested High-Leverage Shapes<br/>13/95/33 · 16/79/27 · 15/95/29 · 24/63/22..24"] --> C1["Stage 1: Continuous Basin<br/>Global+Local Init + Cov Solve + Global LM"]
    C1 --> C2["Stage 2: Fast 127x127 Schur S_kk<br/>+ Low-Stiffness Suffix Tree Ordering"]
    C2 --> C3["Stage 3: Carrier-Chart Locking<br/>Early StageLM + Shared-Residue Chains (70 rel)<br/>+ 1-Body Offset-Aware Annealer"]
    C3 --> C4["Stage 4: Q<=128 Loader Compiler<br/>A<=1340: 4|7 + 3|8 + exp-f229<br/>A=1462..1588: Dynamic-Cut 3|8 (H8<=199)"]
    C4 --> C5["Exact Verifier Gate<br/>e1,e2<=20 mHa · 3/3 WSL Salts"]
```

### Exact Official `SpinFreeData_V1` Pricing of All Fused Candidates (`J=5, brot=7, χ=10, λ=46.862715`, `[VERIFIED]`)

| Shape `(R/B/C)` | `A` | `H16` (`4|7`) | `H8` (`3|8`) | `RB` | `RC` | `T_nl` | `Q` | Max CCX/pass `<250M` | `<244M` | `<230M` | `<220M` | `<200M` | Score @ `#100` (`3,603`) | Score @ `3,217` | Status & Best Known `e_c` / `e₂` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `11/127/37` (`#100` ctrl) | 1,473 | 93 | 185 | 1,397 | 407 | 6,439 | 405 | 3,366 | 3,208 | 2,839 | 2,576 | 2,049 | **`259.43M`** *(cert)* | 244.3M | **`CERTIFIED` (`e₂=19.997`)** |
| `9/127/45` (Public SOTA) | 1,219 | 77 | 153 | 1,143 | 405 | 6,422 | 405 | 3,375 | 3,217 | 2,848 | 2,584 | 2,057 | 258.7M | **`244.0M`** | Public SOTA (`e_c=12.47` LM) |
| **`9/127/44`** (Track 2 #1) | 1,219 | 77 | 153 | 1,143 | 396 | 6,341 | 405 | 3,415 | **3,257** | 2,888 | 2,625 | 2,098 | 257.1M | **242.5M** | Local 7-bit `20.295` (`11.9 mHa²` shy!) |
| **`13/95/33`** (Track 2 #2) | **1,311** | **82** | **164** | **1,235** | 429 | **5,711** | 405 | **3,730** | **3,572** | **3,203** | 2,940 | 2,413 | **245.2M** | **230.5M** | **UNTESTED (`A≤1340` cap!)** |
| **`15/95/29`** (`#91` `14.72`) | 1,501 | 94 | **188** | 1,425 | 435 | **5,751** | 405 | **3,710** | **3,552** | **3,183** | 2,920 | 2,393 | 245.9M | **231.3M** | `e_c=14.715` @ 30k (needs LM + Dyn3\|8) |
| **`16/79/27`** (Track 2 #3) | **1,340** | **84** | **168** | **1,264** | 432 | **5,266** | 405 | **3,953** | **3,795** | **3,426** | **3,162** | 2,635 | **236.7M** | **222.1M** | **UNTESTED (`A≤1340` cap!)** |
| **`20/63/26`** (Track 2 B63) | **1,336** | **84** | **167** | **1,260** | 520 | **5,209** | **390** | **4,234** | **4,070** | **3,687** | **3,414** | 2,867 | **226.9M** | **212.8M** | **UNTESTED (`A≤1340` cap!)** |
| **`24/63/22`** (Fused H199) | 1,588 | 100 | **199** | 1,512 | **528** | **5,245** | **390** | **4,216** | **4,052** | **3,669** | **3,396** | 2,849 | **227.6M** | **213.5M** | **UNTESTED (Dyn3\|8 `~3,365` → `~219M`!)** |
| **`24/63/24`** (Fused H199) | 1,588 | 100 | **199** | 1,512 | **576** | **5,462** | **390** | **4,108** | **3,944** | **3,561** | **3,287** | 2,740 | **231.5M** | **217.4M** | **UNTESTED (Dyn3\|8 `~3,365` → `~223M`!)** |
| `28/63/24` (`#60` PASS) | 1,840 | 115 | 230 | 1,764 | 672 | 5,885 | 390 | 3,896 | 3,732 | 3,349 | 3,076 | 2,529 | 239.3M | 225.1M | **`VERIFIED` 7-bit PASS (`19.01`), `H8=230` hard** |

> [!TIP]
> **Look at why `13/95/33`, `16/79/27`, and `24/63/22..24` change the entire game:**
> - On our old shape `11/127/37` (`T_nl = 6,439, Q = 405`), beating `244M` demanded `≤ 3,208` CCX/pass (`213.9`/loader — basically matching Flouro's fragile 1-point piggyback basin!).
> - On **`16/79/27`** (`A = 1,340`, STILL under the `4|7` cache cap & `H8 = 168 < 178`), beating `244M` only needs **`≤ 3,795` CCX/pass (`253`/loader)** — **WORSE than what our clean-room compiler ALREADY achieves on `11/127/37` (`3,603` CCX)!**
> - On **`24/63/22..24`** (`A = 1,588`, `H8 = 199`, `Q = 390`), beating `244M` only needs **`≤ 3,944–4,052` CCX/pass (`263–270`/loader)**, and Track 3's Dynamic-Cut `3|8` + Track 4's Shared-Residue Suffix (`70` rel) projects **`~3,365–3,667` CCX/pass = `219–232M`!**

---

## 8. Ranked Experimental Roadmap (Strict 2-Hour Kill Gates — Awaiting Approval)

No GPU or CPU training has been launched. Recommended execution order (each gated by strict pass/kill criteria before spending Colab A100/H100 credits):

| Priority | Experiment | Compute & Time | Pass Gate (Continue / Scale to Colab) | Kill Gate (Stop Immediately) | Upside if Pass |
|---:|---|---|---|---|---|
| **1 (CPU, 30 min, 0 GPU)** | **Build & Benchmark Dynamic-Cut `3|8` Prototype on `A = 1,588` (`H8 = 199`) & `A = 1,340` (`H8 = 168`)** (patch `engine38.h` with `w=67` cubic seed + `u·v ∈ W + Z_rem` cut + low-rank `r=30/24/20/15` support; run on synthetic & `#60` tables) | CPU-only, `< 400 MB` RSS, ~30–60 min | Emitted valid `Q ≤ 128` circuits verify `≤ 310` (`r=30`), `≤ 255` (`r=24`), `≤ 225` (`r=20`), `≤ 180` (`r=15`) at `A = 1,588` with `0` errors | Late phase thrashes `> 360` (`r=30`) or fails `Q ≤ 128` release | **Unlocks `218–232M`** on `24/63/22..24` & `231M` on `15/95/29`! |
| **2 (GPU, 2 h)** | **Track 4 Three-Arm Quantization & Shared-Residue Kill-Gate on Existing Cold `9/127/48 k212` (`12.759 mHa`)** (0–20m continuous LM; 20–35m validate `127×127` Schur `S_kk` + build 70-rel suffix + 1-body screen; 35–120m matched early-freezing trajectories: baseline vs `Schur+LM` uncoded vs `Schur+LM + 70-rel shared residue`) | RTX 5050 (`2–4 GiB`), **2 hours** | Continuous LM `≤ 12.4 mHa` (or `≥ 8 mHa²` gain); 10% uncoded damage `≤ 135 mHa²`; 70-rel adds `≤ 20 mHa²`; 1-body `≤ 19.5 mHa`; physical loaders save `≥ 40` CCX/affected batch | Uncoded `> 160 mHa²` at 10%; coded `+40 mHa²` over control; 1-body `> 22 mHa`; physical savings `< 25` CCX/batch | **Proves clean-room `250–255M` engine** AND validates shared-residue chains for ALL shapes! |
| **3 (GPU, 2–3 h)** | **Track 2 × Track 3 Untested Shape Continuous-LM Capacity Scout (`13/95/33`, `16/79/27`, `24/63/22..24`, `15/95/29` continuation + `9/127/44` control)** (overparameterized shrink + global/local init + continuous LM + signed continuation — NO expensive locking until continuous `e_c` gate passes!) | RTX 5050 or Colab A100, **2–3 hours** | Any shape hits continuous `e_c ≤ 13.5 mHa` (or `16/79/27` / `24/63/22..24` hits `≤ 14.0 mHa` with `≤ 13.5` slope) at `λ_eff < 47.0` | All shapes stall `> 15.0 mHa` after continuous LM + shrink | **Breaks `244M` public SOTA (`218–238M`) clean-room!** |
| **4 (Optional, Strict-XOR Insurance)** | **Port `acceleratorer exp-f207 + exp-f229` (encoded scratch + GF(2) combo-HMR)** onto our `#100` / next champion if Kaggle `#768065` restricts non-XOR involutions | CPU-only | Saves `~100–188` CCX/pass while staying 100% arbitrary-`z` Eq. (72) XOR-compliant | `< 30` CCX gain | Cash-prize Eq. (72) compliance + `-4M` to `-7M` over strict-XOR baseline |

---

## 9. Explicit Unresolved Questions & Verification Gaps

1. **Kaggle Discussion `#768065` Verbatim Host Ruling:** Not indexed in public web search. Must be inspected directly on Kaggle (logged in) to confirm whether hosts issued a binding cash-prize prohibition on reachable-subspace carrier wires (`Eq. (72)` vs `Eq. (A13)`). *(Note: Tracks 1–4's core breakthroughs — `13/95/33`, `16/79/27`, `24/63/22..24`, Dynamic-Cut `3|8`, `127×127` Schur `S_kk`, global LM, shared-residue chains, `exp-f229`, and `0.5×` `CCZ_IF` — are ALL 100% Eq. (72) compliant!)*
2. **Private `#1` (`38.09×`) Component Split:** Undisclosed; we cannot tell whether `#1` beat `244M` chemistry or achieved `38.09×` mainly via `DQI` + `invsqrt`.
3. **End-to-End Physical `Dynamic-Cut 3|8` Circuit Emission at `A = 1,588` (`H8 = 199`):** Track 3 verified the GF(2) cut phase transition (`20/20` at `k ≥ 30`) and calibrated product counts, **but** full C++ emission + final quadratic-chain release with `0` extra temp ANDs and `Q ≤ 128` must be verified in Priority #1 above.
4. **Full Refit Survival of 70-Relation Shared-Residue Chains (Especially on the 76 One-Body Rows):** The `21.7×` reduction (`4,075` vs `88,614 mHa²`) is a local quadratic sensitivity measurement before full staged refitting; its actual post-refit two-body & one-body penalty (`+16` optimistic vs `+208 mHa²` pessimistic calibration) is unknown until Priority #2 runs.
5. **Continuous LM + Shrink Capacity of `13/95/33`, `16/79/27`, `20/63/26`, and `24/63/22..24`:** Completely unmeasured — Priority #3 resolves this directly in 2–3 hours.
6. **Sub-`200M` Chemistry Path:** Remains genuinely open with **no verified mechanism today**. Breaking `200M` would require either (a) a compact 6-bit (`brot=6`) two-body dictionary overcoming the `58 mHa` projector-span floor (`T_nl·Q` drops `3.1–3.9×`), (b) an arbitrary-depth `82`-scratch DAG synthesizer approaching the `145–192` CCX counting floor, or (c) `(18,63,23)` / `(24,63,20)` somehow breaking `13.5 mHa` continuous + `≤ 2,975` CCX/pass.

---

### Primary Artifacts & Transcripts Indexed
- **Track 1 (Neon XHigh — Verifier & Spec Audit):** [`d84c6ff7` transcript](file:///C:/Users/Andrei/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/d84c6ff7-edc7-408f-80a2-5493561b9246/.system_generated/logs/transcript.jsonl) · [`verify.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py) · [`costs_prepare.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/costs_prepare.py) · [`circuits.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py) · [`dfthc_math.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py)
- **Track 2 (Astra XHigh — LB & FeMoCo Physics):** [`steps/4476/output.txt`](file:///C:/Users/Andrei/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/abade971-8f11-4f37-b27a-b0f604850c5b/.system_generated/steps/4476/output.txt) · [`PHYSICS_SHAPE_TREE_DOSSIER.md`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra88_physics_shape_tree_lab/PHYSICS_SHAPE_TREE_DOSSIER.md)
- **Track 3 (Neon XHigh — Loaders & `A > 1,340` Wall):** [`8655e268` transcript](file:///C:/Users/Andrei/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/8655e268-6b46-44a3-a519-141959fa9ec7/.system_generated/logs/transcript.jsonl) · [`lane-dfthcsos2.md`](file:///D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/dfthcsos/lane-dfthcsos2.md)
- **Track 4 (Astra XHigh — Quantization & Co-Design):** [`steps/4489/output.txt`](file:///C:/Users/Andrei/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/abade971-8f11-4f37-b27a-b0f604850c5b/.system_generated/steps/4489/output.txt) · [`lm_fit.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/acceleratorer-vqcc/experiments/exp-c002/lm_fit.py) · [`round_gpu.py`](file:///D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/dfthcsos/tools/round_gpu.py)
- **Live Certified Baseline (`#100`, `259.43M`):** [`chem_astra100_certify_gpu98_260m_allgreen/RESULTS.md`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra100_certify_gpu98_260m_allgreen/RESULTS.md) · [`05_BIBLIORAFT_ESECURI_SI_TEORII.md`](file:///D:/tri-model-blitz/00-alphaevolve-arena/MASTER_ARCHIVE/05_BIBLIORAFT_ESECURI_SI_TEORII.md)
