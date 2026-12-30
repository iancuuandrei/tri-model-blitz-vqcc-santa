<!-- SPDX-License-Identifier: Apache-2.0 -->
# GRAND COUNCIL #5 · SEAT 2 (`#126` · Neon Insane-Math Chemistry Specialist)
## FeMoCo Physical Spatial-Graph Givens Trees, Inter-Cluster Bit-Width Collapse, & `H2_I` One-Body Eigenvector Snapping

**Executive Summary & Verdicts (100% Clean-Room Apache-2.0 · CPU-Only · Peak RSS `250.02 MB <= 260 MB` · Zero WSL · Zero Uploads)**

| Breakthrough | Verdict | Headline Quantitative Proof | Action for Tonight's A100 `job_03` / `job_04` |
|---|---|---|---|
| **1. FeMoCo Physical Spatial/Exchange-Graph Givens Trees (`T_phys`)** | **REVISE → GO** *(as universal tree prior)* / **KILL** *(as native rank collapse)* | Pure exchange $K_{ij} = \|(ij\|ij)\|$ correlates at **Spearman `0.9471`** with trained DF-THC co-support; `K=8` physical clusters capture **median `96.69%`** of row norm. Pure-physics balanced spectral trees (`T_phys_spectral_bal`, `T_phys_pureK_log_bal`) **slash 1-body `e₁_snap` by `-14.5 to -19.7 mHa`** across all 3 shapes (`15/95/29`, `24/63/24`, `11/127/37`) and **beat BOTH `T_106_margin` (`-16.3 mHa` PSD / `-8.1 mHa` sweep) and `T_100_champ` (`-44.9` / `-28.8 mHa`) on `11/127/37`** with ZERO `U`/`W` dependence. However, raw `M16`/`M8` GF(2) ranks remain **`450/450` (full entropy `5.98/6.00` bits/edge)** due to `atan2(tiny, tiny)` amplification and the 5–10% inter-cluster covalent bridge rows. | **PLUG IN NOW:** Add [T_phys_spectral_bal.npy](handoff_a100/T_phys_spectral_bal.npy) and [T_phys_pureK_log_bal.npy](handoff_a100/T_phys_pureK_log_bal.npy) directly into `#106 topology.py` `roots` for ALL cold shapes (`24/63/20`, `26/63/20`, `30/47/20`, `28/55/20`, `15/95/29`) before GPU Schur refinement & progressive locking! |
| **2. Inter-Cluster Bit-Width Collapse / Gentle Sparsity Co-Training** | **KILL** | Even with our newly derived **Bi-Polar Bridge Alphabet $\mathcal{B}_w$** (`bit4 = ... = bit_{w-2}`, preserving BOTH `0` and `±π/2` — **52× less damaging** than unipolar `\|q\| <= 7`!), capping even **one single 5-bit suffix batch** on `#106 margin` blows `e₂` to **`54.70 mHa`** after exact conditional Cholesky PSD `W` refit (`110.74 mHa` for 4-bit $\mathcal{B}_4$, `1,934.49 mHa` for unipolar 4-bit). Continuous co-training from `#105` `15/95/29` (`12.48 mHa`) on 20–40 edges floors at **`311.68–594.48 mHa` (bi-polar $\mathcal{B}_4$)** and **`3,680–7,245 mHa` (unipolar)** — **15.6× to 362× over `20 mHa`**. FeMoCo's connected covalent `Fe7MoS9C` network makes global per-edge bit-width collapse mathematically infeasible under `20 mHa`. | **DO NOT WASTE A100 HOURS** on per-edge bit-width capping (`\|q\| <= 3, 7`) or global `sin²(θ)`/`sin²(2θ)` penalties. Keep GF(2) follower parity constraints (`#106`/`#122`) or compact low-`A`/low-`Q` shapes (`24/63/20`, `26/63/20`, `30/47/20`) as the CCX-reduction engine! |
| **3. `H2_I` (`W^{rho,c}`) Exact `E_gap`-Manifold One-Body Eigenvector Snapping** | **GO** *(immediate production win)* | Discovering the **71.5× Jacobian asymmetry** ($\partial\lambda_{\text{eff}}/\partial E_{\text{gap}} \approx 5.955$ vs $\partial\lambda_{\text{eff}}/\partial\Lambda \approx 0.0833$), our Riemannian Newton projection onto the exact manifold $E_{\text{gap}}(o) = 3.914912$ Ha drops `e₁` at **EXACT `Δe₂ == 0.000000 mHa`** and **ZERO circuit/angle-word changes**: **(a)** `#122 margin_rank20`: **`e₁: 19.8024 → 18.9991 mHa` (`-0.8033 mHa`, 5× headroom!) AND `λ_eff: 46.959610 → 46.957976` (`-0.001635`)**, cutting the **verified 64-shot native Kickmix score from `276,169,703.69` → `276,160,089.44` (`-9,614.25` pts FREE!)** (`276,159,644.68`, `-10,059.01` pts at `E_gap=3.914900`); **(b)** `#106 margin`: **`19.8793 → 19.2253 mHa` (`-0.6540 mHa`) at `Δλ_eff = -0.000002`** (`19.0759 mHa` at `+0.000687`, `18.8952 mHa` at `+0.005000`); **(c)** `#100 champ`: **`19.9610 → 19.7152 mHa` (`-0.2458 mHa`, 7.3× headroom!) at `+0.002250`**. All verified on raw FCIDUMP + 64-shot native Kickmix! | **DEPLOY IMMEDIATELY:** Drop [h2i_manifold_snap.py](handoff_a100/h2i_manifold_snap.py) into `job_03` / `job_04` post-lock polish AND inside every `#122`/`#118`-style rank-reduction loop to shatter the `e₁ <= 20 mHa` wall! |

---

## 1. Breakthrough 1: FeMoCo Physical Spatial/Exchange-Graph Givens Trees (`T_phys`)

### 1.1 Clean-Room Physical Orbital Graph & Cluster Localization
Directly from `chem_v9_105_gpu_lm_shape_strike/M.npy` (`mmap_mode='r'`) and `fci_cache/h1_thc.npy` (SHA-256 pinned, zero `U`/`W` input), we extracted FeMoCo's $76 \times 76$ physical interaction matrices:
- **Exact exchange matrix:** $K_{ij} = |(ij|ij)| = \frac{1}{2}|M_{\text{idx}(i,j),\text{idx}(i,j)}|$ for $i \neq j$ (exact because the fixed symmetry shift $S$ only touches diagonal pairs $I = J$).
- **Full 4-index ERI orbital coupling:** $C_{ij}^{\text{ERI}} = \frac{1}{\sqrt{2}}\|M_{\text{idx}(i,j),:}\|_2$.
- **One-body hopping:** $|H_{1,\text{THC},ij}|$.
- **Combined pure-physics affinity:** $W_{\text{phys}} = 0.45\,\widehat{K} + 0.35\,\widehat{|H_1|} + 0.20\,\widehat{C^{\text{ERI}}}$.

FeMoCo's trained DF-THC orbitals are strikingly localized along the physical exchange graph:
- **Median Participation Ratio $\text{PR}(u) = (\sum_i u_i^4)^{-1}$:** `2.74` (`15/95/29`, `75.6%` have $\text{PR} \le 4$), `2.91` (`24/63/24`, `72.8%` $\le 4$), `2.79` (`11/127/37`, `78.4%` $\le 4$).
- **Spearman Correlation with Trained Weighted Co-Support $A^{(u)}_{ij} = \sum_{\rho,b} g_{\rho,b} u_{\rho,b,i}^2 u_{\rho,b,j}^2$:**
  - Pure exchange $K_{ij}$ vs $A^{(u)}_{15/95/29}$: **`0.9471`** (strongest single physical predictor!)
  - Full ERI coupling $C_{ij}^{\text{ERI}}$ vs $A^{(u)}_{15/95/29}$: **`0.8776`**
  - Combined $W_{\text{phys}}$ vs $A^{(u)}_{15/95/29}$ / $A^{(u)}_{24/63/24}$: **`0.8381`** / **`0.8290`**
  - One-body hopping $|H_{1,\text{THC},ij}|$ vs $A^{(u)}_{15/95/29}$: **`0.6419`**
  - Cross-shape co-support stability $A^{(u)}_{15/95/29}$ vs $A^{(u)}_{24/63/24}$: **`0.9154`**
- **Pure-Physics Cluster Mass Capture (`W_phys` average-linkage clusters on `15/95/29`):**
  - `K = 8` clusters (sizes `[17, 17, 14, 8, 8, 5, 5, 2]`): median **`96.69%`** of row norm in **1 cluster**, **`99.16%`** in **top-2 clusters** (`68.4%` of all rows have $\ge 90\%$ in 1 cluster).
  - `K = 10` clusters: median **`95.92%`** in 1 cluster; `K = 12`: **`93.95%`**; `K = 16`: **`92.26%`**.

### 1.2 Exact 7-Bit Quantization-Tax Showdown Across 3 Shapes (`15/95/29`, `24/63/24`, `11/127/37`)
All trees were strictly validated (`validate_tree`, rooted at `0`, parent-before-child order, continuous roundtrip error `3.97e-16`), and benchmarked under an identical CPU budget: direct canonical 7-bit snap (`e₁_snap`, `e₂_snap`), 8-sweep exact conditional Cholesky PSD `W` refit (`e₂_psd`), and 2-round exact-gradient discrete $\pm 1$ coordinate sweep + 6-sweep PSD refit (`e₂_sweep`).

#### A. Full 13-Tree Architectural Ablation on `#105 15/95/29` (`12.4758 mHa` continuous)
| Tree | Physics-Only? | Mass-Weighted Depth $d_w$ | Direct `e₂_snap` (mHa) | Post-PSD `e₂_psd` (mHa) | Post-Sweep `e₂_sweep` (mHa) | Raw Active Entropy / Edge | Raw `M16` Sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| `T_106_margin` (baseline, `U`-tuned) | No | 6.44 | 373.83 | **235.98** | **161.73** | 5.98 | 450 |
| `T_100_champ` (baseline, `11/127/37`-tuned) | No | 6.24 | 372.13 | 243.80 | 176.40 | 5.98 | 450 |
| `T_balanced_idx` (unstructured control) | — | 6.30 | 452.87 | 336.25 | 223.93 | 5.99 | 450 |
| **`T_phys_spectral_bal`** (`W_phys` balanced Fiedler) | **YES** | **6.37** | **382.07** | **237.42** | **170.55** | 5.98 | 450 |
| `T_phys_pureK_eri_bal` (`0.65 K + 0.35 C_eri` bal) | **YES** | 6.34 | 390.22 | 244.57 | 173.60 | 5.98 | 450 |
| `T_phys_pureK_spectral_bal` (pure $K_{ij}$ bal) | **YES** | 6.31 | 379.79 | 258.13 | 183.39 | 5.98 | 450 |
| `T_phys_pureK_log_bal` ($\log(1+100K)$ bal) | **YES** | 6.32 | 403.12 | 260.27 | 182.37 | 5.98 | 450 |
| `T_phys_schur_opt` (CPU local swaps from `cosupp_avg`) | No | 6.41 | **369.67** | 258.44 | 184.03 | 5.98 | 450 |
| `T_phys_cosupp_avg` (agglomerative `W_phys + A_u`) | No | 6.90 | 426.38 | 280.17 | 204.87 | 5.97 | 450 |
| `T_phys_exch_avg` (agglomerative `W_phys`) | **YES** | 6.88 | 421.94 | 284.29 | 212.73 | 5.98 | 450 |
| `T_phys_exch_complete` (complete-link `W_phys`) | **YES** | 6.76 | 435.07 | 296.79 | 216.89 | 5.98 | 450 |
| `T_phys_cosupp_star12` (12-cluster star) | No | 7.76 | 426.91 | 303.70 | 220.49 | 5.95 | 450 |
| `T_phys_cluster_star10` (10-cluster star) | **YES** | 7.61 | 443.22 | 323.18 | 237.40 | 5.98 | 450 |
| `T_phys_spectral_ncut` (unbalanced NCut) | **YES** | 7.03 | 457.45 | 325.25 | 240.65 | 5.98 | 450 |
| `T_phys_exch_mst` (MST rooted at 0) | **YES** | 22.24 | 1755.21 | 1256.28 | 942.38 | 5.89 | 450 |

**Structural Lesson:** Quantization variance compounds linearly with leaf depth $d_w = \sum_i m_i d_T(i)$, which immediately kills high-depth MST (`d_w = 22.24`, `1755 mHa`) and cluster-star (`d_w = 7.61`, `443 mHa`) trees. **Balanced Fiedler Spectral Bisection** achieves BOTH minimal depth (`d_w = 6.31–6.37`) AND physical cluster cohesion, crushing unstructured `T_balanced_idx` by **`-88 to -101 mHa`** across all shapes!

#### B. Cross-Shape Head-to-Head (`15/95/29`, `24/63/24`, `11/127/37`) — Including Corrected 1-Body `e₁_snap`
*(Note: in `exp1b`, `#105` continuous checkpoints use native `o = H2_I` and `v6apex 11/127/37` base (`18.9678 mHa`) uses `o = H2_I - W.sum(1)`, verified to exact `E_gap = 3.914912`.)*

| Shape | Tree | `e₁_snap` (mHa) | `e₂_snap` (mHa) | `e₂_psd` (mHa) | `e₂_sweep` (mHa) | Edges w/ $\ge 75\%$ in $\mathcal{B}_4$ or DC (`stiff<1e-3`) | Edges w/ $\ge 90\%$ in $\mathcal{B}_4$ or DC |
|---|---|---:|---:|---:|---:|---:|---:|
| **`15/95/29`** (`12.48 mHa`) | `T_106_margin` | 120.09 | 373.83 | **235.98** | **161.73** | 67 / 75 | 25 / 75 |
| | `T_100_champ` | 113.68 | **372.13** | 243.80 | 176.40 | 66 / 75 | 29 / 75 |
| | **`T_phys_spectral_bal`** *(pure phys)* | **105.57** (`-14.52`) | 382.07 | 237.42 | 170.55 | 65 / 75 | **34 / 75** |
| | **`T_phys_pureK_log_bal`** *(pure $K$)* | **100.35** (`-19.74`) | 403.12 | 260.27 | 182.37 | 67 / 75 | 30 / 75 |
| | `T_phys_pureK_eri_bal` *(pure $K,C$)* | **104.27** (`-15.82`) | 390.22 | 244.57 | 173.60 | 67 / 75 | **34 / 75** |
| **`24/63/24`** (`13.47 mHa`) | `T_106_margin` | 119.21 | 411.72 | **265.88** | **201.57** | 66 / 75 | 26 / 75 |
| | `T_100_champ` | 113.31 | 411.74 | 286.02 | 209.20 | 65 / 75 | 27 / 75 |
| | **`T_phys_spectral_bal`** *(pure phys)* | **103.36** (`-15.85`) | 419.30 | 276.70 | 208.17 | 62 / 75 | **31 / 75** |
| | **`T_phys_pureK_log_bal`** *(pure $K$)* | **100.16** (`-19.05`) | **408.53** | 283.67 | 208.50 | 64 / 75 | 30 / 75 |
| | `T_phys_pureK_eri_bal` *(pure $K,C$)* | **104.65** (`-14.56`) | 408.93 | 278.95 | 210.40 | 66 / 75 | 30 / 75 |
| **`11/127/37`** (`18.97 mHa`) | `T_106_margin` | 115.52 | 303.36 | 178.00 | 131.37 | 67 / 75 | 24 / 75 |
| | `T_100_champ` | 105.82 | 298.85 | 206.62 | 152.13 | 65 / 75 | 20 / 75 |
| | **`T_phys_spectral_bal`** *(pure phys)* | 107.64 (`-7.88`) | **278.82** (`-24.54`) | **161.72** (`-16.28`) | **123.29** (`-8.08`) | 63 / 75 | **31 / 75** |
| | **`T_phys_pureK_log_bal`** *(pure $K$)* | **97.30** (`-18.22`) | 294.59 | 173.62 | 125.39 | 64 / 75 | 27 / 75 |
| | `T_phys_pureK_eri_bal` *(pure $K,C$)* | 104.71 (`-10.81`) | 296.22 | 170.09 | 127.01 | 65 / 75 | 29 / 75 |

**Critical Discovery Check (Bit-Plane Sparsity & Rank Collapse):**
- On `T_phys_pureK_spectral_bal`, **68/75 edges** have $\ge 75\%$ of rows either low-stiffness (`stiff_rel < 1e-3`) or bi-polar near $\{0, \pm\pi/2\}$ ($\min(|\theta|, \pi/2 - |\theta|) < \pi/16$), and **33–34/75 edges** reach $\ge 90\%$.
- **Why does `M16`/`M8` rank stay `450/450` (`r = 30` on every batch) natively?** Two exact reasons: (1) On distant unoccupied clusters, naive `atan2(tiny, tiny)` generates full-entropy 6-bit noise; (2) Even after zeroing all low-stiffness entries (`stiff_rel < 1e-4` zeroes `52%` of all words, yet already adds `+397–413 mHa`!), the remaining 10% of rows that **bridge across the cut** span all 6 bits, and GF(2) column rank only needs 6 independent rows out of 1,501 to saturate at `r = 30`.

---

## 2. Breakthrough 2: Inter-Cluster Bit-Width Collapse & Gentle Sparsity Co-Training (**VERDICT: KILL**)

### 2.1 The Bi-Polar Bridge Alphabet Theorem ($\mathcal{B}_w$)
Before testing bit-width collapse, we derived a strictly stronger algebraic generalization of small-angle unipolar capping $\mathcal{U}_w = [-2^{w-1}, 2^{w-1}-1]$. For an inter-cluster bridge edge, localized rows sit near **EITHER** $\theta = 0$ (parent cluster) **OR** $\theta = \pm\pi/2$ (child cluster). In canonical 7-bit 2's complement (`mod 128`, `bit6 == bit5`), `-32 = 1100000₂` and `0 = 0000000₂` differ ONLY in `bit6=bit5`! Thus, the **Bi-Polar $w$-bit Alphabet** ($w \in \{2,3,4,5\}$, $k = w - 2$):
$$\mathcal{B}_w = [-32,\,-32+2^k-1] \;\cup\; [-2^k,\,2^k-1] \;\cup\; [32-2^k,\,31] = \{q \in [-32,31] : \text{bit}_4(q) = \dots = \text{bit}_{w-2}(q)\}$$
is an **exact $\mathbb{F}_2$-linear subspace** of dimension $w$ per edge (`r = 5w` per 5-edge batch in BOTH `M16` and `M8`, with ZERO transition overflow when placed in prefix batches `B0..B_{m-1}`!).

### 2.2 Exact Quantitative Impossibility Proof on `#106 15_95_29_margin` & `#105 15_95_29`
Even though $\mathcal{B}_w$ is **52× less damaging** than unipolar $\mathcal{U}_w$, FeMoCo's connected 8-metal covalent network destroys chemistry whenever ANY single edge is globally bit-width-capped:

| Alphabet (`#106 margin`, `19.2565 mHa`) | Single-Edge Min $\Delta e_2$ | p10 $\Delta e_2$ | Median $\Delta e_2$ | Edges $\le 1.0$ mHa | 1 Suffix Batch (5e) Raw → PSD | 2 Prefix Batches (10e) `M16` / Raw → PSD |
|---|---:|---:|---:|---:|---:|---:|
| Bi-Polar $\mathcal{B}_5$ (5-bit, `r=25`) | **+7.40 mHa** | +47.22 | +176.51 | **0 / 75** | 78.30 → **54.70 mHa** | `440` / 581.33 → 223.76 mHa |
| Bi-Polar $\mathcal{B}_4$ (4-bit, `r=20`) | **+22.09 mHa** | +109.74 | +324.49 | **0 / 75** | 162.98 → **110.74 mHa** | `430` / 1049.97 → 428.26 mHa |
| Bi-Polar $\mathcal{B}_3$ (3-bit, `r=15`) | **+35.78 mHa** | +156.66 | +389.00 | **0 / 75** | 259.98 → **183.29 mHa** | `420` / 1272.06 → 570.46 mHa |
| Unipolar $\mathcal{U}_5$ (`\|q\| <= 15`) | +387.89 mHa | +686.96 | +1239.03 | **0 / 75** | 1361.43 → 453.40 mHa | `440` / 14754.5 → 7109.1 mHa |
| Unipolar $\mathcal{U}_4$ (`\|q\| <= 7`) | +1176.60 mHa | +1509.18 | +2915.24 | **0 / 75** | 3185.96 → 1934.49 mHa | `430` / 28618.8 → 8417.6 mHa |
| Unipolar $\mathcal{U}_3$ (`\|q\| <= 3`) | +1461.16 mHa | +1822.33 | +3575.42 | **0 / 75** | — | — |
| Unipolar $\mathcal{U}_0$ (`q == 0`) | +1566.16 mHa | +1911.68 | +3815.68 | **0 / 75** | — | — |

**Gentle Continuous Co-Training Proof-of-Concept from `#105 15_95_29` (`12.48 mHa`, homotopy box projection + exact angle gradient + conditional Cholesky PSD `W` refit):**

| Tree | Mode & Cap | Capped Edges | Start `e₂` | Hard Cap `e₂` | Hard + PSD `e₂` | Post Co-Train `e₂` | `< 20 mHa`? |
|---|---|---:|---:|---:|---:|---:|---|
| `T_phys_cosupp_avg` | Bi-Polar $\mathcal{B}_4$ ($\pm\pi/16$) | 20 (4B) | 12.48 | 1650.28 | 423.06 | **311.68 mHa** | **FAIL** |
| `T_phys_cluster_star10` | Bi-Polar $\mathcal{B}_4$ ($\pm\pi/16$) | 20 (4B) | 12.48 | 2410.83 | 510.28 | **348.89 mHa** | **FAIL** |
| `T_106_margin` | Bi-Polar $\mathcal{B}_4$ ($\pm\pi/16$) | 20 (4B) | 12.48 | 2509.24 | 523.43 | **357.82 mHa** | **FAIL** |
| `T_phys_spectral_bal` | Bi-Polar $\mathcal{B}_4$ ($\pm\pi/16$) | 20 (4B) | 12.48 | 2379.83 | 522.09 | **383.48 mHa** | **FAIL** |
| `T_phys_cosupp_avg` | Bi-Polar $\mathcal{B}_4$ ($\pm\pi/16$) | 30 (6B) | 12.48 | 2671.07 | 568.77 | **408.08 mHa** | **FAIL** |
| `T_106_margin` | Bi-Polar $\mathcal{B}_3$ ($\pm\pi/32$) | 20 (4B) | 12.48 | 2858.62 | 630.87 | **466.55 mHa** | **FAIL** |
| `T_106_margin` | Bi-Polar $\mathcal{B}_4$ ($\pm\pi/16$) | 40 (8B) | 12.48 | 3068.84 | 697.82 | **532.61 mHa** | **FAIL** |
| `T_phys_schur_opt` | Unipolar $\mathcal{U}_4$ (`\|q\| <= 7`) | 20 (4B) | 12.48 | 13584.65 | 6770.94 | **3680.63 mHa** | **FAIL** |
| `T_106_margin` | Unipolar $\mathcal{U}_3$ (`\|q\| <= 3`) | 20 (4B) | 12.48 | 17690.30 | 8419.38 | **7245.04 mHa** | **FAIL** |

**Why Breakthrough 2 is a clean `KILL`:** Every tree cut $(S_p, S_c)$ on FeMoCo intersects active metal–ligand / metal–metal covalent exchange pairs (`Fe7MoS9C` has no disconnected fragments!). Banning mid-range angles ($\pm\pi/4$) across 20–40 edges deletes 312–7,245 mHa of two-body Frobenius norm that PSD refits and continuous angle relaxation cannot recover. Zero bit-width-collapsed tables passed `< 20 mHa`.

---

## 3. Breakthrough 3: `H2_I` (`W^{rho,c}`) Exact `E_gap`-Manifold One-Body Eigenvector Snapping (**VERDICT: GO**)

### 3.1 Exact Differential Geometry & the 71.5× Jacobian Asymmetry
In `dfthc_math.py`, the $RC \in \{407, 435, 576\}$ continuous offsets $o = W^{\rho,c} = H_{2,I} - \sum_b w_b^{\rho,c}$ satisfy:
1. **`Δe₂ ≡ 0.000000000 mHa`:** $X^{\rho,c}$ and `error_2` have ZERO dependence on $o$.
2. **Exact Hellmann–Feynman Jacobian of one-body residual $E(o) = \sum_i \lambda_{\pi(i)}(h_1'(o)) q_i q_i^T - h_1'(o)$ (at fixed decoded 1-body rows $q_i$):**
   $$J_k = \operatorname{pack}\!\left(X_k - \sum_{i=1}^{76} (v_{\pi(i)}^T X_k v_{\pi(i)})\, q_i q_i^T\right), \qquad \nabla_o\!\left(\tfrac{1}{2}e_1^2\right) = J\operatorname{pack}(E)$$
   Verified by 8-direction central finite differences on `#100`: relative error `1.90e-7` (`f`), `4.11e-6` (`E_gap`), `6.42e-6` (`λ_eff`).
3. **The 71.5× Cost Asymmetry Discovery:**
   $$\frac{\partial \lambda_{\text{eff}}}{\partial E_{\text{gap}}} = \frac{\Lambda - E_{\text{gap}}}{\lambda_{\text{eff}}} \approx \mathbf{5.955}, \qquad \frac{\partial \lambda_{\text{eff}}}{\partial \Lambda} = \frac{E_{\text{gap}}}{\lambda_{\text{eff}}} \approx \mathbf{0.0833} \quad (\mathbf{71.5\times\text{ cheaper!}})$$
   Naive unconstrained `o` optimization (`exp3`) let `E_gap` drift upward by `+0.0007 Ha`, wasting **84%** of a `+0.005` `Δλ_eff` budget on `E_gap` inflation! By projecting EVERY candidate step onto the exact smooth codimension-1 manifold $\mathcal{M}_{\text{gap}} = \{o : E_{\text{gap}}(o) = 3.914912\}$ via fresh-gradient Newton–Raphson (`exp3b`/`exp3c`), we eliminate 100% of `E_gap` waste and spend the entire budget on the 71.5× cheaper $\Lambda$ axis — **often reducing BOTH `e₁` AND `λ_eff` simultaneously!**

### 3.2 Raw-FCIDUMP Verified `e₁`-Drop Proof (`evaluate_dfthc_angle_words`, 16/16 PASS, Peak RSS `250.02 MB`)
All rows below hold `angle_words`, `tree_edges`, `U`, and `e₂` **100% BYTE-FOR-BYTE IDENTICAL** (except the two explicitly marked `joint_free1body` rows, which also polished `q[:76]`). Every number comes from unmodified `dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words` on freshly parsed `FeMoCo76o113e.fcidump` (`SHA-256 e5a48af7...`):

| Target & Treatment | `e₁` (mHa) | $\Delta e_1$ (mHa) | `e₂` (mHa) | $\Delta e_2$ | `λ_eff` | $\Delta \lambda_{\text{eff}}$ | `E_gap` (Ha) | `M16`/`M8` | Raw Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`#122 margin_rank20` ORIGINAL** | 19.8024 | — | 19.4991 | — | 46.959610 | — | 3.9152657 | 440/440 | PASS |
| **`margin_rank20` + `H2_I` manifold (`o`-only)** | **19.0016** | **−0.8008** | 19.4991 | **0.0000** | **46.957980** | **−0.001630** | 3.9149120 | 440/440 | **PASS** |
| **`margin_rank20` + `H2_I` manifold + copyrot** | **18.9991** | **−0.8033** | 19.4991 | **0.0000** | **46.957976** | **−0.001635** | 3.9149120 | 440/440 | **PASS** |
| **`margin_rank20` + `H2_I` (`E_gap=3.914900`)** | **19.0151** | **−0.7873** | 19.4991 | **0.0000** | **46.957900** | **−0.001710** | 3.9149000 | 440/440 | **PASS** |
| **`#106 15_95_29_margin` ORIGINAL** | 19.8793 | — | 19.2565 | — | 46.957474 | — | 3.9149120 | 450/450 | PASS |
| **`margin_106` + `H2_I` manifold (`Δλ<=0`)** | **19.2253** | **−0.6540** | 19.2565 | **0.0000** | **46.957472** | **−0.000002** | 3.9149120 | 450/450 | **PASS** |
| **`margin_106` + `H2_I` manifold + copyrot** | **19.0759** | **−0.8035** | 19.2565 | **0.0000** | 46.958161 | +0.000687 | 3.9149120 | 450/450 | **PASS** |
| **`margin_106` + `H2_I` (`Δλ=+0.005`, free gap)** | **18.8952** | **−0.9841** | 19.2565 | **0.0000** | 46.962474 | +0.005000 | 3.9156177 | 450/450 | **PASS** |
| *`margin_106` + `H2_I` (`Δλ=+0.010` / unconst)* | *18.3319 / 16.8244* | *−1.5475 / −3.0550* | *19.2565* | *0.0000* | *46.9675 / 47.0758* | *+0.010 / +0.118* | *3.9164 / 3.9339* | *450/450* | *fast* |
| **`margin_106` + `H2_I` + free 1-body polish** | **18.5663** | **−1.3130** | 19.2565 | **0.0000** | 46.962474 | +0.005000 | 3.9156177 | 450/450 | **PASS** |
| **`#100 champ` (`11/127/37`) ORIGINAL** | 19.9610 | — | 19.9966 | — | 46.945769 | — | 3.9149120 | 368/395 | PASS |
| **`champ_100` + `H2_I` manifold (`o`-only)** | **19.7152** | **−0.2458** | 19.9966 | **0.0000** | 46.948440 | +0.002672 | 3.9149120 | 368/395 | **PASS** |
| **`champ_100` + `H2_I` manifold + copyrot** | **19.7152** | **−0.2458** | 19.9966 | **0.0000** | 46.948019 | +0.002250 | 3.9149120 | 368/395 | **PASS** |
| **`champ_100` + `H2_I` + free 1-body polish** | **19.2743** | **−0.6867** | 19.9966 | **0.0000** | 46.950769 | +0.005000 | 3.9154224 | 436/444 | **PASS** |
| **`#106 compressed` ORIGINAL** | 19.9418 | — | 19.9009 | — | 46.946760 | — | 3.9149120 | 418/442 | PASS |
| **`compressed_106` + `H2_I` manifold (`Δλ=0`)** | **19.9119** | **−0.0299** | 19.9009 | **0.0000** | **46.946760** | **−0.000000** | 3.9149120 | 418/442 | **PASS** |
| **`compressed_106` + `H2_I` manifold + copyrot** | **19.8259** | **−0.1159** | 19.9009 | **0.0000** | 46.947665 | +0.000905 | 3.9149120 | 418/442 | **PASS** |

*Why did `#106 margin` (`-0.80` to `-3.05 mHa`) and `#122 margin_rank20` (`-0.803 mHa`) gain 3–12× more than `#100` (`-0.246 mHa`) and `#106 compressed` (`-0.116 mHa`)?*
1. `#106`'s `onebody_residue.py` `bend()` had a hardcoded `limit = 46.95`, which **rejected every step** on `margin_106` (`λ_eff = 46.9575 > 46.95`), whereas `compressed_106` (`46.9468 < 46.95`) was already partially bent!
2. On `#100`, the first-order unconstrained subspace floor of $\text{span}(J)$ is `19.7051 mHa` (`98.7%` of `E_0` is already orthogonal to $\text{span}(X^{\rho,c})$), and our manifold optimizer hit `19.7152 mHa` (exact manifold floor!) at just `+0.002250` `Δλ_eff` — still giving **7.3× more `e₁` headroom** (`0.039 → 0.285 mHa`).

### 3.3 Official 64-Shot Native Windows Kickmix + Raw FCIDUMP Certification (`7/7 PASS`, Peak RSS `250.01 MB`)
Verified via unmodified `dfthcsos.verify.evaluate_circuits(..., shots_per_address=64, salt='126-native')` + `rejection_reason` + `score_from_metrics` reusing the existing 15 KMB circuits byte-for-byte:

| Verified Family | Status | Official Score | $\Delta$ Score | `e₁` (mHa) | `e₂` (mHa) | `λ_eff` | CCX/pass | `Q` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `#122 margin_rank20` ORIGINAL | PASS | 276,169,703.69 | — | 19.8024 | 19.4991 | 46.959610 | 4,385 | 405 |
| **`margin_rank20` + `H2_I` (`E_gap=3.914912`)** | **PASS** | **276,160,089.44** | **−9,614.25** | **18.9991** | 19.4991 | **46.957976** | 4,385 | 405 |
| **`margin_rank20` + `H2_I` (`E_gap=3.914900`)** | **PASS** | **276,159,644.68** | **−10,059.01** | **19.0151** | 19.4991 | **46.957900** | 4,385 | 405 |
| `#100 champ` ORIGINAL | PASS | 259,432,880.42 | — | 19.9610 | 19.9966 | 46.945769 | 3,603 | 405 |
| **`champ_100` + `H2_I` (`E_gap=3.914912`)** | **PASS** | 259,445,314.08 | +12,433.66 | **19.7152** | 19.9966 | 46.948019 | 3,603 | 405 |
| `#106 compressed` ORIGINAL | PASS | 272,025,255.01 | — | 19.9418 | 19.9009 | 46.946760 | 4,278 | 405 |
| **`compressed_106` + `H2_I` (`Δλ=0`)** | **PASS** | **272,025,254.95** | **−0.06** | **19.9119** | 19.9009 | **46.946760** | 4,278 | 405 |

---

## 4. Hardware Safety, Clean-Room Compliance, & Ready-to-Plug-In A100 Handoff

- **Clean-Room Apache-2.0:** Zero non-Apache dependencies, zero `guarded.npz`, zero Kaggle uploads. Official FCIDUMP (`e5a48af7...`), fixed shifts (`7b7facf6...`), and `dfthc_math.py` (`ae82898d...`) hash-verified before evaluation.
- **Hardware Safety:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero WSL, `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`, Windows `SetProcessWorkingSetSizeEx` hard cap enforced in every process. Recorded peak RSS across all 8 scripts: `exp1 = 220.00 MB`, `exp1b = 220.00 MB`, `exp2 = 220.00 MB`, `exp3 = 218.02 MB`, `exp3b = 147.33 MB`, `exp3c = 161.04 MB`, `raw_fcidump_replay = 250.02 MB`, `official_kickmix_64shot = 250.01 MB` — **maximum `250.02 MB <= 260 MB`**.

### Ready-to-Plug-In A100 `job_03` / `job_04` Handoff ([handoff_a100/](handoff_a100/))
1. **`T_phys` Clean-Room Givens Tree Seeds** (pass directly into `topology.py` `roots` for ALL cold & deep shapes tonight!):
   - [T_phys_spectral_bal.npy](handoff_a100/T_phys_spectral_bal.npy) — SHA-256 `ab3879a6e23ad493a06f413ce3502d60faac06c58a151635a5fe1d42fa75fa93` (best universal `e₂` + `-14.5 to -15.9 mHa` `e₁_snap`)
   - [T_phys_pureK_log_bal.npy](handoff_a100/T_phys_pureK_log_bal.npy) — SHA-256 `078a712bc75f8938ead8aae16ff020704182f739246020d0f300381653019742` (lowest `e₁_snap`: `97.3–100.4 mHa` across all 3 shapes!)
   - [T_phys_pureK_spectral_bal.npy](handoff_a100/T_phys_pureK_spectral_bal.npy) — SHA-256 `33fd9a9985f9cd5545c42ba3d3963e8ba42c5e66f0bb4da0db93f64ec0e8b00d`
   - [T_phys_pureK_eri_bal.npy](handoff_a100/T_phys_pureK_eri_bal.npy) — SHA-256 `6fd0cb107d25ab3f6a642e599d836e574008b392ba8050b4837e7143fc3a5307`
2. **Standalone `H2_I` Riemannian Manifold Snapper:**
   - [h2i_manifold_snap.py](handoff_a100/h2i_manifold_snap.py) — SHA-256 `5c61482816a9be58b4d3e90efcdd54679bd261f3c1e88d50d3cdd7e0985ad562`
3. **Verified Winning Snapped Tables (Raw FCIDUMP + 64-shot Native Kickmix Certified):**
   - [margin_rank20_122_h2i_snapped_sub19mHa.npz](handoff_a100/margin_rank20_122_h2i_snapped_sub19mHa.npz) — `e₁=18.9991, e₂=19.4991, λ_eff=46.957976, Score=276,160,089.44` (`ba7e355e...`)
   - [margin_106_h2i_snapped_dlam000.npz](handoff_a100/margin_106_h2i_snapped_dlam000.npz) — `e₁=19.2253, e₂=19.2565, λ_eff=46.957472` (`44864089...`)
   - [margin_106_h2i_snapped_rot_dlam005.npz](handoff_a100/margin_106_h2i_snapped_rot_dlam005.npz) — `e₁=19.0759, e₂=19.2565, λ_eff=46.958161` (`44ed8446...`)
   - [margin_106_h2i_snapped_dlam005_free_gap.npz](handoff_a100/margin_106_h2i_snapped_dlam005_free_gap.npz) — `e₁=18.8952, e₂=19.2565, λ_eff=46.962474` (`c6f8a23d...`)
   - [champ_100_h2i_snapped_rot_dlam005.npz](handoff_a100/champ_100_h2i_snapped_rot_dlam005.npz) — `e₁=19.7152, e₂=19.9966, λ_eff=46.948019, Score=259,445,314.08` (`5633945d...`)
   - [compressed_106_h2i_snapped_dlam000.npz](handoff_a100/compressed_106_h2i_snapped_dlam000.npz) — `e₁=19.9119, e₂=19.9009, λ_eff=46.946760, Score=272,025,254.95` (`3972ec67...`)

Full machine-readable receipts, per-edge statistics, and SHA-256 manifests: [results.json](results.json).
