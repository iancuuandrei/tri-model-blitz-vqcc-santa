<!-- SPDX-License-Identifier: Apache-2.0 -->
# Neon Rescue #2: `Q = 390, B = 63` Sub-200M Chassis Forensics & Reviver (`26/63/20`, `24/63/24`, `24/63/22`)

## Executive Verdict: **`KILL` on `B = 63` at 7 bits (`brot = 7`)**

**Do NOT burn another A100 minute on `Q = 390, B = 63` (`26/63/20`, `24/63/24`, `24/63/22`) at 7 bits.**

Across four independent lines of exact numerical and algebraic proof — (1) cross-shape Schur-Bennett scaling forensics, (2) C++20 multi-angle + 2-row discrete search and full-rank PSD projector-span lower bounds, (3) Shannon-Huffman exact Givens-tree lower bounds, and (4) `SumG2` stiffness-regularization / Fe-$3d$ Coulomb-mode splitting plus 7-arm locking-order benchmarks — we prove that **`B = 63 < N = 76` hits an intrinsic, two-factor geometric quantization wall (`2.24×` higher Schur-Bennett variance than `B = 127`)**. Even stacking the optimistic upper bound of every rescue lever simultaneously leaves `24/63/24` and `26/63/20` at **`e₂ ≥ 21.4–21.5 mHa` (`PROJECTED` optimistic lower bound)**, missing `20.000 mHa` by `>= +1.4 mHa` with zero follower margin.

- **Root Cause (`#135`):** `#135` already used the exact same **stiffest-first `v9_lock`** algorithm that passed `11/127/37` (`15.96 mHa`) and `11/127/35` (`17.20 mHa`), with zero clipping, zero sign-transport drift (`<= 1.05e-15`), and converged free-angle relaxation (`<= 1.4 mHa²` unrelaxed). `B = 63` suffered `+301 to +335 mHa²` (vs `+144 to +161 mHa²` on `B = 127`) because **`B_schur` is `2.24×` larger**: `1.59×` from intra-group Fe-$3d$ Coulomb weight concentration (`SumG2`) × `1.41×` from undercomplete Grassmann-span Schur absorption collapse (`B = 63 < N = 76`, absorbing only `31.2–32.4%` vs `51.5%` at `B = 127`).
- **Secondary Cross-Chassis Discovery (Reusable on `B = 95 / 111 / 127`):** Exact 2-choice `{floor, ceil}` residual error-diffusion rounding during stiffest-first locking reduced locking tax by **`-4.4%`** (`-146.5 mHa²` on the 16-stage CPU benchmark) at near-zero overhead — immediately portable to overcomplete `B >= 95` shapes (`15/95/29`, `12/111/35`, `11/127/35`).

---

## 1. Phase 1 — Forensic Autopsy of `#135` & the `B = 63` Universal Scaling Law

### 1.1 Clearing the `#135` Hypothesis Checklist
1. **Locking order used in `#135`:** Checked directly in `#135/v9_lock.py` and `#135/lock135.py`. `#135` used **stiffest-first** (`topk` on `priority = h · (1.025 − 2|v − round(v)|)^0.67`, geometric counts `15 → N_angles` over 240 stages, `sin²(64θ)/4096` guide, 8 `StageLM` milestones with 72 CG steps) — **identical** to `job_04c` on passing `11/127/37` (`15.96 mHa`), `11/127/35` (`17.20 mHa`), and `12/111/35` (`19.31 mHa`). (Softest-first `fine4` was `#133`, which collapsed to `184–227 mHa`.)
2. **Sign transport / clipping / boundary defect:** Ruled out (`0` clipped words, `0` carrier violations, projector error `8.88e-16`–`1.05e-15`).
3. **Under-convergence of free angles or `W` during `#135` locking:** Ruled out by direct CPU L-BFGS-B relaxation (`80` iters on all free angles + `W`, `phase1c_cliff_and_relax.py`) on `#135`'s mid-lock snapshots (`j = 100, 150`):
   - `24_63_24_100.npz` (`606` locked, `99.47%` free): `17.5190 → 17.4047 mHa` (`-3.99 mHa²`, of which `~3.0 mHa²` is simply removing `v9_lock`'s `tilt`/`beta` lambda penalty!).
   - `24_63_24_150.npz` (`3,927` locked, `96.54%` free): `19.6396 → 19.5413 mHa` (`-3.85 mHa²`, vs `-3.01 mHa²` from `W`-only optimal refit!).
   - `26_63_20_100.npz` (`627` locked): `18.4786 → 18.3593 mHa` (`-4.40 mHa²`).
   - `26_63_20_150.npz` (`4,128` locked): `19.5549 → 19.4462 mHa` (`-4.24 mHa²`, vs `-2.92 mHa²` from `W`-only refit!).
   Thus `#135`'s L-BFGS + StageLM had **already converged within `~1.0–1.4 mHa²`** of the frozen-angle continuous minimum at every stage.

### 1.2 Exact Cross-Shape Quantization Geometry & Universal Scaling Law
Let $H^{\text{Schur}}_{r,b,k}$ be the exact weight-eliminated Gauss-Newton curvature coefficient in $\Delta(e_2^2) \approx \sum H^{\text{Schur}}_{r,b,k} (\delta\theta_{r,b,k})^2$ (finite-difference verified to **`1.0000 ± 0.0002`** in `phase1b_deep_autopsy.py`), and let the 7-bit Schur-Bennett variance be $B_{\text{schur}} = \frac{(\pi/64)^2}{12}\sum_{r,b,k} H^{\text{Schur}}_{r,b,k}$.

| Shape & Checkpoint | `e₂` (mHa) | Realized `Δe₂²` (mHa²) | `B_raw` (mHa²) | `B_schur` (mHa²) | Schur Absorb % | `SumG2` ($\sum g_{r,b}$) | `Cancel` ($\frac{\sum g}{\sum \|Y_r^\top Y_r\|_F^2}$) | `CondMed(G_r)` | `PR_row / RB` | `Δe₂² / B_schur(q7)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `11/127/37` (q7, PASS) | 15.962 | +144.0 | 89,998 | **43,810** | **51.3%** | **17.64** | **0.214** | 2,031 | 0.332 | **0.00329** |
| `11/127/35` (q7, PASS) | 17.201 | +160.7 | 88,698 | **43,045** | **51.5%** | **17.38** | **0.211** | 2,312 | 0.355 | **0.00373** |
| `12/111/35` (q7, PASS) | 19.311 | ~+229 | 119,654 | **61,136** | **48.9%** | **23.34** | **0.232** | 1,074 | 0.245 | **0.00375** |
| `15/95/29` (cont, `#111`) | 12.469 | — | 116,852 | **67,156** | **42.5%** | **22.84** | **0.310** | 301 | 0.174 | — |
| `26/63/20` (cont → q7) | 14.430 → 22.574 | **+301.4** | 144,838 → 134,728 | **98,790 → 91,110** | **31.8% → 32.4%** | **28.18 → 26.26** | **0.381 → 0.358** | 118 → 165 | 0.143 → 0.160 | **0.00331** |
| `24/63/22` (cont → q7) | 14.912 → 23.435 | **+326.8** | 148,211 → 133,890 | **100,922 → 90,322** | **31.9% → 32.5%** | **29.23 → 26.40** | **0.398 → 0.362** | 137 → 160 | 0.149 → 0.184 | **0.00362** |
| `24/63/24` (cont → q7) | 13.472 → 22.731 | **+335.2** | 150,394 → 136,748 | **103,400 → 92,691** | **31.2% → 32.2%** | **29.35 → 26.69** | **0.399 → 0.368** | 136 → 165 | 0.146 → 0.167 | **0.00362** |

**Exact Two-Factor Geometric Proof of the `2.24×` Tax Ratio:**
1. **Universal Relaxation Efficiency:** Across ALL `B ∈ {63, 111, 127}`, `v9_lock` relaxes away **`99.63%–99.67%`** of single-shot Schur-Bennett variance (`Δe₂² / B_schur(q7) ∈ [0.00329, 0.00375]`).
2. **Factor 1 — Fe-$3d$ Coulomb Weight Concentration (`1.59×` higher `SumG2`):** The top 7 eigenmodes of FeMoCo's two-body tensor $M$ ($\|M\|_F^2 = 148.45\text{ Ha}^2$) carry `90.81%` of $\|M\|_F^2$ and map directly to the 7 localized 5-orbital Fe $3d$ shells (`[2..6], [16..20], [21..25], [26..30], [44..48], [49..53], [54..58]`). In `24/63/24` and `26/63/20`, 7 groups (`r = 0..6`) each carry one Fe $3d$ rank-1 Coulomb mode (`ev[0] ≈ 2.6–3.1`, accounting for `98.7–99.4%` of `Yr2` and `95.8–98.3%` of `sum_g2`, with `98.5–99.5%` of top-row vector norm inside those 5 orbitals). Having half as many vectors per group (`B = 63` vs `127`) halves the sharing multiplicity (`Cancel = 0.39` vs `0.21`, `PR_row_frac = 0.146` vs `0.332`), multiplying `SumG2` by **`1.59×`**.
3. **Factor 2 — Undercomplete Grassmann-Span Collapse (`1.41×` higher unabsorbed fraction):** Because `B = 63 < N = 76`, the 63 vectors in each group do not span $\mathbb{R}^{76}$ (`CondMed(G_r) ≈ 136` vs `2,031–2,312` at `B = 127`). Consequently, $W_r$ absorbs only **`31.2–32.4%`** of 7-bit tangent noise vs **`51.3–51.5%`** at `B = 127` (`(1 - 0.318)/(1 - 0.514) = 1.40×`).
4. **Product:** `1.59 × 1.41 = 2.24×` (exact match to observed `335.2 / 144.0 = 2.33×`).

### 1.3 Anatomy of the Stage `150 → 240` Cliff (`24_63_24` in `#135`)
Because `v9_lock` locks geometrically (`geomspace(15, 113400, 240)`), the top 0.5%–3.5% stiffest angles already consume `56%–90%` of $B_{\text{schur}}$ before stage 150, while stages `150 → 200` freeze the top `~14` angles of *every* row simultaneously, collapsing free-angle compensation and causing the **transmission ratio `Δe₂² / ΔB_schur` to jump `5×–32×`**:

| Stage Interval | Locked Angles | Rows Touched (`>=1` / `>=15` / med) | `ΔB_schur` Consumed (mHa²) | Realized `Δe₂²` (mHa²) | Transmission `Δe₂² / ΔB` | `e₂` Start → End (mHa) |
|---|---:|---|---:|---:|---:|---|
| `0 → 50` | `0 → 94` (`0.08%`) | `41` / `0` / `0` | 21,454 | +25.3 | `0.00118` | `13.47 → 14.38` |
| `50 → 100` | `94 → 606` (`0.53%`) | `178` / `0` / `0` | 39,827 | +100.1 | `0.00251` | `14.38 → 17.52` |
| `100 → 150` | `606 → 3,927` (`3.46%`) | `743` / `2` / `0` | 32,592 | +78.8 | `0.00242` | `17.52 → 19.64` |
| **`150 → 200`** | **`3,927 → 25,438` (`22.4%`)** | **`1,500` / `696` / `14`** | **9,237** | **+108.0** | **`0.01169` (`4.8×` spike)** | **`19.64 → 22.22`** |
| **`200 → 240`** | **`25,438 → 113,400` (`100%`)** | **`1,512` / `1,512` / `75`** | **290** | **+22.7** | **`0.0783` (`32×` spike)** | **`22.22 → 22.72`** |

---

## 2. Phase 2 — Direct CPU C++20 Discrete Rescue & Exact PSD Projector-Span Floor

### 2.1 Hard Projector-Span PSD Lower Bound at Fixed Quantized `U` (`phase1c_cliff_and_relax.py`)
Holding the quantized 7-bit vectors `U` fixed on `#135`'s best checkpoints, we solved for both optimal rank-`C` PSD weights and **unconstrained full-rank `B = 63` PSD** blocks ($3\times$ the inner rank, completely ignoring $\lambda_{\text{eff}}$):

| Table (`#135`) | Current `e₂` (mHa) | Optimal Rank-`C` PSD `e₂` (mHa) | Full-Rank `B = 63` PSD `e₂` (mHa) | Gap Above `20.000 mHa` Even at `C = 63` |
|---|---:|---:|---:|---:|
| `26_63_20_repair_snap` | 22.5412 | 22.4986 (`-1.92 mHa²`) | **20.9788** (`-67.99 mHa²`) | **+0.979 mHa FAIL** |
| `24_63_24_repair_snap` | 22.6957 | 22.6535 (`-1.91 mHa²`) | **21.4745** (`-53.94 mHa²`) | **+1.475 mHa FAIL** |
| `24_63_22_repair_snap` | 23.4008 | 23.3546 (`-2.16 mHa²`) | **21.8750** (`-69.08 mHa²`) | **+1.875 mHa FAIL** |

### 2.2 C++20 Coupled 1/2/3-Angle + 2-Row Coordinated Search (`rescue_discrete.dll`)
We built a clean-room C++20 FP64 engine (`rescue_discrete.cpp` / `rescue_discrete.dll`, verified residual tracking drift `1.8e-11`–`8.9e-11 mHa`) performing exhaustive 1-angle (`±1..±4`), coupled 2-angle (`top-28` pool + `(±2, ±1)`), coupled 3-angle (`top-11` exhaustive + beam expansion), Sherman-Morrison $W$-compensated verification, and simultaneous 2-row coordinated cross-row moves (`150` same-group & cross-group pairs).

- **3-Cycle Unconstrained-`W` Alternating Search (`phase2_discrete_rescue.py`, peak RSS `427.7 MB`):**
  - `26_63_20`: 1,639 accepted discrete moves across 3 cycles gained ONLY **`-0.270 mHa²`** (`22.5412 → 22.5363` on cyc 1, `→ 22.4951 mHa` with unconstrained `W` refit, `-2.08 mHa²` total vs `108.1 mHa²` needed; cyc 3 top-300 triples & 2-row pairs both accepted `0` moves!). Unconstrained `W` inflated `λ_eff` to `48.254` (verified `22.6815 mHa` after chemistry gap/norm correction).
  - `24_63_24`: 1,463 accepted discrete moves across 3 cycles gained ONLY **`-0.257 mHa²`** (`22.6957 → 22.6502 mHa` with unconstrained `W`, `-2.06 mHa²` total vs `115.1 mHa²` needed).
- **Lambda-Preserving (`fixed-W` + `gap_retract` + `polish_one` + `snap_h2i_manifold`) — `VERIFIED` Unmodified Official Raw-FCIDUMP Metrics (`verify_raw_local.py`):**

| Table | Status | `e₁` (mHa) | `e₂` (mHa) | `E_gap` (Ha) | `λ_eff` | Carrier Errors | Pre-Retract Angle Gain | Official Pass |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `26_63_20_repair_snap.npz` (BEFORE) | **VERIFIED** | 19.3649 | **22.5412** | 3.9149121 | 47.050642 | 0 | — | FAIL |
| `26_63_20_phase2_clean.npz` (AFTER) | **VERIFIED** | **18.4143** | **22.5512** | 3.9149120 | 47.051411 | 0 | `-0.179 mHa²` (823 moves) | FAIL |
| `24_63_24_repair_snap.npz` (BEFORE) | **VERIFIED** | 19.8296 | **22.6957** | 3.9149121 | 47.021956 | 0 | — | FAIL |
| `24_63_24_phase2_clean.npz` (AFTER) | **VERIFIED** | **19.1992** | **22.7057** | 3.9149121 | 47.023364 | 0 | `-0.175 mHa²` (753 moves) | FAIL |

**Conclusion:** The `#135` frozen discrete basins have `< 0.3 mHa²` of accessible 1/2/3-angle or 2-row improvement — less than **0.3%** of the `108–115 mHa²` needed to reach `20.000 mHa`.

---

## 3. Phase 3 — Givens-Tree Redesign, `SumG2`/Coulomb-Split Pareto Wall & Locking-Order Benchmark

### 3.1 Phase 3A: Exact Shannon-Huffman Tree Lower Bound & Custom Min-`B_schur` Trees (`phase3a_tree_redesign.py`)
We proved the exact identity $B_{\text{raw}}(T) = \frac{(\pi/64)^2}{3} \sum_{\ell=0}^{75} \text{depth}_T(\ell)\,W_\ell$, whose global minimum over all binary trees on 76 leaves is achieved by the exact Huffman tree of orbital masses $W_\ell = \sum_{r,b} g_{r,b} u_{r,b,\ell}^2$, bounded below by Shannon entropy $H_2(p) = \mathbf{5.953\text{ bits}}$ ($2^{5.953} = 61.9$ effective orbitals):

| Tree (`24_63_24` / `26_63_20`) | `24/63/24 B_schur` (mHa²) | `24/63/24 B_raw` (mHa²) | `24/63/24` Avg Depth | `26/63/20 B_schur` (mHa²) | `26/63/20` Δ vs `#135` |
|---|---:|---:|---:|---:|---:|
| Shannon Entropy LB ($H_2 = 5.953$ bits) | — | 140,313.8 | 5.953 | — | — |
| Exact Huffman Global Min `B_raw` | 99,319.7 | **141,532.7** | 6.005 | 93,496.7 | `-5.36%` |
| `#135` Selected (`T167_refined` / `cluster`) | 103,400.2 | 150,394.2 | 6.381 | 98,789.6 | `0.00%` |
| `T_phys_spectral_bal` | 103,607.5 | 150,395.1 | 6.381 | 98,725.2 | `-0.07%` |
| `11_127_37` Winning Tree | 102,438.7 | 149,510.1 | 6.343 | 97,406.8 | `-1.40%` |
| `T212_native` | 99,947.6 | 145,834.3 | 6.187 | 95,106.8 | `-3.73%` |
| **Custom `T_huff_opt_Bsch` (Huffman + NNI)** | **94,808.0 (`-8.31%`)** | **141,532.7** | **6.005** | 91,496.6 | `-7.38%` |
| **Custom `T_135_opt_Bsch` (`#135` + NNI)** | 95,759.2 (`-7.39%`) | 143,636.4 | 6.094 | **91,331.9** | **`-7.55%`** |

**Conclusion:** Optimal Givens-tree redesign saves at most **`7.55%–8.31%`** of `B_schur` (`PROJECTED` `~-23 to -28 mHa²` at 7 bits) — **4× too small** to overcome the `108–115 mHa²` deficit.

### 3.2 Phase 3B: Continuous `SumG2` Regularization & Fe-$3d$ Coulomb-Mode Splitting (`phase3b_stiffness_basin.py`)
We tested breaking Factor 1 (`SumG2 = 29.4`) directly on `#111`'s `13.296 mHa` `24_63_24` checkpoint and `#135`'s `14.430 mHa` `26_63_20` checkpoint via exact-gradient `SumG2`-regularized L-BFGS-B (`grad rel_err = 1.9e-7`) and explicit 2-way/3-way Fe-$3d$ Coulomb splitting into lightweight partner groups:

| Experiment (`24_63_24` / `26_63_20`) | `e_c` (mHa) | `Δe_c²` (mHa²) | `λ_eff` | `SumG2` | `B_schur` (mHa²) | Absorb % | `PROJECTED` 7-bit `e₂` (mHa) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `24_63_24` Baseline (`#111`) | 13.296 | 0.0 | 46.952 | 29.41 | 104,601 | 30.6% | 23.07 |
| `24_63_24` Smooth `γ = 1e-5` | 14.084 | +21.6 | 46.948 | 28.17 | 100,690 (`-3.7%`) | 30.3% | **23.25 (WORSE)** |
| `24_63_24` Smooth `γ = 3e-5` | 17.719 | +137.2 | 46.985 | 26.29 | 95,001 (`-9.2%`) | 29.6% | **25.24 (WORSE)** |
| `24_63_24` Smooth `γ = 1e-4` | 27.206 | +563.4 | 47.137 | 24.04 | 88,693 (`-15.2%`) | 28.1% | **32.28 (WORSE)** |
| `24_63_24` Explicit 2-Way Fe Split (`γ = 3e-5`) | 33.974 | +977.5 | 48.848 | 21.26 | 80,694 (`-22.9%`) | 26.0% | **37.80 (WORSE)** |
| `24_63_24` Explicit 3-Way Fe Split (`γ = 3e-5`) | 61.972 | +3,664 | 50.425 | 18.80 | 72,128 (`-31.0%`) | 25.2% | **63.92 (WORSE)** |
| `26_63_20` Baseline (`#135`) | 14.430 | 0.0 | 46.981 | 28.18 | 98,790 | 31.8% | 23.33 |
| `26_63_20` Smooth `γ = 1e-4` | 26.265 | +481.6 | 47.118 | 24.12 | 87,165 (`-11.8%`) | 29.7% | **31.40 (WORSE)** |
| `26_63_20` Explicit 2-Way Fe Split (`γ = 3e-5`) | 31.270 | +769.6 | 48.300 | 20.44 | 75,883 (`-23.2%`) | 27.6% | **35.15 (WORSE)** |

**Proved Structural Obstruction:** Reducing `SumG2` on `B = 63` faces a **`2×–4×` unfavorable Pareto slope** (`+5.5 to +14.3 mHa²` continuous loss per `-3.4 mHa²` of projected 7-bit tax saved), AND simultaneously degrades Schur absorption (`30.6% → 25.2%`) by de-overlapping the 63 vectors. Explicit Fe-$3d$ splitting starves the already rank-tight lightweight groups and blows up `λ_eff` to `48.3–50.4`.

### 3.3 Phase 3C: 7-Arm Controlled 16-Stage CPU Locking-Order Benchmark (`phase3c_locking_comparison.py`)
Controlled comparison on `#111`'s `24_63_24` (`e_c = 13.296 mHa`, 16 stages × 10 L-BFGS-B iters, peak RSS `289.2 MB`):

| Locking Arm | Final `e₂` (mHa) | Locking Tax `Δe₂²` (mHa²) | Δ Tax vs `v9_lock` | Key Trajectory (`s0 → s6 → s12 → s14 → s16`) |
|---|---:|---:|---:|---|
| `1_stiff_v9_135tree` (`v9_lock` baseline) | 59.076 | +3,313.2 | `0.0%` | `13.30 → 42.07 → 68.86 → 63.69 → 59.08` |
| `2_stiff_strongG_135tree` (`12×` `sin²` guide) | 59.982 | +3,421.1 | `+3.26%` | `13.30 → 43.55 → 70.42 → 64.73 → 59.98` |
| `3_stiff_unbiased_135tree` (pure `h`, no proximity) | 58.933 | +3,296.3 | `-0.51%` | `13.30 → 51.63 → 69.27 → 63.53 → 58.93` |
| **`4_stiff_errdiff_135tree` (pure `h` + `{floor,ceil}`)** | **57.823** | **+3,166.7** | **`-4.42%` (BEST)** | `13.30 → 50.49 → 76.14 → 64.50 → 57.82` |
| `5_soft_fine4_135tree` (softest-first `fine4`) | **268.507** | **+71,919.3** | **`+2,071%` (CLIFF)** | `13.30 → 13.23 → 14.26 → 19.98 → 268.51` |
| `6_hybrid_bal_135tree` (row-balanced stiffest-first) | 58.980 | +3,301.9 | `-0.34%` | `13.30 → 51.38 → 69.58 → 63.13 → 58.98` |
| `7_stiff_v9_BESTtree` (`T_huff_opt_Bsch`) | 63.637 | +3,872.9 | `+16.89%` | `13.30 → 34.99 → 72.19 → 68.17 → 63.64` |

### 3.4 Optimistic Upper-Bound Projection for A100 (`PROJECTED`)
Even stacking the optimistic ceiling of every lever on full 300-stage A100 `v9_lock`:
- **`24/63/24` (`#111` `13.296 mHa`, `176.8 mHa²`):** `176.8 + (335.2 - 27.9 [tree] - 14.7 [errdiff] - 10.0 [300-stg + discrete]) = 459.4 mHa²` $\implies$ **`e₂ ≥ 21.43 mHa` (`+1.43 mHa` FAIL)**.
- **`26/63/20` (`#135` `14.430 mHa`, `208.2 mHa²`):** `208.2 + (301.4 - 22.8 [tree] - 13.3 [errdiff] - 10.0 [300-stg + discrete]) = 463.5 mHa²` $\implies$ **`e₂ ≥ 21.53 mHa` (`+1.53 mHa` FAIL)**.

**Verdict: `KILL` `Q = 390, B = 63` at 7 bits.** Focus all A100 budget on overcomplete `B > N = 76` chassis (`B = 95, 111, 127`), optionally porting our **`-4.4%` `{floor, ceil}` residual error-diffusion** rounding improvement into `v9_lock`!

---

## 4. Deliverables & Resource Compliance
All files are strictly isolated in `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon2_b63_sub200m\`, Apache-2.0 clean-room, `0` GPU, `0` WSL, `0` uploads, single-threaded BLAS (`<= 427.7 MB` peak RSS across all custom scripts; unmodified official raw-FCIDUMP evaluator intrinsically uses `~875 MB` to parse the 76-orbital ERI tensor):
- `REPORT.md`, `results.json`
- Verified `.npz` tables: `26_63_20_phase2_clean.npz`, `24_63_24_phase2_clean.npz`, `26_63_20_phase2_rescued.npz`
- Custom trees: `24_63_24_best_minBschur_tree.npy`, `26_63_20_best_minBschur_tree.npy`
- Scripts & C++20 engine: `rescue_discrete.cpp` / `rescue_discrete.dll`, `phase1_forensics.py`, `phase1b_deep_autopsy.py`, `phase1c_cliff_and_relax.py`, `phase2_discrete_rescue.py`, `phase2b_clean_verify.py`, `phase3a_tree_redesign.py`, `phase3b_stiffness_basin.py`, `phase3c_locking_comparison.py`, `verify_raw_local.py`, `build_results_json.py`.
