# Round 1 — Fable 5.2 chair: how to train and 7-bit quantise FeMoCo `dfthcsos` from the raw FCIDUMP

2026-12-26. Blind round: I have not read `ROUND1_NEON.md` or `ROUND1_ASTRA.md`.
All numbers below were measured today on the 24-orbital reduced FeMoCo model (pair block of the official shifted `M_pack`, 300 pairs, `‖M₂₄‖_F = 6.631208627599` Ha, the same object the three chairs used in Council #2). Shapes: `U(6,40,15)` private (240 vectors), `S2(6,40,15)` every vector in two groups (120 vectors), `S3(6,40,15)` every vector in three groups (80 vectors). CPU only, 2 BLAS threads per process, no process above 260 MB, no GPU, no WSL, nothing written outside this room. Scripts: `scripts_fable/` (`tlab.py`, `t00`–`t10`), raw results: `scripts_fable/results/*.json`.

Labels: **[P]** proved or derived here, **[M]** measured here, **[X]** refuted here, **[C]** conjecture or extrapolation.

## 0. Position

1. **The continuous optimiser question is decided by preconditioning, not by variable projection or Gauss–Newton. [M]** L-BFGS with the exact block preconditioner (Kronecker inverse `K_rr⁻¹ ⊗ (Y_rY_rᵀ)⁻¹` on the weights, `1/(8‖a_d‖²)` on the vectors) reaches 21.9 mHa on `S2` in 90 s from a random start. Plain L-BFGS reaches 24.1–27.7, LM-CG with the exact Gauss–Newton operator 26.9–31.6, Adam 45.9–48.3, VarPro with an exact weight solve at every step 98–102.
2. **The lab numbers of Council #2 were not converged, mine included. [X]** My `S2 = 40.65`, `U = 30.99` and Neon's Polar-Quartimax `29.56` / `18.49` are above what a random start reaches with a preconditioner: `S2 = 21.8`, `U = 10.2`, `S3 = 43.0`. The cause is a scaling error in the L-BFGS variables (rows of norm √n): 38.9 against 27.7 mHa with nothing else changed.
3. **Minimising `e₂` alone is the wrong continuous problem. [M]** The converged unregularised `S2` optimum carries `Σ‖a_d‖² = 52,779` against about 10 for a regularised one, rounds to 2,348 mHa, and still ends 17 % worse after the best quantiser. The objective must contain the expected rounding noise `κ·(Δ²/12)·T(U,W)`.
4. **7-bit quantisation is a closest-vector problem in the metric of the reduced Hessian, and sequential quantisers obey Babai's formula. [P + M]** The Cholesky pivots of the reduced Gauss–Newton Hessian predict the result of every locking order to 5–15 %: stiff-first 68 predicted / 60 measured, random 154 / 164, soft-first 282 / 307 (6-bit lab grid).
5. **Stiffness ordering is worth a factor 2.6–4.8. Everything else I tried is worth 13 % or less. [M]** Sequential stiff-first locking with full re-optimisation (SHL, the non-linear form of OBQ/GPTQ) beats the annealed `sin²` penalty by 4–13 % in the quantisation component. Doubling the QAT budget: 0 %. Large-neighbourhood search: 0.7 %. Exact ±1 local search after SHL: 0–0.3 %.
6. **I could not find a 2–3× reduction of the quantisation component, and I can say why two candidates fail. [X]** One-shot linear OBQ gives 795 mHa where it predicts 60, because it pushes soft angles by up to 357 grid steps. A discrepancy-style edge walk inside the rounding cells gives 287 mHa, because stiff coordinates freeze last. The sphere bound sits at 13 mHa against 59 achieved, so better tables probably exist; no local method I tested reaches them.
7. **The quantisation component grows as distinct rows shrink and as tying multiplicity grows. [M, three points]** `q·N` is 3,094 / 3,232 / 4,254 mHa·rows for private / two-way / three-way frames and `q/e_c` is 1.02 / 1.10 / 1.22 at 7 bits. For the 948-row quotient frames this is the binding constraint.
8. **In-the-loop don't-cares are real but small. [M]** Fixing low bits before the rest re-optimises costs +0.5 % error for 5 % of the table bits, +1.5 % for 8 %, +7 % for 17 %, +27 % for 25 %.

## 1. Continuous optimisation geometry

### 1.1 The model in kernel form

`u_d ∈ S^{n−1}`, `d = 1..N` distinct directions; `p_d = pack(u_d u_dᵀ) ∈ R^m`, `m = n(n+1)/2`; `Z ∈ R^{N×m}` with rows `p_d`; gather maps `A_r ∈ {0,1}^{B×N}`; `P_r = A_r Z`, `Y_r = W_rᵀ P_r`.

```
M̂ = Σ_r Y_rᵀ Y_r = Zᵀ Λ Z,     Λ = Σ_r A_rᵀ W_r W_rᵀ A_r  ⪰ 0   (N×N assembled core)
f(U,W) = ‖M − M̂‖²_F,           K = Z Zᵀ = (U Uᵀ)∘²
a_d = Σ_{(r,b) ↦ d} (W_r Y_r)_b = (ΛZ)_d                     (carrier of direction d)
```

Tied frames are ordinary THC with a core restricted to the cover `∪_r t_r × t_r`. A change `δp_d` of one direction gives exactly `δM̂ = δp_dᵀa_d + a_dᵀδp_d + Λ_dd δp_dᵀδp_d`.

### 1.2 Gradient and Gauss–Newton operator [P, checked by finite differences to 9 digits in `t00`]

With `E = M − M̂` and `X_g = unpack(g/c)` (the symmetric matrix with `⟨g, pack(S)⟩ = ⟨X_g, S⟩`):

```
∂f/∂W_r = −4 P_r E Y_rᵀ
∂f/∂u_d = −8 X_{a_d E} u_d ,        grad_{S^{n−1}} = (I − u_d u_dᵀ) ∂f/∂u_d
J(δU,δW) = δYᵀY + YᵀδY ,            δY_r = W_rᵀ A_r dpack(U,δU) + δW_rᵀ P_r
H_GN (δU,δW) = 2 JᵀJ(δU,δW) :  the gradient formulas with E replaced by −J(δU,δW)
```

Per-vector block: `H_dd = 8‖a_d‖²(I − u uᵀ) + 16 b bᵀ`, `b = (I − u uᵀ) X_{a_d} u`. Per-group weight block: `H_rr[δW] = 4 (K_rr δW Γ_r + Q δWᵀ Q)`, `Γ_r = Y_rY_rᵀ`, `Q = K_rr W_r`.

**Cost. [P]** A gradient needs the two products `YᵀY` and `YE`, each `m²·RC` multiply-adds. A Gauss–Newton product needs `δYᵀY` and `YD`, the same two sizes. One HVP costs one gradient. Truncated-CG Newton therefore pays 25–60 gradients per outer step and has to earn that back in iteration count. It does not (1.4).

### 1.3 Variable projection [P, then M]

For fixed frames the block step `H_r ← Π_{PSD, rank C}(Q_r (M − M̂_{−r}) Q_rᵀ)` is exact (Eckart–Young inside the PSD cone, `Q_r` an orthonormal basis of `span P_r`). All of it runs in kernel space from `K` and `Z M Zᵀ`: one `N·m²` product per frame, then `R·N²B` per sweep. At a stationary `W*(U)`, `∇_W f = 0`, so `∇φ(U) = ∇_U f(U, W*(U))` for `φ(U) = min_W f`: no derivative through the eigensolver.

Three facts limit it:
- the envelope identity needs `∇_W f = 0` to solver accuracy; that took 20–60 block sweeps per frame in the lab;
- `W*(U)` is only piecewise smooth: it kinks where eigenvalue `C` meets eigenvalue `C+1` of a block target or crosses zero;
- the joint problem in `W` is not convex, so "exact" means block-stationary.

### 1.4 Measured: equal wall-clock, identical random starts [M]

`t01_continuous.py`, 90 s, mean of two seeds (mHa):

| method | U(6,40,15) | S2 | S3 | evaluations in 90 s |
|---|---:|---:|---:|---:|
| Adam, joint, cosine lr | 33.4 | 47.1 | 73.3 | ~6,000 |
| L-BFGS, joint | 17.3 | 26.6 | 47.7 | 6,000–13,000 |
| LM-CG, exact GN-HVP, Jacobi metric | 18.6 | 31.4 | 53.2 | 170–580 outer, 6,600–23,600 HVP |
| VarPro: L-BFGS on U, exact W each call | 81.3 | 100.3 | 115.0 | 104–207 |

`t01b_precond.py`, `S2`, 90 s, seeds 0 / 1:

| method | final | at 25 % of the budget |
|---|---:|---:|
| L-BFGS, rows scaled to √n (Council #2 labs) | 38.90 / 31.91 | 74.8 / 60.4 |
| L-BFGS, unit rows | 27.65 / 24.06 | 45.2 / 31.7 |
| LM-CG, Jacobi metric | 29.21 / 30.37 | 34.7 / 36.7 |
| LM-CG, block-Kronecker metric | 26.91 / 27.53 | 32.5 / 31.0 |
| **L-BFGS, H₀ = block-Kronecker preconditioner** | **21.92 / 22.28** | **24.1 / 24.1** |
| preconditioned L-BFGS 60 %, then LM-CG 40 % | 21.93 / 22.77 | 23.0 / 24.3 |

The preconditioner is `M⁻¹ = blockdiag{ (8‖a_d‖²)⁻¹ ; ¼ (K_rr + ε)⁻¹ ⊗ (Γ_r + ε)⁻¹ }`, applied through one `eigh(B)` and one `eigh(C)` per group, refreshed every 50 iterations. This is the first term of `H_rr` in 1.2 and the same structure as the `pre`/`h0` pair in the wave-12 trainer. It is the decisive ingredient; the wave-12 authors had it.

VarPro at every step loses by a factor 4: it makes 100–200 outer evaluations while L-BFGS makes 6,000–13,000, and its gain per evaluation does not cover that. LM-CG loses by 1.2–1.5×. The exact weight solve remains the right final step, but after a converged joint run it moved `e₂` by less than 0.01 % (25.4276 → 25.4268 mHa).

### 1.5 Converged lab capacities and a correction to Council #2 [M]

`t06_recheck.py`, 120 s of preconditioned L-BFGS plus exact weight solve, seeds 0 / 1:

| shape | distinct | today | my Round 1 (Council #2) | Neon Round 2 |
|---|---:|---:|---:|---:|
| U(6,40,15) | 240 | 10.32 / 10.21 | 30.99 | 18.49 |
| S2(6,40,15) | 120 | 21.84 / 22.54 | 40.65 | 29.56 |
| S3(6,40,15) | 80 | 43.13 / 42.97 | 59.90 | 52.72 |
| U(3,40,30) | 120 | 25.77 / 26.19 | 44.87 | – |
| U(2,40,40) | 80 | 69.4 / 80.9 | 78.20 | – |

Sharing recovers 25 % (two-way) and 45 % (three-way) of the gap to the unshared nominal shape; I reported 30 % and 39 %. The qualitative verdict stands. The initialisation verdict does not: a random start with a correct preconditioner beats Polar-Quartimax with plain L-BFGS by 1.35× and 1.8×. Whether Polar-Quartimax still helps under the preconditioner is open.

These are unregularised numbers. They are not usable capacities (1.7).

### 1.6 How to train tied frames [M]

`t05_homotopy.py`, equal budget T = 120 s, preconditioned L-BFGS, seeds 0 / 1:

| strategy | S2 | S3 |
|---|---:|---:|
| (a) tied from step 0 | 21.86 / 22.43 | 43.25 / 42.86 |
| two tied runs of T/2, keep the better | 22.28 / 21.48 | 43.46 / 43.42 |
| (b) unshared → slot matching → quadratic penalty `μ‖u_a − s u_b‖²` over 5 decades → hard tie → polish | 22.60 / 22.65 | failed (100–145) |
| (c) rank continuation C = 40 → 28 → 20 → 15, exact Eckart–Young cut, re-optimise | 21.59 / 22.97 | 43.93 / 43.99 |

No strategy beats tied-from-zero beyond seed noise (±0.4). In (b) the unshared optimum (11.1 mHa) has mean matched overlap 0.72–0.75 and sits at 51–174 mHa at the hard tie; the polish only returns to the tied-from-zero level. In (c) each rank cut jumps to 50–61 mHa and recovers to the same basin. My C = B stage did not converge (765–2,189 mHa), so (c) started handicapped; `S3` is rank-insensitive (44.2 / 43.8 / 43.9 at C = 28 / 20 / 15).

### 1.7 The unregularised optimum is degenerate; train noise-aware [M]

First-order rounding noise at grid step Δ is `(Δ²/12)·T`, with (Round 1 prefix-code identity)

```
T(U,W) = 4 Σ_d ‖a_d‖² A(u_d) ,     A(u) = Σ_k a_k² = Σ_p u_p² depth_p ,     Σ_d ‖a_d‖² = tr(ΛKΛ).
```

`t07_noiseaware.py`, `S2`, 150 s of preconditioned L-BFGS on `f + κ(Δ₆²/12)T` (Δ₆ = π/32), then the best quantiser:

| κ | e_c | Σ‖a_d‖² | ‖W‖₁ | nearest, 6 bit | nearest + exact W | SHL final, 6 bit | SHL final, 7 bit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 21.82 | 52,779 | 6,980 | 2,348 | 413 | 75.4 | – |
| 0.003 | 22.58 | 11.9 | 172 | 481 | 282 | 65.2 | 37.1 |
| 0.01 | 24.42 | 10.6 | 153 | 423 | 247 | 63.8 | 36.4 |
| 0.03 | 27.74 | 9.5 | 159 | 387 | 230 | – | – |
| 0.1 | 33.30 | 9.0 | 160 | 365 | 223 | – | – |

Without the term the optimiser builds finite-difference combinations of near-parallel vectors with weights 40 times larger. That buys 0.75 mHa of `e₂` and costs a factor 5 in rounding noise and a factor 40 in `‖W‖₁`, i.e. in Λ. The λ_eff objective and the quantisation objective push the same way (small weights) and both oppose capacity. Any capacity law fitted on unregularised runs overstates what a submission can use.

## 2. The 7-bit Givens-tree quantisation barrier

### 2.1 Quantisation is a closest-vector problem [P]

Chart: `θ ∈ R^{N×(n−1)}`, orthogonal with metric `diag(a_k²)`; grid `Δ·Z`, Δ = π/2^{b−1}. Let `H = 2JᵀJ` be the Gauss–Newton Hessian of `f` in `(θ, W)` at the continuous optimum and

```
S = H_θθ − H_θW H_WW⁺ H_Wθ          (reduced Hessian: cost of an angle displacement after the optimal weight response)
```

In the quadratic model `excess f = ½ δᵀ S δ`, with rounding residuals uniform on a cell:

| quantiser | expected excess |
|---|---|
| nearest rounding, weights kept | `(Δ²/24) tr H_θθ` |
| nearest rounding, exact weight re-solve | `(Δ²/24) tr S` |
| sequential locking in order π, everything not yet locked re-optimised (Babai nearest plane = OBQ = GPTQ) | `(Δ²/24) Σ_i d_i(π)`, `d_i = 1/[(S_FF)⁻¹]_ii` with F = {i and all later coordinates} = Cholesky pivots of S in reversed lock order |
| any table (sphere bound) | `≥ n/(n+2) · V_n^{−2/n} · Δ² · det(S/2)^{1/n}` |

Two consequences. `Π_i d_i = det S` for every order, so a good order equalises the pivots. For two coordinates with `S₁₁ ≫ S₂₂` the sums are `S₁₁ + S₂₂ − S₁₂²/S₂₂` (stiff first) and `S₁₁ + S₂₂ − S₁₂²/S₁₁` (soft first): lock the stiff coordinate while the soft ones can still absorb it.

### 2.2 The theory against the true non-linear objective [M]

`t04_lattice.py` builds S exactly for the `S2` basin (2,760 angles, 3,600 weights, `e_c = 24.63`), 6-bit grid. Quantisation components `q = √(e² − e_c²)` in mHa; "measured" is the exact `e₂` of an integer table after an exact weight re-solve (`t03_quant.py`):

| procedure | predicted q | measured q |
|---|---:|---:|
| nearest, weights kept | 535.8 | 553.0 |
| nearest + exact weights | 325.3 | 334.5 |
| sequential, soft first | 282.1 | 307.1 |
| sequential, closest-to-grid first | – | 264.3 |
| sequential, random order | 153.8 | 163.8 |
| sequential, natural order | 141.2 | – |
| sequential, marginal-stiff first | 68.4 | 59.8 |
| sequential, conditional-stiff first (V-BLAST) | 66.9 | – |
| sphere bound | 13.3 | – |

`Σd/tr S` is 0.752 soft-first, 0.224 random, 0.044 stiff-first, 0.042 V-BLAST. The spectrum of S spans nine decades: 31 of 2,760 eigen-directions carry 50 % of the trace, 143 carry 90 %, 424 carry 99 %; the median conditional-to-marginal stiffness ratio of a single angle is 0.046.

This answers the mandate's "why":
- **unweighted ADMM** treats all angles alike, which is a random order in Babai terms: 232.8 mHa;
- **greedy per-row or nearest-first schemes** lock soft or already-near coordinates first and leave the stiff ones with nothing to absorb them: 265–308 mHa. This is the "last 2 % of angles → 208 mHa" failure of my wave-7 progressive quantiser;
- **the annealed `sin²` penalty with a stiffness-dependent temperature** is a soft stiff-first schedule, which is why it is the only prior recipe that works.

### 2.3 Sequential Hessian-compensated Locking (SHL) [M]

Algorithm: recompute the marginal stiffness `|a_k|·2‖a_d‖` of every free angle; snap the stiffest block to the grid; re-optimise all remaining angles and W with the preconditioned L-BFGS; repeat on a geometric schedule (0.3 % of the angles in the first round, K rounds). It is Babai's algorithm with the linear compensation step replaced by a non-linear solve. All pipelines below use the same inner solver and the same number of gradient evaluations; `e₂` in mHa of the integer table after exact weights (in brackets `q`):

| pipeline (`S2`, e_c 24.63) | 6 bit | 7 bit |
|---|---:|---:|
| nearest + exact W | 335.4 (334.5) | 139.8 (137.6) |
| nearest + exact ±1 local search (GLS) | 134.3 (132.0) | 64.6 (59.7) |
| unweighted ADMM | 232.8 (231.5) | – |
| Adam + `sin²` QAT | 71.3 (67.0) | – |
| L-BFGS + `sin²` QAT (wave-12 schedule) | 69.0 (64.4) | 41.2 (33.0) |
| same, twice the stages | 69.1 (64.6) | 40.1 (31.7) |
| **SHL, stiff first** | **64.6 (59.8)** | **38.5 (29.6)** |
| SHL + large-neighbourhood search + GLS | 64.2 (59.2) | 38.5 (29.6) |

On the noise-aware basin (κ = 0.01, e_c 24.42, 7 bit): `sin²` QAT 38.70, SHL 36.68 / 36.36 / 36.06 for K = 40 / 80 / 160. On the private frame (e_c 12.62, 7 bit): QAT 19.42, SHL 18.04. Second `S2` basin, 6 bit: QAT 71.3, SHL 68.0.

Over six basin and bit-depth cases SHL lowers the quantisation component by 4–13 % against the stiffness-annealed penalty and the total by 4–7 %. It lowers the total by 2.6× against a random order, 3.6× against unweighted ADMM and 4.1–4.8× against closest-first and soft-first. The claim "OBQ-style locking beats simultaneous snapping by 2–3×" is true against naive snapping and false against the wave-12 recipe.

End to end, 7 bit, `S2`: Adam (150 s, 30.03 mHa) followed by Adam + `sin²` QAT gives **43.5 mHa**; noise-aware preconditioned L-BFGS (150 s, 24.42) followed by SHL gives **36.1–36.4 mHa**: −17 %.

### 2.4 What does not work [X]

- **One-shot linear OBQ/GPTQ.** Babai on the dense S, evaluated on the true objective: 795 mHa (stiff-first) and 720 mHa (V-BLAST) where the model predicts 60 and 57. The linear compensation moves soft angles by up to 185 and 357 grid steps (rms 9–13); a low-amplitude angle cannot deliver more than `2|a_k|` of displacement however far it turns. Compensation has to be non-linear, which is SHL.
- **Constructive-discrepancy edge walk** (`t09_edgewalk.py`): Brownian motion of the free coordinates inside the soft eigen-subspace of `S_FF`, coordinates frozen when they hit a cell face, stiff subspace corrected by Newton steps. Result 287 mHa (predicted 316), no better than nearest rounding. Soft eigenvectors have almost no weight on stiff coordinates, so the stiff coordinates reach their faces last, which is the soft-first order. Inside one rounding cell the soft coordinates cannot supply the many-step moves that compensation needs.
- **More search after SHL.** Re-opening 10 % of the vectors and re-locking them stiff-first, 250 s of trials: −0.7 %. ±1 local search: 0 to −0.3 %. The SHL endpoint is a stable local optimum.
- **A better starting basin.** κ = 0.003, 0.01, the two LM-CG basins: SHL ends at 63.8–68.0 mHa (6 bit) although their nearest-rounding noise differs by 36 %. Only the degenerate κ = 0 basin is worse (75.4).

The distance between the sphere bound (13 mHa) and what every sound method reaches (59 mHa) is the open problem. Closing it needs a non-local method: lattice reduction of coordinated multi-angle moves or enumeration. I have none that scales to 71,100 angles and I will not promise one.

### 2.5 Scaling of the quantisation component [M, three designs; C beyond]

Noise-aware basins (κ = 0.01), SHL, 7 bit:

| design | distinct N | e_c | e₂ quantised | q | q/e_c | q·N |
|---|---:|---:|---:|---:|---:|---:|
| private U(6,40,15) | 240 | 12.62 | 18.04 | 12.89 | 1.02 | 3,094 |
| two-way tied S2 | 120 | 24.42 | 36.36 | 26.93 | 1.10 | 3,232 |
| three-way tied S3 | 80 | 43.59 | 68.76 | 53.18 | 1.22 | 4,254 |

`q` halves per bit (59.0 → 26.9, 28.6 → 12.9). Fewer distinct rows carry larger weights and offer fewer integers; tying multiplies the damage of each rounded row by the number of groups it serves.

Full-scale reference points at 7 bits: public (9,127,45), N = 1,143, q ≈ 13.4; wave-12 #48, N = 1,651, q = 15.3. In `q·√N` these are 453 and 622: #48 is 1.37× from public quality at equal row count.

**[C]** Two extrapolations to a 948-row tied frame, neither of which can separate row count from multiplicity (the three lab designs change both):
- by row count: public quality scaled from 1,143 to 948 rows gives `q ≈ 14.7` (√N) to `16.2` (1/N); the lab's two-way surcharge in `q·N` is +4.5 %, the three-way one +37 %. Two-way: `q ≈ 15.4–16.9`, so `e_c ≤ 12.6` to `10.5`. Three-way surcharge: `q ≈ 20–22`, above the gate by itself;
- by ratio: tied `q/e_c` is 1.08–1.20 times the private ratio. From the public private ratio 0.94 that is 1.01–1.12 and `e_c ≤ 13.3–14.0`; from the #48 ratio 1.46 it is 1.57–1.75 and `e_c ≤ 9.9–10.7`.

So a 948-row tied frame needs a continuous error of roughly 10–13.5 mHa, and the four-way layout is the one at risk. This rests on three lab designs and two full-scale tables; the direct measurement is gate G2 in section 4.

### 2.6 Tree topology, orbital order, sign gauges [P from Round 1, unchanged]

The tree changes the lattice basis but not the first-order noise beyond 5–8 % (action ≥ entropy). V-BLAST ordering, which uses the full conditional structure, gains 2 % over marginal ordering. The sign gauge (`θ → θ + π`, reflections at a parent) maps grid points to grid points and is free for the compiler; it does not change accuracy. I see no coupling of topology and locking order worth more than the 5–8 % already known.

## 3. The coupled problem: `e₁`, `E_gap`, `λ_eff`, don't-cares

Verifier quantities (`dfthc_math.py`): offsets `o ∈ R^{R×C}`, `h₁'(o) = H₀ − unpack(oᵀY)`, `H₀ = H1_THC − (η/2)S + β₁I`, eigenvalues `λ_j`; `κ₀ = E_upper − ecore + ηβ₁ = −559.1324731` Ha.

```
E_gap = κ₀ + 2 tr(h₁')₋ + ½‖o‖² ,        Λ = Σ_j|λ_j| + ¼ Σ_rc (‖w^{rc}‖₁ + |o_rc + Σ_b w_b^{rc}|)² ,
λ_eff² = E_gap (2Λ − E_gap).
```

### 3.1 An exact identity for λ_eff [P]

Subtracting the two definitions:

```
λ_eff² = E_gap(o) · ( −κ₀ + F ) ,
F = 2 tr(h₁'(o))₊ + ½ Σ_rc [ (‖w^{rc}‖₁ + |o_rc + Σ_b w_b^{rc}|)² − o_rc² ]  ≥ 0 .
```

`F = 0` gives the universal floor `λ_eff ≥ √(g₀·559.1325) = 46.786` at `E_gap = g₀ = 3.914898`. Both parts of F are convex in `o`. When `|o_rc| ≥ |Σ_b w_b^{rc}|`, the copy term equals `2|o_rc| s⁻_rc + 2 (s⁻_rc)²`, where `s⁻_rc` is the ℓ₁ mass of the weights in column `(r,c)` that have the same sign as `o_rc`.

**Corollary (complete positivity). [P]** The copy term vanishes for group r iff every column of `W_r` is single-signed and `|o_rc| ≥ ‖w^{rc}‖₁`, i.e. iff `G_r = W_rW_rᵀ` is completely positive with cp-rank ≤ C. Entrywise non-negativity of `G_r` is necessary. Signed weights are a tax of exactly `2|o|s⁻ + 2(s⁻)²` per copy. Copy rotations `W_r → W_rO_r`, `o_r → O_rᵀo_r` leave `M̂`, `oᵀY`, `‖o‖` and `E_gap` unchanged and move only this term: R independent non-smooth problems on `O(C)`.

Targets: `λ_eff = 46.86` needs `F ≤ 1.766`, `46.92` needs `F ≤ 3.204`. The public table has `F = 1.816`, all of it `2tr(h₁')₊`.

### 3.2 The exact dual saddle for the gap [P]

`tr(A)₋ = max_{0⪯X⪯I} ⟨−A, X⟩`. With `D = 2X`, `d = pack(D)`:

```
g_min(M̂) := min_o E_gap(o) = κ₀ − min_{0 ⪯ D ⪯ 2I} [ ⟨H₀, D⟩ + ½ dᵀ M̂ d ] ,        o* = −Y d* .
```

`E_gap = g₀` is attainable iff `g_min(M̂) ≤ g₀`. `g_min` is a convex-concave saddle value, `∂g_min/∂M̂ = −½ d*d*ᵀ` (Danskin). The KKT condition of `min ½‖M − M̂‖²` subject to `g_min(M̂) ≤ g₀` with multiplier ν ≥ 0 is the stationarity condition of an ordinary fit to the shifted target

```
M + (ν/2) d* d*ᵀ .
```

This is the wave-12 device `M + 0.0021·D̂D̂ᵀ`, now with its two unknowns identified: `d*` is the minimiser of the inner problem for the current `M̂` (accelerated projected gradient on the spectrahedron, 76×76 eigendecompositions) and ν is found by bisection on `g_min(M̂) = g₀`. The price is one residual direction: `e₂² ← e₂² + ((ν/2)‖d*‖²)²`, +0.15 mHa at 15 mHa for the measured 2.1 mHa shift.

### 3.3 The coupled program and its block structure [P]

```
minimise   E_gap(o) · (−κ₀ + F(o, W))
over       integer words Q₂ (N×75), Q₁ (76×75), weights W, offsets o
subject to ‖M − M̂(Q₂,W)‖ ≤ ε₂,   ‖V(Q₁)ᵀ diag(λ(h₁'(o))) V(Q₁) − h₁'(o)‖ ≤ ε₁,   E_gap(o) ≥ g₀ .
```

- The two-body block `(Q₂, W)` sees the rest only through ν (a rank-one target shift) and through the choice of copy basis, which does not move `e₂`.
- `o` enters `h₁'` only through `t_r = W_r o_r`, and `E_gap` through `½ Σ_r t_rᵀ G_r⁺ t_r` at minimal norm. The one-body side depends on gauge-invariant data `(G_r, t_r)` only.
- `e₁` is a second CVP on 5,700 words whose target `h₁'(o)` moves with 416 offsets; the Gauss–Newton step on `o` is `J = Y − (Y P_eᵀ) P_v` (wave-12 `offsets`).

Order of operations that respects this structure: train `(U,W)` with ν and the noise-aware term; quantise `Q₂` by SHL with ν updated every round; rotate copies to minimise F; solve `o` on `E_gap = g₀`; quantise `Q₁` with offset co-adaptation; final exact weights in FP64.

### 3.4 In-the-loop compiler constraints [M]

**Coarse cosets.** In SHL the softest fraction `f` of the words (by continuous stiffness) is locked on a grid `2^k` times coarser, i.e. `k` low bits are fixed before everything stiffer re-optimises. `S2`, κ = 0.01, 7 bit, baseline 36.36 mHa:

| f | k | table bits fixed | e₂ | change |
|---:|---:|---:|---:|---:|
| 0.3 | 1 | 5.0 % | 36.53 | +0.5 % |
| 0.5 | 1 | 8.3 % | 36.89 | +1.5 % |
| 0.5 | 2 | 16.7 % | 39.03 | +7.4 % |
| 0.7 | 2 | 23.3 % | 44.50 | +22.4 % |
| 0.5 | 3 | 25.0 % | 46.02 | +26.6 % |

In the Babai model the price of coarsening word i is `d_i (4^k − 1) Δ²/24` with `d_i` its conditional pivot, not its marginal stiffness. My Council #2 Stage B allocated by marginal stiffness against the naive-rounding budget and applied it afterwards; that was wrong twice. In the loop the same idea survives at a tenth of the size: about 8 % of the bits for 1.5 % of error. A compiler plan that needs 25–40 % flexible bits is not supported.

**Dead cells.** An angle is an exact don't-care iff its incoming amplitude is zero. I trained with the tree-structured group lasso `τ Σ_d Σ_nodes √(mass_node + ε²)` on top of the noise-aware objective, set subtrees of mass < 10⁻³ exactly to zero, froze the support and re-optimised (`t08_deadcells.py`, `S2`, baseline 24.3 mHa, support 24 of 24 orbitals):

| τ | e_c with penalty | dead angles | split angles exactly on grid | mean support | e_c after cut and re-optimisation |
|---:|---:|---:|---:|---:|---:|
| 10⁻⁷ | 25.2 | 42 % | 29 % | 7.7 | 92.2 |
| 10⁻⁶ | 24.0 | 43 % | 28 % | 7.5 | 95.2 |
| 10⁻⁵ | 31.3 | 53 % | 28 % | 5.4 | 133.6 |
| 10⁻⁴ | 52.9 | 69 % | 24 % | 2.5 | 248.8 |

Trained frames are dense, and making 42 % of the angles dead costs a factor 3.8 in continuous error. I tested one threshold and no intermediate sparsity below 42 %, so the cheap end of this curve is unmeasured; the expensive end is closed.

## 4. Proposed algorithm for one RTX 5050 (8 GB)

Sizes for (26,127,16) with 948 distinct rows: 71,100 angles + 52,832 weights; `m = 2,926`, `R·C = 416`.

| item | cost | on the RTX 5050 |
|---|---|---|
| `f, ∇f` | two products of `m²·RC` = 3.56·10⁹ multiply-adds each | 7.2 ms in FP32 (measured: wave-12 log, 99 × 209 steps in 148.7 s at N = 1,651) |
| GN-HVP | same two products | same; not used |
| preconditioner refresh | 26 × (`eigh(127)` + `eigh(16)`) | negligible, every 50 steps |
| exact weight solve | `Z M Zᵀ` once (8.1·10⁹), then 3.0·10⁹ per sweep | FP64, seconds |
| memory | M and residual 65 MiB each, P 74 MiB, Z 21 MiB, 15 L-BFGS pairs 30 MiB (FP64) | < 0.6 GB |

VRAM is not a constraint; FP64 throughput is (about 23× slower than FP32 on this card). Train in FP32, evaluate and solve weights in FP64.

1. **Continuous, tied from step 0.** Minimise `¼‖M + (ν/2)d*d*ᵀ − M̂‖² + κ(Δ²/12)T + price·Λ₂` with L-BFGS(15), H₀ = block-Kronecker preconditioner. 20,000 steps ≈ 2.5 min. Three seeds, then exact weights.
2. **Quantise by SHL.** K = 160 rounds, geometric schedule from the 200 stiffest words, 200 preconditioned steps per round on all free angles and W, ν updated per round. 32,000 steps ≈ 4 min. Final exact weights in FP64.
3. **Normalise.** Copy rotations minimising `Σ(2|o|s⁻ + 2s⁻²)`, offsets on `E_gap = g₀`, one-body words with offset co-adaptation.
4. **Don't-cares** only inside step 2 and only up to the measured price list.

Gates, in this order, each a few GPU minutes:
- G1: preconditioned run reaches the wave-12 continuous number for (9,127,45) or (13,127,33) within 3 % (optimiser parity at full scale).
- G2: hard-grid `e₂` of the tied 948-row candidate after SHL. Stop the shape if `q > √(19.9² − e_c²)`.
- G3: SHL against the wave-12 `Integrated` schedule on the same basin. Keep whichever is lower; I expect 5–10 % from the lab and would not be surprised by zero.

## 5. Attack surfaces

To Neon:
1. Polar-Quartimax gained 1.38–1.68× over L-BFGS runs that were mis-scaled. A random start with the block preconditioner reaches 21.8 / 10.2 mHa where your initialiser reached 29.6 / 18.5. Show the initialiser under the preconditioned optimiser at equal time, or withdraw the factor.
2. "The cared bits carry 91 % of T, so in-the-loop don't-cares cost 4.9 %." The measured in-the-loop price is +7 % at 17 % of the bits and +27 % at 25 %. Which of your loader prices survive at 8 % flexible bits?
3. Group-label alignment on the sparse sharing graph: no measurement yet. In the lab the damage of tying grows with multiplicity; does alignment reduce `q`, or only `e_c`?

To Astra:
1. #48 sits at `q·√N = 622` against 453 for the public table. Is that the ordering, the FP32 inner solves (209 steps per stage for 124k coordinates) or the basin? A Babai pivot estimate on #48 would tell.
2. The `e_out²` term does not see weight size. On the lab the unregularised optimum is degenerate (weights ×40). Run the `e_out` arm against the noise-aware arm at equal `e₂`.
3. 26 × 127 × 16 ties each row into up to four groups. Lab `q/e_c` goes 1.02 → 1.10 → 1.22 from private to three-way. Measure the hard grid on the shear layout before any compiler work.

To both: the sphere bound leaves a factor 4 below every local quantiser. If you have a non-local method, show a table. If you claim a quantisation component of 8–10 mHa on 948 rows, show the hard-grid `e₂`.

On myself:
- Everything is n = 24. `S2`/`S3` are symmetric covering designs, not XOR cosets with partial multiplicities.
- My `sin²` baseline is a re-implementation of the wave-12 schedule without its localisation and price terms and with GLS instead of its beam.
- The SHL advantage is 5–10 % on four lab cases. It may vanish at full scale.
- The `1/N` law rests on three designs whose `e_c` also differs.
- The GN model ignores the residual-curvature term; predictions were 5–15 % off.
- No full-scale run. The timing is read from a wave-12 log, not measured by me.

## 6. Reproduce

```
cd D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_fable
python -B t00_selftest.py                         # derivative checks, chart metric, weight solve     1 min
python -B t01_continuous.py 90 0,1 S2             # optimisers at equal wall-clock                   15 min
python -B t01b_precond.py S2 90 0,1               # preconditioner and scaling                       18 min
python -B t05_homotopy.py S2 120 0,1              # tied-from-0 / penalty / rank continuation        16 min
python -B t06_recheck.py 120 0,1                  # converged capacities                             20 min
python -B t02_basin.py S2 420 0                   # LM-CG basin S2_s0                                 9 min
python -B t07_noiseaware.py S2 6 150 0 0,0.003,0.01,0.03,0.1
python -B t04_lattice.py S2_s0 6                  # reduced Hessian, Babai pivots, sphere bound       3 min, 260 MB
python -B t03_quant.py S2_s0 6 80 8 adam_sin,qat_sin,qat_sin2x,admm pl A
python -B t03_quant.py S2_s0 6 80 8 shl_stiff,lns,shl_soft,shl_near,shl_random pl B 250
python -B t03_quant.py S2_k0.01 7 80 8 shl_stiff pl      # and U_k0.01, S3_k0.01; COARSE=0.5:2 for cosets
python -B t09_edgewalk.py S2_s0 6 0.5 0.12 0      # negative result
python -B t10_adam_basin.py S2 150 0              # then: t03_quant.py S2_adam 7 80 8 adam_sin pl
python -B t08_deadcells.py S2 150 0 0,1e-7,1e-6,1e-5,1e-4
```

Timings are from a machine shared with other jobs; equal-wall-clock comparisons ran side by side and carry that noise.
