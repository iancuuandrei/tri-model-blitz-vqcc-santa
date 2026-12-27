# FeMoCo76o113e DF-THC-SOS: capacity laws, quantisation geometry and the real frontier

Fable 5.2 research sub-agent, 2026-12-26. Workspace `sota_strike/research_fable52_chem_math/`.
CPU only, at most 2 BLAS threads, every script under 500 MB. No Kaggle upload. Nothing outside this folder was written.

Every number below was produced by a script in this folder on the `M_pack` that `01_build_mpack.py` rebuilds from the SHA-checked official FCIDUMP and fixed shift. Each claim carries one of four labels:
**[proved]** (derivation in the text), **[measured]** (re-computed here), **[conjecture]**, **[refuted]**.

---

## 0. Verdict

1. **The B = 63..105 stall is a capacity law, not a trainer failure.** Across 12 independently re-measured raw-FCIDUMP shapes (R = 9..15, B = 63..127, C = 28..45) the continuous two-body error obeys
   `e2 ≈ κ / (R·B²)`, with fitted exponent 0.94, κ = 2.17·10⁶ mHa for the cold 12k-step screens, RMS scatter 2.2 %, worst case 7.6 %. Best-effort basins sit at κ ≈ 1.9–2.1·10⁶. **[measured]**
2. **Eckart–Young (R·C ≥ 290) is the wrong yardstick.** It bounds the direct flattening rank and cannot see B. The binding object is the span `Σ_ρ Sym²(V_ρ)` of R·B² rank-one pair terms. **[proved]** With the frames frozen, lifting C all the way to B improves the error by only 6–19 %, and the stored weights are within 0.1–1.7 % of the exact optimum. **[measured]**
3. **The 10-bit cliff is closed for unshared frames.** With R·B ≤ 948 the law gives `e2 ≥ 2290/B` mHa: 36 at B = 63, 22 at B = 105. A 10-bit shape that reaches 14.7 mHa needs B ≥ 156 and then costs T_heur ≥ 7,479 and Q = 423, which is worse than (9,127,45). **[measured law + exact costs]**
4. **brot = 6 is blocked at every cost-competitive shape.** Lattice nesting gives `e*(6) ≥ e*(7)`; the measured nearest-rounding-plus-exact-weights curve grows ×1.66–1.87 per removed bit; the best known 7-bit quantisation parts (13.5 mHa at B = 127, about 12 at B = 200) would become 22–27 mHa, above the 20 mHa gate on their own. No impossibility proof exists; the criterion is `e_c² + 4·e_q7² ≤ 400`. **[measured + scaling argument]**
5. **No unshared shape reaches 195M even with loaders at the generic counting bound** (best 209M at (34,62,12), J = 7). With public-class loaders the frontier is flat at 238–250M around (9,120..127,45). **[exact cost model + laws]**
6. **Where the remaining slack is.** Per-column bit allocation saves 3–5 % of table bits at equal first-order distortion; per-word allocation saves 37 % for +10 % distortion. The slack is per word and can only be harvested as don't-cares. **[measured]**
7. **New lever: shared frames through a GF(2)-linear address quotient.** One XOR mask turns nominal (13,127,32) into exactly 1,024 distinct rows with 170,876 distinct pair terms, and nominal (10,127,41) into 1,024 rows with 143,912 terms (the public shape has 145,161 terms on 1,219 rows). The CNOT network is free. **[proved combinatorics]** Sharing is not free in capacity: in a converged 24-orbital sub-space test it recovered 30–39 % of the gap to the unshared model of the same nominal shape. **[measured, reduced model]** Real-scale capacity is untested; a post-hoc tie of the public basin did not converge on CPU.
8. **Honest target.** The verified laws support a staged path to about 195–225M. They do not support a 175M architecture. Section 8 states exactly what would have to be true for 175M.

---

## 1. Objects and independent verification

`N = 76`, `D = N(N+1)/2 = 2926`. `pack: Sym(N) → R^D` scales off-diagonals by √2, so `⟨pack X, pack Y⟩ = tr(XY)`.
`M_pack[i,j] = c_i c_j [(pq|rs) + (S_pq δ_rs + δ_pq S_rs)/2]` with the verifier's float32 integral rounding and fixed shift.
For a unit vector `u`, `p(u) = pack(u uᵀ)` and `⟨p(u), p(v)⟩ = (u·v)²`.
The verifier's model is `M̂ = Σ_ρ P_ρᵀ G_ρ P_ρ`, `G_ρ = w_ρ w_ρᵀ` (B×B, PSD, rank ≤ C), and `error_2 = ‖M_pack − M̂‖_F`.

| Check | Result |
|---|---|
| `‖M_pack‖_F` | 12.184184978001 Ha |
| max abs difference to a sibling's independently cached matrix | 1.4·10⁻¹⁷ |
| eigenvalues | 2,925 positive, one negative (−2.976·10⁻⁴ Ha) |
| PSD Eckart–Young floor, rank 290 / 307 / 330 / 405 / 420 | 19.858 / 14.744 / 9.974 / 3.895 / 3.262 mHa |
| floor at full positive rank (the negative eigenvalue) | 0.2977 mHa |
| re-measured `e2` of 13 wave-12 screening checkpoints | equal to their stored value to all printed digits |

The fast parser in `fx_common.py` reproduces `reference.load_reference` exactly: the official eightfold canonicalisation never changes the unordered pair `{pair(a,b), pair(c,d)}`, so a vectorised assignment is identical. It builds `M_pack` in 8 s instead of 12 min.

---

## 2. Structure theorems

**T1. Flattening ranks. [proved]** The direct flattening of `M̂` has rank ≤ R·min(B,C). The exchange flattening `K̂[(p,r),(q,s)] = M̂[p,q,r,s] = Σ_ρ Σ_{b,b'} G^ρ_{bb'} vec(u_b u_{b'}ᵀ) vec(u_b u_{b'}ᵀ)ᵀ` has rank ≤ R·B², which exceeds the ambient dimension 5,776 for every shape of interest, so it gives nothing. Eckart–Young on the direct flattening is therefore the only flattening obstruction, and it depends on R·C alone. This is the whole content of the "paradox": the rank bound cannot see B.

**T2. Span and exact frame capacity. [proved]** For frames `U`, let `V_ρ = span{p(u_b^ρ)}`. Every admissible model lies in the linear space `𝒮(U) = Σ_ρ Sym²(V_ρ)`. With `Q_ρ` an orthonormal basis of `V_ρ`, `A_ρ = Q_ρ M Q_ρᵀ`, `T_ρσ = Q_ρ Q_σᵀ`:

- free core: `Σ_σ T_ρσ H_σ T_σρ = A_ρ` (linear least squares, solved by block CG);
- PSD core of any rank: block coordinate descent with the exact block step `H_ρ ← Π_PSD(A_ρ − Σ_{σ≠ρ} T_ρσ H_σ T_σρ)`;
- rank-C core: the same with Eckart–Young truncation inside the cone;
- ordinary THC on the union: `e² = ‖M‖² − ‖Q_all M Q_allᵀ‖²`.

They nest: `EY(R·B) ≤ e_fullcore(U) ≤ e_free(U) ≤ e_psd(U) ≤ e_C(U) ≤ e2(U,w)`. All four are exact in the weights and cost seconds through the kernel identity `P_ρ P_σᵀ = (U_ρ U_σᵀ)^{∘2}` (`fx_frame.py`).

**T3. Segre–Veronese secant count. [proved count, numerically checked non-defective at reduced sizes]** The C matrices of one group form a point of the B-th secant variety of `P^{C−1} × ν₂(P^{75})`. Its affine dimension is `B(75 + C)`; the ambient dimension is `2926·C`. Terracini rank checks at ten reduced sizes show no defect (`11_terracini.py`).

| B, C | secant dimension | ambient | fraction | generic joint rank ⌈2926C/(75+C)⌉ |
|---|---:|---:|---:|---:|
| 63, 28 | 6,489 | 81,928 | 7.9 % | 796 |
| 105, 45 | 12,600 | 131,670 | 9.6 % | 1,098 |
| 127, 45 | 15,240 | 131,670 | 11.6 % | 1,098 |
| 127, 32 | 13,589 | 93,632 | 14.5 % | 876 |

Every group lives in a secant variety of codimension above 84 %. Exact representation is out of reach by a factor 7–13 in B, so capacity is an approximation-theoretic quantity.

**T4. Apolarity form. [proved]** Let `L_ρ = span{X^{ρc}}` and `Z_ρ = {[u_b]} ⊂ P^{75}`. Since `⟨ℓ_b², Q⟩ = Q(u_b)`, we have `L_ρ ⊂ ⟨ℓ_b²⟩ ⟺ I(Z_ρ)₂ ⊂ L_ρ^⊥`. A frame exists for a C-plane `L` exactly when the (2926 − C)-dimensional system `L^⊥` of quadrics contains a (2926 − B)-dimensional subsystem with B common zeros. More than 76 generic quadrics in `P^{75}` have no common zero; here 2,799 quadrics must share 127 points.

**T5. Hilbert-function reading. [proved]** `𝒮(U)` is spanned by `p_b ⊗ p_{b'} + p_{b'} ⊗ p_b` over the configuration `W = ∪_ρ Z_ρ × Z_ρ ⊂ P^{75} × P^{75}`. For disjoint frames in general position `dim 𝒮 = R·B(B+1)/2`. Measured: every trained frame has `dim V_ρ = B` and union rank `R·B`. DF-THC is interpolation of the biquadratic Coulomb kernel `T(x,y) = (xx|yy)` on `W`; R·B² is the number of interpolation pairs.

---

## 3. The capacity law

`13_law_fit.py` re-evaluates every wave-12 screening checkpoint; `03_checkpoint_diagnostics.py` adds the exact decomposition of T2.

| R | B | C | A | e2 stored | e_C exact weights | e_psd (C→B) | e_fullcore | e2·R·B² (10⁶) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | 63 | 28 | 1021 | 35.305 | 35.259 | 33.218 | 17.678 | 2.102 |
| 15 | 63 | 30 | 1021 | 33.781 | 33.734 | 32.099 | 17.501 | 2.011 |
| 14 | 67 | 30 | 1014 | 33.535 | 33.487 | 31.327 | 16.798 | 2.108 |
| 13 | 72 | 32 | 1012 | 32.024 | 31.973 | 30.037 | 17.015 | 2.158 |
| 12 | 79 | 35 | 1024 | 28.863 | 28.806 | 27.029 | 15.340 | 2.162 |
| 10 | 94 | 42 | 1016 | 24.177 | 24.107 | 22.506 | 13.304 | 2.136 |
| 9 | 105 | 45 | 1021 | 22.254 | 22.175 | 20.424 | 12.388 | 2.208 |
| 9 | 127 | 45 | 1219 | 15.211 | 15.092 | 13.247 | 7.593 | 2.208 |
| 10 | 127 | 41 | 1346 | 13.790 | – | – | – | 2.224 |
| 11 | 127 | 37 | 1473 | 13.162 | – | – | – | 2.335 |
| 12 | 127 | 36 | 1600 | 11.430 | 11.268 | 9.577 | 4.531 | 2.212 |
| 13 | 127 | 33 | 1727 | 10.480 | 10.304 | 8.506 | 3.661 | 2.197 |
| 9 | 127 | 40 | 1219 | 17.786 | 17.682 | 14.692 | 8.517 | 2.582 (rank-starved, R·C = 360) |

All errors in mHa. The 10-bit rows also have the free-core value (32.911, 31.856, 31.035, 29.769, 26.799, 22.348, 20.224), within 1 % of `e_psd`.

**Fit over the 12 shapes with R·C ≥ 400 (R·B² from 59,535 to 209,677). [measured]**

| regressor | exponent | log-RMS residual | worst residual |
|---|---:|---:|---:|
| R·B² | 0.941 | 2.2 % | 4.3 % |
| R·B·(75 + C) (all parameters) | 2.00 | 5.7 % | 9.3 % |
| R·[75B + BC − C(C−1)/2] (gauge-free count) | 1.91 | 7.3 % | 12.2 % |
| R·[BC − C(C−1)/2] (core only) | 1.38 | 7.5 % | 14.1 % |
| R·B (vectors) | 2.00 | 15.6 % | 24.9 % |

R·B² is the only single descriptor that collapses the data. With the exponent fixed at 1, κ = 2.170·10⁶ mHa.

**What the decomposition shows. [measured]**

- Weights are not the problem: exact rank-C re-solves gain 0.1–1.7 %.
- C is not the problem above the knee: with the frames frozen, C → B gains 6 % at B = 63 and 13–19 % at B = 127.
- The knee is sharp and sits at R·C ≈ 405–430 for every shape. Dropping 4 copies multiplies the error by 1.3–2.2; adding 8 gains 5–10 %.

| frames | C−8 | C−4 | C | C+8 |
|---|---:|---:|---:|---:|
| (15,63,28) | 111.97 | 56.23 | 35.26 | 33.69 |
| (9,105,45) | 42.82 | 29.72 | 22.17 | 21.14 |
| (9,127,45) | 36.57 | 23.02 | 15.09 | 14.07 |
| (12,127,36) | 40.03 | 22.22 | 11.27 | 10.34 |
| (13,127,33) | 45.20 | 22.42 | 10.30 | 9.27 |

- The block structure costs a factor 1.6–2.3: ordinary THC on the same vectors (all pairs coupled) gives 17.7 instead of 33.2 at (15,63,28) and 3.7 instead of 8.5 at (13,127,33).
- The stalled basin is a local optimum for an unrelated optimiser: 2,400 L-BFGS iterations with two exact weight solves moved (15,63,28) from 35.305 to 35.160 mHa (`04_polish.py`).

**Best-effort basins.** The public table relaxed to its continuous basin is 14.718 mHa (κ = 2.14·10⁶); a sibling's cold (9,127,48) basin is 13.13 mHa (κ = 1.91·10⁶ with three extra copies). I use κ_screen = 2.15·10⁶ and κ_best = 1.90·10⁶.

**Why 1/(R·B²)? [conjecture]** R·B² counts the partially symmetric rank-one terms `u_b⊗u_b⊗u_{b'}⊗u_{b'}` available to the model, i.e. the bidegree-(2,2) Hilbert function of `W`. An n-term law with exponent 1 is what the data show; I have no derivation of the exponent.

---

## 4. Answers to question 1

**Why did B = 63..105 stall at 22–35 mHa?** At a fixed address budget `R·B ≤ 948` the law reads `e2 ≈ κ/(948·B) = 2290/B` mHa. Predicted and measured: B = 63 → 36.3 (35.3), 79 → 29.0 (28.9), 94 → 24.4 (24.2), 105 → 21.8 (22.3). Capacity per address is proportional to B; splitting a fixed number of vectors into more, smaller groups destroys it linearly.

**Which shapes have < 12 mHa continuous?** `R·B² ≥ 181k` (screen) or `158k` (best effort). At B = 127 that is R ≥ 12 (measured 11.43 and 10.48 at R = 12, 13). No shape with at most 1,024 unshared rows qualifies except B ≥ 167–191 with R ≤ 5.

**Which shapes can pass at 7 bits (< 19.5 mHa quantised)?** With the best measured quantisation part (13.5 mHa) the continuous error must stay below 14.1 mHa: `R·B² ≥ 135–152k`. The public shape (145k) sits exactly on this edge, which is why it is razor-sharp.

| 10-bit candidate | R·B² | law e_c (screen / best) | T_heur | Q (J=5) | loader budget for 195M |
|---|---:|---:|---:|---:|---:|
| (15,63,28) | 59,535 | 36.1 / 31.9 | 4,719 | 386 | 3,026 |
| (9,105,45) | 99,225 | 21.7 / 19.1 | 5,973 | 405 | 2,147 |
| (7,135,58) | 127,575 | 16.9 / 14.9 | 6,877 | 422 | 1,488 |
| (6,158,70) | 149,784 | 14.4 / 12.7 | 7,479 | 423 | 1,175 |
| (5,189,84) | 178,605 | 12.0 / 10.6 | 8,381 | 423 | 724 |
| (4,237,105) | 224,676 | 9.6 / 8.5 | 9,709 | 422 | 72 |

The cheap 10-bit shapes have no capacity; the ones with capacity have no budget. **(15,63,28) at "179M" and (9,105,45)/(9,95,45) at "201–215M" are refuted.** (7,135,58) remains plausible at brot = 8 only.

**Shapes proposed elsewhere (council round 1), priced by the law.** Shapes with R·C ≈ 360 are below the rank knee; (9,127,40) measures 17 % above the law and that factor is applied in the last column. A 7-bit pass needs about 14 mHa.

| proposal | shape, brot | R·B² | R·C | law (screen / best) | with rank factor |
|---|---|---:|---:|---:|---:|
| Neon BP-A | (8,127,46), 7 | 129,032 | 368 | 16.8 / 14.7 | 19.7 / 17.2 |
| Neon BP-B | (7,111,52), 7 | 86,247 | 364 | 25.2 / 22.0 | 29.4 / 25.8 |
| Neon BP-B2 | (9,95,40), 7 | 81,225 | 360 | 26.7 / 23.4 | 31.3 / 27.4 |
| Neon BP-C | (8,111,45), 6 | 98,568 | 360 | 22.0 / 19.3 | 25.8 / 22.6 |
| Neon BP-D | (12,79,30), 7 | 74,892 | 360 | 29.0 / 25.4 | 33.9 / 29.7 |
| Astra | (36,31,12), 6 | 34,596 | 432 | 62.7 / 54.9 | – |

B = 31 is outside the fitted range, so the last row is an extrapolation.

---

## 5. Quantisation geometry and brot = 6

**Q1. The Givens tree is an orthogonal chart. [proved, checked to 3·10⁻¹⁰]** Write `u = G_{75}…G_1 e_0`. Edge k finds amplitude `a_k` on its parent and zero on its fresh child. Then `∂u/∂θ_k = R_{>k}[a_k(−sin θ_k e_parent + cos θ_k e_child)]`, of norm `|a_k|`. For k < l the inner product reduces to `a_l s_p(−cos θ_l sin θ_l + sin θ_l cos θ_l) = 0`, because the image of the earlier tangent has no component on the fresh child of edge l. So `ds² = Σ_k a_k² dθ_k²`. These are the polyspherical coordinates of S⁷⁵ indexed by rooted trees.

**Q2. Tree action and Kraft. [proved, checked to 6·10⁻¹⁵]** `A(u) = Σ_k a_k² = Σ_p u_p² d_p`, with `d_p` the number of rotations that the mass ending on orbital p passes through. Each rotation is a binary split, so `Σ_p 2^{−d_p} ≤ 1` and `Σ_p m_p d_p ≥ H₂(m)` for any mass profile. One tree serves all rows, so the relevant profile is the stiffness-weighted average.

| basin | mean action | stiffness-weighted action | entropy bound | log₂ 76 |
|---|---:|---:|---:|---:|
| public (9,127,45), relaxed | 6.316 | 6.258 | 5.956 | 6.248 |
| cold (13,127,33) | 6.435 | 6.429 | 5.932 | 6.248 |

No tree can lower the first-order noise by more than 5–8 %. Tree search is exhausted.

**Q3. Two-body response. [proved]** With `Z_b = Σ_c w_{bc} X^{ρc}` and `δu ⟂ u_b`: `‖δM‖² = 4‖Z_b‖_F² ‖δu‖² + 8(δu·Z_b u_b)²`. Independent nearest rounding without refit gives `E‖δM‖² = (Δ²/12)·T`, `Δ = π/2^{brot−1}`, `T = Σ_b [4‖Z_b‖² A_b + 8‖J_bᵀ Z_b u_b‖²]`. The rank-one part is 0.05 % of T. My T for the public basin is 567.02, identical to a sibling's independent value.

**Q4. Check on a generic cold basin, (13,127,33), 123,825 words. [measured]**

| brot | rms ‖δu‖ measured / predicted | e2 nearest rounding measured / predicted | after exact weight refit |
|---:|---:|---:|---:|
| 9 | 0.0089 / 0.0090 | 80.0 / 83.9 | 54.7 |
| 8 | 0.0176 / 0.0180 | 168.1 / 166.7 | 102.4 |
| 7 | 0.0342 / 0.0359 | 299.4 / 333.0 | 170.0 |
| 6 | 0.0681 / 0.0719 | 596.8 / 665.7 | 318.1 |
| 5 | 0.1303 / 0.1438 | 1238.3 / 1331.3 | 550.7 |

The first-order formula is right to 1–11 %. The public relaxed basin is not generic (it remembers its 7-bit lattice: 100.7 measured against 337.7 predicted at 7 bits), and agrees again at 5–6 bits.

**Q5. Stiffness is extremely concentrated. [measured]** In the public basin 739 words (0.9 %) carry 50 % of T, 4,920 carry 90 %, 15,517 carry 99 %; the median word is 5·10⁴ times softer than the stiffest. In the cold basin the counts are 622, 8,082 and 31,116.

**Verdict on brot = 6.**

- Nesting: every 6-bit table is a 7-bit table with even words, so `e*(6) ≥ e*(7)` on the same shape. **[proved]**
- Scaling: nearest rounding plus exact weights grows ×1.66, ×1.87, ×1.73 per removed bit (table above); the quadratic lattice model is homogeneous of degree 2 in Δ. **[measured]**
- Best coordinated 7-bit results: quantisation part 13.5 mHa (public, 14.72 → 20.00), 15.3 mHa (wave-12 beam, 10.48 → 18.55), about 12 mHa at B = 200 (sibling's 13.2 mHa total, with the continuous part estimated from the law). They beat nearest rounding plus refit by a factor 11, by moving far along soft directions; the same factor at 6 bits gives 25–29 mHa.
- Criterion: brot = 6 passes on a shape only if that shape reaches `e_c² + 4·e_q7² ≤ 400`, that is a 7-bit table near 10–11 mHa total. The closest known is 13.2 mHa at (9,200,52), whose zero-loader score at brot 6 is already 163M and whose 1,876 addresses put it far above.
- Gain if it worked at the public shape: about −10 % (300 Givens Toffolis, 75 fewer bit columns, 5 qubits). It does not pay for a larger shape.

No rigorous lower bound on the best 6-bit table exists; the statement is "blocked at every cost-competitive shape by a factor 1.2–1.4 in quantisation amplitude".

---

## 6. Entropy ledger of the angle table

`14_rate_distortion.py`, first-order independent-rounding model, word registers capped at brot = 7. Bits per word needed when the total first-order distortion may grow by ε:

| ε (amplitude factor) | public basin, per word | public, per column | cold (13,127,33), per word | cold, per column |
|---|---:|---:|---:|---:|
| 2 % (1.01) | 5.22 | 6.95 | 5.52 | 6.96 |
| 10 % (1.05) | 4.44 | 6.80 | 4.82 | 6.87 |
| 25 % (1.12) | 3.95 | 6.64 | 4.35 | 6.71 |
| 50 % (1.22) | 3.56 | 6.45 | 3.96 | 6.49 |
| 100 % (1.41) | 3.15 | 6.17 | 3.56 | 6.23 |

**Per-column water-filling is nearly worthless at equal distortion** (3 % of the bits for ε = 10 %). **Per-word allocation removes 31–37 % of the table for the same ε.** The amplitude gradient across tree edges is real, but the stiffness varies far more inside a column than between columns. The only way to bank this is don't-care synthesis: the compiler chooses the low bits of soft words, and the trainer accepts them.

---

## 7. Shared frames through an address quotient

**Legality. [proved from the verifier]** Nothing requires the R·B two-body rows to be distinct. T_heur and Q use the nominal (R,B,C). The register contract only asks each circuit to act as `|a⟩|z⟩ → |a⟩|z ⊕ f_k(a)⟩` and to restore workspace and phases.

**P1. Free quotient. [proved]** If the word table is constant on the cosets `a ⊕ K` of a subgroup `K ≤ GF(2)^{ab}` (restricted to valid addresses), and `L` is a linear surjection with kernel K, then `T(a) = D(L a)`. An in-place CNOT network computes L on the selection register, the loader acts on `ab − dim K` bits, and the network is undone. Cost: zero Toffolis.

**P2. Rank bound. [proved]** `rank M̂ ≤ n_distinct`, so `e2 ≥ EY(n)`: n ≥ 330 for 10 mHa.

**P3. A covering design is not a THC core. [proved]** `M̂ = Pᵀ Z P` with `Z = Σ_ρ E_ρᵀ G_ρ E_ρ`, a sum of PSD blocks on principal sub-matrices. A dense rank-one `z zᵀ` is not such a sum (any PSD summand of a rank-one matrix is a multiple of it). Capacity under sharing therefore has to be measured.

**P4. Design bounds. [proved]** Distinct pair terms ≤ min(C(n,2), R·C(B,2)); a row lying in r groups meets at most r(B−1) others.

**Exact combinatorics on the real layout `a = 76 + ρ·B + b`** (`08_xor_designs.py`; one-body rows must not acquire a valid partner, otherwise the slot is counted as wasted). Exhaustive over all 2,047 single masks:

| nominal shape | mask | distinct two-body rows | rows incl. one-body | distinct pair terms (2·pairs + n) | unshared terms |
|---|---:|---:|---:|---:|---:|
| (9,127,45) public | – | 1,143 | 1,219 | 145,161 | 145,161 |
| (10,127,41) | 1600 | 948 | **1,024** | 143,912 | 161,290 |
| (11,127,37) | 1856 | 948 | **1,024** | 152,696 | 177,419 |
| (12,127,34) | 1856 | 948 | **1,024** | 161,840 | 193,548 |
| (13,127,32) | 1856 | 948 | **1,024** | 170,876 | 209,677 |

Random search over two- and three-dimensional kernels (220 samples each): (26,127,16) with masks {2662, 3776} gives 1,024 rows and 239,946 terms; (20,127,21) with three masks gives 512 rows and 120,240 terms; (26,127,16) with three masks gives 512 rows and 126,754 terms. In these multi-mask designs 152 to 456 slots fall on cosets of one-body rows; they must carry those eigenvectors and are counted as wasted. Nominal costs stay at T_heur 6,465–6,552 and Q 405–406.

A clean bit split (B a power of two, no offset) would make the design degenerate: every group's row set is a coset of one subspace, so two groups share everything or nothing. The designs above work because 127 and the offset 76 are not aligned.

**Capacity under sharing. [measured, reduced model]** `12_reduced_femoco.py`: the 24-orbital sub-active-space of the real tensor (300 pairs), three restarts of 8,000 L-BFGS iterations each.

| model | nominal | distinct vectors | distinct terms | e2 (mHa) |
|---|---|---:|---:|---:|
| unshared | (6,40,15) | 240 | 9,600 | 30.99 |
| every vector in 2 groups | (6,40,15) | 120 | 8,640 | 40.65 |
| every vector in 3 groups | (6,40,15) | 80 | 6,080 | 59.90 |
| unshared, same distinct count | (3,40,30) | 120 | 4,800 | 44.87 |
| unshared, same distinct count | (2,40,40) | 80 | 3,200 | 78.20 |

Sharing recovers 30 % (two groups) and 39 % (three groups) of the gap between the unshared model with the same rows and the unshared model with the same nominal shape. **The hypothesis "capacity depends only on distinct pair terms" is refuted**: it predicted 34.4 and 48.9. The gain per distinct row is 9 % and 23 %. The reduced model is more saturated than the real one (its unshared law is weaker than 1/R), so the transfer is uncertain in both directions.

**Real scale. [measured, inconclusive]** In the public basin the median vector has a twin in another group at |cos| = 0.90; 562 have one above 0.9 and 32 above 0.99. Tying the m most parallel cross-group pairs after training is destructive: m = 100 gives 319.7 mHa raw, 98.7 with exact weights, 32.3 after 200 tied iterations; m = 250 gives 53.0 after 200 iterations and 34.5 after a further 528 evaluations, still falling when the machine ran out of memory. Shared frames have to be trained tied from the start.

**What it buys if the 30 % recovery transfers.** 948 unshared rows at B = 127 are worth 15.8–18.0 mHa; nominal (13,127,32) with one mask would land near 13.8–15.7 mHa on exactly 1,024 rows, with T_heur 6,517 and Q 405. The native 10-bit shape of equal capacity, (7,135,58), costs T_heur 6,877 and Q 422.

---

## 8. Frontier under the exact cost model

`10_frontier.py`: official `SpinFreeData_V1`, capacity law, R·C ≥ 400, `e_q7 = 13.5` mHa in quadrature, λ_eff = 46.9.

| ranking | best unshared shape | T_heur | Q | score |
|---|---|---:|---:|---:|
| public-class loader (2.64 CCX per address per pass), κ_best | (9,120,45), J = 5 | 6,408 | 405 | 237.6M |
| same, κ_screen | (10,121,40), J = 5 | 6,364 | 405 | 249.8M |
| generic counting bound `t² + (2n + m)t = mA` per loader | (34,62,12), J = 7 | 4,660 | 402 | 209.3M |
| zero loader (heuristics only) | (81,40,5), J = 5 | 4,179 | 389 | 76.2M |
| zero loader at the public shape | (9,127,45) | 6,422 | 405 | 122.0M |

Loader budgets in CCX per pass: (9,127,45) needs 1,922 for 195M and 1,396 for 175M; (13,127,32) needs 1,875 and 1,348; (38,63,11) would allow 3,003 and 2,453 but carries 2,470 addresses.

**What 175M would require.** At T_heur 6.4–6.5k and Q 405 a loader of 1,396 CCX per pass is 93 ANDs per loader. By the counting bound that carries at most `93² + 57·93 ≈ 14.0k` bits per loader, 209k bits in all, against 640k for the full 7-bit table: **33 % of the table**. Reaching it needs both a compiler at the counting bound and one of: a 512-row quotient (capacity not demonstrated, reduced-model evidence weak), or cared bits near 2.3 per word (ε ≈ 300 %, which the 20 mHa gate does not allow at the public capacity).

**Defensible staged path.**

| stage | change | evidence | expected score |
|---|---|---|---:|
| 0 | public (9,127,45) | certified by others | 244M |
| A | nominal (13,127,32) + mask 1856, 1,024 rows, 10-bit loader | combinatorics proved; capacity needs one GPU run | 222–228M |
| B | per-word don't-cares at ε = 10 % (4.4–4.8 cared bits per word) | RD ledger measured; needs don't-care synthesis | 204–210M |
| C | compiler at the counting bound, J = 6–7 | counting bound only | about 195M |

Each stage has a kill test (section 9).

---

## 9. Recipe for the GPU trainer

1. **Do not train unshared shapes with R·B² < 135k for brot 7** (or < 105k for brot 8). Use `e2 ≈ 2.17·10⁶/(R·B²)` as the screen and R·C = 405–430 as the rank.
2. **Quotient-10 run (stage A).** Nominal (13,127,32). Build the tie with `07_shared_frames.design_xor(13, 127, [1856])`: 948 distinct vectors. In the trainer replace `U` by `U_distinct[tie]` (a gather; autograd does the rest). Cold start with the existing pivoted-Cholesky pipeline on the distinct vectors. **Kill test:** continuous `e2 > 15.0` mHa after the standard budget. Reference points: unshared 948 rows 15.8–18.0, unshared (13,127,33) 10.48.
3. **Exact weights.** Call the block Eckart–Young solve (`fx_frame.Frames.bcd`, 3–60 s on CPU) at every checkpoint and after every quantisation stage. It is exact for the frames at hand and removes weight noise from every comparison.
4. **Rank schedule.** Train at C + 8, truncate by the exact block step to C, polish. Never go below R·C = 400.
5. **Quantisation.** Order by the exact stiffness `h = a²·4‖Z_b‖²` (`14_rate_distortion.py` produces it without integrals). Freeze the stiffest 5 % first; they carry 90 % of T.
6. **Cared-bit mask (stage B).** Run the capped allocation at ε = 10 %; hand the compiler the per-word bit counts as don't-care masks; re-solve weights exactly on the table the compiler returns. **Kill test:** e2 after exact weights above 20 mHa at ε = 5 %.
7. **Do not spend on:** tree search (bound 5–8 %), per-column water-filling (3 %), brot = 6, cold 10-bit unshared shapes, and post-hoc tying of an unshared basin.

---

## 10. Ledger

| Claim | Status |
|---|---|
| `e2 ≈ 2.17·10⁶/(R·B²)` for R·C ≥ 400, 12 shapes | measured, ±7.6 % |
| Eckart–Young cannot see B; exchange flattening is vacuous | proved |
| frames, not C or weights, limit the stalled shapes | measured (exact decomposition) |
| (15,63,28) at 35.3 mHa is a local optimum | measured (independent optimiser, −0.41 %) |
| 10-bit unshared shapes cannot reach 195M | exact costs + law |
| Givens chart orthogonal; action ≥ entropy 5.93–5.96 | proved + measured |
| first-order rounding formula accurate to 1–11 % on a cold basin | measured |
| brot = 6 blocked at competitive shapes | measured scaling; no impossibility proof |
| per-column water-filling saves 3–5 % of bits; per-word 31–37 % at ε = 10 % | measured (first-order model) |
| one XOR mask gives 1,024 rows at nominal (10..13,127,·) | proved (exhaustive) |
| capacity depends only on distinct pair terms | refuted (reduced model) |
| sharing recovers 30–39 % of the gap | measured in a 24-orbital reduced model only |
| a 175M all-green architecture | not supported by any verified law |

Corrections to earlier dossiers: the (9,105,45) and (9,95,45) "201–215M" projections and the (15,63,28) "179M" projection need 14 mHa continuous where the law and the measurements give 22–36; the "280× single-column sensitivity" does not translate into a column bit budget.

Not done: real-scale tied training (GPU); a 6-bit coordinated search; low-R cold runs (the reduced model has them, the real tensor does not); the law for R < 9 or B > 127 on the real tensor rests on two sibling points (B = 170, 200) only.

---

## 11. Scripts

| Script | Purpose | Time, RAM |
|---|---|---|
| `fx_common.py`, `fx_frame.py`, `fx_train.py`, `fx_cost.py` | exact loader, frame solvers, tied L-BFGS trainer, official cost model | – |
| `01_build_mpack.py` | M_pack, spectrum, Eckart–Young floors | 35 s, 250 MB |
| `03_checkpoint_diagnostics.py [--light]` | exact frame decomposition of checkpoints | 2–5 min per shape, 300 MB |
| `04_polish.py` | independent optimiser on a checkpoint | 16 min, 250 MB |
| `05_quant_theory.py` | chart, action, noise formula, rounding table | 10 min per basin, 300 MB |
| `08_xor_designs.py` | coset-design combinatorics | 5 min, 60 MB |
| `09_tie_basin.py`, `09b_continue_tied.py` | post-hoc tying at real scale | 12 min, 310 MB |
| `10_frontier.py` | frontier under exact costs | 1 min |
| `11_terracini.py` | secant dimension check | 5 s |
| `12_reduced_femoco.py` | converged sub-active-space laboratory | 25 min at 24 orbitals, 80 MB |
| `13_law_fit.py` | re-measurement and law fit | 1 min, 200 MB |
| `14_rate_distortion.py` | bit ledger | 1 min, 150 MB |

`06_cold_runs.py` and `07_shared_frames.py` are working tools (greedy spectral-deflation initialiser, design builders) whose long runs were stopped; no result in this dossier depends on them. Machine-readable numbers are in `RESULTS.json` and `results/`.
