# What the FeMoCo data rule out

All bounds use the packaged FeMoCo76o113e shifts and the verifier's coefficient error. They depend on the supplied numerical data and double-precision eigenspectra. The algebra is exact. The spectrum calculations use floating point without interval arithmetic.

## Pair space and four feasibility tests

Let `p(A)` contain the lower triangle of a real symmetric 76 by 76 matrix with off-diagonal entries multiplied by √2. This is a Frobenius isometry. The shifted target `T` has dimension `d = 2926`. Put `a_rb = p(u_rb u_rbᵀ)`, stack these rows as `P_r`, and write

```text
Y_r = w_rᵀ P_r
G_r = Y_rᵀ Y_r
G   = sum_r G_r
error_2 = ||G - T||_F
```

All fits use projectors on unit vectors. None assumes orthogonality within a group.

1. **Pair rank.** Each group contributes rank at most min(B,C). A dictionary of D₀ distinct projectors caps the total rank at D₀ as well. If k is the smaller cap, the best unrestricted PSD approximation keeps the first k positive eigenvalues. Its squared error is the sum of squares of all negative eigenvalues and the omitted positive eigenvalues. This requires rank at least 290 for 0.020 Ha or 295 for 0.0185 Ha. The proposed (1,280,320) has error at least 0.0233340232 Ha. The four examples (10,20,32), (12,16,28), (16,16,22), (8,24,42) have caps 200, 192, 256, 192.
2. **Trace.** Let v = p(I). Every X represented by a row of Y has matrix rank at most B. Cauchy-Schwarz gives tr(X)² ≤ B ||X||². Thus ⟨vvᵀ − B I_d, G⟩ ≤ 0. The error is at least the positive part of `(vᵀ T v − B tr(T)) / sqrt(76² − 152 B + d B²)`. Here vᵀ T v = 521.849238355 and tr(T) = 53.297000570. The bounds for B=8 and B=9 are 0.21798678 and 0.08583938 Ha. A passing solution needs B ≥ 10.
3. **Common span in a group.** Let U_r be the orthogonal projector onto the span of the B orbitals in group r. Then vᵀG_r v = p(U_r)ᵀG_r p(U_r) ≤ B λ_max(G_r). The projector Π onto the leading direction of every G_r has rank at most R and tr(ΠG) ≥ Σ_r λ_max(G_r). Pad its range to s = min(R,d). The Ky Fan inequality and Cauchy-Schwarz imply

   ```text
   vᵀ T v − B sum_{i=1}^s λ_i(T)
       ≤ ⟨vvᵀ − BΠ, T − G⟩ ≤ sqrt(76² + B²s) error_2 .
   ```

   The cross term in the squared norm is nonpositive. This forces at least 178 groups for B=10, 74 for B=11 and 36 for B=12. It rules out (58,11,5), an otherwise attractive cost point.
4. **Realignment.** Permute the four indices of the unpacked tensor to `Z_ik,jl = T_ij,kl`. This preserves the Frobenius norm. Each fitted term becomes X ⊗ X and commutes with the swap of the two orbital factors. On symmetric and antisymmetric pairs each group has ranges inside the corresponding tensor squares of the common orbital span. Their ranks are bounded by R B(B+1)/2 and R B(B−1)/2. Sum the squared omitted singular values of the two measured sectors. The sector-wise necessary ranks are 2,898 and 2,822. The code checks norm preservation before using the tail sums.

The maximum of the bounds is valid. Adding squared errors from unrelated flattenings would double-count error. All tests are necessary conditions only.

## Score bounds

Write o = H2_I − Σ_b w_b for the native offset, s = Σ_b w_b, l = Σ_b |w_b| and H = h1_prime. With the fixed shift, `g0 = E_upper − ecore + eta beta_1 = −559.1324731485`. Substitution in the official formula gives

```text
2 Lambda − E_gap
  = ||H||_* + tr(H) − g0 + 1/2 sum_rc ((l + |o+s|)² − o²)
  ≥ −g0 .
```

The first two terms sum to twice the positive spectral mass. Also |o| ≤ |o+s| + l. Therefore **lambda_eff > sqrt(3.914898 × 559.1324731485) = 46.78617959**. This uses the fixed system, with no assumption that the gap is less than Lambda. To beat 130 million the product T_total Q_total must be below 2.779 million.

### A bound for every shape with brot ≥ 7

Every passing candidate has RC ≥ 290 and B ≥ 10. Let L = RBC, b₂ = ceil(log₂ B)+11 ≥ 15, and k denote the inner block exponent used by the qubit calculation. The qubit calculation does not apply the later Toffoli-only B clamp.

- The unconstrained optimizer starts at k ≥ 4, since L ≥ 290 B > 128 b₂. This makes the 16-block cheaper than the 8-block. For L ≤ 2²⁰ the block 16 passes the temporary-work test because 20 + 15 × 31 < 7 × 75. Hence k ≥ 4 in this range. If k < 4 then L > 2²⁰, so the inner lookup alone exceeds 131,072 Toffolis. The persistent qubits alone are at least 80.
- For k ≥ 4, the inner temporary qubits are at least 2 + 9 + 15 × 15 = 236. The outer and inner persistent minima are 40 and 33. At least one word adds 7. Hence Q_total ≥ 316.
- For X = 76+RC ≥ 366 and b₁ ≥ 19 the outer Toffolis are at least `ceil(72 + 2√(366×19) − 19 + 2√366 − 1 + 39) = 297`. Combine the ±b₁ terms before taking minima. The AM-GM lower bound on the inner cost is `ceil(2√(290×11×15) + 2√(290×11) + 91 + 32) = 674`. The two terms come from the forward and inverse lookups. The forward block may be clamped to B, which preserves the AM-GM inequality for any positive block size.
- Givens rotations cost at least 1,950. Even with zero ANGLE Toffolis the resulting lower bound is **43,185,328**. An 80× score would require 41,944,995 or less. This excludes 80× throughout brot ≥ 7. The bound leaves 25× open in some regimes.

### Pure THC in the requested box

For R=1 feasibility requires B,C ≥ 290. For B ≤ 450 and C ≤ 320 the inner word width is 20 and the qubit exponent is either 4 or 5 throughout brot 7 to 10. Block 16 always fits and block 64 never fits.

- At k=4 the forward lookup costs at least 290 × 19 + 320. Including Givens yields T ≥ 7,780. Persistent state, words and inner work imply Q ≥ 40 + 43 + 7 + 300 = 390.
- At k=5 the workspace test requires brot ≥ 9. Hence T ≥ 290 × 10 + 640 + 2,550 = 6,090 and Q ≥ 40 + 43 + 9 + 620 = 712.

This gives a floor of **141,958,626** before paying for the ANGLE oracles or the outer lookup. It excludes both the 130 million target and a 25× improvement at R=1 in this box. The reduction to nine selection bits alone cannot compensate for PREPARE.

## Search and codebook

The trainer works on the supplied isometric target and its eigensystem. The 7–10 bit experiments fix C=34 after projection from the official sample. The original, unrounded sample has error 0.0161332241 Ha. The angular loop computes the full residual F=G−T in float32 for speed. For a row i, set b_i to the corresponding row of wY. The gradient of ||F||² with respect to the projector row is 4 b_i F. Pull it back through p(uuᵀ) and the ordered rotations. The tree pullback metric for one coordinate is its incoming squared amplitude times (2π/2^brot)². The algorithm proposes integer moves of at most one unit with diagonal curvature proportional to ||b_i||², resamples the coordinate subset, and retains improvements. Each reported terminal error is recomputed in float64. One-body refinement tests rowwise integer changes and rechecks the eigenvalue assignment.

For fixed U the weight refit uses the Jacobian action `Jδw = YᵀδY + δYᵀY` with δY = δwᵀP. Conjugate gradients solve the damped linearized least squares system with block preconditioners built from PPᵀ and YYᵀ. The full nonlinear error is re-evaluated. A copy-space orthogonal rotation jointly rotates the augmented weights and preserves the two-body matrix and the native correction. The alternate score-focused fit uses a previous local 10-bit solution as its starting point.

For the codebook trial, a cross-group merge replaces a projector by an existing row. Priority is proportional to `||b_i||² (1−(u_iᵀu_j)²)`. The first four disjoint substitutions survive refitting. This gives only four repeated rows. The circuit saving comes primarily from the lookup construction below. The full frame remains dense. The sparse controls project onto the largest k entries after each gradient proposal and recompute the actual tensor error. A vanishing final orbital component does not imply a free edge. A free edge needs zero incoming amplitude. Both the correlation spanning tree and the supplied balanced tree were measured with exact quarter-turn zeros.

## Reversible lookup

Use ten-bit words and J=3. Back-substitution folds each collapsed subtree's orientation into its parent. All integer angles lie in [0,512), preserving each rank-one projector up to a global vector sign. Each delta therefore uses 27 independent bit positions. With address a = 4h + x + 2y the four rows A,B,C,D at high address h have the Boolean expansion

```text
A xor x(A xor B) xor y(A xor C) xor xy(A xor B xor C xor D).
```

The valid high addresses 0 through 993 form a down-set under submask inclusion. The positive-polarity Reed-Muller transform is exact on this prefix. The empty monomial and ten singleton monomials need only Clifford gates. The remaining 983 are traversed with five ladder wires by freeing a prefix at its last child and recording its HMR phase obligation. The three derivative banks consume 81 clean wires. The two five-bit phase bases need 26 nonlinear monomials apiece and reuse this space. Measured phases are canceled by conditioned NEG, Z or CZ. Thus each circuit uses 983 + 81 + 1 + 52 = 1,117 CCX and 12 + 30 + 81 + 5 = 128 qubits. All 25 batches cost 55,850 Toffolis forward plus reverse.

The independent audit tracks every selection value as a bitset and represents the incoming words by 30 affine indeterminates. It rejects target-dependent nonlinear controls, residual workspace, unmatched measurement phase coefficients and incorrect XORs on the 3,976 legal addresses. This audit applies to the compiler's instruction stream. The separate official verifier checks the actual KMB bytes with its default 64 shots per address.

## Sub-grid interpolation at 8 and 9 bits

The fixed-width 9-bit fit stalled above 0.020 Ha after two rounds of angular and weight optimization. To cancel first-order quantization error, let z be the selected 10-bit angle row and set L = 2^(10−brot). Split each projector into L unit-vector projectors. For coordinate j use floor(z_j/L) in L − (z_j mod L) children and the ceiling in the rest. Independently permute the children per coordinate, then fold each child's sign back into the parent. The sign folds preserve projectors. The original, pre-fold angular perturbations sum to zero.

For the smooth projector-valued Givens map P, Taylor expansion cancels the average of DP(θ) δ_i. The surviving difference is second order in the mesh spacing. Use weights w/L for every child. Then Σ w, Σ |w| and the native offset stay fixed. The two-body LCU norm is unchanged. The one-body spectrum, total norm, SOS gap and both errors must still be recomputed. The code diagonalizes the new one-body matrix and refines the integer words again.

The cost is explicit. The nine-bit version needs 7,876 rows with 13 selection bits. The four-address compiler uses an 11-bit high address and streams the second phase bank. The eight-bit control needs 15,676 rows and 14 selection bits. Its full coefficient checks and symbolic compiler audit do not constitute an official verifier receipt. The two additional trials from a different 34-copy seed missed the strict gap floor despite passing both coefficient tests.
