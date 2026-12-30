<!-- SPDX-License-Identifier: Apache-2.0 -->
# What can change after the words are fixed?

These diagnostics concern one specific tree, its angle words, and the partition of the two-body rows into 15 groups of 95. They use the packed matrix with the same digest and scaling as the training input. Raw molecular replay remains a separate check. All bounds below are evaluated in FP64. They do not use interval arithmetic.

## One-body error

Let p(u) be the lower triangle of uuᵀ with off-diagonal entries scaled by √2. This packing preserves Frobenius norms. Write V for the 76 one-body projector rows, P for the 1,425 two-body projector rows, and h for the packed one-body base. Given fixed W, let Y stack WᵣᵀPᵣ over the 15 groups. For any assignment of eigenvalues α and internal offsets o, the one-body residual is

    Vᵀα + Yᵀo − h.

Allowing α and o to be arbitrary gives a least-squares problem in the rows of [V, Y] stacked vertically. Even if W also varies, Y is in the row span of P. A second relaxation uses [V, P] stacked vertically. The resulting unrestricted fit can only improve on the constrained fit for identical angle words. For the stacked matrix A and any candidate residual r, the squared suboptimality of the least-squares fit is at most ‖Ar‖² / λ_min(AAᵀ). The receipts record both quantities.

## Two-body error

Each group contributes PᵣᵀWᵣWᵣᵀPᵣ to the packed target M. Replace every rank-29 positive semidefinite covariance by an unrestricted symmetric 95 × 95 matrix. This enlarges the feasible set. Cholesky whitening within each group gives row-orthonormal Zᵣ with the same span. Stack these into Z. With a symmetric block-diagonal A define

    T(A) = ZᵀAZ
    E = M − T(A)
    K = ZZᵀ
    R = blockdiag(ZEZᵀ).

Here blockdiag keeps only diagonal blocks. The least-squares normal operator on this subspace sends B to blockdiag(KBK). Conjugate gradients minimize the squared residual, starting at the actual W covariance transformed into the whitened basis. Every reported checkpoint reconstructs E in slabs directly from M. The achieved residual is an upper bound on the relaxed minimum. To bound it from below, choose q equal to 99% of the measured smallest eigenvalue of K, check K − qI by Cholesky, and let S = K − qI. For any symmetric block-diagonal B,

    ‖T(B)‖² = tr(BSBS) + 2q tr(B²K) − q²‖B‖²
             ≥ q(2(1 − ε) − q)‖B‖².

The first term is a squared norm. The diagonal blocks of K differ from I in operator norm by at most ε, bounded here by their maximum Frobenius error. Denote the last coefficient by γ. Minimizing ‖E‖² − 2⟨B,R⟩ + γ‖B‖² bounds the squared optimum below by ‖E‖² − ‖R‖²/γ. The block solver also records a second bound from the explicit lift C = ZᵀK⁻¹RK⁻¹Z. Since blockdiag(ZCZᵀ) = R, E − C is orthogonal to the range of T. Thus the squared norm still removable from E is at most ‖C‖².

The smaller residual from a single rank-435 fit across the combined row span ignores all group restrictions. It is an additional diagnostic only. The block bound retains group membership and is stronger on these tables. Neither argument fixes the best achievable error once words or groups change.

## Sign transport

At an edge splitting parent p into p and c, let sₚ and s꜀ be the output signs required by later edges. In word units replace x by sₚs꜀x − 64n, choosing integer n for the half-open interval [−32, 32). The input sign becomes sₚ(−1)ⁿ. Applying this rule backwards through the prefix leaves only a whole-row sign at the root. Subtree amplitudes may vanish. Existing integer angles stay integer. The separate suffix needs no changes. This also handles a nearest-integer result of +32 exactly.

