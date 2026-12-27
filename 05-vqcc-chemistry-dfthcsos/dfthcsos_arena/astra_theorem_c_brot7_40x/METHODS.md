# Real FeMoCo76o113e experiments

This folder contains independently implemented numerical and circuit generators. The reported objective is Google's local DFTHC-SOS score. A speedup is the exact sample score 3,355,599,588.3155375 divided by the verified score. No result here establishes a leaderboard record or an optimum.

## What carried over from the theorem report

The copy weights are called w, the native identity offset is o, and the archive stores W = w and H2_I = o + sum_b w. The matrix P(u) is the lower triangle of uuᵀ with a factor √2 on the off-diagonal entries. This packing is an isometry for symmetric matrices. Every group r has B such rows, Pᵣ. Write Xᵣ = wᵣᵀ Pᵣ and stack the Xᵣ into X. The cached two-body error is exactly the Frobenius norm of XᵀX − H after including the fixed shift in H. Every reported cache norm uses the full float64 target. Only optimization steps may use a float32 approximation.

* Seven-bit one-body fitting worked. Each coordinate update compares nearby integer rotations with the correct incoming amplitude and two suffix directions. The row objective is a Rayleigh quotient against the residual excluding that row. After each sweep, a fresh maximum-absolute-overlap assignment gives the one-body error. The offset update solves a damped least-squares problem against the current packed error and rediagonalizes. The nonlinear error is rechecked.
* The state-preparation workspace changes discontinuously with precision. For B = 180, the inner word width is 19 and 31 × 19 already exceeds 525, so k2 = 5 cannot be retained at seven bits. The selected k2 = 4 still charges the lookup address and uniform-preparation qubits. The control has 306 temporary preparation qubits. For B = 132 and eight bits, the extra address bits also push the k2 = 5 expression above 600. This permits testing an eight-bit variant with the same k2.
* The proposed zero-error weight refit fails empirically. With fixed new projectors, the optimal unconstrained refit of a copy only reproduces its projection into their span. A positive ridge biases even that projection. On the full Google sample, the original floating-point error is 16.1332 mHa. Seven-bit rounding gives 302.7053 mHa and the 10⁻⁹ ridge refit gives 258.6950 mHa. Five-bit refitting gives 946.9176 mHa. See [probe.json](probe.json). The original sample's 12-bit result is reproduced by this metric to roundoff.
* The 340-mode factor has only 8.6165 mHa of residual as an unrestricted packed matrix. A count of large individual eigenvalues of its modes does not imply a decomposition in a common B-vector projector frame per group. Discarding eigenvalues below a per-mode threshold does not bound the total tensor error.

## Compact shape experiments

The columns of the 340-mode weighted eigensystem are rotated by 14 iterations of orthogonal quartimax. Group seeds use a diversity-weighted choice of modes. The leading orbital moment directions initialize the projectors. For a fixed group, whiten the projectors by a regularized Cholesky solve, project the residual after removing the other groups, and retain up to C positive eigenvalues. The L-BFGS objective for a target factor Z uses the terms ‖XXᵀ‖² − 2‖XZ‖². Orbital vectors are normalized inside every evaluation and derivatives are projected onto their tangent planes. Each trial runs 70 iterations at depth 128 and 70 at depth 340, with block refits against the full H. After rounding there is another three-sweep refit. The shape arrays and logs are under [runs](runs/) and [compact.json](compact.json).

| R × B × C | Unrounded error in Ha | Seven-bit error in Ha | Five-bit error in Ha |
|---|---:|---:|---:|
| 16 × 24 × 21 | 1.046421 | 1.167561 | 1.933494 |
| 15 × 26 × 21 | 1.002515 | 1.132523 | 1.873814 |
| 10 × 36 × 34 | 0.758353 | 0.926139 | 1.769953 |
| 8 × 44 × 42 | 0.664875 | 0.846204 | 1.779148 |

The verifier limit is 0.020 Ha. These finite optimization runs establish neither an impossibility result for the shapes nor a minimum feasible precision. No certified speedup is assigned to them.

## Precision interpolation and adaptive fitting

The practical starting point is the existing local ten-bit 65 × 60 × 31 grid, whose file hash appears in [INPUTS.sha256](INPUTS.sha256). It comes from an optimization of the official sample. The 7-bit control expands each orbital into three nearby rotations. For each ten-bit word z = 8q + r, find three signed integer displacements dᵢ with 5d₁ + 2d₂ + d₃ = r and minimum weighted second moment in the enumerated range. The three initial lower-weight tensors receive fractions 5/8, 2/8, 1/8. This preserves the first-order angular mean before wrapping, leaving a second-order projector residual. A regularized least-squares fit uses the decoded vectors and targets the original copy matrices.

The adaptive variant ranks each row by the norm of the corresponding row of wᵣ Xᵣ, which measures first-order influence on the Gram matrix. Each row receives one, two or three representatives, subject to the group cap. The two-row rule uses weights 3/4 and 1/4. Zero-weight rows remain inactive. On a given discrete frame, conjugate gradients solve the damped Gauss-Newton equations with the Jacobian action XᵀδX + δXᵀX. The preconditioner diagonalizes the per-group projector Gram and copy Gram factors. Every accepted step is checked against the nonlinear double-precision loss. The discrete refinement then proposes single-unit angle changes from the pulled-back gradient and an incoming-amplitude curvature estimate. It accepts a proposed batch only after a full approximate loss check and reevaluates the final tensor in float64.

Copy-space Jacobi rotations operate on w augmented by H2_I, preserving both the Gram matrix and the offset contraction. The implementation searches angular breakpoints where a coefficient vanishes. It checks orthogonality through the group Gram matrices. Scale tuning solves the quadratic inequality for ‖s²XᵀX − H‖², and offset tuning uses the actual eigenvalues of the shifted one-body matrix. Finalization checks the strict physical floors and additionally requires E_gap below 5% of Lambda. No raw metric is clipped.

## Circuit construction

The compiler uses signed amplitudes in reverse tree traversal to fold each angle into a half turn. The resulting root sign disappears in the projector. A Boolean reachability traversal detects exactly zero incoming amplitudes using integer multiples of the quarter turn. Such words may carry the previous value. The final padding remains zero. For K batches, the k-th circuit applies the XOR of consecutive batches, starting from a zero predecessor.

For two low selection bits x and y, write A, B, C, D for the four successive delta rows at a fixed high address. The lookup is

```text
A xor x(A xor B) xor y(A xor C) xor xy(A xor B xor C xor D).
```

The one-bit version retains only the first two terms. Each high-address vector-valued polynomial is compiled in algebraic normal form. The occupied prefix is closed under submasks. When an entire block has zero coefficient weight, recursive interpolation saves a product. In a split f(x,t) = g(x) xor t h(x), h is specified on the intersection of the validity sets at t = 0 and t = 1. After h is completed, g is specified on their union. This produces a common downward-closed monomial family with exactly one element per constrained block.

The constant term is XORed directly into the public words. Nonconstant low-address coefficients occupy clean workspace. Measurement of a coefficient f at outcome m leaves phase m f. Splitting each high monomial into two factors lets the circuit cancel the phase with measurement-conditioned NEG, Z and CZ instructions. Temporary ANDs are cleared with HMR and a conditioned CZ on their two controls. No arbitrary-angle phase operation is used. Tests exercise arbitrary nonzero public inputs. The optional [audit_submission.py](audit_submission.py) checks all addresses by bitsets, rejects word-dependent controls and keeps every measurement's phase coefficient separate.

## Scope and license

The original code and tests in this folder are licensed under [Apache-2.0](LICENSE). The competition data, sample, official code, simulator and pre-existing training inputs retain their original terms. They are read from this checkout. Only the generated factorization and circuit files are included in each submission ZIP. The training cache is never substituted for the FCIDUMP during scoring. No submission was sent to an external service.
