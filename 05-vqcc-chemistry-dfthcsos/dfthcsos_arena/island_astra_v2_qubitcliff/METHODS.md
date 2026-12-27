# FeMoCo qubit and angle experiments

All reported scores are local results. The only scoring program is the packaged Google `dfthcsos/verify.py`. The two official score commands receive a directory with 25 binary angle circuits and one factorization. The CLI loads the original 128,128,348-byte FCIDUMP and fixed shift under its own checksum checks. No simulator seed, salt or shot override is passed.

## Why spectral rank alone misses the cost of the orbital vectors

Let P(u) pack the lower triangle of uuᵀ, scaling off-diagonals by √2. This is a Frobenius isometry. Put the B rows of a group into Pᵣ. Its C copies are Xᵣ = wᵣᵀ Pᵣ. The verifier compares the full pair matrix H against Σᵣ Xᵣᵀ Xᵣ. The cached H is float64. Its cached eigenvectors are float32 and only seed or accelerate search. The final norm checks use H directly.

* The approximation rank is at most R min(B,C). The discarded spectral tail, including negative eigenvalues, is a lower bound. On this reference the first rank reaching 20 mHa is 290. Rank 296 leaves 17.94036 mHa. The first rank reaching 17.5 mHa is 298. A 16 × 32 × 16 proposal has rank at most 256 and a 33.76848 mHa lower bound.
* Crossing the middle indices turns a group into a sum of Xᵣ꜀ ⊗ Xᵣ꜀. Each term acts on the tensor square of the *same* at-most-B dimensional orbital space. Its symmetric and antisymmetric sectors therefore receive at most B(B+1)/2 and B(B−1)/2 dimensions per group. The two discarded squared spectral tails add. For 20 × 16 × 15 this gives 234.20 mHa, even though the ordinary pair-rank test gives only 16.70 mHa.
* Write i for packed identity. Every rank-at-most-B matrix X satisfies tr(X)² ≤ B ‖X‖². Therefore iᵀGi ≤ B tr G for any attainable G. Cauchy–Schwarz bounds the approximation error below by the positive part of (iᵀHi − B tr H)/‖iiᵀ − B I‖. This excludes B ≤ 9. The optional PSD witness in `witness.py` tests weighted variants and saves the directions. It did not establish a stronger exclusion.

The shape sweep enumerates every positive integer triple satisfying R C ≥ 300 and R B C ≤ 16,384. It retains C > B for completeness. The three necessary tests prune the grid. The vectorized implementation checks a deterministic sample of 4,096 costs against `SpinFreeData_V1`. Its curves assume a conventional unary lookup with 2 (76 + R B − 2) ceil(75/J) Toffolis across both passes, a rotation precision from 9 to 12, sufficient ladder workspace and a hypothetical λ_eff of 48. The curves are conditional resource estimates. Their entries have no physical score unless the fitted and rounded vectors pass verification.

The separate optimistic floor drops the ANGLES cost. For gap g, let g₀ = E_upper − E_core + η β₁ = −559.1324731485. The triangle inequality implies (‖w‖₁ + |o + Σ w|)² ≥ o². Also ‖h′‖_* + tr h′ ≥ 0. Substituting these into the score gives 2Λ − g ≥ −g₀. Hence λ_eff > √(3.914898 × 559.1324731485) ≈ 46.78618. This explains why reducing the table and state-preparation costs matters more than fine adjustments to the normalization.

## Numerical work

`compact.py` seeds each group using a deflated spectral mixture, then diagonalizes its 76 × 76 matrix to initialize orbital rows. The block solver whitens the projectors, fits a positive part of the projected residual and clips to the copy cap. L-BFGS normalizes every orbital inside its objective and projects each derivative onto the tangent plane. On a stage with truncated eigenvectors Z the fast objective uses ‖XXᵀ‖² − 2 ‖XZ‖² + ‖H‖². After each stage, evaluation switches to the actual packed matrix residual. The retained trials in `fits/` record all stages. The finite optimization results cannot establish nonexistence of a better factorization.

The competitive submissions start from the existing 10-bit angle checkpoint, whose original weights are checked against the public sample. The earlier islands are read-only. The 24-copy path combines the following operations.

1. In a whitened projector frame Aᵣ with Aᵣ Aᵣᵀ = I, hold the other groups fixed. The exact best PSD block of rank at most C is the positive part of Aᵣ (H − G_other) Aᵣᵀ truncated to C eigenvalues. Update every projected residual by the cross-Gram action of the changed block. Verify the incremental error against the full matrix before returning.
2. On the ten-bit grid, pull the residual gradient back through the projector and the Givens tree. The squared local angle derivative is the squared incoming amplitude times (π/512)². Propose a subset of small integer changes weighted by the local curvature and accept only a decrease in the full float64 residual. Alternate with PSD block fitting.
3. Apply pairwise Jacobi rotations to the augmented weight and shifted-identity columns. This preserves the Gram matrix and offset contraction. The fixed-weight objective g(o) + αΛ(o) is convex. L-BFGS solves a smooth approximation at finite iteration budgets. Exact metrics determine feasibility. No assertion of global optimality of the resulting offsets or score is made. A final scale search targets a gap of 3.91525 Ha and checks its effect on the entire tensor.
4. Recompute the one-body eigensystem and use the same zero-high-bit sign gauge for all rows. Reversing the elimination at a half turn changes the upstream sign and preserves the rank-one projector. Complete a coordinate freely only at zero incoming amplitude. Rearrange the one-body range and each 60-row group independently, moving weights with the vectors. A Gray-cycle local search reduces differential Hamming distance. It is an ordering diagnostic, with no separate discount in the official score.

The graph and LSB controls are saved in `alternatives.json`. Direct 10-bit rounding on the weighted clustering tree was worse than on the balanced tree. Applying derivative parity constraints across all 75 angles exceeded both error budgets. Shorter suffixes were feasible on some packed tests. Neither final submission relies on approximate free bits.

## Reversible circuits

The first two address bits x,y distinguish four adjacent rows with XOR differences A, B, C, D. The 10-bit high address takes precisely 994 valid values. Load

```text
A ⊕ x(A ⊕ B) ⊕ y(A ⊕ C) ⊕ xy(A ⊕ B ⊕ C ⊕ D).
```

All batches are three words wide. A zero high bit leaves 27 active target bits and 81 independent derivative bits in the measured design. The 30 public target wires remain arbitrary. The mapping is reversible on every target input. The prefix 0 through 993 is closed under taking subsets of set bits, so its Boolean Möbius transform needs only 983 nonlinear monomials. The other 30 high addresses do not impose data constraints. Selection, target dependence, clean workspace and phase are checked on all 4,096 addresses.

The 26-copy control uses 983 lookup products, 81 derivative applications, one low-bit product and 52 phase products. The improved design retains five terminal products x₉ xᵢ for i from 0 to 4 until phase repair. It measures the first derivative bank before computing xy, so the five products fit alongside 12 selection, 30 target and 81 derivative wires. The phase stage starts from the ten high bits and these five products. A deterministic program of reversible CNOT changes and 33 ANDs produces 48 available Boolean functions. The constant, linear and pairwise products of these functions have full GF(2) rank 1,024 on the ten-bit address space. The compiler constructs and verifies a right inverse. It therefore expresses *each* measurement phase as a sum of conditioned NEG, Z and CZ instructions. The CNOTs are reversed and each AND is erased by HMR with a conditioned CZ while its original controls are available.

The resulting cost is 983 + 81 + 1 + 33 = 1,098 Toffolis per batch. All 25 batches are used twice. The official simulator checks the actual KMB files. Separately, `audit.py` propagates truth-table bitsets, algebraically independent input target bits and an independent phase coefficient for each measurement. It rejects dirty nonlinear controls, nonzero workspace and uncorrected phase. The tests include deletion of a required correction.

## Reproduction

Run from this directory. `run.sh` selects the project WSL interpreter and the packaged libraries, confines temporary files to this directory and caps BLAS threads. The numerical search used native Windows Python with NumPy and SciPy, plus one or two BLAS threads. Independent runs on different BLAS builds can change optimizer trajectories. For exact circuit replay, use the saved ten-bit archives and fresh destination directories.

```bash
bash run.sh compiler.py ready24.npz replay24 --quadratic
bash run.sh score replay24 replay24.json
bash run.sh compiler.py ready26.npz replay26
bash run.sh score replay26 replay26.json
bash run.sh -m unittest discover -s tests -v
```

The following commands regenerate the numerical stages. Use a separate copy of the experiment at the same directory depth to preserve the saved checkpoints. These commands do not change the official benchmark or the reference islands.

```bash
bash run.sh bounds.py
bash run.sh sweep.py
bash run.sh witness.py
bash run.sh compact.py 18x24x18 20x20x20 32x16x16 24x20x17 20x24x17 32x32x16 36x12x9
bash run.sh compact.py 14x21x22 38x13x8 40x40x10
bash run.sh extend.py
bash run.sh refit.py 23x18 24x24 25x20 26x18
bash run.sh tenfit.py 26x25 24x24 25x28 27x22
bash run.sh normalize.py ten26
bash run.sh prepare.py fits/ten26_grid.npz ready26.npz
bash run.sh angles.py 24 16 2
bash run.sh angles.py 24 30 1 1
bash run.sh normalize.py grid24p
bash run.sh prepare.py fits/grid24p_grid.npz ready24.npz
bash run.sh alternatives.py ready26.npz
```

## Provenance and scope

The local generator and tests are provided under Apache-2.0. The official verifier, kickmix, molecular data, baseline and source checkpoints retain their original terms. They are read from the project and are not redistributed as generator source. The directory includes the Apache-2.0 license and attribution in the adapted files. `mixing.py` uses the pair rotation implementation from `island_astra_real_femoco/rotation.py`. `pprm.py`, `audit.py` and `route.py` adapt the reversible gate builder, symbolic audit and Gray search from `island_astra_real_femoco_freeangle`. The initial angle grid is `island_astra_real_femoco/runs/long10.npz`. The other numerical inputs are the official sample and the two `island_neon_real_femoco` caches. Runtime verification never substitutes those caches for the FCIDUMP.
