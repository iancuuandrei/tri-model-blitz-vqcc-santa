# DFTHC-SOS | Island Astra Max

A reproducible, synthetic FeMoCo-scale experiment with real kickmix binary circuits. The paper fixes the symmetry shift to the reference values. The code only optimizes the ranks, factors, identity offsets, tree, precision, batch size and reversible lookups. There is no official Kaggle archive, private scorer or Google baseline in this run.

## Recorded measurements

All 58 binary circuits passed both traversals with 64 shots at each of 1,036 addresses. The 15 candidate circuits use 121–125 qubits, zero Z_POW, 4,059 Toffolis per pass and 1,989,120 simulated oracle shots across the two directions. All 77,700 angle words matched. No phase, address or workspace errors occurred. The candidate uses (R,B,C) = (15,64,23), 11 bits, J=5 and a centre-sorted local tree. Its decoded Lambda is 203.266467891342 Ha and E_gap is 4.496576668113 Ha.

| Quantity | Full-rank control | Candidate | Reduction |
| --- | ---: | ---: | ---: |
| Decoded lambda_eff (Ha) | 51.6635755413 | 42.5180821784 | 17.70% |
| Measured angle Toffolis, two passes | 27,066 | 8,118 | 70.01% |
| Peak oracle qubits | 118 | 125 | −5.93% |
| Modeled Q_tot | 261 | 218 | 16.48% |
| Modeled T_tot | 49,691 | 24,434 | 50.83% |
| Modeled T_tot Q_tot | 12,969,351 | 5,326,612 | 58.93% |
| Modeled score | 670,043,045.1095 | 226,477,326.7483 | 66.20% |

The one- and two-body residuals move from 0.0003480311 and 0.0004738500 Ha to 0.0110442661 and 0.0194759871 Ha. The latter is 0.5240 mHa below the limit. The 2.95854× modeled improvement is specific to the stated synthetic fixture and cost choices.

On identical word tables the unary control used 31,230 Toffolis at 77 qubits. The candidate saved 74.01% of those gates and 57.80% of peak-qubits × angle-Toffolis. For identical represented orbitals the fixed-zero folded control used 17,898 Toffolis at 128 qubits. Allowing free angles cut that count by 54.64%, with no change in residuals to displayed precision.

## Run in WSL2 from this directory

```bash
bash island.sh run.py --verify
bash island.sh -m pytest -q -p no:cacheprovider
bash island.sh run.py --out reproduction
```

The launcher uses the supplied read-only Python 3.13 environment and keeps temporary files under this directory. The local .deps directory contains h5py 3.16.0 for the HDF5 adapter. Reinstall it if needed with the following command after creating .tmp.

```bash
TMPDIR="$PWD/.tmp" pip3 --python "$PWD/../../.venv/bin/python" install --target .deps --no-deps --only-binary=:all: --no-cache-dir h5py==3.16.0
```

Use a new empty directory for a build. Verification regenerates the source problem, checks the recorded metrics and hashes, and never invokes the search. Rebuilding can change floating-point ties, basis signs, and exact circuit bytes across BLAS or NumPy versions. The reported numbers come from the stored builds. The tests also exercise altered circuits, padding, a high-only interpolation constraint, copy rotations, both loaders and the Slater reference.

## Files

* `circuits/Angles_*.kmb` and matching `.kmx` files are ordered by zero-based batch number. `circuits/factors.npz` holds the tree, beta, J, expected words, w and W. The classical factors contain no substitute orbital vectors. Each oracle declares a little-endian selection register followed by word_0 through word_(J-1).
* `controls/baseline` holds a feasible full-rank, 16-bit, kickmix unary-iteration control using the largest batch allowed by that layout. `controls/matched_unary` uses identical factors, tree, batch size and words to the candidate. `controls/fixed_lut` forces zero at every unreachable rotation and then runs the binary LUT compiler, including folding. This last control uses the same orbitals, but its angle bits may differ.
* `results_dfthcsos_astra.json` contains per-oracle gate histograms, SHA-256 digests, decoded residuals, score components, control comparisons and search data. `search.json` contains just the search data. The search is a finite heuristic sweep, with no global optimality claim.

## Hamiltonian and input contract

The fixture uses 76 spatial orbitals, 113 electrons and E_upper = -22140.27335 Ha. It starts at R=15, B=64, C=32 with an 11-bit coefficient cost model and 16-bit rotation control, inspired by [Low et al., Table XI](https://arxiv.org/pdf/2502.15882#page=35). Their chemical accuracy metric and 48.9071 mHa Frobenius example are separate from this experiment. No physical FeMoCo measurement or ab initio electronic integrals were used.

Each of eight orbital centres has nine or ten coordinates. Most vectors are localized with continuous near and far tails. About 12% of them have broad support. The weights have a decaying spectrum with small nonzero columns, mixed by an orthogonal matrix. All unrounded vectors are dense. A seeded, independent orbital frame defines a 56-doubly-occupied plus one singly occupied Slater determinant. A scalar energy-origin shift makes its expectation of the **original** Hamiltonian equal to the stated upper bound. This uses the determinant variance tr(P X (I-P) X) for each spin projector P and each square X. The tensor is constructed from the full factors, so the baseline starts with zero factorization error before quantization. The planted structure favors sparsification. The numerical gains should be remeasured on real inputs.

```bash
bash island.sh run.py --input problem.npz --seed-file reference.h5 --out real-run
bash island.sh run.py --input integrals.hdf5 --keys '{"h1":"data/h1","h2":"data/h2","S0":"S","beta1_0":"beta1"}' --out other-run
bash island.sh run.py --input problem.npz --seed-file reference.h5 --out real-run --verify
```

Files can combine problem and seed arrays, or split them with --seed-file. Use --keys to map canonical names to dataset paths in either file. The loader expects numeric datasets, with pickled objects disabled. The private file layout remains unverified.

| Canonical name | Meaning |
| --- | --- |
| h1 | 76 × 76 real symmetric, spin-free E_pq E_rs convention of Eq. 45 |
| h2 | 76⁴ or 5776 × 5776, unshifted, axis order p,q,r,s, without the Hamiltonian prefactor of 1/2 |
| h2_pairs | Alternative to h2, 2926 × 2926 symmetric pair matrix using row-major upper triangles. Multiply by sqrt(2) for each off-diagonal pair axis |
| S0, beta1_0 | Fixed reference symmetry matrix and scalar. Both are required |
| core | Optional additive scalar in Ha, included in E_SOS. Default 0 when the energy origin is already encoded |
| u, w, W | Optional joint seed of shapes [R,B,76], [R,C,B], [R,C]. W is the identity offset before adding sum(w) |
| N, eta, E_upper | Optional metadata, checked when present |

Other one-body conventions must be converted before loading. Do not mix in a nuclear or frozen-core constant twice. With no seed, the fallback diagonalizes the shifted symmetric pair matrix, retains enough positive modes for a 12 mHa tail, and diagonalizes each mode as a C=1 ordinary double factorization. This can require a large address space and substantial RAM and time. It does not guarantee feasible floors. A compact feasible seed is recommended. External input runs use a narrower rank sweep and a wider precision sweep. Failed checks raise errors rather than clipping scores.

## Optimization

The implementation follows [Khattar et al., Sec. III C and Appendix A](https://arxiv.org/pdf/2610.23832v2#page=15).

1. Project each retained group onto the leading eigenvectors of its copy Gram matrix, using the exact projector inner product (u_i · u_j)². Evaluate trial changes to R, B, C and column-dependent removal of weak spatial tails against the full pair tensor. The matrix packing is an isometry, so the Euclidean residual in this basis is the four-index Frobenius norm. Neither residual is sampled.
2. Rotate pairs of coefficient copies by a grid of Jacobi angles. Apply the same rotation to the offset column. Orthogonality preserves XᵀX, WᵀX and ‖W‖². The squared row one-norms in Lambda can fall. Refine W by L-BFGS using a smoothed search objective, then re-evaluate the exact nonsmoothed Lambda and gap. Neither S0 nor beta1_0 changes.
3. Quantize by eliminating tree edges in reverse order, rounding the polar angle in turns to beta bits. Rebuild X from the quantized two-electron vectors, form h1' = h1 − eta S0 / 2 + beta1_0 I − Σ W X, then diagonalize and encode the resulting one-body vectors. Search over feasible precisions and batches with the actual circuit costs. Low-precision failures remain in the search log.
4. An edge reached with exactly zero incoming amplitude on the quantized grid has a free angle. Each batch imposes constraints only on live words, with zero padding mandatory. The next batch uses the actual filled previous words in the XOR. An exact equality check on the canonical grid verifies that this completion left the represented vectors unchanged.
5. For a selection bit x, a binary lookup can be written as g XOR x h. On intersecting care masks, h is the XOR of the two branches. Complete h first, subtract its actual value on high-only constraints, and recurse on g. A prefix trie shares the resulting positive-polarity Reed–Muller monomials across output bits. Interior ANDs are cleared with HMR and a conditioned CZ. A leaf writes one dirty output directly and uses conjugated CX fanout for the rest.
6. Where space allows, factor h over GF(2) into an independent output basis. Load g and the correction coordinates together using the same prefix trie. One CCX per coordinate applies the selected difference. After measuring the correction register, split each monomial into two half-products, reconstruct their shared factors and correct the phase with conditioned NEG, Z and CZ operations. Clean the half-products in reverse order. Every CCX is unconditional, so kickmix's static Toffoli count equals the count for every shot.

## Verification and cost interpretation

The verifier reloads each binary and requires equality with its text counterpart. It checks every valid address with 64 independent measurement samples per direction, carrying the state through all batches and back to zero. It checks selection, workspace, phase and words after each call. A separate trial at each address starts each batch from pseudorandom nonzero-capable word contents. Seeds derive deterministically from the binary hashes without the private Kaggle salt. The address domain is exhaustive, measurement outcomes and arbitrary starting words are sampled.

Only the recovered words feed the independent trigonometric reconstruction. The verifier matches one-body eigenvectors by maximum total absolute overlap and uses the associated eigenvalues. It recomputes both Hamiltonian residuals, Lambda, E_SOS, E_gap and lambda_eff under Eqs. 52, 56, 57, 74–77 and 82–87. It requires finite quantities, eps_1 and eps_2 at most 0.020 Ha, Lambda > 49, 3.914898 < E_gap < 2 Lambda, and Q <= 128 for each angle oracle with no Z_POW. The coefficient residuals do not bound the many-electron energy error at 20 mHa.

T_angles = 2 Σ T_k is measured. The angle-only TQ diagnostic multiplies this by peak oracle qubits. Q_tot, T_tot and S are **local estimates**. The official heuristic, exact packaging and baseline constant were unavailable. In cost.py the preparation rows use [Low et al., Table III](https://arxiv.org/pdf/2502.15882#page=11) at 11 coefficient bits. The included test reproduces the table's 54-orbital prep rows at its stated parameters. The local convention counts one outer and two inner rows including their adjoints, and two sweeps of 75 adders at 2 beta − 1 each. It takes Q_prep + J beta + max(W_out, W_in, W_ang), with no separate system or phase-gradient charge. It minimizes T_tot Q_tot over powers-of-two preparation blocks independently for each design. The modeled score multiplies that product by the decoded lambda_eff. Replace estimate() when the exact scorer is available. The per-oracle counts and decoded chemistry are independent of this accounting choice.
