# FeMoCo76o113e with 1,024 addresses

**The verified score was 734,816,133.18. The experiment missed 243.996M and the 170M–210M range.** The five proposed high-group shapes did not meet the numerical gates. A wider three-group fallback passed at 10 bits. Even after setting the loader charge to zero and replacing the measured normalization by its theoretical floor, this shape costs at least 322.708M at its measured precision and batch size.

| Verified quantity | Result |
|---|---:|
| R, B, C | 3, 316, 139 |
| F, addresses, selection bits | 417, 1,024, 10 |
| Bits per word, words per batch | 10, 5 |
| One-body error | 12.911536067 mHa |
| Two-body error | 19.399418555 mHa |
| Gap | 3.914940000002 Ha |
| Raw Lambda | 288.135938986 Ha |
| Effective normalization | 47.3364877314 |
| Preparation and rotations | 8,900 Toffolis |
| CCX per pass | 5,565 |
| Total Toffolis | 20,030 |
| Charged qubits | 775 |
| Maximum loader width | 128 |
| Symbolic Full-XOR loaders | 15 of 15 |
| Independent incoming target bits per loader | 50 |
| Measurement signs checked | 4,364 |
| Word controls and Z_POW gates | 0 and 0 |
| Rejected mutations | 240 |
| Official trials with distinct salts | 3 of 3 |
| Peak verifier RSS | 958,368 KiB |

The verifier was run with its original SHA-256, two logical CPUs, one numerical thread and serial salts. It has no --threads option. With 1,024 valid addresses, exactly 234,048 shots cannot be divided into integral per-address batches. The selected family used 76, 76, 77 shots per address on three independent salts. The total of **234,496** rounds upward by 448 to the closest feasible count at or above the target. All runs used the unmodified verify function without an explicit seed, and produced identical submission digests and scores.

The 12-bit control returned 839,231,672.80 on its first official salt. The run was superseded by a cheaper table. The 11-bit table passed the numerical gate but is not claimed as officially scored. The archive contains a full generator and a separate optional checkpoint. There were 44 final candidate evaluations by the supplied angle-word routine. On 20 jointly optimized tables, the maximum absolute difference from the CUDA calculation across e1, e2, Lambda, gap and effective normalization was 2.66e-11. The compiler evaluated both splits. The narrow-panel search returned 2,713 locally improving masks in 6,520 calls and won 0 windows. All chosen splits are recorded in RESULTS.json.

## Leading ten-bit shapes under the cost model

Each row minimizes over the requested precisions and batch sizes for a distinct shape. The necessary filters leave 337,843 nonredundant ten-bit shapes. The table shows model estimates only. The first three actual fits missed the error limit by a wide margin.

| R | B | C | F | A | s(B+1) | brot | J | T_heur | Q_total | CCX estimate | Score estimate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 58 | 11 | 5 | 290 | 714 | 4 | 6 | 5 | 2892 | 345 | 2752 | 135.736M |
| 58 | 12 | 5 | 290 | 772 | 4 | 6 | 5 | 2896 | 345 | 2752 | 135.800M |
| 58 | 13 | 5 | 290 | 830 | 4 | 6 | 5 | 2900 | 345 | 2752 | 135.865M |
| 58 | 14 | 5 | 290 | 888 | 4 | 6 | 5 | 2904 | 345 | 2752 | 135.930M |
| 59 | 11 | 5 | 295 | 725 | 4 | 6 | 5 | 2905 | 345 | 2752 | 135.946M |
| 49 | 12 | 6 | 294 | 664 | 4 | 6 | 5 | 2907 | 345 | 2752 | 135.978M |
| 58 | 15 | 5 | 290 | 946 | 4 | 6 | 5 | 2908 | 345 | 2752 | 135.994M |
| 30 | 15 | 10 | 300 | 526 | 4 | 6 | 5 | 2933 | 344 | 2752 | 136.003M |
| 59 | 12 | 5 | 295 | 784 | 4 | 6 | 5 | 2909 | 345 | 2752 | 136.010M |
| 42 | 13 | 7 | 294 | 622 | 4 | 6 | 5 | 2911 | 345 | 2752 | 136.043M |

The best filtered nine-bit estimate uses (29,15,10). Its continuous fit measured 1,051.64 mHa. For the highlighted ranges see requested.csv and highlight.csv. The raw ranking omits the diagonal witness, so use top.json for the final physically filtered list. Two early exploratory starts used a squared residual where a norm belonged in a separate ranking script. The error was corrected and all distinct-shape rankings regenerated with a consistency assertion against the rank tail. The original preparation costs were unaffected. An initial discrete search also failed to save trials exceeding 1 Ha. The corrected search uses an infinite incumbent and was rerun for the affected final leaders.

## What the smaller address space changes

The verifier uses ceil(log2(76+RB)) selection bits. Shrinking the *padded* space from 2,048 to 1,024 removes one bit. It does not impose a factor of two on the number of nonlinear Boolean products. The previous table specified 1,219 rows, and this one specifies 1,024. The new table has fewer unconstrained rows and, at 12-bit precision, more independent target bits. A loader score has to be measured on the actual words.

The 98,832 prior combinations were rechecked with Google's SpinFreeData_V1. All T_heur and Q_total values matched. The extended calculation includes all R,B with 290 ≤ RB ≤ 1,972, all C from ceil(290/R) through B, brot in 6, 7, 8 and J in 3, 4, 5, 6. That gives 2,335,620 shapes and 28,027,440 configurations. Smaller RB cannot meet the ordinary rank requirement. A nine-bit selection register is the smallest left after this filter. The exact preparation implementation in grid.py uses integer QR thresholds and the two separate block adjustments for Toffolis and qubits. The branch at a tie keeps the smaller power. We checked 903 sampled rows and every retained leader against the supplied model.

There is no finite upper limit on C in the file format. Surplus copies above B add no two-body rank. For ranking them we used an interval cover, not an arbitrary finite sample. At fixed R, B, precision and J, preparation cost is nondecreasing until the inner block changes. The outer QR block can only increase, and its temporary cost increases even when the selection term drops one bit. For each power p through 32 the inner QR choice changes at FB > 2p² b2. Feasibility can change when F ceil(B/p) exceeds 2^(75 brot − (p−1)b2 − 1). A 64-wide block cannot fit for brot ≤ 8. The first ten C values of each interval suffice for the top ten. Beyond F=65,536 the inner charge alone exceeds 65,536 and the charged width is at least 173, which cannot enter the top ten at either estimate. grid.one is also a direct oracle for individual unrestricted dimensions. The compressed block files retain the nonredundant grid. The rankings include the surplus-copy check.

For each width the ranking assumes a 128-qubit loader, so Q = Po + Pi + J brot + max(Do, Di, 128 − s(A) − J brot). Q_min shows the cost without the loader temporary term. Pi = s(B+1) + 14 + s(B) + 11 + s(R). In particular s(R) changes from 4 to 5 at 17 groups. At B=31 and seven bits, the model can select a 32-wide block for the qubit calculation and then reduce to 16 for Toffolis. For (30,31,13) this gives Di=508 and Q=623 with J=5. The corresponding (15,63,26) costs Di=270, Q=386 and 4,576 heuristic Toffolis. The best savings do not follow the B threshold alone.

The two ranking models are explicit hypotheses. With K=ceil(75/J), the first estimate in grid.py is K times a cache allowance (37, 68, 80) plus 2,267 sqrt(L/1219) (brot−1)/6 times KJ/75, rounded upward. L is 512, 1,024 or 1,219 for the three selection widths. The estimate reproduces the earlier guarded control at 11 bits of selection, 7 bits per word and J=5. Its parameters are extrapolations, not fits to these new tables. The optimistic sensitivity calculation instead uses ceil(3467 times 2^(s(A)−11) times sqrt(K/15) times (brot−1)/6). Both use the requested normalization of 46.86. The raw grid, physically filtered distinct-shape rankings and threshold budgets are kept separate. None of the estimates are verifier scores.

## Two extra necessary bounds

The packed symmetric-pair basis multiplies each off-diagonal entry by sqrt(2). This preserves the Frobenius error. The verified shifted Hamiltonian G has squared norm 148.45436357815237. A PSD approximation of rank at most R min(B,C) must pay for its negative eigenvalues and its discarded positive eigenvalues. The numerical tail is 20.187308 mHa at rank 289 and 19.858426 mHa at rank 290.

**Reshuffling.** Change the grouping of indices from (ij,kl) to (ik,jl). A term vec(X) vec(X)^T becomes X tensor X. Every X in one group has image in the same subspace of dimension u ≤ min(B,76). Each reshuffled block preserves the symmetric and antisymmetric sectors separately. The total ranks are therefore bounded by R u(u+1)/2 and R u(u−1)/2. Reshuffling preserves the Frobenius norm. Sum the squared discarded singular values of both blocks and take a square root. The full block norms reconstruct 148.45436357815242. Even allowing the entire error budget in a single sector requires symmetric rank ≥ 2,898 and antisymmetric rank ≥ 2,822. For example (31,14,10) fails this test at 20.3177 mHa despite F=310. The two sector residuals can be added in quadrature. Combine that result with the original rank test by taking the larger bound.

**Trace witness.** For M positive semidefinite, Y=M^(1/2) X M^(1/2) has rank at most B. Cauchy–Schwarz on its nonzero eigenvalues gives tr(MX)² ≤ B tr(MXMX). With diagonal M=diag(m), m≥0, and z=pack(M), this is the linear inequality

    <zz^T − B diag(m_i m_j), G_fit> ≤ 0.

A positive inner product with the target divided by the matrix's Frobenius norm lower-bounds the fit error. The vector in witness.json for B=9 gives 110.984 mHa. Since the trace inequality for B=9 also holds at any smaller rank, all B≤9 fail regardless of C, group count, angles, or offsets. At B=10 this search finds only 11.445 mHa. Passing a necessary test does not construct an approximation. The code checks the full witness matrix directly near the threshold. All spectral computations are numerical double precision, without interval certificates.

## Fresh training and failed directions

The only external numerical training inputs are the official integrals and symmetry shift. The raw parser rechecks the supplied digests and keeps the scorer's float32 rounding of the two-body integrals. The native run used the RTX 5050 Laptop GPU and PyTorch cu128. Initial orbitals come from local perturbations of orbital coordinates and pairs, with a balanced subset when B<76. Initial weights come from ridge regression against spectral roots of G. A preconditioned, sphere-constrained L-BFGS iteration minimizes one quarter of the squared Gram residual. The continuous errors below were re-evaluated in float64. The wider trials used different step budgets, so these rows do not isolate the effect of group count.

| R × B × C | A | Unquantized e2 in mHa |
|---|---:|---:|
| 2 × 474 × 210 | 1024 | 9.096 |
| 3 × 316 × 139 | 1024 | 13.502 |
| 4 × 237 × 105 | 1024 | 18.647 |
| 6 × 158 × 70 | 1024 | 26.983 |
| 9 × 105 × 46 | 1021 | 42.288 |
| 10 × 94 × 38 | 1016 | 52.942 |
| 12 × 79 × 32 | 1024 | 65.523 |
| 15 × 63 × 26 | 1021 | 77.655 |
| 16 × 59 × 24 | 1020 | 85.123 |
| 30 × 31 × 13 | 1006 | 142.212 |

We also trained the first three distinct ten-bit shapes in the filtered cost ranking. At (58,11,5), (58,12,5) and (58,13,5) the continuous errors were 1,122.31, 830.79 and 572.43 mHa. They have only 290 total factors. The rank tail leaves almost no room for errors from sharing orbitals. This is a finite search and not a universal exclusion of these shapes.

For the five highlighted shapes the quantization tests cover 6, 7 and 8 bits. The solver uses a signed Givens chart, projected straight-through updates, fixed-word reoptimization and a discrete one-word neighborhood with a full residual recheck. The joint CUDA objective differentiates through the full decoded Hamiltonian, the eigenvalues, both norm errors, the SOS gap and the effective normalization. It recomputes the Hungarian assignment at each objective call. The derivative is local to the current assignment and to smooth eigenvalue branches. Rounding uses a straight-through surrogate. The offset and weight QP is a local ridge step followed by full evaluation. Only the exact official tensor routine decides whether an NPZ may reach compilation. No circuit is assembled from a rejected table.

For a fixed two-body chart let Q be an orthonormal basis containing its packed projector rows. Every possible two-body Gram then lies in the range of G ↦ QQ^T G QQ^T. The projection residual is a lower bound even for unlimited C and unrestricted coefficients. At (15,63,26), seven bits, this bound is 115.753 mHa. Optimizing offsets or weights alone cannot rescue those directions. A changed chart would require a new check.

## Quantized results for the proposed shapes

All entries in the three error columns are measured two-body errors in mHa using the official angle-word function after joint fitting. The projection column is a lower bound with those particular seven-bit directions held fixed. The two preparation columns use seven bits and five words per batch.

| R × B × C | 6 bits | 7 bits | 8 bits | 7-bit projection floor | T_heur | Q_total |
|---|---:|---:|---:|---:|---:|---:|
| 10 × 94 × 38 | 334.750 | 183.148 | 129.604 | 106.869 | 5374 | 405 |
| 12 × 79 × 32 | 378.504 | 194.374 | 144.437 | 107.599 | 4987 | 404 |
| 15 × 63 × 26 | 388.954 | 211.895 | 142.712 | 115.753 | 4576 | 386 |
| 16 × 59 × 24 | 431.058 | 207.170 | 151.315 | 105.930 | 4538 | 386 |
| 30 × 31 × 13 | 512.720 | 262.148 | 197.016 | 129.120 | 3674 | 623 |

All 15 errors in the table exceed the 20 mHa limit. The smallest measured value among these joint fits is still more than six times the threshold. Only accepted numerical inputs reached chemistry compilation. The compiler tests in the development directory used separately labeled synthetic arrays.

## How the selected fit crossed the gate

The larger basis at (3,316,139) permits a better continuous fit within the same address budget. After a nonnegative Procrustes warm start, the fit penalizes a smoothed column L1 norm and then the excess of its square over the squared trace. The last continuous checkpoint has e2 = 16.550 mHa. The offsets are minimized against the convex SOS-gap expression, with eigenvalue smoothing only during fitting. Set p_r = o_r / ||o_r|| and apply W'_r = W_r + (s−1)(W_r p_r) p_r^T, o'_r = o_r/s. This leaves W_r o_r unchanged. Choosing s from the remaining squared-offset energy moves the gap to 3.914940 without changing the absorbed one-body matrix. At 12 bits the resulting e2 is 20.167577 mHa.

For the final weight update we project the negative two-body gradient along the copy-space complement I − p_r p_r^T. This gives dW_r o_r = 0 identically. Set X to the packed factor matrix, D to its change and R0 = X^T X − G. The quadratic step length is −2 <X R0,D> / ||X^T D + D^T X||². The next measurement includes the omitted second-order tensor. One step moved e2 to 19.716354 mHa and kept e1 at 3.306386 mHa. The triangle slack is 5.414108 Ha and the positive eigenvalue sum is 1.608278 Ha. These numbers account for the difference between the measured effective normalization and the 46.78618 floor.

## Full-XOR compiler

Each loader XORs the next padded batch against its predecessor. The first predecessor is zero. The compiler constructs an algebraic normal form in 3+7 and 4+6 splits, removes the pure terms and eliminates linearly dependent target functions. Within each output group the high rows constrain a binary subspace of low functions. For every possible fan, compute the compatible low kernel. A Walsh transform counts how many two-dimensional low subspaces become available on dropping one constraint. Independent low pairs sharing an output fan are collected before singles. Exact binary elimination determines the two high masks. Each product (y+g)(z+h) supplies yh+zg plus the pure terms yz and gh. Those terms are canceled in the monomial caches. A second construction applies fast_meet to narrow panels, and each resulting mixed tensor is checked by explicit reconstruction. The cheaper complete plan wins. A successful narrow-panel search need not translate to any circuit savings.

A multi-target product uses a dedicated clean ancilla. After fanout the compiler applies HMR and a measurement-conditioned CZ before restoring the linear controls. The proof reads the serialized circuit, assigns each incoming word bit a distinct formal variable and checks all 1,024 selection states in parallel. Every independent measurement sign must have zero net coefficient. It rejects any use of word bits as controls, any unapproved instruction and any changed selection, scratch or output bit. A second evaluator verifies the same files using the consequence of never reading a word. The mutations include a pair of canceling illegal controls, bad XOR bits, dirty ancillas, address changes and phase errors. They exercise the local proof checker, not Google's stochastic acceptance rate.

## Scope and eligibility

The chemistry-only ZIP is a local verification artifact. It is not a complete three-task Kaggle entry. This study makes no live leaderboard claim. No files were uploaded. Source and attribution are provided under Apache-2.0. The official integrals, scorer and kickmix module are external prerequisites and keep their original terms. A local digest attributes a generator requirement to the host discussion, but direct retrieval of [discussion 768065](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065) failed. The [competition description](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/) treats licensing, reproducibility and documentation as separate conditions. Only the organizers can determine prize eligibility. The isolated replay used the same host. Cross-machine portability remains untested.


## Further precision reduction

The 12-bit table above served as a separate fallback. For the selected 10-bit table, we returned to the continuous sparse checkpoint and rounded its signed Givens chart directly. We first optimized W for 540 iterations, alternated local integer-word changes with 425-step refits, then used a stronger squared L1 penalty and fresh offset minimization before applying the rank-one gap correction. An initial additional GPU polish exhausted memory under concurrent load. Reducing the row batch from 128 to 32 let the retry complete. A reverse pass through the tree moved every angle to its signed interval by propagating signs to ancestors. The numerical gate was rerun on the actual resulting table. In the 10-bit trial the first four sparse cycles produced 20.6714 mHa after gap calibration. Five more cycles and a fresh offset solve reduced the two-body error to 19.3994 mHa before compilation. The exact stages and iteration counts are in selected.py, roundwide.py, discrete.py and ten.py.

At five 10-bit words the complete 4+6 cache and dedicated fanout wire would need 129 qubits. The compiler defers high monomial 63. It handles the first 62 high rows, clears high monomial 62 and uses that wire for 63 via the product of 31 and 32. The residual high row costs at most 15 additional products, one for each nonconstant low monomial. This schedule fits 128 qubits with no borrowed word control. Negative cases reuse a copy of the exact post-circuit symbolic state and append a freshly parsed gate sequence to that state. All 16 appended corruptions per loader are rejected. Only the original unmutated circuits are written to the submission.

## Replay evidence

Recompiling in a fresh directory from the measured checkpoint and compiler files matched all 15 circuit hashes and the submission NPZ hash. See replay_evidence.json.

The isolated native replay began without any numerical checkpoints. Of 8 checked stages, 8 matched bit for bit. The final NPZ matched. See cold_evidence.json for the raw digests. This is a same-host test.
