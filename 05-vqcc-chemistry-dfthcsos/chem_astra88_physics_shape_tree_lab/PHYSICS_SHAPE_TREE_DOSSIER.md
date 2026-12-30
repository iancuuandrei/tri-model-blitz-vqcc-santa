# FeMoCo physics, shape and Givens-tree lab #88

**Keep the cold-start 7-bit route for compact loaders.** Both frozen one-body targets admit six-bit words below 20 mHa. A separate, uniformly six-bit construction passes full chemistry with 3,002 addresses. Its resource cost already exceeds 74 billion before loading. The compact six-bit dictionaries in this study miss chemistry even after lifting all copy and group restrictions on their weights.

**Changing the tree costs angle accuracy.** The concentrated tree cuts the largest follower stiffness by about 42%. It gives a worse two-body fit after the matched short CPU recovery. Exact reordering on the existing #78 topology preserves chemistry. The new topologies require fresh fitting. None of the 42 frozen product-code projections passed. No circuit record, salt verification, GPU measurement or upload is claimed.

**Useful outputs.** The [37-copy table](scaled_submission_base_11_127_37.npz) and [42-copy table](scaled_submission_base_11_127_42.npz) reduce normalization by 0.07498 and 0.08487. [The ten-follower variant](f10_onebody_retained.npz) preserves all 88,380 binary checks and improves one-body error modestly. [The unconstrained one-body variant](f10_onebody_unrestricted.npz) frees 8.47 mHa. Its old compression plan cannot be assumed.

## V8-OMEGA priorities

The following frontier is exact for a **specified screen**. Require a constructed continuous error ≤20 mHa using the four projected #78 families below. Minimize H16 and maximize the integer budget below 243.73M at λ_eff = 46.935. This leaves 3 distinct price points. The ordering for GPU work is a recommendation. Only fresh training and circuit construction can determine the winning shape.

| Shape | A | H16 | Upper mHa | Max CCX/pass |
| --- | --- | --- | --- | --- |
| 9/127/48 | 1219 | 77 | 19.330 | 3082 |
| 10/127/43 | 1346 | 85 | 19.190 | 3090 |
| 11/127/35 | 1473 | 93 | 18.822 | 3288 |

1. **10/127/43** first. Its 85 banks and 3,090-CCX limit are a useful compromise. The supplied 14.29 mHa running fit would leave 13.99 mHa in quadrature. I did not inspect the live run. Compare matched hard-lock trials on the original tree and #79 before using the concentrated tree.
2. **11/127/35** as the cost experiment. Start from the clean 37-copy factorization and pass through 36 copies. The untrained 35-copy projection is 18.822 mHa. Recover continuous accuracy before spending a long integer run. The 36-copy bridge measures 15.430 mHa and permits 3,240 CCX.
3. **9/127/48** as the address-reduction experiment. It fits 77 banks and retains a 19.330 mHa continuous witness. Shrinking straight to 45 gives 26.664 mHa under this projection. No successful compact nine-group grid was established.

### Direct checks on the short list

I materialized the three frontier points and two additional shapes, applied 12 conditional PSD block sweeps and checked the resulting continuous factors with the official vector evaluator. These use exact one-body eigenvectors. Two further probes keep the #78 37-copy seven-bit two-body directions, reduce C, refit weights and rebuild one-body words. Those use the official integer evaluator. The SVD column is measured before the sweeps. These checks are independent of the four-family screen above. The new copy frame raises λ_eff substantially, so the 46.935 budget table cannot be applied to these probes as measured scores.

| Shape | Directions | SVD e₂ | Refit e₁ | Refit e₂ | λ_eff | Archive |
| --- | --- | --- | --- | --- | --- | --- |
| 10/127/43 | continuous | 19.190 | 0.000 | 16.082 | 64.647046687 | [probe](probe_10_127_43.npz) |
| 11/127/35 | continuous | 18.822 | 0.000 | 16.418 | 63.280900358 | [probe](probe_11_127_35.npz) |
| 9/127/48 | continuous | 19.330 | 0.000 | 17.143 | 65.429781592 | [probe](probe_9_127_48.npz) |
| 9/127/45 | continuous | 26.664 | 0.000 | 21.926 | 65.306855491 | [probe](probe_9_127_45.npz) |
| 11/127/36 | continuous | 15.430 | 0.000 | 14.318 | 63.345214103 | [probe](probe_11_127_36.npz) |
| 11/127/36 | frozen 7-bit | 21.037 | 11.642 | 20.239 | 62.543542115 | [probe](probe_11_127_36_frozen.npz) |
| 11/127/35 | frozen 7-bit | 23.634 | 11.707 | 21.940 | 62.480802375 | [probe](probe_11_127_35_frozen.npz) |

Use the [probe receipts](probes88.json) to distinguish the continuous fit from hard locking. A continuous probe contains U, W and the stored identity offsets. The frozen variants also contain words and the actual tree.

The [extended 36-copy test](extended36.json) keeps all two-body angles fixed. After another 110 PSD sweeps, a copy rotation and fresh one-body quantization, the official result is 11.563378/20.184199 mHa at λ_eff = 54.054113947. Its chemistry verdict is **FAIL**.

The transferable threshold is the measured fit after locking. For comparison, the #78 corrected continuous values for A/B/C/D are 11.2764, 11.9056, 13.1889 and 12.5221 mHa. Their best short probes were 19.8643, 21.9555, 24.3809 and 21.1103 mHa. Only A and D have the two supplied deep bases here. The archived 14/95/31 and 11/111/37 controls reached 16.33 → 25.08 and 16.67 → 24.28 mHa. The supplied 28/63/24 pass is outside both limits. These historical figures provide context only.

## 1. Tree and scheduling experiments

[Batch comparison](comparison88.html) · [Per-edge sensitivities](edge_sensitivities.csv) · [Scalar derivatives](scalar_edge_sensitivity.csv) · [Finite differences](gradient_checks.csv) · [Stiffness tree](optimal_stiffness_tree.npy) · [Low-rounding tree](optimal_lowquant_tree.npy)

Rows are independently normalized. Use the symmetric isometric packing with off-diagonal weight √2, pᵢ = pack(uᵢuᵢᵀ), G block diagonal with blocks wwᵀ, R = PᵀGP − M and aᵢ = ΣⱼGᵢⱼpⱼ. For the split tangent v = ∂uᵢ/∂θ, A = ‖v‖² is the mass of its input branch. With d = pack(uᵢvᵀ + vuᵢᵀ), the derivative of the tensor is aᵢdᵀ + daᵢᵀ. Its exact squared Frobenius norm is

    H₂ᵢₖ = 4 ‖aᵢ‖² A + 2(aᵢᵀd)²
    H₁ᵢₖ = 2 λᵢ² A
    ∂‖R‖/∂θᵢₖ = 2 dᵀR aᵢ / ‖R‖

H₁ uses the ideal assigned eigenvalue on the one-body rows. S = √H is in Ha/rad. Batches sum H over independent row angles, in Ha²/rad². These are Jacobian norms, with the residual-dependent Hessian term excluded. Per-row arrays are stored under trees/ as S1 and S2. Across 30 central differences, the largest tensor and scalar discrepancies were 4.56e-11 and 8.62e-13.

All 75 split slots are eligible. The search compares a star, norm-ordered star, binary, balanced and weighted hierarchies, a tempered weighting for shallower trees, both native trees, #79 and protected candidates. Annealing swaps compatible subtrees, including leaves, at their scheduled slots. It searches both topology and batch membership. The five-bit signature pattern comes from #79. The concentrated search penalizes total and peak tail mass and rewards the first 15 splits. The nearest-grid search uses weighted squared sine error and reranks on the full physical tensor. The two selected files are best in this finite joint tournament. Global optimality is unproved.

| C | Tree | B0–2 share | Max tail | Σ tail | Σ B12–14 | Raw e₂ | Locked e₂ | Refit e₂ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | #79 | 62.41% | 24.845 | 135.935 | 26.147 | 254.651 | 73.151 | 50.628 |
| 42 | Concentrated | 67.16% | 14.401 | 120.691 | 28.365 | 280.704 | 79.530 | 55.203 |
| 42 | Low rounding | 60.03% | 21.966 | 146.871 | 16.418 | 243.055 | 74.424 | 53.770 |
| 37 | #79 | 62.37% | 25.684 | 141.579 | 27.481 | 253.068 | 74.625 | 50.579 |
| 37 | Concentrated | 67.23% | 14.929 | 125.478 | 29.772 | 295.391 | 79.405 | 54.791 |
| 37 | Low rounding | 60.08% | 22.706 | 152.497 | 16.607 | 247.651 | 73.069 | 52.337 |

All error columns above are mHa on the same #78 corrected continuous inputs. The 14-wave CPU schedule freezes high curvature, grid-confident angles first. Between waves it minimizes a coupled tangent approximation with kernel (aaᵀ) ⊙ (uuᵀ), six inner L-BFGS iterations per wave. Then 15 block-coordinate PSD fits whiten the current projector Gram, retain the leading C positive eigenmodes and align the copy frame. Final offsets and one-body words are recomputed. The official angle evaluator checks both direct and final words. This short solver differs materially from #78’s full 320-wave nonlinear training. Its e₂ values cannot be compared as equal-budget improvements to the 17.304/18.968 mHa deep bases.

Individual longer searches reached 233.793 and 241.884 mHa on C = 42 and 37. Their extra errors after subtracting the continuous residual in quadrature were 233.521 and 241.559 mHa. #79’s historical 231.520 was an extra-error measurement on #74. No improvement over that figure was established.

### Sign proof and the cost of a new topology

For canonical signed bins −32 through 31, the top two bits match. Start the backward mask propagation at zero. At each split the child masks agree, so a change of gauge cannot negate a payload word. Merge by XOR with the unit vector for the current lane. At the root only a whole-row sign remains. Every path from root to leaf has the same lane XOR. Consequently all leaf depths must have the same parity. Both #78 base trees have depths 5, 6 and 7. A mere commuting reorder of either tree cannot give this certificate.

For each selected tree, all 75 edges and all 14 adjacent transitions satisfy the structural check. The replay covers all 32 masks on 1,473 physical rows plus 65 stress rows per tree. The largest signed component errors were 1.22e-15 and 1.22e-15. Each mask also went through the full official evaluator. Algebraic invariance is exact. The largest absolute FP64 metric drift was 5.68e-14. The two sign-test tables are re-encodings and fail chemistry. See [42-copy mask receipts](sign_stiffness_42.json) and [37-copy mask receipts](sign_lowquant_37.json).

The independent full-schedule permutation keeps each branch's split order. The largest signed component differences were 7.77e-16 and 8.05e-16. Official e₂ remained 17.304366 and 18.967807 mHa. The 42-copy concentrated re-encoding instead measures 268.306263 mHa before any lock. The 37-copy value is 274.865169.

### Frozen locks and a conditional impossibility result

For n adjacent terminal deltas, keep the first 5(14−n) angles frozen. The remaining splits partition the orbitals into disjoint live branches. Every suffix preserves the squared amplitude inside each branch, and keeps any singleton amplitudes fixed. Project the symmetric-pair space onto the orthonormal normalized identities of those branches plus the off-diagonal pairs between singletons. Write B for this isometry. With fixed weights, BᵀRB is invariant under every suffix and its Frobenius norm lower-bounds e₂. Permuting complete rows together with their weights within a group preserves the same bound.

For four locks the concentrated tree alone forces at least 140.110 and 132.513 mHa for 42/37 copies. At eight locks the figures are 74.344 and 74.751. The #79 four-lock bounds are 133.797 and 135.473, falling to 74.774 and 73.165 at eight. The bounds exclude every suffix depth 1–12 on the concentrated tree, 1–11 on #79 with 42 copies, and 1–12 on #79 with 37 copies. Prefix edits, weight refits or joint retraining change the premises. See [all 120 restrictions](prefix_bounds.csv).

| C | Chart | 1×22/6 | 1×30/6 | 2×16/12 | 4×16/12 | 4×22/6 | 4×30/6 | 8×16/12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | tree79 | 267.607 | 265.600 | 275.793 | 295.076 | 478.062 | 457.874 | 399.709 |
| 42 | stiffness | 291.863 | 290.336 | 309.337 | 328.187 | 504.129 | 485.697 | 416.031 |
| 42 | terminal | 24.594 | 21.020 | 30.915 | 52.915 | 155.416 | 145.870 | — |
| 37 | tree79 | 266.454 | 266.071 | 280.219 | 294.554 | 454.476 | 439.262 | 375.090 |
| 37 | stiffness | 289.813 | 289.426 | 318.478 | 335.197 | 477.690 | 464.606 | 399.425 |
| 37 | terminal | 24.172 | 21.758 | 28.017 | 45.641 | 146.309 | 137.579 | — |

The table gives official e₂ in mHa. A dash means untested. The [showdown](tree_lock_showdown.csv) includes e₁, gaps, file hashes, edits and all controls. The sign-safe comparisons use source-order product-code projection with the same basis seed and one trial. The terminal experiments keep the original topology, group disjoint terminal splits by low paired cost, then use two within-group swap sweeps and three projection trials, with grid recovery for single 30/6. The M16 gauge is seeded with 6174. No weight or unrestricted prefix repair is applied to those projections. The #85 successes included extensive subsequent recovery. They remain historical controls.

Every projected transition was reconstructed from a bank intercept and its low and output factors over F₂. [Independent rank replay](lock_rank_checks.csv) confirmed the requested widths on all 130 transitions. Nominal prices 183, 149 and 173 CCX identify the three #85 code families. No new gate count is certified. The compact records under lock_tables/ carry the actual words, tree, order and P. Recover W by applying the stored order after subtracting 76 on the two-body rows, with the source offsets unchanged. The earlier #85 recovered controls were 19.6570/19.9926 mHa for two 16/12 locks and 17.0125/19.6947 mHa for one 22/6 lock on 42 copies.

## 2. Six-bit feasibility and the scope of the bounds

The [six-bit audit](brot6_audit.json) separates three questions. The first pair of columns below is an isolated one-body experiment, using six-bit words for the first 76 rows with the two-body vectors decoded from the passing seven-bit inputs. The official vector evaluator therefore sees the original h′. The later columns are uniformly six-bit fits from continuous cold-start factors. Each fit builds its own new h′.

| Copies | Frozen h′ e₁ | Control e₂ | 6-bit raw e₂ | 6-bit locked e₂ | 6-bit refit e₂ | Refit e₁ | Span floor e₂ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 19.158 | 17.304 | 476.235 | 153.770 | 104.912 | 42.462 | 61.384 |
| 37 | 19.191 | 18.968 | 517.931 | 155.580 | 102.275 | 38.770 | 58.284 |

For each fixed h′, ten trees were annealed with eigenvalue-squared weights. The two best direct rounders entered conditional locking and coordinate sweeps. Deeper schedules reached 19.157559 mHa in [82 waves](deep6_42_0.npz) and 19.191428 mHa in [110 waves](deep6_37_1.npz). The integer step is π/32. Both trees pass the five-lane structural check. The maxima over 32 sign assignments are below 10⁻¹⁴. These are constructive upper bounds on the best one-body error, with no claimed global minimum. Re-encoding the entire frozen table at six bits on those same trees gives 563.702 and 581.821 mHa two-body errors. See [the distinct official evaluations](one6_validation.json).

For fixed decoded two-body directions, form Q by a thin QR of the packed projector columns. Every admissible two-body tensor has both ranges in span(Q). The distance to the larger unconstrained space of all QZQᵀ is √(‖M‖² − ‖QᵀMQ‖²). Even retaining extra orthogonal columns from a rank-deficient QR is conservative in exact arithmetic. The reported double-precision QR residual and orthogonality errors are below 6 × 10⁻¹⁴. This rules out weight-only rescue of the two measured dictionaries at numerical precision. Other directions remain possible.

For fixed J = 5, moving to six bits reduces the Givens charge from 1,950 to 1,650. Total non-loader T is 6,139 and 6,635 for 37/42 copies. Q is 400 and 402. J = 6 has 13 loaders and Q of 406 and 408. All sign certificates here concern J = 5.

### A uniform six-bit counterexample

[Witness table](sixbit_witness.npz) · [Official receipt](witness.json) · [Construction](witness88.py)

Use the 76 basis vectors and all 2,850 normalized pair sums. On any ordered binary split tree their nonzero branches require only θ = π/4 or π/2. The actual words are 0, 8 and 16. Their projectors span the real symmetric matrices. To represent X, give pair (i,j) coefficient 2Xᵢⱼ and subtract Xᵢⱼ from each corresponding diagonal coefficient, starting from Xᵢᵢ.

Use the leading 335 positive spectral factors of M. Regress the off-diagonal entries of H₀ onto those factors, with ridge 0.002. Scale the remaining off-diagonal matrix to Frobenius norm √0.002 and add it as one extra factor. Its offset cancels that remainder exactly. This adds at most 2 mHa to the two-body residual by the triangle inequality. The new h′ is diagonal, so the one-body rows are the coordinate basis.

The official angle-word evaluator on 1/2926/336 gives e₁ = 2.532e-11 mHa, e₂ = 9.484712 mHa, Λ = 4070.498270055, E_gap = 685.332342101 and λ_eff = 2260.444161385. All chemistry gates pass. With Q = 490 and T_nl = 67,276, even zero-cost loading gives 74,516,084,286.65. This falsifies a universal six-bit prohibition. It leaves feasibility inside the compact atlas unanswered. A permanent F-CHEM-23 closure would overstate the evidence.

## 3. Exact resource and capacity atlas

[All shapes](shape_pareto_atlas.csv) · [Rank frontier](frontier.csv) · [Frontier including RB²](capacity_frontier.csv) · [Enumeration audit](shape_checks.json)

All 276,821 positive integer shapes with 33 ≤ B ≤ 191, RB ≤ 1,724 and RC ≤ 512 are included. C can exceed B under the official factorization loader. SpinFreeData_V1 was called directly at N = 76, χ = 10, β = 7 and J = 5. H16 and H32 count nonempty banks including the reference bank. Mixed counts exclude bank zero. A = 1,473 therefore gives 93/47 total and 92/46 mixed. Q assumes a 128-qubit loader with exactly ⌈log₂ A⌉ selection bits. The no-ancilla column is the preparation-dominated lower end. The two Q conventions differ on 2,189 small shapes.

For a strict target T, at λ_eff = 46.935, compute floor(((1000 T − 1) div (46935 Q) − T_nl)/2). Both neighboring integers were checked for each shape and each goal. The ideal columns use the optimistic 46.78617959252637 bound. No universal measured λ is presumed. Target headers below are in millions, each cell is the maximum integer CCX per pass. The last columns give a lower bound and a constructed upper bound on continuous e₂ in mHa.

| R/B/C | A | RB² | RC | H16 | H32 | Q | T_nl | 243.73 | 220 | 200 | 190 | Lower | Upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11/127/42 | 1473 | 177419 | 462 | 93 | 47 | 407 | 6935 | 2912 | 2290 | 1767 | 1505 | 2.004 | 11.276 |
| 11/127/37 | 1473 | 177419 | 407 | 93 | 47 | 405 | 6439 | 3191 | 2567 | 2041 | 1778 | 3.806 | 12.522 |
| 11/127/36 | 1473 | 177419 | 396 | 93 | 47 | 405 | 6341 | 3240 | 2616 | 2090 | 1827 | 4.321 | 15.430 |
| 11/127/35 | 1473 | 177419 | 385 | 93 | 47 | 405 | 6245 | 3288 | 2664 | 2138 | 1875 | 4.925 | 18.822 |
| 10/127/43 | 1346 | 161290 | 430 | 85 | 43 | 405 | 6641 | 3090 | 2466 | 1940 | 1677 | 2.893 | 19.190 |
| 10/126/43 | 1336 | 158760 | 430 | 84 | 42 | 405 | 6639 | 3091 | 2467 | 1941 | 1678 | 2.893 | 49.258 |
| 10/128/43 | 1356 | 163840 | 430 | 85 | 43 | 407 | 7081 | 2839 | 2217 | 1694 | 1432 | 2.893 | 19.190 |
| 9/127/45 | 1219 | 145161 | 405 | 77 | 39 | 405 | 6422 | 3200 | 2575 | 2049 | 1786 | 3.895 | 26.664 |
| 9/127/48 | 1219 | 145161 | 432 | 77 | 39 | 405 | 6658 | 3082 | 2457 | 1931 | 1668 | 2.828 | 19.330 |
| 12/111/36 | 1408 | 147852 | 432 | 88 | 44 | 405 | 6194 | 3314 | 2689 | 2163 | 1900 | 2.828 | 1180.380 |
| 12/112/36 | 1420 | 150528 | 432 | 89 | 45 | 405 | 6628 | 3097 | 2472 | 1946 | 1683 | 2.828 | 1055.753 |
| 11/111/39 | 1297 | 135531 | 429 | 82 | 41 | 405 | 6172 | 3325 | 2700 | 2174 | 1911 | 2.927 | 1180.205 |
| 11/111/37 | 1297 | 135531 | 407 | 82 | 41 | 405 | 6000 | 3411 | 2786 | 2260 | 1997 | 3.806 | 1180.285 |
| 14/95/31 | 1406 | 126350 | 434 | 88 | 44 | 405 | 5744 | 3539 | 2914 | 2388 | 2125 | 2.763 | 2697.697 |
| 16/95/27 | 1596 | 144400 | 432 | 100 | 50 | 405 | 5730 | 3546 | 2921 | 2395 | 2132 | 2.828 | 2698.546 |
| 16/96/27 | 1612 | 147456 | 432 | 101 | 51 | 405 | 6164 | 3329 | 2704 | 2178 | 1915 | 2.828 | 2654.884 |
| 15/95/29 | 1501 | 135375 | 435 | 94 | 47 | 405 | 5751 | 3535 | 2911 | 2385 | 2122 | 2.731 | 2697.975 |
| 20/79/21 | 1656 | 124820 | 420 | 104 | 52 | 406 | 5196 | 3797 | 3174 | 2649 | 2387 | 3.262 | 4054.667 |
| 20/80/21 | 1676 | 128000 | 420 | 105 | 53 | 406 | 5618 | 3586 | 2963 | 2438 | 2176 | 3.262 | 3888.587 |
| 24/63/18 | 1588 | 95256 | 432 | 100 | 50 | 387 | 4777 | 4320 | 3667 | 3116 | 2841 | 2.828 | 5606.878 |
| 24/64/18 | 1612 | 98304 | 432 | 101 | 51 | 390 | 5219 | 4048 | 3399 | 2853 | 2580 | 2.828 | 5483.999 |
| 28/63/15 * | 1840 | 111132 | 420 | 115 | 58 | 387 | 4719 | 4349 | 3696 | 3145 | 2870 | 3.262 | — |
| 28/63/24 * | 1840 | 111132 | 672 | 115 | 58 | 390 | 5885 | 3715 | 3066 | 2520 | 2247 | 0.371 | — |

The two starred shapes exceed A = 1,800. The 24-copy one also exceeds RC = 512. They are separate cost checks. At fixed copies the 111 → 112 jump adds 434 T on 12/36, 95 → 96 adds 434 T on 16/27, 79 → 80 adds 422 T on 20/21 and 63 → 64 adds 442 T plus three Q on 24/18. Exact QROAM and persistent register costs matter at the power-of-two boundaries.

The paired ERI matrix is 2,926 × 2,926, shifted using the verifier’s float32-rounded S. Its PSD rank-r lower bound includes the squares of all negative eigenvalues and omitted positive eigenvalues, with r = R min(B,C). The rank-289 floor is 20.187308 mHa. Rank 290 permits 19.858426 mHa. The negative tail alone costs 0.297650 mHa. A second bound unfolds one orbital and uses mode rank ≤ min(76,RB). Exactly 63,878 shapes survive both necessary tests. The rank-only Pareto comparison minimizes Q, T_nl and H16 while maximizing r. It leaves 35 rank-possible rows. Adding larger RB² as a separate objective leaves 52,360. RB² is an empirical proxy.

For each shape, the constructive check projects the #78 A, B, C and D continuous factors onto retained orbital-projector spans in each group. It ranks atoms by the exact solo-deletion estimate, rotates copy axes by the local SVD, truncates copy and group prefixes and pads unused slots with zero coefficients. It evaluates ‖M‖² − 2 tr(YMYᵀ) + ‖YYᵀ‖² including cross-group terms. The lowest of the four feasible errors supplies the upper column. At the four original shapes the corresponding anchor errors agree with the source reports within 10⁻⁶ mHa. 1,525 shapes have an explicitly constructed continuous e₂ ≤20 mHa. Large errors for smaller B show how poorly simple deletion transfers. They do not prove the shape fails after retraining. Neither bound certifies the discrete chemistry of a new shape.

## 4. One-body and normalization headroom

The official Hungarian assignment maximizes absolute overlap. With a unique assignment any signed row permutation just reindexes the same projectors and eigenvalues. On f10 the original, shuffled and sign-flipped tests all gave 19.723909 mHa. The permutation freedom becomes useful when the destination imposes a code. I priced all 76² source-destination combinations after the actual M8 gauge using the full signed-bin syndrome trellis, then solved the linear assignment. The additive surrogate fell from 0.00231091 to 0.00139254. That projected initialization ended at 26.350429 mHa. Starting from the original locked words instead reached 19.663546 mHa while keeping 10 post-sign widths of 24. [Headroom receipt](headroom.json)

| f10 one-body experiment | e₁ mHa | e₂ mHa | Scope |
|---|---:|---:|---|
| Original | 19.723909 | 19.945673 | 10 checks per address |
| Prefix-only sweeps | 19.689236 | 19.945673 | First 15 angles writable |
| Full constrained recovery | 19.663546 | 19.945673 | 88,380 binary checks replayed |
| Free coordinate sweeps | 16.708582 | 19.945673 | No follower requirement |
| Fresh free one-body hard locks | 11.253890 | 19.945673 | Same tree and two-body rows |

### How far λ_eff can move

Let g₀ = E_upper − E_core + 113β₁ = −559.1324731485038, F = −g₀ and G = 3.914898. Let o be the native offsets, s the sums of each copy's weights and L the sums of their absolute values. H₀ is H1_THC − 113S/2 + β₁I. The rows of Y are the packed X factors. With h = H₀ − unpack(Yᵀo), g = E_gap and f = 2Λ − g,

    g = g₀ + 2 tr(h₋) + ½ ‖o‖²
    f = F + 2 tr(h₊) + ½ Σ ((L + |s + o|)² − o²)

Here h₊ and h₋ are the positive and negative parts, both PSD. Since L ≥ |s|, the last summand is nonnegative. The strict gap test gives λ_eff > √(GF) = 46.786179592526. This is a lower bound. Attainment is unproved. A 0.15 reduction from any of the three controls is impossible.

A stronger fixed-Gram bound follows by taking 0 < t ≤ F/G and a symmetric certificate −2I ≤ Z ≤ (2/t)I. Then gf ≥ G[f+t(g−G)] and 2 tr(h₊)+2t tr(h₋) ≥ t tr(Zh). Dropping the nonnegative weight tax and minimizing the resulting quadratic over o gives

    λ_eff² ≥ G [ F + t (g₀ − G + tr(ZH₀) − ½ ‖Y pack(Z)‖²) ].

This depends on Y only through YᵀY. Retaining the tax and minimizing the two quadratic pieces on either side of o = −s gives the fixed-weight column. All six certificates were independently evaluated, including their eigenvalue limits. [Dual curves](dual_bounds.json) · [Certificate matrices](dual_certificates.npz)

| Input | Initial λ_eff | Gram floor | Weight floor | New e₁ | New e₂ | New λ_eff | Drop | Table |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 base | 46.934764595 | 46.897693940 | 46.903185904 | 15.542 | 19.840 | 46.849895686 | 0.084869 | [42 base](scaled_submission_base_11_127_42.npz) |
| 37 base | 46.934851107 | 46.906631847 | 46.917883108 | 17.101 | 19.909 | 46.859867517 | 0.074984 | [37 base](scaled_submission_base_11_127_37.npz) |
| 37 f10 | 46.929073971 | 46.891904201 | 46.893494279 | 11.737 | 19.987 | 46.882503751 | 0.046570 | [37 f10](scaled_submission_11_127_37_f10_sweep10.npz) |

All new rows in this table pass chemistry. The strongest observed reduction is 0.084869. The fixed-Gram certificates rule out 0.05 without changing the reconstructed tensor. The new fits explicitly change it. For each copy j scale its weights by √(1+dⱼ) and set its offset to zⱼ/√(1+dⱼ), so h remains H₀ − Yᵀz. The squared e₂ is exactly quadratic in d with kernel (YYᵀ) ⊙ (YYᵀ). The optimization uses regularized solves and a scalar Newton correction to restore the gap. It then rebuilds the one-body words. The resulting archives preserve the two-body angle rows. They require a new loader analysis. In particular the f10-derived scaled archive does not claim ten locks.

## Reproduction and limits

Run [run88.ps1](run88.ps1) from a fresh source-only directory at the same depth under sota_strike. Include the Python, C++ and PowerShell sources, notices and comparison HTML. Native Windows Python, NumPy, SciPy, psutil and g++ are required. The default script serializes the stages. Intermediate caches are reused in an existing run. The driver uses external read-only #78 solver code and cold checkpoints, the #79 tree and #85's CPU projection modules, verified against the supplied archive. [Input hashes](input_manifest.json) pin the checked FCIDUMP, fixed shifts, mathematical evaluator, costs, circuit contract and dependencies. No externally trained competitor arrays were used. The checker loads offsets as H2_I minus the sum of W and subtracts half the trace of S from H1_I.

The full official evaluator ran unchanged under an OS working-set cap. Peak measured worker RSS was 331,358,208 bytes. The conservative sum of per-worker high-water marks for overlapping jobs was 331,358,208 bytes. This is resident memory, distinct from virtual allocations. There were at most two single-lane numerical workers with OMP, MKL and OpenBLAS each set to one. Windows may create idle helper threads. [Resource ledger](resource_ledger.jsonl) records process lifetimes and high-water marks, including failed development attempts. The first control run used an incorrect offset conversion. Its receipts were replaced after matching verify.py and all three source metrics. A finite-difference check also caught a factor of two in the scalar-error derivative. The corrected derivative and tensor norms agree with all 30 probes.

The [final readback](raw_readback.jsonl) bypassed the local integral cache and recomputed six saved tables from the packaged FCIDUMP. All official metrics agreed within 10⁻¹⁰ in their native units. To recheck a single full integer table, run python -B replay88.py sixbit_witness.npz from this directory. The large raw reference caches can be rebuilt with python -B core88.py.

All lab workers exited. GPU use, WSL use, uploads and scratch KMB files were zero. The compact CSV and NPZ outputs are local research artifacts under the supplied Apache-2.0 terms and notices. No external program was killed. No sibling workspace was edited. Resource and chemistry results here do not establish full circuit admission or a new certified score.
