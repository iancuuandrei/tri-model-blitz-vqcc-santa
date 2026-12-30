<!-- SPDX-License-Identifier: Apache-2.0 -->

# FeMoCo bank transposition and two-tier loaders

**KILL for the tested route.** 0 of 840 word-changing cases cleared both raw limits. 40 grid cells reproduce the canonical input exactly. The closest changed case by the larger error was 11_f50_n7_mode1_m20_L15 with e₁ = 73.674972053 and e₂ = 54.895993821 mHa. The initial grid's smallest changed e₂ was 54.895993821 mHa.

The replayed #134 reference remains the verified benchmark at 3597 CCX/pass, Q = 128 in the circuit and 259,119,820.095874 by walk arithmetic. The unchanged transposed controls both cost more. The sparse circuit fixtures do not establish an improved joint score. No submission was exported or uploaded.

Even 180 CCX per loader would cost 2,700 CCX/pass. At the replayed normalizations, the actual sub-200M thresholds average 136.12 CCX/loader on 11/127/37 and 158.97 on 15/95/29. The fixed walk costs matter.

## Why the premise fails

The 0.0888% two-body figure in #137 is for its 24/63/22 hybrid. Each batch here ties five split decisions together. Every stiff-bank choice further ties 11 or 12 different rows. The last column below gives an optimistic lower bound across all within-group permutations and all linear maps keeping each group injective, allowing a different optimum for each batch.

| R | Bottom 68% of two-body row-edge mass | Bottom 68% after batching | Rows for 98% | Clustered banks for 98% | Per-batch lower bounds for 98% |
|---|---:|---:|---:|---:|---:|
| 11 | 0.256580% | 2.449943% | 420–1105 | 79–109 | 49–99 |
| 15 | 0.186742% | 1.627475% | 309–1057 | 64–106 | 43–89 |

## Address geometry

Use h = a & 127 and ℓ = a >> 7. The public-address permutation is a′ = 16h + ℓ, an invertible cyclic rotation of 11 wires. The compiler brackets the loader with inverse linear networks. Both combined cost zero Toffolis. For B = 127 set d = 1, and for B = 95 set d = 33. Define t = 76 − d r + b. Exactly h = t mod 128 and ℓ = r + floor(t/128), including negative carries. For fixed r, h is injective and inverse b = (h − 76 + d r) mod 128 exists iff b < B. The first 76 rows use ℓ = 0. The proposed modulo-B wrap does not implement this carry.

Taking ℓ equal to a constant group label throughout each interval is impossible for a nonzero linear projection. For each k from 1 to 11 there is an adjacent pair inside one group whose XOR is 2ᵏ−1. These independent differences span all 11 bits. A projection constant inside each group would annihilate them all. A second proof fixes the bank count. Every nonzero low-seven-bit difference occurs between two addresses inside a single group. An injective h within every group must thus be invertible on the low seven bits. Each aligned 128-address slab then visits all 128 banks. All witnesses are in bounds11.json and bounds15.json. Each bank holds at most 12 legal addresses. A = 1473 has 65 banks of 12 rows and 63 of 11. A = 1501 has 93 of 12 and 35 of 11. The respective groups represented by a bank can differ.

For any such map and any K, covered mass is at most the lesser of the heaviest 12K rows globally and the sum of the heaviest min(K, group size) rows in each group, including the one-body block. This proves the lower bounds above. For unrestricted maps the weaker 16K-row bound is retained in results.json. These are necessary conditions for concentration, not chemistry impossibility proofs.

## Raw controls and actual permutation

| R | Table | e₁ mHa | e₂ mHa | Gap Ha | Λ | λ_eff |
|---|---|---:|---:|---:|---:|---:|
| 11 | original | 19.946549798190 | 19.999769651504 | 3.914912050001 | 283.248785402180 | 46.930391324586 |
| 11 | permuted | 19.946549798190 | 19.999769651504 | 3.914912050001 | 283.248785402180 | 46.930391324586 |
| 11 | q | 19.946549798190 | 19.999769651504 | 3.914912050001 | 283.248785402180 | 46.930391324586 |
| 15 | original | 19.079476080335 | 19.270926252452 | 3.914912000000 | 283.385396205155 | 46.941785655096 |
| 15 | permuted | 19.079476080336 | 19.270926252452 | 3.914912000000 | 283.385396205155 | 46.941785655096 |
| 15 | q | 19.079476080336 | 19.270926252452 | 3.914912000000 | 283.385396205155 | 46.941785655096 |

In rows11.npz and rows15.npz, perm[new] gives the old address, original holds source words, permuted applies only row moves and q also rewrites signs. Each two-body group moves the corresponding rows of W with its directions. Group order is fixed, an allowed subgroup. H2_I is unchanged. The one-body block is independently reordered and matched by the official evaluator. The #113 reverse sign transformation maps words to [−32,31] with duplicated sign. Every decoded vector agrees with its source up to global sign to 2 × 10⁻¹⁴. Both raw errors drift by 0.000000 mHa at six decimal places after both operations. Full precision deltas are in results.json.

The matching uses six deterministic starts and repeated Hungarian assignments within each legal block. A Hellinger similarity initialization is followed by reassignments using top-K coverage and log mass. Selection rewards coverage across the five fractions and small 95/98/99% counts. This is one shared heuristic permutation per shape. It has no claim to permutation optimality.

## Row and bank counts by native five-edge batch

M and edge in each rows archive are in original address order. bank is in transposed bank order. M sums five Schur entries from schur_fast.schur_numpy per two-body row and the fixed-eigenvalue Frobenius derivative 2λ²(‖du‖² + (u·du)²) per one-body row. This is a local stiffness proxy. We propagated derivatives at the actual submitted angles. An inverse chart can change orientations below exactly zero subtrees, affecting an upstream derivative even when vectors agree. The #137 chart counts are separately retained in row_K_137 and bank_K_137. No reordering of the 75 edges took place.

### 11/127/37

| j | Rows 95 / 98 / 99 / 99.5% | Banks 95 / 98 / 99 / 99.5% | Original banks 98% | Tail at K = 20 | Tail at K = 64 |
|---|---|---|---:|---:|---:|
| 0 | 896 / 1105 / 1215 / 1293 | 92 / 109 / 117 / 122 | 121 | 44.907% | 12.399% |
| 1 | 747 / 939 / 1058 / 1156 | 85 / 104 / 112 / 118 | 119 | 39.798% | 10.518% |
| 2 | 674 / 870 / 994 / 1095 | 87 / 105 / 114 / 120 | 119 | 43.601% | 10.887% |
| 3 | 535 / 769 / 934 / 1072 | 73 / 95 / 107 / 115 | 114 | 34.239% | 6.709% |
| 4 | 590 / 831 / 984 / 1110 | 78 / 100 / 111 / 117 | 115 | 37.263% | 8.001% |
| 5 | 392 / 635 / 812 / 973 | 61 / 89 / 104 / 114 | 107 | 23.361% | 4.498% |
| 6 | 452 / 685 / 851 / 995 | 65 / 92 / 105 / 114 | 112 | 22.713% | 5.137% |
| 7 | 445 / 637 / 779 / 916 | 71 / 95 / 107 / 116 | 113 | 32.021% | 6.249% |
| 8 | 423 / 656 / 834 / 992 | 65 / 91 / 106 / 115 | 108 | 26.916% | 5.037% |
| 9 | 251 / 420 / 566 / 723 | 56 / 84 / 98 / 109 | 104 | 19.319% | 3.811% |
| 10 | 496 / 720 / 873 / 1007 | 70 / 95 / 107 / 114 | 113 | 27.436% | 5.944% |
| 11 | 460 / 674 / 826 / 960 | 72 / 96 / 107 / 115 | 111 | 34.110% | 6.458% |
| 12 | 335 / 535 / 698 / 845 | 59 / 84 / 98 / 109 | 105 | 20.759% | 4.166% |
| 13 | 504 / 739 / 897 / 1035 | 68 / 95 / 108 / 116 | 115 | 30.984% | 5.665% |
| 14 | 299 / 509 / 682 / 855 | 52 / 79 / 97 / 108 | 104 | 19.543% | 3.341% |

### 15/95/29

| j | Rows 95 / 98 / 99 / 99.5% | Banks 95 / 98 / 99 / 99.5% | Original banks 98% | Tail at K = 20 | Tail at K = 64 |
|---|---|---|---:|---:|---:|
| 0 | 830 / 1057 / 1188 / 1282 | 86 / 106 / 115 / 121 | 120 | 43.112% | 10.226% |
| 1 | 707 / 933 / 1079 / 1194 | 84 / 103 / 112 / 119 | 120 | 41.425% | 9.348% |
| 2 | 593 / 784 / 910 / 1016 | 79 / 98 / 107 / 113 | 118 | 37.949% | 8.257% |
| 3 | 418 / 564 / 657 / 753 | 65 / 87 / 98 / 106 | 114 | 31.398% | 5.092% |
| 4 | 542 / 753 / 895 / 1022 | 68 / 90 / 104 / 113 | 115 | 31.990% | 5.858% |
| 5 | 399 / 538 / 645 / 759 | 67 / 86 / 97 / 104 | 116 | 34.060% | 5.602% |
| 6 | 294 / 449 / 584 / 729 | 53 / 78 / 93 / 104 | 106 | 18.144% | 3.373% |
| 7 | 380 / 547 / 666 / 775 | 60 / 83 / 97 / 106 | 109 | 26.371% | 4.273% |
| 8 | 301 / 487 / 636 / 779 | 54 / 77 / 92 / 103 | 105 | 20.563% | 3.287% |
| 9 | 512 / 712 / 848 / 975 | 69 / 89 / 101 / 110 | 114 | 31.209% | 5.906% |
| 10 | 297 / 461 / 598 / 735 | 59 / 82 / 95 / 104 | 111 | 22.891% | 4.141% |
| 11 | 279 / 408 / 495 / 578 | 57 / 76 / 88 / 97 | 107 | 24.161% | 3.658% |
| 12 | 282 / 445 / 579 / 725 | 50 / 75 / 92 / 104 | 106 | 17.286% | 3.018% |
| 13 | 380 / 568 / 709 / 835 | 56 / 79 / 94 / 104 | 109 | 23.560% | 3.513% |
| 14 | 199 / 309 / 402 / 514 | 45 / 64 / 78 / 90 | 100 | 16.173% | 1.990% |

## Direct chemistry test

880 of 880 grid cells have receipts, including 720 distinct changed refits. All reported errors use unmodified dm.evaluate_dfthc_angle_words with the checked raw FCIDUMP and fixed shifts. The input SHA-256 is e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd. The gate requires valid normalization, both errors ≤ 20 mHa, E_gap > 3.914898 and Λ > 49. All passes also satisfy the strict error inequality.

For each fraction use ceil(128f) = 20, 26, 32, 45, 64. Each batch gets its own top-K mask. Select the 7, 10, 14 or 15 batches of smallest absolute unprotected stiffness for that fraction. The exact zero-based lists are in analysis11.json and analysis15.json under stiff_ids[fraction index][j]. The subset is js in each receipt. All unselected batches use full width. There is one selected subset of each size, not an exhaustive subset search.

Each transition XORs the preceding five words into the next, starting at zero. A 7-bit duplicated-sign word has six independent bits. Dropping 2, 3 or 4 LSBs leaves 20, 15 or 10 independent bits over five lanes. We also tested 5 bits by dropping 5. On soft rows the nearest legal signed word with the previous residue is used. A later stiff row restores its source target. Mode 2 constrains the transition to the first L monomials of [0,1,2,4,8,3,5,6,9,10,7,11,12,13,14,15], including the constant. Mode 3 applies both constraints. Greedy independent rows by stiffness and exact GF(2) interpolation preserve the heaviest independent constraints. This is a reproducible projection, not a global optimum.

At L = 12 the first twelve columns interpolate all legal rows in every bank. This reproduces the source for Mode 2 and duplicates the corresponding Mode 1 projection in Mode 3. The compiler counts nonconstant terms separately. At most 11 are needed. Reused rows in chemistry.csv identify these exact duplicates by hash. Exact unchanged controls keep the already fitted source parameters.

Changed tables receive four FP64 conditional PSD sweeps of W via whitened group eigensystems, a projected density update and offset adjustment, orthogonal copy alignment, and two cycles of constrained one-body coordinate refinement and offset bending. The one-body solver freezes both endpoints of any soft constraint. Refit preserves the transition restrictions. Stiff one-body words outside those endpoints can move during refinement. A deeper refit is triggered if e₂ < 27 mHa. The screen does not optimize the two-body angles jointly or train a new representation.

| R | Mode | Batches | Best K | m | L | e₁ mHa | e₂ mHa | E_gap | Λ | λ_eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 1 | 7 | 64 | 20 | 15 | 73.674972 | 54.895994 | 4.245483 | 299.573207 | 50.255763 |
| 11 | 1 | 10 | 64 | 20 | 15 | 132.081951 | 79.919265 | 4.403531 | 311.327152 | 52.177453 |
| 11 | 1 | 14 | 64 | 20 | 15 | 341.214032 | 148.942000 | 5.196477 | 345.904151 | 59.732425 |
| 11 | 1 | 15 | 64 | 20 | 15 | 724.023017 | 279.741553 | 7.655996 | 417.091213 | 79.547992 |
| 11 | 2 | 7 | 64 | 30 | 10 | 157.097930 | 91.882463 | 4.487791 | 307.890669 | 52.377070 |
| 11 | 2 | 10 | 64 | 30 | 10 | 243.748251 | 119.127320 | 4.780170 | 321.709862 | 55.252199 |
| 11 | 2 | 14 | 64 | 30 | 10 | 591.962271 | 196.453900 | 5.996570 | 365.483186 | 65.934303 |
| 11 | 2 | 15 | 64 | 30 | 10 | 629.057149 | 225.192085 | 6.711606 | 393.392363 | 72.357056 |
| 11 | 3 | 7 | 64 | 20 | 12 | 73.674972 | 54.895994 | 4.245483 | 299.573207 | 50.255763 |
| 11 | 3 | 10 | 64 | 20 | 12 | 132.081951 | 79.919265 | 4.403531 | 311.327152 | 52.177453 |
| 11 | 3 | 14 | 64 | 20 | 12 | 341.214032 | 148.942000 | 5.196477 | 345.904151 | 59.732425 |
| 11 | 3 | 15 | 64 | 20 | 12 | 724.023017 | 279.741553 | 7.655996 | 417.091213 | 79.547992 |
| 15 | 1 | 7 | 64 | 20 | 15 | 78.338245 | 57.065798 | 4.193393 | 294.110295 | 49.487934 |
| 15 | 1 | 10 | 64 | 20 | 15 | 133.435761 | 74.763323 | 4.318771 | 298.252859 | 50.571927 |
| 15 | 1 | 14 | 64 | 20 | 15 | 406.009150 | 162.550466 | 5.409539 | 325.661262 | 59.110843 |
| 15 | 1 | 15 | 64 | 20 | 15 | 809.691775 | 317.821530 | 8.519180 | 374.642294 | 79.440000 |
| 15 | 2 | 7 | 64 | 30 | 10 | 106.235403 | 74.683786 | 4.390639 | 291.734438 | 50.423443 |
| 15 | 2 | 10 | 64 | 30 | 10 | 156.841039 | 86.182158 | 4.468648 | 293.784483 | 51.045764 |
| 15 | 2 | 14 | 64 | 30 | 10 | 460.071384 | 175.922793 | 5.863187 | 326.872464 | 61.633205 |
| 15 | 2 | 15 | 64 | 30 | 10 | 512.373779 | 216.239667 | 6.839069 | 350.220214 | 68.873707 |
| 15 | 3 | 7 | 64 | 20 | 12 | 78.338245 | 57.065798 | 4.193393 | 294.110295 | 49.487934 |
| 15 | 3 | 10 | 64 | 20 | 12 | 133.435761 | 74.763323 | 4.318771 | 298.252859 | 50.571927 |
| 15 | 3 | 14 | 64 | 20 | 12 | 406.009150 | 162.550466 | 5.409539 | 325.661262 | 59.110843 |
| 15 | 3 | 15 | 64 | 20 | 12 | 809.691775 | 317.821530 | 8.519180 | 374.642294 | 79.440000 |

The table minimizes the larger raw error among changed projections. chemistry.csv includes every evaluated cell. All metrics in the JSON are in Ha unless explicitly marked mHa.

## Deeper fixed-word confirmation

Another 26 official raw checks froze all 75 angle words on every row, including all stiff entries. We ran 24 PSD sweeps and up to eight one-body offset adjustments with official eigenvalue rematching. The tests cover the lowest-e₂ distinct changed refit in every shape, mode and subset size plus the two exact sparse circuit fixtures. The lowest e₂ was 50.508051403 mHa on 11_f50_n7_mode1_m20_L15. Passes numbered 0. All rechecks are in results.json under frozen_rechecks.

| Exact compiled sparse table | e₁ mHa | e₂ mHa | Gap Ha | Λ | λ_eff |
|---|---:|---:|---:|---:|---:|
| 1473_sparse | 26496.056804 | 4505.587517 | 191.039049 | 2452.158390 | 948.904681 |
| 1501_sparse | 30776.628435 | 4556.848768 | 184.569994 | 803.081545 | 512.233764 |

## Can a better W rescue the closest projections?

For the two strongest seven-batch Mode 1 projections, the numerical answer is no at fixed two-body words. The same holds for two Mode 2 checks. This is separate from the direct raw measurements. The table brackets the minimum in a larger model allowing arbitrary matrices within each group, removing both the PSD constraint and the copy-rank limit.

| Fixed projection | Relaxed lower estimate mHa | Relaxed candidate mHa | Raw frozen refit e₂ mHa |
|---|---:|---:|---:|
| 11_f50_n7_mode1_m20_L15 | 42.295249 | 43.119481 | 50.508051 |
| 15_f50_n7_mode1_m20_L15 | 46.265995 | 46.877774 | 53.049721 |
| 11_f50_n7_mode2_m30_L10 | 75.000077 | 75.283144 | 86.787896 |
| 15_f50_n7_mode2_m30_L10 | 64.713920 | 65.175095 | 72.087083 |

Let Pᵢ contain orthonormalized packed dyads of the rows of group i, P stack all groups and G = PPᵀ. The model Pᵀ Z P has arbitrary block-diagonal Z. The original weights form a subset. For candidate residual D = M − Pᵀ Z P, set R = blockdiag(P D Pᵀ). The normal operator F(X) = blockdiag(G X G) obeys ⟨X,F(X)⟩ ≥ λ_min(G) tr(Xᵀ X G) = λ_min(G) ‖X‖² because the diagonal blocks of G are identities. The remaining improvement in squared residual is ⟨R,F⁻¹R⟩. It is at most ‖R‖²/λ_min(G). A second bound is ‖Pᵀ G⁻¹ R P‖² because this matrix has the same block moments as D, so its orthogonal projection onto the model equals the projection of D. The smaller bound is subtracted from the squared residual with an extra 10⁻⁹ margin. dual138.py uses averaged conjugate-gradient iterates and recomputes the residual explicitly. These are FP64 diagnostics, not interval certificates. They cannot exclude a different word table. The first, weaker attempt in relax.json had loose or vacuous bounds and skipped two rank-deficient cases.

confirm138.py compared all 8,561,476 scaled pair-matrix entries with the unmodified FCIDUMP loader and shifts. Maximum absolute difference was 1.39e-17. The two saved Mode 1 deep refits agree with the official angle-word e₂ values to less than 10⁻¹⁰ Ha.

## Heterogeneous synthesis

twotier_compiler.py forms high truth tables for each low monomial and independent output bit on the exact public-address domain. Unsupported monomials are zero. Coarse bits in the allowed soft modes use all banks. Other coefficients have support only on the supplied stiff set. The compiler checks both properties and tries two rectangular decompositions plus a fused version. It verifies its GF(2) decomposition before emitting gates. The F₂ map from sign-extended inputs to sign-extended outputs is exact on the legal trajectory.

For each triple of low monomials the compiler finds independent dual output directions with rank at most two by testing the kernels of all seven nonzero low combinations. It inverts the dual basis to recover the output fanout, falling back to direct coefficient pairing if cheaper. One product (u ⊕ b)(v ⊕ a) gives ua ⊕ vb after pure high uv and pure low ab corrections. Here u,v are high truth tables and a,b are low polynomials. Zero high entries remove every mixed contribution on a soft bank. In a superposition the gates still execute globally. Additional stiff detail therefore costs more than just K selectors. The #131 window supplies the physical product emitter and adaptive high-function synthesis. window138.py extends its exhaustion fallback to any independent live-wire product. A CNOT bracket applies the bit transpose.

Every KMB is deserialized, symbolically checked in both directions for every legal address and independent measurement outcome, then mutation-tested. For each new loader native Kickmix replays 4 salts × 16 shots per address per direction on the exact transition endpoints. The unmodified official state checks cover selection, scratch, and phase. Every output bit is compared. The #134 control instead uses full official recovery with 8 salts × 8. Expected CCX equivalents use CCX + ½ CCZ_IF. Observations use executed forward plus backward Toffoli-like counts divided by 128A. No Z_POW is used.

Verified 38 new families, 570 loaders and 6631 symbolic mutation rejections, plus the 15-loader baseline. All verified receipts have zero errors. Coverage in (K,m,L) triples by address count is {1473: 110, 1501: 110, 1406: 110, 1311: 110}. The complete grid contains 110 triples per shape. Costs depend on the actual words and masks. compiler.csv contains each measured loader and refers to its JSON with exact totals, seeds, masks and hash. The KMBs and words.npz files are retained alongside each pass.json.

| A | Family | Expected/pass | Observed/pass | Observed/loader | Max Q |
|---|---|---:|---:|---:|---:|
| 1311 | grid0 | 5446.0 | 5446.00322988 | 363.066882 | 128 |
| 1406 | grid0 | 4939.5 | 4939.50695679 | 329.300464 | 128 |
| 1473 | grid0 | 5524.5 | 5524.50102363 | 368.300068 | 128 |
| 1501 | grid0 | 5761.0 | 5760.99946910 | 384.066631 | 128 |
| 1311 | grid1 | 4979.5 | 4979.50448131 | 331.966965 | 128 |
| 1406 | grid1 | 5240.0 | 5239.98755334 | 349.332504 | 128 |
| 1473 | grid1 | 11753.5 | 11753.50026519 | 783.566684 | 128 |
| 1501 | grid1 | 6262.0 | 6261.99714773 | 417.466477 | 128 |
| 1311 | grid2 | 4891.5 | 4891.50458858 | 326.100306 | 128 |
| 1406 | grid2 | 4912.5 | 4912.49938878 | 327.499959 | 128 |
| 1473 | grid2 | 5205.0 | 5204.99118508 | 346.999412 | 128 |
| 1501 | grid2 | 5207.5 | 5207.50432004 | 347.166955 | 128 |
| 1311 | grid3 | 5164.0 | 5164.00289617 | 344.266860 | 128 |
| 1406 | grid3 | 4856.5 | 4856.50319501 | 323.766880 | 128 |
| 1473 | grid3 | 4928.0 | 4928.00265190 | 328.533510 | 128 |
| 1501 | grid3 | 4930.5 | 4930.49818871 | 328.699879 | 128 |
| 1311 | grid4 | 4512.5 | 4512.50383176 | 300.833589 | 128 |
| 1406 | grid4 | 4451.0 | 4451.00346728 | 296.733564 | 128 |
| 1473 | grid4 | 4644.0 | 4643.99487653 | 309.599658 | 128 |
| 1501 | grid4 | 4622.5 | 4622.49780875 | 308.166521 | 128 |
| 1311 | grid5 | 4386.0 | 4385.99873069 | 292.399915 | 128 |
| 1406 | grid5 | 4626.0 | 4625.99664385 | 308.399776 | 128 |
| 1473 | grid5 | 4652.0 | 4651.99664800 | 310.133110 | 128 |
| 1501 | grid5 | 4632.5 | 4632.50348205 | 308.833565 | 128 |
| 1311 | grid6 | 5655.0 | 5655.00022049 | 377.000015 | 128 |
| 1406 | grid6 | 4475.5 | 4475.50325613 | 298.366884 | 128 |
| 1473 | grid6 | 7024.0 | 7023.99933702 | 468.266622 | 128 |
| 1501 | grid6 | 6949.5 | 6949.49480555 | 463.299654 | 128 |
| 1311 | grid7 | 4509.5 | 4509.50292596 | 300.633528 | 128 |
| 1406 | grid7 | 4508.0 | 4507.99963327 | 300.533309 | 128 |
| 1473 | grid7 | 5038.0 | 5038.00085391 | 335.866724 | 128 |
| 1501 | grid7 | 5032.0 | 5032.00439811 | 335.466960 | 128 |
| 1473 | real | 6183.5 | 6183.49645176 | 412.233097 | 128 |
| 1501 | real | 6181.5 | 6181.49591418 | 412.099728 | 128 |
| 1311 | sparse | 2944.0 | 2944.00000000 | 196.266667 | 116 |
| 1406 | sparse | 2943.0 | 2943.00000000 | 196.200000 | 116 |
| 1473 | sparse | 2976.0 | 2976.00000000 | 198.400000 | 128 |
| 1501 | sparse | 2962.0 | 2962.00000000 | 197.466667 | 116 |

real uses the exact raw-replayed canonical L12 control. sparse uses K = 20, m = 10 and L = 1 across 15 batches before one-body refitting. grid families vary the tuple across 15 consecutive transitions, with the schedule in pass.json. They are coverage tests. For 1,406 and 1,311 the address domains are prefixes of the 1,501 table with masks recomputed on the prefixes. They represent compiler fixtures only. No raw chemistry is inferred for those shapes.

At R = 11, fixed λ_eff = 46.930391324586, walk Q = 405 and fixed T = 6439, a sub-200M walk requires < 2041.772563 CCX/pass. The matched L12 arithmetic is 357,441,905.51. Even holding the good λ_eff artificially fixed, the sparse diagnostic gives 235,513,363.96. That diagnostic has no valid score.

At R = 15, fixed λ_eff = 46.941785655096, walk Q = 405 and fixed T = 5751, a sub-200M walk requires < 2384.495477 CCX/pass. The matched L12 arithmetic is 344,372,764.31. Even holding the good λ_eff artificially fixed, the sparse diagnostic gives 221,958,365.75. That diagnostic has no valid score.

An independent subcube-parity audit regenerated 880 pre-refit projections, checked the 38 circuit families and inspected 11,155,781 soft row-batch assignments. It found 0 word, residue or mode violations. The ten-row boundary of the shorter fixtures needs a rank check because one of the first ten monomials vanishes there. The corrected projector uses the independent restrictions on each legal prefix.

## Decision and next experiment

Retire this transposed whole-batch compression grid. The concentration bounds exclude the proposed small stiff sets at 98% coverage for either native tree. The changing projections fail the raw gate. The full-width controls recover chemistry but cost more than the reference. These findings do not rule out a different tree or a trained table. For a follow-up, first screen individual lane transitions, optimize row clustering and lane order together under causal XOR constraints, then retain only candidates clearing both the raw gate and the shape-specific measured circuit threshold. Recheck the selection map and earlier residue at every boundary.

For an explicit next screen, calculate each lane’s nearest-residue loss for each predecessor and rank candidates by measured reduction in mixed writes per projected error. Use independent per-lane masks and reject any proposal whose fixed-word relaxed e2 bound already exceeds 20 mHa. Advance a changed projection only after a fresh raw replay and a full 15-transition native cost measurement on the same words.

## Reproduction and limits

CPU only. Single-thread BLAS, OpenMP and MKL. The largest measured worker peak working set was 169,013,248 bytes. Raw and circuit workers ran concurrently with individual hard working-set limits of 169,000,000 and 54,000,000 bytes. Windows rounds limits to pages. RSS is distinct from committed memory. The official raw tensor uses paged memory. Source and data dependencies are read-only. No upload, GPU, or external workspace edits.

Use Windows CPython with NumPy and SciPy in this directory, the supplied sibling dependencies and the native Kickmix environment. Keep assertions on. Run reproduce.ps1 in a fresh copy. The script reuses completed receipts by filename in an existing run. The manifests include all saved outputs except the checksum list itself. See NOTICE for source credits. Only per-loader receipts and pass.json entries under circuits plus baseline134/family.json enter the circuit totals. Pilot logs and interrupted attempts are retained for diagnosis. The Windows runner restarts the compiler between chunks to avoid temporary-stream exhaustion, reusing verified entries only. The final sweep validates KMB hashes and executed counts.

