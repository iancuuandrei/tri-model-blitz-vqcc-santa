# Polarized multiplication in the DQI decoder

## What counts as a product

All linear forms and matrices below are binary. A mixed AND with output word w is

    ((a · x) XOR (b · y)) AND ((c · x) XOR (d · y)).

Its cross matrix is a dᵀ + c bᵀ. This matrix has rank at most two. Conversely, every binary matrix of rank at most two admits such a factorization. The corrections on the individual inputs are w (a · x)(c · x) and w (b · y)(d · y). Diagonal monomials are linear on bits. Every other correction must be implemented, shared or eliminated by a proven identity. Cross-rank prices only the mixed terms when both corrections are free. The compiler charges the actual circuit, including corrections and conditional gates on the accepted input distribution.

The [survey by Ballet et al., §9.1 and Table 1](https://arxiv.org/pdf/1906.07456#page=37) records ordinary bilinear ranks 9 and 15 for GF(16) and GF(64). Its restriction to one input on each side of a product gives rank-one cross matrices. These figures are compatible with the following smaller cross-ranks. I make no claim of priority for the polarized model. The [DQI application paper](https://arxiv.org/abs/2510.10967) describes the underlying Reed–Solomon phase oracle for optimal polynomial intersection.

## Unrestricted results for small fields

| Field | Modulus | Both self-terms free | Only one self-term free | Ordinary bilinear |
|---|---|---:|---:|---:|
| GF(4) | 0x7 | 2 | 3 | 3 |
| GF(8) | 0xb | 4 | 6 | 6 |
| GF(16) | 0x13 | 5 | 9 | 9 |
| GF(64) | 0x43 | 10 | 15 | 15 |

For a multiplication tensor of degree n, contracting a nonzero output functional gives a nonsingular n by n matrix. The output columns w generate a binary code of dimension n. Each nonzero codeword must have weight at least ceil(n/2), because its active cross matrices add to rank n. For degrees 2, 3 and 4, dimension and the Singleton bound give 2, 4 and 5. For degree 6, a length-nine code with dimension six and minimum distance three would need 64 disjoint balls of size ten among 512 words. Equivalently a three-row parity check cannot have nine distinct nonzero columns. The CaDiCaL parity check at length nine is UNSAT. The unrestricted direct rank-nine SAT experiment exhausted its conflict budget. Its UNKNOWN status plays no role in the lower bound.

To attain the lengths, cross_search.cpp enumerates parity frames and rank-two offsets for degrees three and four. With n+1 gates, the distance-two output code has just one parity check, with no zero columns. After an output basis change the n+1 matrices have the form H and H + M_i, where the M_i are a basis of the multiplication slices. The native search checks 28 unordered bases for GF(8) and 840 for GF(16). For GF(4) each of the two output matrices already has rank two. The Python solver then searches all input factors for the chosen output frame. For GF(64), write a field element as a quadratic over GF(4), multiply at the four finite points and infinity, and reconstruct the quartic before reduction. This uses exactly ten mixed gates. The direct full GF(64) solver was warm-started from the lifted witness. The returned assignment passes the binary matrix identities. All four fields were also checked on 16, 64, 256 and 4,096 input pairs, respectively.

## Why a shared multiplier alone does not give the advertised savings

Suppose only Qx is free. The alternating matrix of every nonzero output contraction has blocks [A M / Mᵀ 0] for nonsingular M. Its rank is 2n. Each AND contributes rank at most two, so the binary output code has distance at least n. Griesmer gives 3 and 6 for the two smallest fields. For degree six the only shorter case allowed by Griesmer is [14,6,6]. Distance seven already requires at least 16 positions. Remove the support of a weight-six word. The residual code has dimension five and distance at least three. In fact only the removed word and zero can vanish on the complement, and either a word or its sum with the removed word has at most three ones in the removed positions. A binary [8,5,3] code would require 32 × 9 > 256 words. Thus 15 gates are necessary. Ordinary interpolation attains all three lengths.

The remaining case is eight gates for GF(16). Put a generator of [8,4,4] into systematic form. Its last four columns form a matrix with four rows of weight at least three and pair distances at least two. The all-ones row cannot occur, so the rows are all four weight-three vectors. The eight columns are the nonzero coset of a binary hyperplane. Up to output change and ordering they are (1,i) for i in GF(2)³. The code equals its dual.

Let p_i be the six coefficients of the exterior product b_i ∧ d_i. Since the pure y quadratics must cancel, each of the six sequences is a codeword of the dual. Hence p_i is affine in i and is determined by its values at 0,1,2,4. The 35 nonzero decomposable bivectors specify exactly the 35 right planes. Zero also allows an arbitrary right line. For each weight-four output contraction the four right subspaces have to span all four right dimensions.

The native check one_sided.cpp enumerates these assignments. If four wedges vanish, the complementary plane has the same nonzero wedge at all four points and fails the span test. The other mixed cases give 4,864,405 assignments, none of which survives all 14 tests. If all wedges vanish, there are eight ordinary rank-one matrices. Their right forms must generate another [8,4,4] code. Of 15 × 8! = 604,800 right assignments, 161,280 survive the span test. For each, the program solves for the binary output changes B for which B M_x belongs to the span of the allowed output-column times right-form matrices on all four basis inputs x. No invertible B survives. This includes arbitrary output bases. The nine-gate bilinear formula attains the lower bound.

These are depth-one results with linear controls. They do not bound an arbitrary multilevel circuit, multiple outputs coupled across points, or a schedule using additional live products.

## Larger tensors

All entries use the benchmark polynomial basis of GF(4096), modulus 0x1053. GF(2²⁴) is its quadratic extension with θ² = θ + 2048. The Wronskian contract is exactly (xy, xy²). For convolution, input polynomials each have k coefficients and the output has 2k−1 coefficients. For Hankel, h has 2k−1 coefficients and the output is Σ_j h_(i+j) v_j. Transposition is over the extension field. It need not preserve binary cross-rank.

| Tensor | Unrestricted lower | Constructed upper | Binary basis pairs tested |
|---|---:|---:|---:|
| Wronskian | 35 | 50 | 144 |
| Convolution, k = 2 | 100 | 165 | 2,304 |
| Convolution, k = 3 | 151 | 275 | 5,184 |
| Hankel, k = 2 | 97 | 165 | 3,456 |
| Hankel, k = 3 | 149 | 275 | 8,640 |

The unrestricted minimum is open in each of these rows. For the Wronskian, a nonzero output contraction is a trace form in x applied to ay + by². Its kernel has binary dimension at most one. This gives distance six and code dimension 24. Puncturing a putative length 34 once yields a [33,24,5] code, impossible by sphere packing. A nonzero convolution contraction has a nonzero Hankel block over GF(2²⁴), hence binary rank at least 24. A nonzero Hankel contraction has rank 24k because multiplying by a fixed nonzero polynomial is injective. The resulting distances are 12 and 12k. In code_bounds.py, packing is combined with integer bounds on the number of codewords in a ball. For M words at radius at most t in length r, their ordered pair distance sum is at most 2M²t(1−t/r), by summing column weights and using concavity. Compare this with dM(M−1) and average the ball size over all centres. The certificates retain the obstruction for the last excluded length.

### Exact Wronskian minimum inside an 80-dimensional space

Write x and y as quadratics over GF(16). Evaluate at five points and repeat with the binary-linear y² argument. Each point needs five mixed gates per orientation. At each of these ten slots allow all forms

    bit_0(P(x) · (A Q(y) + B Q(y)^4)),    A,B in GF(16).

P is the left evaluation and Q is the right evaluation, optionally after squaring. These ten spaces contribute eight independent dimensions each. Every cross matrix of the exhibited 50-term witness belongs to their sum V.

The program span80.cpp enumerates all 2,794,155 binary planes in dimension 12. For a basis a,b, it solves for all vectors c,d such that a cᵀ + b dᵀ vanishes modulo V. This is exhaustive for nonzero matrices of rank at most two, including rank one. After deduplication there are 6,375 matrices. Exactly 75 per slot occur in individual slots and 1,125 per paired point mix its two orientations. No matrix reaches two different points.

At each point the projected output has dimension eight. Its 255 nonzero contractions all have rank four and the common left space has dimension four. Nine products would require a [9,8,2] parity code. Every pair of its nine generators would then sum to a rank-four matrix. Their left planes would have to be pairwise disjoint outside zero, needing 27 distinct nonzero vectors in a space with only 15. CaDiCaL also excludes the nine-plane packing. Each point needs at least ten products, and the witness attains 50. This holds for arbitrary output assignments using all 6,375 matrices in V. An unrestricted 49-term SAT run and a separate 35-term run ended UNKNOWN. This result bounds a different dictionary from the inherited pure rank-62 analysis.

### Fixed GF(16) evaluation sites for convolution and Hankel

Interpolate at 2k−1 distinct extension-field points. At each point use degree-five polynomials over GF(16) and eleven evaluations. The five-gate binary leaf gives 165 or 275 cross terms. For the Hankel tensor transpose the two scalar interpolation maps. The code checks every binary pair against the direct coefficient formula.

For every leaf, place_spaces.py takes the entire 16-dimensional space of binary products on its four left and four right coordinates. The 33 spaces have joint dimension 528, and the 55 spaces have joint dimension 880, in both orientations. The sum is direct. Every point-local representation therefore has to reproduce the prescribed component in every leaf. Each component has four independent output bits with all 15 nonzero contractions of rank four. Five gates are necessary per leaf. This proves optimality when each gate is confined to one such evaluation site. It leaves gates operating across sites and different evaluations open. The additional CaDiCaL dictionary experiment checks all rank-two sums of up to three witness matrices, allowing arbitrary output vectors. It too has a restricted scope.

## Charged cost in the deployed decoder

For a complete grid of M by N operands, separate corrections are fanned out once per operand. This assumes every value and independent destination is live together.

| Product field and base | Explicit cost |
|---|---|
| 12 bits via GF(4) | 28 MN + 14(M+N) |
| 12 bits via GF(16) | 25 MN + 20(M+N) |
| 12 bits via GF(64) | 30 MN + 15(M+N) |
| 24 bits via GF(4) | 66 MN + 33(M+N) |
| 24 bits via GF(16) | 55 MN + 44(M+N) |

The converter uses the fresh CaDiCaL GF(16) witness in eight three-output transforms. For each set of three linear multipliers u₀ + p u₁ the left corrections cost 3 × 80 gates over the evaluation set, and each p costs 3 × 25 mixed gates plus 20 shared right corrections. The schedules of lengths 9, 11, 13 and 15 in both directions save 1,056 gates. Length seven would cost 905 versus 882, so the scalar update remains there. The code checks the full composed Boolean polynomial at all 16 points on all monomials of degree at most two in the 36 input bits. This is 10,672 checks. The GF(4) coupled lift also passes all 64 inputs. The paired border, the centre outer products, and the fusion of converter cell zero with its input walk remain separate optimizations.

The scheduled extractor uses projected endpoints, a joint early B update with three rank-62 pairs, two carry lifetime changes, and shared terminal intermediates. Resequencing the factors changes the identity of the early node at index six. The compiled B update uses the physical node selected by the schedule, with 576 basis-pair checks per site. The terminal zero-point pass gets its first three updates from the cubic hoist. The remaining two independent products per head share a running multiplier. The next head reads the newly computed numerator. A full grid cannot be inferred from this recurrence.

Synthesis uses 660 forward and 594 return scalar evaluations. The coefficient from D is different at each point. Even granting free left setup, the independent GF(16) construction costs 5 × 9 = 45 per point and the direct GF(4) construction costs 14 × 3 = 42. The GF(64) construction also costs 3 × 15 = 45. The 42-gate path remains. Thirty-three returns also recover the two overwritten head coefficients via a norm-preserving division. A cached left correction does not recover them. Retaining such a cache from prefix to return also crosses the 889-qubit peak.

For the 50-gate Wronskian construction, the separate quadratic output dimensions on x and y are 12 and 24. Paying them separately from linear inputs needs at least 36 further gates. This cannot improve a 62-gate implementation. The convolution witnesses have separate correction dimensions 72+72 and 120+120. A count of only their cross matrices would similarly underprice them. The Chien scan charges zero predicates and a phase against classical masks. There is no matching rectangular multiplication there. The exact classical mask-mode selection remains in use.

All verification data are sample results. Inherited exceptional pivots can fail on valid inputs. The unmodified verifier counts a phase error only on a shot with correct syndrome and scratch. Runs with the same circuit digest and salt replay the same inputs.
