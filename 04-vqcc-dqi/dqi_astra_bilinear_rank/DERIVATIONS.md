# Scope and derivations

The finite checks below concern **symmetric** product terms with a projectively invariant set of linear forms, or the indicated small dot-product tensors. They do not prove an unrestricted lower bound at any A1–A4 target. The graph walk is a separate heuristic experiment. No novelty or publication claim is assumed.

## Field conventions and construction

Write F = GF(q), K = GF(qⁿ). A row (u,v,w) encodes (u·x)(v·y)w over F. The first three integers of a seed file are log₂(q), n and the number of rows. The remaining triples are hexadecimal with low-coordinate-first packing. For the block dot seeds, n is the combined dimension of each input block, and the output uses its low half. Binary field operations use polynomial 0x1053. The 24-bit field is the degree-two extension by Y² + Y + 2048. The constant 2048 has absolute trace one, so this extension is a field. In the base fields GF(4) and GF(8) the irreducible polynomials in the packed basis are 0x7 and 0xB.

[fields.py](fields.py) constructs polynomial interpolation, elliptic evaluation and tower decompositions. Binary lifts use diagonal and pair-sum products in dimensions two and three, at respective costs 3 and 6. Replacing a basis on either input or the output by an invertible linear map preserves the number of rank-one terms in both directions. The normal and four tower conversions are therefore interoperability tests, not independent lower bounds.

[extras.py](extras.py) uses the asymmetric interpolation framework described by [Randriambololona](https://arxiv.org/abs/1107.0336). The genus-two Artin–Schreier models are y² + y = x⁵ + x³ + c x with c = 1 over GF(4) and c = 0 over GF(8). The unique point at infinity O gives pole orders 2 and 5 for x and y. With P = (0,0), use D = (n+1)O and E = (n−1)O + 2P. The two evaluation spaces have dimension n. Their product lies in L(2nO + 2P), of dimension 2n+1.

For the double pole at P, add (y+1)/x and (y+1+c x)/x². Evaluate after multiplying by the appropriate uniformizer power at poles. The model over GF(4) has 9 rational places and 8 quadratic places, counted directly by enumerating points over GF(4) and GF(16). For n = 6 take nine rational and two quadratic places, giving 15 GF(4) products. For n = 12 take all nine and eight, giving 33. The GF(8) curve has 17 rational places and uses all 17 at n = 8. Both input evaluation maps at the chosen target and the product evaluation matrix are inverted by exact elimination. Singular choices are discarded. Every retained list is checked against the entire field multiplication tensor.

## Characteristic-two graph walk

[walk.cpp](walk.cpp) uses the shared-factor moves of [Kauers and Moosbauer](https://arxiv.org/abs/2212.01175) and adapts the plus transition of [Arai, Ichikawa and Hukushima](https://arxiv.org/abs/2312.16960). Scalar factors are carried explicitly while vectors are normalized projectively. AVX-512 compares packed direction labels. Neighbor sets use 64-bit masks or two 64-bit halves for larger problems.

For terms s A⊗B⊗C and t D⊗E⊗F choose nonzero λ and μ. Their sum equals

    s A⊗(B+λE)⊗C + t D⊗E⊗(F+μC) + (sλA+tμD)⊗E⊗C.

The cross terms cancel in characteristic two. When A = D and μ = sλ/t, the third term vanishes and this is a flip. The explicit split path divides a factor into two summands and then flips the new term against a different row. Sharing two directions permits a merge. For one shared direction, a linear dependence among the second factors allows the third factors to absorb one term by substitution. The walks alternate random, tabu and annealed policies, varying the allowed rank increase and restart lengths. The annealing test penalizes lost equal-direction edges. Equal-rank samples are retained for independent checks. The code counts accepted operations separately from rejections.

## Exact support test

Let W be the n-dimensional span of the output slices of multiplication in Sym²(Fⁿ) written as symmetric matrices. Every nonzero element of W has matrix rank n. Indeed it is the form (x,y) ↦ L(xy) for a nonzero F-linear functional L, and multiplication by any nonzero x is invertible. For projective input forms u, write z(u) = u uᵀ. A symmetric decomposition supported on S exists exactly when W is contained in the span of z(u) for u in S. Each output coordinate can be solved independently. Conversely each product term contributes just one such matrix. Repeated proportional forms may be combined.

The search tests sets invariant under the map on trace coefficients α ↦ h α^q, where the associated form is x ↦ Tr(K/F)(αx). Multiplication by a common nonzero scalar on all input forms can be absorbed by a field multiplication on each input and the inverse scale on the output. Conjugating this action by scalar multiplication changes h by a (q−1)st power. The field norm identifies these cosets, and multiplying h by an element of F* has no projective effect. For GF(4) the representatives 1, 2 and 4 have distinct norms in the ambient field. For GF(8) with n = 8, the eighth-power map on GF(8)* is bijective, so only one projective class remains. GF(2) has one class. The programs test the full one-step base Frobenius symmetry. Stability under a proper subgroup alone is weaker and outside this exclusion.

### A1 and A2

[orbits.py](orbits.py) lists the projective orbits and constructs the true multiplication slices. [cyclic.cpp](cyclic.cpp) tests unions under the term cap by exact elimination. The three A1 runs considered 263,246, 31,571 and 31,571 supports including the empty support in each run, with zero successes.

A2 has 335 orbits of length 12, nine of length 6, three of length 4, two of length 3, one of length 2 and one fixed point. There are 181,431,362 unions of size at most 41 including the empty support. Write σ for the induced Frobenius action. The polynomial P = (1+σ²)(1+σ⁶) annihilates every shorter orbit. So does E = P(1+σ+σ²). Thus E(W) and P(W) must be covered by the corresponding projected long terms alone. The projected target dimensions were checked to be 2 and 4. E and P have cyclic image dimensions at most 2 and 4 on each orbit since their complementary factors in 1+σ¹² have these degrees. Of 6,266,176 long-orbit subsets, 52,224 passed E and 480 passed P. The remaining 7,680 supports after including short orbits were tested in the original space. None contained W.

### A3

[a3_orbits.py](a3_orbits.py) constructs a normal basis and uses the diagonal of the matrices as coordinates on W. This is valid because the squares of the normal basis are again a basis. Simultaneous coordinate rotation induces σ. All short-orbit forms lie in the same four-dimensional space U. A rotation raised to the fourth power has order two, so a projectively fixed point has scalar eigenvalue 1. Its fixed space consists of vectors repeating after four coordinates.

Modulo the space of symmetric matrices supported on U, W still has dimension 8 by the full-rank property. With just one orbit of length eight, its eight images would have to span exactly that image of W. Each would then express a nonzero rank-eight matrix as a sum of a rank-one matrix and a matrix of rank at most four, which is impossible. The only possible supports under 16 terms contain two distinct length-eight orbits.

[a3_orbits.cpp](a3_orbits.cpp) projects each orbit modulo W. All 299,520 projected orbits have rank 8. Two successful orbits must have equal projected spans since their combined rank is at most 16 and their span must contain W. The program uses a weaker necessary condition. It hashes the unique six-dimensional invariant tail in each cyclic span, obtained by applying (1+σ)². The cyclic module is a single length-eight Jordan chain because X⁸+1 = (X+1)⁸. Equal subspaces have identical reduced echelon forms. A hash collision can add a full test but cannot reject equal forms. Of 44,855,965,440 possible pairs, 6,912 reached the exact unprojected span test. Zero survived.

### A4

[a4_orbits.py](a4_orbits.py), [a4_orbits.cpp](a4_orbits.cpp) and [finish_a4.py](finish_a4.py) use the 78 independent entries of a symmetric 12 by 12 matrix. For an allowed group of short orbits let N be the full span of their squares. It is generated from the eigenspaces of powers of the input action T. If e and f are basis vectors, z(e+f)+z(e)+z(f) provides the cross term. The program checks W ∩ N = 0 and invariance. The calculation deliberately permits every contribution in N regardless of the term cap. Failure in this enlarged space excludes the corresponding actual support.

Write Aᵢ for the span of one long orbit modulo N and Bᵢ for its image modulo N + W. Put rᵢ = dim Aᵢ, dᵢ = dim Bᵢ and δᵢ = rᵢ−dᵢ. A single long orbit would require δᵢ = 12, which never occurred. Zero long orbits are impossible since W survives the quotient. At most two length-12 orbits fit in 32 terms. Covering W with two requires

    dim(B₁ ∩ B₂) ≥ 12 − δ₁ − δ₂.

This follows from dim(B₁+B₂) ≤ r₁+r₂−12. If both losses vanish, both projected spans must have dimension 12 and must coincide. Canonical echelon keys screen this case and all matches are tested exactly.

For the two nontrivial twists, N has dimension 21. Each twist has 465,920 long orbits. All losses vanish and each has 229,376 candidate pairs after hashing. No pair covers W even in the enlarged quotient.

For ordinary Frobenius the initial N has dimension 42. A single long orbit still fails, but a pair now leaves exactly eight slots. The refined tests exhaust the possibilities below.

1. With no four-orbit, every short form belongs to the fixed space of T⁶.
2. With one four-orbit, only periods 1, 2 and 3 can accompany it. Include the fixed spaces of T² and T³ and one T⁴ eigenspace. There are three possible nonzero eigenvalues.
3. With two four-orbits, include two T⁴ eigenspaces. The three unordered pairs of different eigenspaces also cover every case with both orbits in one eigenspace.

Each refined test found maximum loss at most two. For a pair with k = δ₁+δ₂ the intersection needs dimension at least 12−k. The induced action has order dividing 12 and the polynomial X¹²+1 splits over GF(4) into the three linear factors each with multiplicity four. Each cyclic projected orbit has at most one Jordan chain per eigenvalue, of length at most four. The intersection must therefore have dimension at least 4−k in each character. Both chains in that character must share the unique invariant tail of that dimension. The implementation uses the projector 1 + λ⁻¹σ⁴ + λσ⁸, followed by powers of σ+λ, and hashes the direct sum of those tails. For k = 4 the test is vacuous and every eligible pair is examined. Any image of dimension below eight is already too small.

The first four refined cases yielded no surviving pair. The last three yielded 27 each, for 81 distinct long-orbit pairs. Each pair still needed eight directions. A direct unprojected completion test modulo the actual 24 chosen terms tried every two-element subset of the 60 period-four orbits. All 81 × 1,770 = 143,370 failed. The Windows and WSL executables agreed on the screening runs. See the [cross-check](results/a4_crosscheck.json), [completion results](results/cyclic_a4_finish.json) and [independent algebra checks](results/proof_checks.json).

## Two small fused-product obstructions

[leaf_bound.py](leaf_bound.py) tests the two-pair dot over GF(2ᵇ) with binary bilinear terms, grouped as (a,c) versus (b,d). For each nonzero α contract the output by Tr(α ·). The resulting matrix Mα has rank 2b. If m_w counts output labels w and a·w is the binary pairing for the contraction, its active term count t_a is at least 2b. Every nonzero label contributes to 2ᵇ⁻¹ contractions. Hence

    ∑_{a≠0} (t_a − 2b) = r 2ᵇ⁻¹ − (2ᵇ−1) 2b.

Enumerate nonnegative excess profiles of that total. The inverse Walsh transform gives m_w = −2/2ᵇ ∑_{a≠0} t_a (−1)^(a·w) for each nonzero w. Reject fractional or negative counts. Zero terms can be removed and smaller lengths are tested separately.

For a tight contraction with t_a = 2b, the active input matrices U and V are invertible and Mα = U Vᵀ. Consequently vᵢᵀ Mα⁻¹ uᵢ = 1 for every active term i. In fixed trace coordinates Mα is a fixed trace Gram matrix times the block diagonal multiplication-by-α map. Inverting it shows that this expression is binary-linear in α⁻¹. For every label with m_w > 0 there must therefore exist a single binary functional equal to one on all inverses of tight contractions activating w. The program tests every such functional.

| b | Terms r | Excess profiles | Integral profiles | Eliminated |
|---|---:|---:|---:|---:|
| 3 | 11 | 28 | 7 | 7 |
| 4 | 15 | 1 | 1 | 1 |
| 4 | 16 | 319,770 | 240 | 240 |

The count alone excludes shorter lengths. Thus a pair of GF(8) products with a shared output needs at least 12 binary bilinear terms, met by two six-term multipliers. A GF(16) pair needs at least 17. Seven independent GF(8) leaves cannot deliver 77 CCX, and five independent GF(16) leaves cannot deliver 80. The argument does not rule out a coupled 12-bit dot construction. [Machine-readable counts](results/leaf_obstruction.json).

## Restricted primitives

[emit.py](emit.py) aligns one linear form on each input with the absolute trace by invertible field scalings, choosing different term indices. It then applies the trace-zero projection to both operands. Two terms vanish, producing 40 CCX for the projected multiplication and 80 for its two-pair sum.

For the relative trace, write K as a quadratic extension of GF(64) using θ⁶⁴ = θ+1. The high component of a b equals (a₀+a₁)(b₀+b₁)+a₀b₀. It is also a b + (a b)⁶⁴. Each of the two GF(64) products costs 15 CCX by five-point GF(4) interpolation. The 30-CCX primitive returns only this trace.
