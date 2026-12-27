# What the 889-qubit walk actually pays

## Fusing the basis changes across all eight levels

The Chart implementation performs a different recursive traversal in the same 865 live wires plus 24 scratch wires. At the end of one step, C stays in its current quadratic chart and E and the two payload tails stay in evaluation coordinates. The next step uses a direct map L from that basis A to the required basis B. In the upward sweep the inverse of L restores the parent basis. The cross interpolation also enters its quadratic or pencil coordinates directly. At the terminal child the two-word chart and the singleton evaluation are identities.

The builder checks L A = B and inverse(L) B = A over every basis column, covering 48 distinct transitions and 1,062 column checks in the two directions. Hoist and Chart use the same eight public irreducibles and the same scan multiplier. Their raw S3 costs compare as follows.

| S3 stage | Hoist operations | Chart operations | Removed | Static T, both |
|---|---:|---:|---:|---:|
| Forward | 5,359,391 | 3,948,114 | 1,411,277 | 42,194 |
| Return | 9,111,281 | 7,699,374 | 1,411,907 | 47,038 |
| Combined | 14,470,672 | 11,647,488 | 2,823,184 | 89,232 |

This removes 19.51% of the raw S3 operations. The two walks have identical HMR counts, Toffoli counts, conditional counts and peak qubits. The saved operations are linear and contribute zero to the charged-T saving. The per-level walk ledger also matches exactly. chart_compare63.py checks these equalities against the full raw files.

## Fusing both payloads with the interpolation phase

Pencil extends Chart at the five largest levels. Keep C in the common left basis across both payloads, and keep each right operand transformed until after the corresponding 24-bit product measurement. For pole t, a scalar output label z fans out as (z, t z). Use that same paired label against the measurement mask for the phase payment. The correction goes only to the high component. This repays the exact adjoint of the contraction, eliminating the old expansion back into each individual quadratic place. No extra quantum storage is needed.

The forward pass falls to 3,524,332 operations and the reverse to 7,275,592. That is a further 423,782 per direction, or 847,564 combined. Across both changes 14,470,672 falls to 10,799,924, a reduction of **3,670,748 operations (25.37%)**. These changes save zero Toffolis. Twenty of the 48 distinct change-of-basis matrices become unnecessary. The remaining 28 pass 542 basis-column checks. The measured register, T and measurement totals still agree. See pencil_compare63.py, pencil_compare63.json and the complete 14-batch replay for the Pencil program.

## Current attribution

The #55 compiler and the new walk share the same gate schedule. Charge each call in stack/calls.json to its innermost active fwalk_unified frame. The raw walk costs 35,594 forward and 36,212 on return. The centre adds 2,094 and 2,106. The rest of the converter adds 4,506 and 8,720. This gives 42,194 and 47,038 raw. Seven jet substitutions save 39 each on the first pass, yielding **88,959 static T** including the return. The actual charged mean is in the stage CSV. Some return gates are conditional.

| Level | n | C down & up | Separate E | Scalar E,Y | Polarized E,Y | Cross | Forward total | Return total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17 | 1,344 | 630 | 0 | 1,665 | 1,458 | 6,605 | 6,775 |
| 1 | 15 | 1,176 | 546 | 0 | 1,475 | 1,290 | 6,101 | 6,165 |
| 2 | 13 | 1,008 | 462 | 0 | 1,285 | 1,122 | 5,491 | 5,555 |
| 3 | 11 | 840 | 378 | 0 | 1,095 | 954 | 4,881 | 4,945 |
| 4 | 9 | 672 | 294 | 882 | 0 | 786 | 4,248 | 4,312 |
| 5 | 7 | 504 | 210 | 630 | 0 | 594 | 3,552 | 3,616 |
| 6 | 5 | 336 | 126 | 378 | 0 | 396 | 2,850 | 2,914 |
| 7 | 3 | 168 | 0 | 84 | 0 | 0 | 1,866 | 1,930 |

The transform columns are per direction. The final two columns include the quotient and restoration calls. For levels 1 through 7 these calls cost 289 + 655 + 99 + 571 = 1,614 forward and 557 + 289 + 515 + 317 = 1,678 on return. Level 0 folds part of the upper step into the final jet and costs 106 fewer forward. The earlier council's roughly 32,160 attribution includes parts of those same calls. Adding it to the lift and service totals would count locator work twice.

In both directions together the scalar lifts cost 21,336 after the existing leaf substitution, the polarized lifts 11,040, and cross interpolation 13,200. The 21,504 council figure predates removal of four 42-gate evaluations here. The virtual leaf incurs its own costs inside the centre. Counting the shared E channel as a separate scalar operation would give 22,680 locator-only lift T in both directions. That is a counterfactual cost, not another payable item.

## Why these blocks coexist

Let m = X² + X + δ. The downward step computes r = A/B mod m, C = (A+rB)/m, q = B/C mod m and E = (B+qC)/m. Each payload also needs its own h = Y/C mod m and (Y+hC)/m. The three channels q,h₀,h₁ share C. The current binary polarization costs 95t + 240 for t = n−2 evaluation points instead of 126t, and is used at t = 15,13,11,9. Its total saving of 1,056 T is already in #55.

On the opposite side of the child the two payloads have become solution coordinates. Cross interpolation contracts C with those new coordinates, interpolates the result at the parent, and multiplies by q. The earlier downward products have different right operands. At k remaining quadratic places the source uses two copies of 99 + min(99k,42(2k+1)) for k > 0. The cheaper large-k implementation uses a simultaneous matrix pencil. This explains all 13,200. At the scan boundary the locator must be restored in the ordinary basis. The 35-word locator alone is 420 wires. Only 24 clean wires remain at walk entry, so a separate saved copy cannot coexist with the current layout.

## Two and four levels together

The exact lift from [C,E] to [A,B] is

    T = [ m + r q   r m ]
        [ q           m ]       det(T) = m².

For a block let L be the ordered product of the T matrices and H the product of m². Split the input into its remainder pair u and high quotient pair v modulo H. The low recurrence applied to u recovers the same ratios. The correct child is the low result plus adj(L)v. panels63.py checks both directions of this identity, all individual ratios, evaluations and determinants. Across six block positions with 96 examples each the new schedule passed 576 cases.

For the literal dense high update in that script, k steps at n = 17 cost Σ(8j−6) low products, 4(n−2k)+2 dense high products and 3k individual r q products. That gives 72 vs 58 scalar products for k = 2 and 106 vs 100 for k = 4. At 42 T each these cost 588 or 252 T more on a single descent before composing the matrix, cleaning it or accounting for lost polarization sharing. This rejects the specified dense construction only.

## Why the scalar leaf cannot simply replace all levels

The last step needs only one denominator value. At a higher step perturb C by mR keeping both residues and ratios fixed. The change to E is qR. Taking q = 1 and q = X and all deg R < t−1 spans all t words. The next chart exposes two residue coordinates and t−2 evaluation coordinates. Their joint rank is t at all seven higher levels. In particular E and E + m_next have the same next pivot and differ at every ground-field evaluation point. The virtual63.py tests give explicit witnesses and ranks 15,13,11,9,7,5,3. A separate 24-qubit denominator alongside the unchanged child workspace would reach 913. An in-place fusion would have to provide or reconstruct all the remaining coordinates. These facts leave open a redesigned child algorithm.

## Search for a reduction repeated across many sites

The experiments below are finite search results. They place no general bound on circuit size.

* For the paired 62-product evaluation of (xy,xy²), enumerate all 4,095² nonzero pairs of binary forms modulo the 62-dimensional product span. Of 16,769,025 forms, 67 are contained. There are 16,509,926 distinct outside cosets. A single added product direction permits just one such coset together with the original span. The 40-bit grouping is followed by exact vector comparisons of collisions. The five additional in-span products are disjoint pair sums. The original 62 output labels and the five pair differences are distinct. A singleton cannot change the result. A two-element extension pays for two new terms with identical output coefficients and can remove at most one old term.
* For the 8,280 larger groups, 2,386 fail simple rank or mask-count tests. In a group of size k there are f = 5 + k−1 free output vectors and 62 + f + 1 candidate products. A 61-term implementation must satisfy at least f+2 compatible zero-row constraints. This requires at least two independent compatible circuits of rows. The remaining 5,894 groups were checked in growthcheck63.py. The largest nullspace was handled separately by rankbox63.cpp and boxcheck63.py. Its 77 products span 63 dimensions and allow 14 free vectors. Among the 56 rows supported on six coordinates, a minimal dependency has at most seven rows. A dependency involving the other 21 rows can use at most six core rows. Exhausting the possible projected subsets and the core halves yields just one compatible minimal dependency. Therefore 15 zero coefficients are possible and 16 are impossible. The existing 62-term expression achieves the resulting bound.
* For the unilateral G correction to the fixed 25 mixed products, enumerate all 2,794,155 binary planes modulo linear functions. There are 25 in the 20-dimensional starting space. Inside each of five blocks the original four terms and their sum allow a common output shift. All 50 within-block label differences are distinct. With two or three active new terms, whose weights must sum to zero, at most 2^(k−1)−1 distinct nonzero shifts occur. At most that many old terms can disappear. The 15 larger cosets of size ten each affect only one block whose four independent outputs still require four terms. Thus a single additional direction cannot reduce this 20-term correction. This applies to 96 paid points. It does not exclude other choices of the mixed products.

## The extraction change that did reduce T

For the common interpolation across 14 nodes, write V(3) over M(3) instead of discarding T(3). The public coefficient multiplying M(3) is nonzero and the transformation is reversible. The extra product on reversal replaces the previous reversal of T(3). For quadratic T in characteristic two, T(0)+T(1)+T(2)+T(3)=0. Repay the V(2) mask against the products with T(0), T(3) and T(1) as each becomes available. One full evaluation disappears per traversal. The 4,096-row simulator test compares the independent recurrence, carry identity, the 14 targets, terminal contribution, dirty and clean workspace, and phase under three seeds. Its complete local circuit falls from 2,694 to 2,652 T at peak 888 qubits, saving 84 T in the whole raw decoder. This modification does not change the S3 gate count.
