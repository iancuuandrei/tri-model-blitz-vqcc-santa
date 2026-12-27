# What a local rewrite of synthesis can save

The bound below applies to one specific architecture. It requires the five multiplication or norm blocks in the table to be independent, exact, full-domain routines. Within each block, inputs to the nonlinear products are affine binary forms in the block inputs, and outputs are affine combinations of those products and the inputs. Arbitrary mixed controls, linear basis changes and joint generation of the two or four scales are allowed. The six-bit inverse can be multilevel. Nonlinear signals are not shared across block boundaries. Every classical branch must meet this value contract. Cleanup, measurement phases and the second construction of the lower norm are all priced at zero.

Under these assumptions the value path alone costs **at least 206 charged gates per restored head**. This does not bound an unrestricted division circuit. Fusing computations across block boundaries, computing on a smaller proven domain, a different representation or a different recurrence could evade the argument.

| Required block | Binary outputs k | Minimum weight d | Elementary bound | With integer certificates | Actual static |
|---|---:|---:|---:|---:|---:|
| Multiply by the conjugate in the 24-bit extension | 24 | 24 | 69 | 71 | 99 |
| First quadratic norm | 12 | 12 | 32 | 33 | 42 |
| Scale two 12-bit halves jointly | 24 | 12 | 46 | 46 | 84 |
| Second quadratic norm | 6 | 6 | 15 | 15 | 15 |
| Inverse on six bits | 6 | — | 6 | 6 | 21 |
| Scale four six-bit quarters jointly | 24 | 6 | 35 | 35 | 60 |
| **Total before cleanup** | | | **203** | **206** | **321** |

## Why a binary code bounds these routines

For a Boolean output f, write its polar form as f(x+y) XOR f(x) XOR f(y) XOR f(0). Each product of two affine forms contributes a matrix of rank at most two. Let a block have L such products and k output bits. Contracting its output with any binary mask selects a length-L coefficient vector. This is a linear map on the mask.

For multiplication by one common field scalar on several independent words, fix a nonzero output mask. The bilinear pairing between the scalar and the words has full row rank d, where d is the number of bits in the field. For any nonzero scalar, multiplication permutes the field and the nonzero masked component can be set to one by some input word. Thus the scalar side has no left kernel. The symmetric polar matrix has rank 2d. Conjugation is an invertible linear change. For either quadratic norm, the two squared terms are binary linear, and the remaining cross term gives exactly the same rank.

At least d products must occur in every nonzero output contraction. In particular no nonzero mask is in the kernel. The selected vectors form a binary linear code of length L, dimension k and minimum distance at least d. This argument also covers affine corrections on the two individual inputs and multiple fan-outs from one product.

In the six-bit inverse block the search independently tests all 63 nonzero linear combinations of inverse output coordinates, with zero mapped to zero. None is affine in the input. Six independent nonlinear coordinates modulo affine functions require at least six new nonlinear gates, even if a gate uses earlier nonlinear results.

## Rechecking the code length inequalities

Puncturing p positions for p below d preserves the code size and leaves distance at least d minus p. The disjoint Hamming balls of radius floor((d-p-1)/2) in the remaining L-p coordinates must fit. The script tests this for every such p. For the residual bound, choose a minimum-weight word of weight w at least d and delete its support. The dimension drops by exactly one because only the chosen word and zero can live entirely in its support. A remaining nonzero image has weight at least ceil(w/2), by comparing the two preimages that differ by the chosen word. This gives the recursive lower bound d plus the minimum length for dimension k-1 and distance ceil(d/2).

The stronger exclusions use four polynomials. Write K_j(i) for the coefficient of t^j in (1-t)^i (1+t)^(L-i), and F(i) for a nonnegative integer combination of K_j(i) with j greater than zero. Summing K_j over all ordered pairs of codewords at their pairwise distances yields a sum of squares. Each square corresponds to a subset of j bit positions and squares the sum of its parity signs over the codewords. Hence the ordered-pair sum of F cannot be negative. If M is the code size, that sum is at most M times (F(0) + (M-1) max F(i)), with the maximum taken from i=d through L. A negative upper bound rules out the proposed length.

| Excluded length | Dimension | Distance | Upper bound on size | Required size |
|---:|---:|---:|---:|---:|
| 32 | 22 | 6 | 3,710,516 | 4,194,304 |
| 69 | 24 | 24 | 5,064,198 | 16,777,216 |
| 70 | 24 | 24 | 8,768,557 | 16,777,216 |
| 32 | 12 | 12 | 3,082 | 4,096 |

Run python -I -S service_bound.py to verify the integer certificates and all table entries with just the standard library. The independent recheck uses polynomial convolution in check_polynomials.py. The optional --search argument to service_bound.py uses SciPy for candidate coefficients. The script accepts a candidate only after computing the full inequality with exact integer arithmetic. Run the search on a copy if retaining the original certificates.

## Implication for the target

The measurements have about 5,021 gates per shot left to save. The present closing spends approximately 339.94 gates at each of 33 slots. Reducing only that cost requires a mean below 187.79. Even if every separate block attained its lower bound and all remaining costs vanished, about 601 more gates would still be needed elsewhere. This is an optimistic calculation with a fixed input distribution, gate counts outside the closures, width and confidence factor. It is not a measured score.
