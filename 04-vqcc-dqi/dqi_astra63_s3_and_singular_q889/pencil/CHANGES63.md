# Build 63 changes

The input source is the Apache-2.0 #55 distribution with SHA-256 78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387. The new build keeps the 12 unbiased HMR shift bits, the independent offset, the input distribution, the extraction factors and all test salts.

## Public coordinate choices

chart63.py optimizes the order of the 14 movable extraction factors. The dynamic program first minimizes how many movable unordered prefixes coincide with any of the five prior public schedules. A permutation within a prefix can still leave the same failing interpolation minor. A cost-only order preserved two of the five historical failures in the preflight model. The secondary objective is a linear circuit cost estimate plus twelve times the sum of projection weights. The weight of twelve represents the field width. Ties prefer larger total counts of admissible rank-one endpoint charts, then the earliest label. At each aligned node the builder selects the admissible projection with the least binary weight for the image of 1. The first three labels stay fixed. This keeps the original early carry identities and public polynomial. The converter selects eight distinct trace-one quadratics disjoint from the extractor factors, minimizing the sum of two shift matrix weights plus the matrix weights for the quadratic constant and its inverse. They are used consistently to regenerate the scan multiplier and both orientations of the Hermite interpolation. The old hardcoded leaf label is replaced by the last selected label. These permutations change the zero sets of intermediate pivots. They do not prove a lower average failure rate or guarantee universal correctness. The scheduler takes public orders and field operations only. The prior failures motivated the prefix objective. No measurement streams or input values enter it.

## Recursive converter coordinates

Build 63C leaves C in its local quadratic chart, with E and both payloads in the existing GF(16) evaluation coordinates. The next level applies its new chart directly to those coordinates. A sibling cross operation likewise enters its target quadratic or matrix-pencil basis directly from the parent chart. At the end of the walk the two-dimensional chart and singleton evaluation are identities. The same maps in reverse restore the expected registers. For each distinct transition from basis A to B the emitter constructs L = B times inverse(A) and checks L A = B and inverse(L) B = A over the entire field basis. This removes linear gates in the converter. It has no claimed standalone Toffoli reduction.

## Shared cross interpolation

Build 63P keeps the left matrix-pencil coordinates live for the two independent payload contractions at levels 0 through 4 in each direction. A right operand stays in its own pencil basis until its measured product has been repaid. The scalar term z at pole t contributes the paired word (z,t z) to the contraction, while the correction contributes only to the high word. The phase repayment uses these exact images of every binary output mask. This eliminates the repeated conversion back to quadratic residues for the measured phases, as well as a redundant left-hand change of basis. The original matrix-pencil identity is checked on all field basis pairs by the compiler. This optimization reduces operations without increasing live quantum state or changing the number of Toffolis.

## Coordinating the 14 extraction updates

The new hoist uses T(3) twice. First write V(3) in place of M(3), leaving T(3) available through all 14 node products. This is possible because V(3) is a nonzero public multiple of M(3) plus the head term P(3) T(3) and a linear function of P. That public coefficient is nonzero for every ground field evaluation of the irreducible factor. Reversing this step puts M(3) back. The added reverse product replaces the previous T(3) reverse product at the same cost.

Now T is a quadratic. Over the characteristic-two field its values at 0,1,2,3 sum to zero. Repay the mask on V(2) against P(2) times each of T(0), T(3) and T(1) using the saved T(3) and the existing T(0) and T(1) lifetimes. Classical mask controls make these phase payments free of charged gates. Only T(1) must be rebuilt. This avoids one complete 42-gate multiplication per traversal. The dirty target test checks 4,096 rows at all 14 nodes, the independent terminal contribution, all restored input registers, the carry, clean scratch and the output phase for three seeds.

## Terminal transfers

For the padding branch, conjugating the addition D1 += h D2 by the shear D0 += 2048 D1 also adds 2048 h D2 to D0. This linear change saves 12 T in each direction and works for every value of the five words and the control.

For the C branch of the sequential endpoint, the standard regular even-weight trajectory has a zero second jet. Thus d0 starts at zero when the two controlled additions move Ui into d0. A controlled swap does the transfer and the inverse swap reverses it. Both maps agree on this trajectory. A deliberately singular input with an inconsistent jet is outside this argument.

For the padded branch with a collapsed second head at slot 18, the synthesis denominator at slot 17 vanishes and the returned first head x is zero. Let y be the next first head and k the two words after removing the public padding scale. The required correction sends (0,y,k) to (y+k,k,0). Exchange x,y. Then conjugate the y,k swap by an addition from y into x. These two exchanges preserve the inactive branch exactly. The new extension on x nonzero can differ if the regular return has already failed.

The zero flag for the first 12-bit pass stays live over the last head handoff. Its existing truth value and the 12 derivative bits are enough to repay the second flag. The 21-helper hybrid zero test makes room for that retained bit. The call inventory and raw stage assertions reflect the new schedule.

## Reproduction

The word model checks ordinary ratios and the returned heads independently of the simulator. The panel test computes block transfers from residues modulo the square of the public factor product. Its arithmetic comparison covers the explicit dense expansion only. The build runs the regular component suite and the independent terminal and block tests. The fourteen historical batches and sampled verification require the Verify switch.
