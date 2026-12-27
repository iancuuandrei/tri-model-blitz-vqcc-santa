# FeMoCo76o113e from the checked FCIDUMP

## Verdict

The lowest submission cost measured here is **471,759,862.475749**, or **7.11294×** the
official sample cost of 3,355,599,588.3155365. The supplied 243,995,920 reference
and the 225,000,000 goal both remain out of reach in these runs. This result is
for chemistry alone. No Kaggle upload was made.

The selected model uses R = 10, B = 159, C = 54, eight-bit angles and J = 5.
I expanded B beyond the requested training grid when the in-grid quantized fits
at six to eight bits missed the error limit. Expanding 145 to 159 keeps the
same inner QROAM block count while adding fourteen directions per group.
It raises the number of loaded rows from 1,526 to 1,666. This is the best of
the **compiled, officially scored** candidates in this experiment. Most of the
other candidates received exact numerical checks only.

## Why the normalization target cannot work

Write H for the decoded one-body matrix after absorption, L for its nuclear
norm, a for the vector of native identity offsets, and w for the signed
coefficients of the rank-one projectors. For each column k, define

    r_k = |a_k + sum_b w_bk| + sum_b |w_bk|
    g0  = E_upper - E_core + 113 beta_1 = -559.1324731485038 Ha
    Lambda = L + sum_k r_k^2 / 4
    gap    = g0 + L - tr(H) + sum_k a_k^2 / 2

The triangle inequality gives r_k ≥ |a_k|. Subtracting the gap from twice
the normalization yields a sum of nonnegative contributions and a constant.

    2 Lambda - gap
      = -g0 + L + tr(H) + sum_k (r_k^2 - a_k^2) / 2
      ≥ -g0

The middle term L + tr(H) equals twice the sum of positive eigenvalues.
The verifier requires gap > 3.914898. Consequently, in exact arithmetic,

    lambda_eff > sqrt(3.914898 × 559.1324731485038) = 46.78617959252637.

This lower bound depends on the fixed FeMoCo shift. It rules out the
proposed range 40–43 and also excludes an approach to a vanishing radicand
from large positive offsets. It is a bound, with no assertion of attainment.
The verifier additionally computes a high-precision radicand from the
submitted data. The old 46.86209255 is only about 0.162% above the bound.

An independent numerical reconstruction of the selected NPZ gives
3.2622385614 Ha from the positive spectrum and 38.3914816275 Ha from
the triangle-inequality slack. With the constant these sum to
600.7861933374 Ha, equal to 2 Lambda − gap. The latter slack accounts
for about 92% of the distance above the bound before the square root.
The numerical checks and the exact input hashes are retained in the
evidence directory of the source archive.

At T_heur = 6,422 and Q = 405, the 3,217-CCX layout costs more than
243,600,665.56 even at this limiting normalization. A strict sub-225M score
there requires at most 2,726 CCX at the bound, or 2,716 at 46.862. The selected
shape costs 9,089 heuristic Toffolis and 431 qubits. At its measured
normalization it would require at most **837 CCX per pass**. Both the
factorization shape and the loader matter.

## What the verifier actually scores

I read the complete official verify.py and the reference, math, circuit and
preparation implementations used for the run. The SHA-256 of verify.py is
0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d.
All original input hashes are in official-inputs.json.

* N = 76 and eta = 113. The official reader checks the 128,128,348-byte
  FCIDUMP and rounds the two-electron integrals to float32 before expanding
  their eightfold symmetry. The shift file is independently hash-checked.
  The verifier replaces submitted Hsym_lower and H1_I. It reconstructs S
  from its float32 packed lower triangle and beta_1 = H1_I − tr(S)/2.
  There is no free global basis change of the reference integrals.
* The NPZ must contain real, finite U[R,B,76], W[R,B,C], H2_I[R,C],
  H1_I[scalar] and Hsym_lower[2926], with positive dimensions and unique
  entries. The submitted W is lowercase w in the formula. The identity
  offset is a = H2_I − sum_b w. The solver stores the actual decoded
  vectors in U. The official calculation gets the vectors from the circuits.
* The integer edge list has 75 ordered pairs. Starting at orbital 0, each
  step joins an already visited parent to a new child. The rotation angle
  is pi times the word divided by 2^(brot−1), for 1 ≤ brot ≤ 63. The first
  76 decoded rows encode the one-body eigenvectors. Subsequent rows are in
  group-major, basis-minor order. All rows are normalized.
* With I the identity and V the chemist-order ERI matrix, define
  X_k = sum_b w_bk u_b u_b^T within each group. The implementation uses
  the lower triangle to symmetrize X. Its two-body error is the Frobenius
  norm of sum_k X_k ⊗ X_k − V − (S ⊗ I + I ⊗ S)/2.
* The absorbed matrix is H = oei − sum_r (pr|rq)/2 − 113S/2 + beta_1 I −
  sum_k a_k X_k. The verifier assigns each one-body vector v_j to a
  distinct exact eigenvalue of H by maximum total absolute eigenvector
  overlap. The one-body error is the Frobenius norm of
  sum_j lambda_assigned(j) v_j v_j^T − H. Signs and row permutations of
  the one-body vectors are free. The matrix H changes with the two-body
  words. E_SOS = E_upper − gap, with E_upper = −22140.27335 Ha.
* Both errors must be ≤ 0.020 Ha. Lambda > 49 and gap > 3.914898 are
  strict inequalities. The gap must also lie in (0, 2 Lambda), with the
  Decimal calculation consistent to the verifier's tolerance. The gate
  applies to coefficient errors. It gives no independent measurement of
  the many-body ground state.
* There are ceil(75/J) loaders. Selection uses exactly ceil(log2(76+RB))
  qubits. The J little-endian word registers share their layout across
  all loaders. The final batch is padded with zeros if required. Each
  loader XORs the next batch against the preceding batch, with an all-zero
  predecessor for the first loader. The verifier tests both traversal
  directions, consistent shot outputs, clean scratch, restored addresses
  and zero phase. It rejects Z_POW and any loader wider than 128 qubits.

## Cost sweep and matrix-rank relaxation

The isometric packed-pair map stores the diagonal once and multiplies each
lower off-diagonal by sqrt(2). The matrix V* in this basis is V shifted by
(S ⊗ I + I ⊗ S)/2. Its dimension is 2,926. The submitted two-body Gram
matrix is positive semidefinite of rank at most RC. The nearest such
matrix in Frobenius norm retains at most the RC largest positive
eigenvalues of V*. All discarded eigenvalues, including the negative
ones, count in the residual. Over this grid that residual is the tail
norm in grid.csv. Ranks 289 and 290 give 20.18731 and 19.85843 mHa
respectively, so the first viable rank is 290. For example, rank 288
has a 20.51435 mHa floor, rank 320 has 11.74313 mHa, and rank 405 has
3.89550 mHa. This relaxation permits arbitrary symmetric factors. The
grouped projectors and the angle lattice impose further constraints.

grid.py invoked Google's heuristic_costs for every R in 7–10, B in 95–145,
C in 32–54 and brot in 6–8, and evaluated J in 3–6. Of 56,304 rows,
9,792 fail the spectral test. Among the 46,512 survivors, Q spans 386–710.
A target of 360 qubits is outside that grid. At the normalization lower
bound and 3,200 CCX per pass, 8,240 rows survive both necessary tests.
At 2,800 CCX the count is 18,363. These are counts of cost and rank
possibilities. No fitted accuracy is implied.

For the exact preparation cost, write l(x) = ceil(log2(x)), M = 76 + RC,
d = l(B)+11 and o = l(M)+10. QR(L,m) chooses the cheaper of the two integer
neighbors of max(0, log2(L/m)/2) in L/2^k + m(2^k−1), then rounds the cost
up. QI(L) is the corresponding inverse cost with m = 1. Let k1 be the
QR(M,o) exponent. Starting from the QR(RCB,d) exponent, the inner method
lowers k until l(RC ceil(B/2^k)) + (2^k−1)d < 75 brot. In this grid
2^k ≤ B. Write h = 2^k. In the following formulas QR and QI denote costs.

    T_outer = 8 l(M) + QR(M,o) + QI(M) + 2o + 1
    T_inner = RC ceil((B+1)/h) + hd + QR(RC,B+1) + B+1 + 76 + d + 8 l(B+1)
    T_heur  = T_outer + T_inner + 150 (2 brot − 1)
    P_o = l(M) + 2 + o + 10
    P_i = l(B+1) + 2 + d + 10 + l(R) + 2
    A_o = l(M/2^k1) + 2^k1 o + max(0,l(M)−2)
    A_i = l(RC ceil((B+1)/h)) + (h−1)d + max(0,l(B+1)−2)
    A_angle = loader_width − l(76+RB) − J brot
    Q = P_o + P_i + J brot + max(A_o,A_i,A_angle)
    score = lambda_eff × (T_heur + 2 C_angles) × Q

The sweep charges the full 128-qubit loader width. In this range the
preparation workspace dominates even then. The measured result uses 386
outer, 6,453 inner and 2,250 Givens Toffolis. Outer and inner persistence
are 42 and 45 qubits. Their workspace costs are 96 and 304. With 40
persistent angle bits this gives 431 qubits.

## Training method and limitations

Five independent seeds covered five shapes. This is a sampled numerical
search. The exact discrete cost grid is much larger. The runs used native
Windows CUDA, an RTX 5050 Laptop GPU and fp32 tensor arithmetic for the
hot residual calculation. Final numerical checks used float64 on CPU.

1. Initialize each group with coordinate directions and sampled pair
   directions, biased by exchange strength. Fit projected spectral columns
   by regularized least squares. The joint optimizer normalizes each orbital
   direction, projects its gradient onto the sphere tangent plane and uses
   preconditioned limited-memory BFGS with CUDA graph replay and an Armijo
   retry. It minimizes one quarter of the squared Gram residual. These
   normalized rank-one directions are the useful orbital degrees of freedom.
2. With A equal to H before subtracting the offsets, use the fixed-shift
   SOS dual g0 + max_{0≤D≤2I} [−tr(AD) − <D,V*D>/2]. For a PSD Gram
   matrix this follows by expressing twice the negative eigenvalue mass
   as a support function and minimizing the offset quadratic. Use the
   clipped, accelerated density iterate on V* as a heuristic initializer.
   V* has a small negative eigenvalue, so the reference iteration alone
   is no certificate of a global optimum. The fitted native offsets start
   at a_k = −<D,X_k>. A small D ⊗ D training bias encourages a favorable
   gap. The numerical checks always compare to the unmodified V*.
3. Regularize the smoothed absolute column sums, including the identity
   term. Right-orthogonal Cayley updates within a group sparsify the
   columns without changing their Gram matrix in exact arithmetic. A
   reciprocal rescaling w → t w and a → a/t keeps H fixed and sets the
   gap to 3.9151. The Gram matrix changes by t², so e2 is remeasured.
   The reported continuous trials also include this adjustment.
4. Encode a 76-leaf balanced tree. Rank the branch angles by incoming
   radius, projected weight sensitivity and distance to the lattice.
   Freeze a growing fraction on the integer lattice and refit the free
   angles and weights. The coarse low-bit probes also used a partial
   straight-through update. The selected path uses the 52-stage hard
   freeze schedule. Extra projectors come from leading eigenvectors of
   preconditioned residual modes in two rounds of seven per group.
5. The one-body solver sweeps the integer rotations against the actual
   Frobenius residual of all other rows. It rechecks the Hungarian pairing.
   Internal node signs are chosen bottom-up to remove the high word bit
   without changing the rank-one projectors. In the selected run the
   maximum entrywise vector deviation after a whole-row sign was
   6.39 × 10^−16. The parity step forces an even XOR of the five least
   significant bits per absolute batch from batch 7 onward. It changes
   the word at the smallest branch radius and refits the two-body weights.
   Consecutive constrained batches give one rank saving on each of seven
   deltas. The rank sum falls from 525 to 518. Stronger checks exceeded
   the two-body budget. The proposed rank sum below 340 was not reached.

## Numerical trials

The tables display rounded values. Full precision is retained in RESULTS.json
and pareto.csv. A numeric pass tests the two residuals, the gap and the
normalization in the independent computation. Only the two compiled layouts
received official salted calls. A real-vector row uses the ideal one-body
eigenvectors and is a diagnostic.

### Continuous fits after the gap adjustment

| Run | R × B × C | bits | e1 mHa | e2 mHa | Λ | λ_eff | rank sum | numeric gates |
|:--|:--|--:|--:|--:|--:|--:|--:|:--|
| a2 | 9 × 127 × 45 | real | 0.00000 | 25.32174 | 2166.67530 | 130.192830 | — | fail |
| ar | 9 × 127 × 45 | real | 0.00000 | 24.49263 | 338.40737 | 51.327082 | — | fail |
| b | 10 × 145 × 54 | real | 0.00000 | 14.75178 | 1449.73916 | 106.472623 | — | pass |
| br | 10 × 145 × 54 | real | 0.00000 | 12.72840 | 344.49433 | 51.789299 | — | pass |
| br2 | 10 × 145 × 54 | real | 0.00000 | 13.61812 | 294.01217 | 47.820979 | — | pass |
| c | 8 × 127 × 54 | real | 0.00000 | 29.48143 | 1360.93117 | 103.155394 | — | fail |
| d | 9 × 111 × 44 | real | 0.00000 | 38.84226 | 1397.92893 | 104.550156 | — | fail |
| e | 7 × 135 × 54 | real | 0.00000 | 35.34320 | 1686.76672 | 114.858142 | — | fail |

The nondominated measured rows for the pair (e2, lambda_eff) are br, br2.
The in-grid 9 × 127 × 45 run finished above the error limit despite
25,000 initial fit steps. Its regularized continuation improved the
normalization substantially. An unsuccessful local solve is no proof
that a passing fit at that shape is impossible.

### Quantized fits with nearest one-body rounding

| Run | R × B × C | bits | e1 mHa | e2 mHa | Λ | λ_eff | rank sum | numeric gates |
|:--|:--|--:|--:|--:|--:|--:|--:|:--|
| q6 | 10 × 145 × 54 | 6 | 209.61469 | 80.85420 | 330.52459 | 50.722240 | — | fail |
| q7 | 10 × 145 × 54 | 7 | 101.97347 | 47.27054 | 308.56429 | 48.997878 | — | fail |
| q8 | 10 × 145 × 54 | 8 | 50.41070 | 22.47378 | 302.22499 | 48.488701 | — | fail |
| q10 | 10 × 145 × 54 | 10 | 12.10330 | 14.17121 | 298.09956 | 48.154451 | — | pass |

### Quantized fits after one-body optimization

| Run | R × B × C | bits | e1 mHa | e2 mHa | Λ | λ_eff | rank sum | numeric gates |
|:--|:--|--:|--:|--:|--:|--:|--:|:--|
| par0-15 | 10 × 159 × 54 | 8 | 11.08335 | 19.37616 | 299.48315 | 48.266810 | 525 | pass |
| par1-7 | 10 × 159 × 54 | 8 | 12.67510 | 19.25026 | 302.35065 | 48.498846 | 518 | pass |
| par2-7 | 10 × 159 × 54 | 8 | 19.12924 | 27.02240 | 306.11339 | 48.801650 | 511 | fail |
| par3-7 | 10 × 159 × 54 | 8 | 15.97491 | 27.79635 | 307.57927 | 48.919109 | 519 | fail |
| par4-5 | 10 × 159 × 54 | 8 | 17.44437 | 42.22427 | 316.84883 | 49.655430 | 525 | fail |
| par4-7 | 10 × 159 × 54 | 8 | 19.93853 | 39.92618 | 315.90200 | 49.580720 | 521 | fail |
| q7fine | 10 × 145 × 54 | 7 | 26.59392 | 36.32879 | 313.46050 | 49.387553 | 450 | fail |
| q8fine | 10 × 145 × 54 | 8 | 10.40045 | 21.68331 | 304.52012 | 48.673662 | 525 | fail |
| r8 | 10 × 159 × 54 | 8 | 10.83933 | 18.66068 | 308.41488 | 48.985939 | 525 | pass |
| r8p | 10 × 159 × 54 | 8 | 10.91426 | 18.78652 | 308.81243 | 49.017701 | 525 | pass |
| r8x | 10 × 171 × 54 | 8 | 11.57784 | 17.70832 | 302.49592 | 48.510571 | 525 | pass |
| trim143 | 10 × 143 × 54 | 8 | 10.79391 | 24.45949 | 305.92597 | 48.786612 | 525 | fail |
| trim145 | 10 × 145 × 54 | 8 | 11.49761 | 21.46481 | 304.57988 | 48.678469 | 525 | fail |

The nondominated measured rows for (e1, e2, lambda_eff, rank sum) in this
last table are par0-15, par1-7, par2-7, q7fine, q8fine, r8, r8x. Dominance here compares all four numeric objectives
prior to the pass filter. Changing a register width also changes the
meaning of the rank sum. The two trimmed trials show the price of removing
basis directions in this specific fit. Additional search checkpoints in
the logs include surrogate losses before exact reconstruction. They are
excluded from the numerical frontier.

## Circuit synthesis and qualification

The supplied solve143 and Neon plans specialize to a different address
count and word width. The new implementation carries over the clean
fan-out and proof protocol and derives all controls from the new table.
The first layout splits 1,666 addresses into 27 groups of 64, at 7,904 CCX
per pass. Reversible packing improves the layout without changing the NPZ.

For address x put z = floor(x/64), c = floor(x/16) mod 4. For z < 21 use
high coordinate x mod 64 and low coordinate z. In the tail use high
coordinate 64 + x mod 16. The low label starts at (z mod 8) + 8c. XOR it
with 27 when its bitwise overlap with 22 has odd parity, XOR with 13, then
XOR with 9 when its new overlap with 11 has odd parity. This bijects the
tail labels to 0 through 20 on complete 16-address sectors, with a final
partial sector. All 1,666 valid coordinate pairs are distinct. The 14
unused entries have zero table data. The circuit reverses its input
relabeling before terminating.

The 80-by-21 table is written in the algebraic normal form of the low
coordinate. For two low monomials x_i and x_j with high coefficients A
and B, one product (x_i XOR B)(x_j XOR A) generates both mixed terms.
The pure high AB and pure low x_i x_j corrections are applied by CX.
Linear dependencies among the mixed output columns share a product.
Multiple destinations use one clean temporary followed by HMR and a
conditional CZ on the same two controls. The 104 fixed CCX and ten CCX
per independent mixed column cost 454 per loader for the first eight
and 444 for the last seven. The total is 6,740 CCX per pass.

All 15 serialized loaders were independently decoded and proved on all
1,666 addresses, with 40 formal input word variables. Selection is restored
and every scratch bit is clean. The phase coefficient vanishes for each
independent HMR result. The checker forbids word controls, conditional
data gates and arbitrary rotations. It rejected 16 mutations per loader,
240 in total. The 128-qubit maximum is attained. The official verifier
was called with the empty salt and two distinct nonempty salts, with
no seed or shot-count overrides. Each call verified 106,624 shots.
That gives 319,872 shots for this submission. The 234,048 figure in
the brief assumes 1,219 addresses. The peak process RSS for the selected
three calls was 966120 KiB. See the run receipts for individual peaks.

A second end-to-end native run is recorded in the attached evidence. Matching checkpoint and submission hashes covered 10 of 10 files. The generated submission NPZ matched byte for byte. A clean extraction of the compiler sources regenerated all 15 KMBs from the selected NPZ and reproduced the exact bytes of best.zip.

The source archive contains code, measurements and documentation. No
external chemical solution or precomputed loader is needed. The referenced
competition discussion could not be independently retrieved here. A local
pass and source provenance do not establish prize eligibility.
