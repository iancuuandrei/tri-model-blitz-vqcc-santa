# Inverse-square-root phase at n_p = 10

The verifier requests a relative tolerance of 2^-24 in turns for x from 1 to 3,133,452. For each x the reference uses r = isqrt(floor(2^130 / x)), target = ((r+1) >> 1) mod 2^64 and tolerance = r >> 25. The error is a signed modular difference. The synthesis charge depends on the minimum absolute slack over the domain. A small input can have the largest relative error while a larger one determines the charge.

The results in this study concern the stated instance and the generated circuits. In particular there is no assumption about unpublished leaderboard scores.

## Packed normalization

Let k = (21 − floor(log2 x)) div 2 and n = x · 4^k. For k=0 the top two bits of n are either 01 or 10 because x < 3 · 2^20. For k≥1 the bottom 2k bits vanish. The following code uses those two facts.

* Copy the high bit of n to position 21. Put the indicator of k=0 in position 20.
* For k=0 the lower 20 bits are unchanged.
* For k≥1 put n20 XOR n21 in position zero and a single delimiter in position 2k−1. Leave every other low position as in n.

For a zero tag the first odd position carrying a one gives k. Clear the delimiter, recover n20 from the low bit and n21, then clear the low bit. For a one tag the missing bit is the complement of n21. Right shifting by 2k recovers x. This is an injection for the full input domain. The leading nonzero base-four digit ensures that the tag never needs to describe zero.

The 32-wire construction builds Pj = [k≥j]. X20 pays for the prefix scratch because P1 = 1 XOR x20 XOR x21 is already available. A pruned butterfly implements the base-four shift. The marker is Pj XOR P(j+1) on position 2j−1. On the way down Pj is P(j−1) AND NOT marker(j−1). Each such product erases with one X-basis measurement and a conditional CZ in the appropriate frame. Its inverse recomputes the product. Both directions cost 53. All ten temporary wires return to zero at the cut.

Only seven linear combinations of the predicate columns control the butterfly. In order they are P1 XOR P9, P2 XOR P10, P3, P4 XOR P8, P5, P6, P7. The three exceptional predicates P8, P9, P10 are the conjunction of P7 with the complement of their corresponding folded coordinate. The 30-wire version uses a temporary for these products. The 29-wire version borrows a data line for the three-control gates and distributes each marker product by conjugating a single CCX with CNOTs. The 22-wire construction uses a different representation. After taking x20 XOR x21 as tag t, the sector t=0 has x21=0. In that sector write j=k−1. Conditional rotations and disjoint exchanges for j descending from nine to one set a second flag and a delimiter on the previously zero leading pair. Later rotations move that delimiter into bit 2j−1. The ten rotations on the sector t=1 net to the identity. The decoder in packing.py gives both n and k. The full 22-wire map is a permutation because it is a composition of X, CX, CCX and CSWAP gates.

Packing is useful only at a cut where the next operation can accept the code. The ordinary root consumes the top pair and subsequently the low data containing the marker. In the integrated comparison we cancel the marker inserts and their immediate decodes, then expose the binary scale before arithmetic. This leaves an explicit scale and does not reduce the later divider's peak. The smaller results apply to the normalization primitive alone.

## Fused pair of complete non-restoring division rows

For this section d = 257 + 2v with 0≤v<128. Retain the old sign s and write a for the lower 11 bits entering two consecutive rows. Let

    mid = (a + (2s−1) · 2d) mod 2048
    t   = mid >> 10
    b   = 1024t + ((mid + (2t−1) · d) mod 1024).

The inverse first replaces the low ten bits of b by their difference with (2t−1)d, retaining t. It then subtracts (2s−1) · 2d modulo 2048. Both formulae are checked over all 524,288 unrestricted assignments. The generated pair costs 16 forward and 16 back with seven carry temporaries. Narrower banks incur additional undo costs.

For fixed measurement outcomes, X and CX give affine operations over GF(2). A CSWAP changes two columns by the same product. CCX changes one column by a product. Measurements can drop columns and classical conditions are fixed. The phases cannot update data. For an XOR-AND network with r products the degree of any output is at most r+1. To see this, eliminate product nodes in reverse topological order in the multilinear Boolean polynomial. Replacing a node by a product of two affine forms increases a monomial's degree by at most one, since powers of each Boolean variable reduce to that variable.

The degree-17 witness can be checked without constructing an entire polynomial. Use 18 independent bits u, let s = bit 10, v = u >> 11 and restrict bit zero of u to zero. This leaves a 17-dimensional affine cube. In the forward direction use a = ((u mod 1024) − 1024s) mod 2048. In the reverse direction use b = 1024·bit9(u) + (((u mod 512) − 256) mod 1024). XOR all output words on the forward cube to obtain 512. The analogous XOR on the inverse cube gives 1024. A polynomial of degree at most 16 would XOR to zero on either cube. So the update requires at least 16 products in each direction in this representation.

The result also applies to the actual local input states at the pair starting at t=8 in the binary divider. The independent enumeration in coverage.py found 393,216 local states and zero missing points on either 18-bit cube before fixing bit zero. This matters because a lower bound based only on impossible inputs could otherwise be irrelevant. The bound assumes that the row pair sees only its local binary input, divisor and affine scratch or arbitrary borrowed lines. Extra input-dependent nonlinear functions, persistent carry-save digits, other encodings and different boundary states are outside the claim. It is not a bound for all inverse-square-root oracles.

The raw emitted circuit gives a second check of the witness. The script rowaudit.py locates operations 7,336 to 7,559 of the unsimplified parent and simulates the actual qubit columns there. It verifies the local transition and its inverse for all x. Both 131,072-point affine witnesses occur in full. The parent digest and XOR values are recorded in analysis/rowaudit.json.

## What carry-save phase emission buys

For a single 10-bit modular operation let s be the old sign, M the mask of ten copies of NOT s, S = x XOR d and C = 2 ((x XOR M) AND d). Ordinary addition gives

    x + (2s−1)d = S + (2s−1) C  mod 1024.

The subtraction case follows by complementing x, adding d, and complementing the result. The two constant-one bits of d require only affine operations. Its seven varying bits cost seven products. After emission, restore x by XOR and erase the carry products by HMR with CZ. To emit negative C, complement the nine carry bits under NOT s and add a bias of −1022 modulo 1024, which is 2. This is valid for this modular phase because a wrap is an integer turn.

The script carrysave.py checks the resulting phase, data and clean workspace on all 262,144 local assignments. Binary costs 8 forward and 8 reverse with 7 arbitrary rotations and 1 direct T at 25 wires. Carry-save costs 7 forward and zero reverse but 14 arbitrary rotations and 2 direct T at 27 wires. Seven more fine rotations outweigh nine saved products at the benchmark precision. The carry-save output also lacks a binary quotient sign for the next row. This is a local phase experiment. It cannot replace the middle of the binary division without another sign-computation method.

## A single divider and a direct leading phase

For m variable root bits set q = floor(sqrt(n) / 2^(10−m)), d=2q+1, R=2^(9−m) d and Δ=n−R². With z = −Δ/(2R²),

    R / sqrt(n) = 1 + z + (3/2)z² + (5/2)z³ + O(z⁴).

The signed odd coefficient M(d) approximates 2^(p−1+f)/R². The product P = floor(−Δ M / 2^f) estimates 2^p z. A lookup returns the digits of (M+2^L−1)/2. A bit selects addition or subtraction of Δ shifted by its bit index. This implements the signed-digit product because the sum of all the binary weights is 2^L−1. The exponent is carried independently. We count the lookup, every shifted adder, retained digits, sign extension, inverse, endpoint routing and phase synthesis. The deliberately transparent implementation retains the coefficient, exact product, square and triple while the divider runs. Its width is an achievable cost for this schedule, and gives no lower bound for streaming implementations.

The upper l bits of P describe its bin midpoint Z · 2^a, where a = p−1−m−l and Z is odd. The square uses signed digits of Z. Each cross term is a constant minus four times an XOR times a binary weight. It therefore takes l−1 shifted XOR words to subtract the nonconstant terms from (2^l−1)². The correction C comes from 3Z² shifted right by p+1−2a. This is a quadratic approximation. In the optional minimax version the cubic is approximately absorbed into the slope using

    z³ − (3/4)h² z = (h³/4) T3(z/h),   h = 1/d.

Here T3 is the third Chebyshev polynomial. The approximation adds 15/(8d²) to the unit slope. The actual interval for z is slightly asymmetric and may extend beyond h, so the final test uses the exact domain. The minimax code also rounds P and C at their fixed-point cuts.

With U=P+C the unsplit output is floor((2^p+U) · 2^(27+m−p) / d). It uses 26 binary quotient decisions. The split circuit emits H(d) near 2^(27+m)/d directly and computes floor(U · 2^(27+m−p)/d) as a signed tail with 26−m binary decisions. The tail has a separate sign phase. Both are shifted by k using reversible permutations. The split is valid because the two phase factors multiply. This does not make the second router, lookup or additional rotations free.

For the direct head, minimax.py scales each legal constraint by 2^(10−k), so one integer head increment always moves the phase error by 2^38 scaled units. The intersection for each address d is an interval [L_d,U_d]. A native HiGHS linear program maximizes a common continuous normalized slack. Rounding each interval midpoint to the nearest integer independently maximizes that address's minimum scaled slack. The reported phase margin and price are recomputed in unscaled verifier units over all inputs. This optimization fixes the selected head representation only.

## Closed circuit and provenance

The lowest cost obtained here retains the continued root and the two later divisions from the Apache-2.0 local baseline. It uses its supplied 33 angles, including complemented inputs, and one direct T. The source-stage data are in analysis/choice.json. Every inverse and the two directions of the rotation router are included. A separate exact arithmetic pass found the minimum slack of 62,523,662 units at x=2,736. The worst relative usage occurs at x=698.

The changed divider tail treats a selectable carry as the carry from a virtual low cell. MAJ(a,b,a XOR z) equals a XOR z(a XOR b), and its borrowed low sum b XOR z can be restored by CNOT. In the two-bit residue reconstruction there is no subsequent inverse to pay a measurement debt, so a temporary with an explicit erase is used instead. The upper correction adds the sign extension of a biased two-bit lift minus one. The carry recovery uses a nonlinear feature basis fitted on the reachable seven-bit truth table with a bounded reversible schedule. Extra router wires preserve swap predicates until both destinations have had their phase applied. Erasing those predicates costs a conditional pair of CZ gates because the XOR of swapped data is invariant. The explicit exponent variant computes the two required low perturbations of P directly from the four scale bits.

The normal build needs no pre-existing .kmx or .kmb circuit. The included generator lineage, license files and modifications are recorded in NOTICE and LICENSES. The reference arithmetic file has an exceptional-input dictionary. The local model explicitly empties it and normalizes every x. The official files, vqk and the separate qhdl tools remain external validation dependencies.
