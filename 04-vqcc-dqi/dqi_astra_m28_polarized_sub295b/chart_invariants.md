# Why the small aligned map cannot directly replace the 166-gate step

All 190 aligned half-steps in each direction require a coefficient invariant of degree 12 over the binary field. None has the invariant of a direct coefficient lift from GF(4), GF(8) or GF(16). This holds for the exact order and charts recorded by the compiler. The statement concerns the joint operation with the two output roles preserved. It does not rule out a different chart schedule, a sum of several small tensors, a change mixing the two outputs or a different circuit for the same operation.

## Two field directions determined by the residual

Write F = GF(2¹²), K = F[θ] with θ² + θ + 2048 = 0, and let a bar denote the K/F conjugate. Write N for the K/F norm. In the native Wronskian coordinates the two outputs, up to invertible public maps on each role, are

    P(z,n) = z² n
    R_t(z,n) = (t z + z̄) n + overline(z n).

This follows from geometry and evaluate in aligned_wronskian.py and the two uses of the paired products in aligned_native.py. Each B half has an additional nonzero scale on the residual. That scale preserves its singular directions.

For fixed z, the residual map on n has determinant N(t z + z̄) + N(z). Indeed n ↦ a n + b n̄ has determinant N(a) + N(b) in characteristic two. For every selected t the determinant vanishes on exactly two distinct projective lines. Call their representatives z₀ and z₁. Their scales and order may be chosen freely.

## An invariant of the joint operation

In z = x z₀ + y z₁ set X = x², Y = y², h = z₁/z₀ and s = h². The determinant of the product map on n is N(z)². Up to the nonzero factor N(z₀)² this becomes

    X² + (s + s̄) XY + N(s) Y².

For a form aX² + bXY + cY² with b nonzero, define δ = ac / b². Independent scaling of the two axes, interchanging them, and multiplying the whole form by a nonzero constant leave δ unchanged. A change of basis on the input n or on the product output only multiplies the determinant by a constant. The residual singles out the two axes intrinsically. Thus

    δ = N(s) / (s + s̄)².

There is a second way to compute this quantity using only the actual chart parameter. For r = z/z̄, the residual singularity condition gives

    t r² + N(t) r + t̄ = 0.

The two roots r₀,r₁ satisfy r₁/r₀ + r₀/r₁ = N(t). Since s/s̄ = (r₁/r₀)², the same invariant equals 1/N(t)². The independent Python check solves for both singular lines by binary linear elimination and verifies both formulas on every half-step.

## Consequence for the proposed small-field construction

For the common model with cross term C = (X+Y)(u+v), consider the product coordinates

    (Xu + α C, Yv + β C).

The determinant is β X² + (1+α+β) XY + α Y². A zero middle coefficient would make it a square, which is impossible for the nonsingular product. Otherwise the invariant is αβ/(1+α+β)². Any coefficient pair in a proper subfield therefore gives an invariant in that same subfield. More generally the same test applies to a normalized multiplication pencil whose determinant coefficients all lie in that subfield.

For the unweighted model α = β = 1, the determinant vanishes for a primitive cube root of unity as X/Y. The rank-9 SAT witness is valid for its stated truth table. That truth table fails the physical multiplication test. Changing just the two weights to elements of another proper subfield also cannot repair the direct lift on the compiled charts.

## Reproduction

Run python -B chart_invariants.py in the extracted evidence directory. The supplied receipt is located at receipts/chart-invariants.json. Move that receipt aside before requesting a fresh write, or invoke the script with --check to compare the supplied data without a write. The script depends only on Python and the two placement manifests. It implements GF(2¹²) from the polynomial 0x1053.

The compiler hoists the first three half-steps. For each node a from 7 to 16 the remaining earlier doubles are j = 2 through a−1. There are 95 A halves and 95 B halves. In the recorded order, the A half uses the base t for the current node. The B half adds the reciprocal square root of the difference of the two scheduled κ values. This yields 105 distinct parameters. Every δ has absolute trace one and exact binary degree 12. The script also checks α = N(s)/N(1+s), β = 1/N(1+s) and their determinant invariant.

The first A half at a = 7 and j = 2 has t = (1171,3057), roots (1,0) and (4,1), and δ = 2412. The smallest positive d with δ raised to 2ᵈ equal to δ is 12. The reverse order reuses the same tensors.

