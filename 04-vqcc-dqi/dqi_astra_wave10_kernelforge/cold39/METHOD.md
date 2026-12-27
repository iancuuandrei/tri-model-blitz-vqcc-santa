> Historical parent notes. See KERNELS.md and expected.json for the revised build.

# A cubic correction at 889 qubits

The production circuit has 327918 static Toffoli-like gates. Its score uses charged gates after classical guards. The source starts with the Grand Fusion archive whose SHA-256 begins 1aaea5c82ac2955a. It keeps both synthesis traversals, the existing paired border, the merged first Hermite cell, the mask selector and the random cyclic label change. Those features receive no credit as new savings.

## Four half steps with four interpolation values

Write F for GF(4096) in the polynomial basis modulo 0x1053 and K for F[θ] with θ² = θ + 2048. Each head p, A, B and C represents a linear polynomial. Define qᵢ(z) = z² + z + κᵢ. Write xᵢ(Z,z) = √Z₀ + (z + √κᵢ)√Z₁ and s = √C₁. All sums are in characteristic two.

Starting with numerator Y and denominator 1, each half step sends (n,d) to ((d+P n)/qᵢ,n). The derivative correction uses xᵢ(P,z)n on a B step and √P₁ n on an A step. The B step also divides the running correction by qᵢ. Expanding B₀, A₁, B₁ and A₂ gives

    M = x₁(B,z) + s B
    T = q₁(√A₁ + s) + M A
    H = q₁ x₀(p,z) + q₀ M + T p
    correction before the B₀ scaling = (T + H Y)/q₁

H has degree at most three. Four samples at 0,1,2,3 recover all fourteen node updates. At zero, the terminal pass uses the same expression with coefficient 1470 on the unscaled raw words. This also removes the fourth derivative product from the terminal chain. The chart entry between A₂ and B₂ uses the rank-one endpoint multiplied by √(κ₂ + κₐ). In the unaligned zone the ordinary B₂ query still applies.

The carry and one 24-bit allocation supply four clean words. During the node updates H(0) occupies the high half of p, while T(0) occupies the high half of A. These are invertible changes because q₁(0) and q₁(0)√κ₀ are nonzero. After restoring p, H(1), H(2), H(3) are measured. Their phases are repaid using the linear parts, M's slope, and T(3) = T(0) + T(1) + T(2). This leaves all input heads untouched. The installed block is hoist5.py. The independent test uses the direct four-step recurrence, dirty output words, a spectator register and three measurement seeds.

## Second carry

At the second node C = d₃/n₃, after the first three queries. Running those queries backwards gives the following identities at z = α₂.

    n₁ = q₁ n₃ + B d₃
    Y  = q₁ d₃ + A n₁
    1  = q₀ n₁ + p Y
    1/n₃ = (q₀ + p A)(q₁ + B C) + q₁ p C

Measure the old carry and charge its mask through this identity. The next node can use 1 with no scale-in products. During reconstruction V = q₁ + B C, so the carry is q₀ V + p(A V + q₁ C). The registers for C can hold A V + q₁ C while the last product runs. Undo that change before erasing V against B and C. This uses four extension products on return and two on the forward traversal. The reciprocal of the other half of the head runs with the carry freed at nodes 0, 1, and 2. A zero denominator violates the derivation. The full decoder retains exceptional inputs and the sampled receipts do not certify every syndrome.

## Six-point experiment

Adding B₂ raises the polynomial degree to five. An independent six-sample implementation in research/wave10/hoist6_pair.py streams three pairs without destroying the live B₂ word. It stays at 888 qubits, but the paired schedule repeats extension products and costs more than the four-point implementation. There is no lower bound here on an alternative in-place encoding.

## Reciprocal certificate

For x = a + b h over GF(8), h² = h + 5. The six raw norm products use linear masks (6,5), (2,4), (7,6), (1,3), (4,1), (5,2) on a and b. Three more ANDs give w = (a² + ab + 5b²)⁻¹ with inv0(0) = 0. The remaining outputs are ((a+b)w,bw).

The search uses truth tables over all 64 inputs. Let L span the six input bits, three w bits and six raw products. Let Y span the six requested output bits. The 15-dimensional L has 178,940,587 binary planes, each supplying one candidate AND up to linear terms. Reduce the products modulo L + Y and group them by residue. Within a group, differences have coordinates in Y modulo L. With eight products for six independent outputs, the residual rank must be at most two. The search therefore checks triples of nonzero residues u,v,u+v together with within-group differences. The successful exported triple is 824536801280, 4334679113470, 3636851318526. Multiple visits can describe the same triple. No claim of global optimality follows.

The eight products and their linear output offsets are in inverse17.py. Their order keeps 15 to 18 independent signals between steps, with space for one more during emission. A dependent column is accumulated directly into the active outputs. Every measured discarded row is a linear combination of raw products, paid by a classically masked bilinear phase. The three w bits can be erased against the output norm or retained for the terminal division. The 17-gate circuit uses 13 additional wires including its six-bit output. The 12-bit lift costs 15 + 17 + 25 = 57 with 24 added wires. The wide 24-bit reciprocal costs 42 + 57 + 70 = 169 forward and about 231 on return. The latter uses two mutually exclusive guarded branches, giving 293 static gates.

Only the wide reciprocals, three scalar calls and two terminal divisions can use this fresh layout in the selected schedules. A deferred six-bit replacement with six additional wires would need a different schedule. The old 21-gate calls remain in the constrained synthesis and streamed quotient services. The terminal return keeps two class bits. Recreating the earliest two-input product in the 24-bit zero ladder costs one gate and frees the one helper needed by this arrangement. The zero ladder has 21 scratch wires plus its flag.

## Chien order

The nested GF(4), GF(64), F basis is (1,70,396,1068,1315,1615,2,4,8,16,32,2048). The mask interpolation selects the first seventy nonzero entries in that order. The first 69 are omitted, and the seventieth remains the virtual pivot. The normalized subspace polynomials and the FFT butterfly offsets use this same basis. The exhaustive relation checks include every power from 0 to 105, since D has degree at most 35. A closure reconstructs one of the five quadratic products in Tr(D³). Fourteen accumulators beside the ten-wire ladder give 255 closures after omission. The 265 count refers to the larger 4,095-point stream. A zero mask bypasses the final six gates at a touched point. All other stage costs come from the emitted ledger and the per-draw charge replay.


## Relabeling

Twelve independent fair HMR bits choose a shift before the fixed offset. The 4,096 possibilities cover the full cyclic group of order 4,095, with one residue appearing twice. Each branch maps the syndrome S_i to α^(i·d) S_i, rotates the corresponding masks by d and undoes both changes after the oracle. The inherited eight-bit implementation reached only 256 offsets. All branches have the same T and peak width, with more classical operations in the twelve-bit version. This can move the rare failures relative to fixed inputs. It does not imply a lower population error rate for uniformly sampled positions.
