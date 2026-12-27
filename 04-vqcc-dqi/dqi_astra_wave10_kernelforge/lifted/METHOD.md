# Why the narrow Chien scan chooses additive order

The cost measure is the executed number of CCX, CCZ and quantum CSWAP operations. The unrestricted simultaneous circuit and the width-limited streaming circuit have different memory requirements. The following bounds concern one-pass parity reconstruction with the specified local product layer. They leave the general circuit minimum open.

## Historical scan inputs and integration in the parent circuit

The three source inputs, identified by SHA-256, were as follows.

| Input | SHA-256 |
|---|---|
| #18 return schedule | 0bbf8d7dfc024dcd9cdb8d9cd23323d29165fd974a3c91af8e8c0e175841b319 |
| Blitz #1 | 005e8bc8948993f654e957af71ce884bd26edc246b4cbac2371fff2d7e9f0d71 |
| #10 trace construction | 58ecfdb286efe49a8399e77ba00aef79b920e5db28b619fb762aa7dc6408811a |

The parent circuit had 32 GF(64) quotient phases at 220 gates each in return_pass.py. The new schedule uses 219 at all 32 sites. The table below describes the parent. See KERNELS.md for the integrated circuit. The new combined emitter uses the level-zero converter fusion, the three early terminal products hoisted into the extractor, and the second wide inverse after early carry release. The second release is valid because the carry identity uses only words 0 and 1 while the inverse updates word 2. Carry restoration also commutes with the word 2 update. The two terminal directions each skip three 42-gate updates, and each requires one 42-gate product in extraction. The extractor also benefits from the earlier carry release. Stage gains therefore have to be reconciled across both passes.

| Stage | #18 static | Combined static |
|---|---:|---:|
| Extraction | 56,207 | 56,228 |
| Terminal | 6,546 | 6,420 |
| Synthesis | 27,720 | 27,720 |
| Conversion | 42,456 | 42,051 |
| Chien | 44,286 | 44,286 |
| Conversion return | 47,451 | 47,451 |
| Synthesis return | 36,168 | 36,168 |
| Terminal return | 7,989 | 7,863 |
| Extraction return | 61,104 | 61,170 |

The combined fixed-file total is 329,357. The emitted fifth pair at every interval end is a conditional fallback. The scan invokes it only when the corresponding relation was dropped. Static counts alone miss almost all scan savings.

The #10 classical comparison pass checks every control, target and bit position of 137,025 12-bit compare-and-exchanges. For each bit it keeps a XOR b until the exchange, then reconstructs the higher word by XORing the lower word. Removing 24 instructions per comparator saves 3,288,600 instructions. All quantum operand streams are checked byte for byte. The complete result is rebuilt without importing a circuit.

## Dimension and the odd coset issue

Write F for GF(4096) with modulus 0x1053 and alpha = 2. Let D(x) have 36 arbitrary coefficients and C(v) = Tr(v³). For the sequence C(D(x)) a binary check c satisfies

    sum_x c_x x^e = 0 in F,   0 <= e <= 105.

Every exponent in this interval occurs as i+2j with 0 <= i,j <= 35. In the expansion of a trace, compare the coefficient of D_i D_j². The relative twists 0 and 1 identify this term uniquely, including the cube for i=j. All individual degrees in this polynomial representation are below the field size. The binary equations are therefore necessary and sufficient for these trace relations. They also cancel the constant in C+1. For a varying trace coefficient the identical argument inserts that field coefficient at each point.

Doubling an exponent squares the power sum. There are exactly 631 independent binary constraints across F*, as checked both by elimination and by counting the union of doubling orbits of exponents 0 through 105. The latter count follows by extending the binary matrix to F, changing the coordinates of each field word to its 12 Frobenius conjugates, and using independence of the distinct characters on F*. The full nullity is 3,464. The actual gauge omits points 1 through 69, leaving 4,026 tested points, the same rank and 3,395 relations.

A coset of order 117 cancels exponents 1 to 105, but sums to one at exponent zero. Consequently its all-ones vector fails. In fact its binary rank is 117. For a subgroup of odd order m, the rank is the size of the doubling closure modulo m. A weight x^s shifts the starting exponent to s. The best shift for 117 gives a single check with rank 116. Two intact whole cosets can also cancel the constant together. The scan contains punctures, which the order experiments preserve.

## A width bound independent of traversal

A nonzero relation of cubic trace evaluations, even allowing a different field coefficient per point and arbitrarily many trace rows, needs at least 107 distinct positions. Otherwise the first k power equations form an invertible Vandermonde system on its k nonzero coefficients. For the six norm rows, decompose the quadratic polar terms by twist differences 5, 3 and 1. Their multipliers at one point are the corresponding binary sums of beta_r^(1+2^d). A nonzero high component requires at least 1,157 or 317 positions respectively, by the same argument with exponents i+32j and i+8j. The six coordinate maps are independent, so no nonempty combination of their pair products is affine. The minimum over all three cases is still at least 107.

In any streaming interval reconstruction of these pair bits, an independent parity occupies a cut between its first and last contributing points. In a reduced span basis the starts and ends are distinct at the level of individual bits. At any cut the active rows are independent on each side, so a change of state basis cannot remove the required parity storage within this linear model. There are 4,025 internal cuts and each usable check spans at least 106 of them. At width W the number of eliminations is at most floor(4025 W / 106). This gives 531, 759 and 949 at widths 14, 20 and 25. With a fixed lane through both endpoint cells, the stronger bound W floor(4026 / 107) gives 518, 740 and 925. Neither bound assumes cyclic order. Neither covers a fundamentally different circuit using nonlinear state or repeated traversals.

At the default 102,400-shot confidence parameter with zero failures, the cost multiplier at Q=889 is 941,478.1618103553 per charged gate. Beating the supplied 304.332 billion reference requires a mean below 323,249.133485 gates. With about 284,279 outside the scan, the scan would need fewer than about 38,970. This is roughly 5,248 below the parent scan. Even granting 531 avoided gates, this one-pass mechanism cannot achieve that scale. At Q=900 the 302 billion target would require a total under 312,979. The extra lanes cannot compensate for the width penalty with the rest of the circuit fixed.

## Exact packing for a fixed order

The planner adds columns in evaluation order and replaces early pivots with later ones. Each pivot owns a unique starting position in its column history. When a column reduces to zero, its surviving history has the latest possible start for that end. The other histories start at distinct earlier coordinates and any nonzero combination of them retains its earliest coordinate. Equivalently, the pivots form a maximum-recency basis of the prefix. This is a minimum-span relation basis. For any right endpoint, shortening a feasible row to the corresponding minimum interval cannot increase the simultaneous width. For several predicted bits of a point one may first triangularize their end coefficients.

For each interval in ascending right-end order, use the compatible lane with the latest prior end. This leaves earlier lanes usable for later, longer rows. The earlier implementation chose the earliest free end and packed 227 rows. At the same width, the new rule packs 241. The result also admits an explicit independent upper certificate. Mark points 288+256j for 0 <= j < 15. Exactly 31 of the 3,395 shortest intervals avoid all marks. Each mark can cover at most W selected rows, so at most 15 W + 31 fit. The three constructions attain that number for W=14,20,25. The certificate is recomputed by proof.py. The integrality argument can also be expressed as a min-cost interval cover with unit penalties for unmarked rows.

| Order over the 4,026 actual scan points | W=14 | W=20 | W=25 |
|---|---:|---:|---:|
| Native additive FFT | 241 | 331 | 406 |
| Consecutive powers | 84 | 120 | 150 |
| Order-117 cosets | 114 | 160 | 195 |
| Order-195 cosets | 97 | 133 | 163 |
| Order-273 cosets | 101 | 143 | 178 |
| Order-315 cosets | 182 | 260 | 319 |
| Order-455 cosets | 126 | 180 | 225 |

The bounded search also tests shifted weights, alternative subfield bases, block swaps and annealing. Among all 11,811 eight-dimensional additive subspaces containing the fixed 32-point FFT block, 11,408 have nullity 13, 402 have nullity 14 and one has nullity 15. This is exhaustive for that family. The best global permutation is unknown.

## Six rows, tested as joint matrices

For the unrestricted construction, the six F4-trace exponents are 0,273,91,364,182,728. The reference spectral program tests 2,553 candidate bases and obtains sample lengths 3,774, 3,014, 2,264, 1,637, 1,096 and 631. They add to 12,416. Five final ANDs at each of 4,095 points give 32,891 ANDs total, with unconstrained width. The executable verifies all 262,080 indicators across 64 assignments.

The independent multitrace.cpp builds each joint column from explicit field moments with exponents e=0 through 35(1+2^d) for d in {1,3,5}. A norm row has weight beta_r^(1+2^d) in each block. This follows by expanding the relative trace times its square. An ordinary cubic trace has only block d=1. The ranks on the full domain and punctured domain are both 12,416 for the six norm rows. For the chosen basis, of the 63 nonzero combinations, 60 have a nonzero fifth twist, two first become nonzero at twist three, and one at twist one. The shortest useful dependencies all reduce to the cubic layer.

| Rows available per point | F4 norm rank | F4 checks at W=14 | Independent cube-trace checks at W=14 |
|---|---:|---:|---:|
| 1 | 3,774 | 14 | 241 |
| 2 | 6,788 | 14 | 316 |
| 3 | 9,052 | 28 | 361 |
| 4 | 10,689 | 67 | 428 |
| 5 | 11,785 | 67 | 434 |
| 6 | 12,416 | 241 | 434 |

The final column is a hypothetical supply of independent traces with beta = alpha^j for 0 <= j < k. It cannot be priced at zero incremental cost. The polar form of Tr(beta v³) has radical beta²v⁴ + beta v = 0. For nonzero beta its rank is 10 if beta is a cube and 12 otherwise. Exhaustive evaluation gives 1,365 of rank 10 and 2,730 of rank 12. In any basis of six disjoint pairs, a sum of r pair products has polar rank 2r. Every nonzero cubic trace represented there must therefore use five or six pairs. The XOR of two distinct such sums uses at most two pairs, so their nonzero trace sum would have rank at most four, a contradiction. This rules out two simultaneous independent cubic traces in this local layer. The six actual norm rows give exactly the same packing as one trace at W=14,20,25.

## Adaptive removal of zero masks

The rank-ten trace chart supplies q(v)=C(v)+1 as five products of complemented chart bits plus a linear correction. A completed parity therefore replaces the fifth product. Each product is erased by HMR and a measurement-controlled CZ on the two known controls. At an endpoint the reconstruction equals the product before it is measured. The linear chart is restored after the cell.

There are 4,024 touched cells. On a zero classical mask at a touched point z, consider all checks containing z. Let P start last and F end first. All affected checks remain live throughout the interval from P.start through F.end. A classical selector admits disjoint intervals of this kind. It never uses an input-dependent quantum measurement. Scaling a mask by a nonzero field constant preserves whether it is zero.

Before z, subtract P from all affected rows. Its lane stays clean. At z, change coordinates to subtract F instead. When P and F differ, copy F's accumulated value into every other affected lane and clear F by XORing back the new P. The value in the old F was F+P, so this is precisely the desired basis change. Skip z. From that point through F.end, each affected row receives its own updates plus F's. Drop F's prediction and compute its fifth product directly if F.end is active. The other predicted endpoints remain exact because the total F parity vanishes. Cases P=F, z=P.start and z=F.end need no special assumptions. Nonoverlapping changes compose, even if they affect the same long check successively.

Write Z for the total zero masks, A for the admitted touched zeros, and U for the untouched zeros. On each shot the exact cost is

    T_scan = 44286 - 241 - 6 Z - 4 A - 5 U.

The reference on the same masks costs 44286 - 11 Z. A selected zero saves its five first-layer products and forfeits one prediction. Other touched zeros still contribute their pair products to pending checks. Unused cells retain the original bypass. The physical ladder and 14 parity wires reach exactly 889 qubits from a live entry of 865. The cell test covers 40,960 combinations of field words and control states, and the incidence test checks 150 multiple-omission patterns using 256 parallel traces. The qualifications remain sampled tests of the complete decoder, whose exceptional pivots have not been eliminated by the scan.

## Linear costs

For a concrete alternative traversal, update each degree-zero word by the differences of successive evaluation powers, then restore it. With the native polynomial basis and bitwise matrix expansion, advancing D and K and restoring both costs 20,020,530 CX for cyclic order. The order-117, 195, 273, 315 and 455 walks cost respectively 20,012,612, 20,017,724, 20,018,858, 20,011,168 and 20,011,034 CX. These counts apply to that implementation. The additive FFT views use 3,629,390 CX and 527 SWAP, including the basis changes and inverse views. No optimality claim is made for those linear networks.

The entire scan grows from 5,463,958 to 6,227,608 instructions, adding 354,575 CX, 72,432 SWAP and 114,537 classical XORs over the #18 scan. The full compacted file contains 66,889,216 instructions. The compacted selector more than offsets the scan growth. See costs.py for direct counts and the receipts for the measured reaction depth.
