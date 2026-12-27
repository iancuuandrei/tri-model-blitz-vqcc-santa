# Local certification

**All three official salts passed.** The mean score was **62,837.700187814** and the worst was **62,837.712502926**. The mean is 127.469812 points below the supplied 62,965.17 record and 420.781275 below #34's three-salt mean. The worst run also cleared the first target by 127.457497 points. The run did not reach 60,000 or the supplied V30 target of 58,597.44.

| Salt | Shots | Mean Toffolis | Official score | Peak process RSS, KiB |
|---|---:|---:|---:|---:|
| Empty | 200,540,928 | 1510.000514279 | 62,837.708586279 | 522,876 |
| wave10-q36-A | 200,540,928 | 1510.000623075 | 62,837.712502926 | 522,712 |
| wave10-q36-B | 200,540,928 | 1509.999705611 | 62,837.679474237 | 522,392 |

The unmodified Google verifier ran locally in WSL using the project's Python environment. Each serial invocation used two workers, a two-CPU affinity mask, 64 shots per input, a batch size of 5,376 and a 960 MiB address-space cap per process. All 601,622,784 shots used the same KMB. The RSS column is the per-run maximum reported by GNU time. No network submission was made.

The edge-case receipt records x = 1, 2 and 3 at scale 10, with positive margins of 341,271,059,045, 292,743,830,742 and 217,852,073,026 fixed-point units. The sample simulator's sign column includes the intentional high wrap phase. The independent all-outcome proof isolates measurement signs and finds zero residuals.

The evidence archive contains the full verifier outputs, commands, timestamps, engine hashes, memory receipts, local checks and independent build logs. Rebuilds on Windows and WSL matched all four generated artifacts byte for byte. The Apache-2.0 source contains no binary circuits, downloaded lookup tables or stored angle arrays.

## Additional checks on the two constrained stages

The fourth MAIN carry wire would require a cheaper way to retire a second sign. Across the exact domain there are 191 combinations of the seven divisor digits and w20. They determine w21 uniquely. The broader prefix-bin model includes 192 combinations. Testing every nonzero linear direction on the reachable keys showed that dropping even the best direction creates ten conflicting pairs. For example, inputs 1,082,128 and 1,115,135 have opposite w21 with keys 2 and 3. No polynomial through degree four fits the full set over GF(2). Degree five is feasible. This rules out a linear reduction to seven inputs for that choice of signals. It does not bound the best reversible implementation of a nonlinear decoder.

For NORM I also allowed arbitrary switch controls when both positions of the existing 11-position network carry structural zeros. A rank search still required eight joint coordinates including the four binary scale controls. Keeping 34 reverse swaps and materializing these controls already costs at least 38 before phase repairs in this model. The supplied V30 reverse estimate of 37.78125 needs a change to that model.

## File identities

| Artifact | SHA-256 |
|---|---|
| KMB | `a8a82cc40751c48ba2b9dee41b1c0afec36072d2ba099b48a61758239e1773ba` |
| KMX | `a1eb329ecc755813243e21deccf35b2dac5662ee47f0ca751ef5607151844956` |
| Source archive | `ce8ca8c830dba66cedb3217114d085f72266deff7d766a062d4cbda84bcfe87f` |
| Google verifier | `ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a` |
| Kickmix | `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e` |

# Wave 10 continued-root inverse square root

The generated circuit uses 36 qubits, m = 7, a 24-bit MAIN field, four direct T gates and 33 arbitrary rotations on q18, q19, q24 and q26. The expected product count is **1,510**. With the new rotation charge of 234.491390895356 Toffoli equivalents the analytical score is **62,837.690072233**. The all-input vqk screen scored **62,837.783396784**, with zero failures in 3,133,452 shots. The separate release report includes all three official runs.

## Stage ledger

Each cell lists forward / reverse expected Toffoli-like gates. As in the supplied #34 ledger, END counts its complete router in the forward column. V30's stage boundaries are inferred and its total END cost includes scale processing. Both local circuits were regenerated from source. The V30 column is the supplied comparison, with no imported circuit or gate sequence.

| Stage | #34 | Wave 10 | V30 estimate | Saved from #34 | Remaining vs V30 |
|---|---:|---:|---:|---:|---:|
| NORM | 51 / 43.25 | 51 / 43.25 | 46 / 37.78125 | 0 | 10.46875 |
| ROOT | 35 / 35 | 35 / 35 | 35 / 35 | 0 | 0 |
| CENTRE | 9 / 9 | 9 / 9 | 9 / 9 | 0 | 0 |
| DIV1 and residue | 150 / 182.5 | 150 / 182.5 | 150 / 182.5 | 0 | 0 |
| DIV2 and residue | 122 / 133 | 122 / 132 | 121 / 120 | 1 | 13 |
| Higher order | 60 / 81.75 | 59 / 77.75 | 56 / 64 | 5 | 16.75 |
| MAIN | 188 / 240.5 | 188 / 240.5 | 185 / 212.375 | 0 | 31.125 |
| END and scale | 165 / 16 | 160 / 16 | 126 / 0 | 5 | 50 |
| **Directional totals** | **780 / 741** | **774 / 736** | **728 / 660.65625** | **11** | **121.34375** |
| **Combined** | **1,521** | **1,510** | **1,388.65625** | | |

The rotation charge falls by another 0.688821484 equivalent, bringing the analytical improvement to 420.797573411 points. The emitted KMX contains 1,602 static products. Of these, 1,429 run every time, 151 run with probability 1/2, and 22 with probability 1/4. The independent stream counter enumerates the local support of each guard, including inhibited repairs. All six affine substitutions were separately checked. Five belong to DIV1 and one to DIV2. The subsequent quadratic pass found no further discount.

## Implementation and attribution

* The regenerated #34 KMB matched its supplied digest. NORM, ROOT, CENTRE, DIV1, the corresponding reverse operations, and the live-register map up to DIV2 match that source exactly.
* DIV2 retains its 18 decisions. The last row passes the selected carry through a constant one by OR, leaving the low digit untouched. Rebuilding the measured low digit now spans rows 12 through 17 and costs six products. The divider itself costs 122 / 126. The sign-only last row draws on the sibling 64330 implementation.
* FIVE costs 46 / 51. The cubic term remains live across the first addition. Its initially zero top target is measured first on reversal and serves as a temporary carry. The same trick on the other fresh overflow frees another checkpoint. In the two intermediate additions, both operands of the input parity are under the same affine frame. Computing that parity at each use frees one wire in each inverse. The measured low cubic parity explicitly implements erasures that the earlier optimizer already found. Those erasures count only once.
* LIFT is unchanged at 13 / 18.25. For RECOVER the wave 6 fusion cofactor gives a nine-product starting point. On the 55 selected addresses the new difference uses three more products with three of the base products available. The selector adds one product. Overwriting the first difference product by the difference itself leaves one conditional regeneration at half cost. RECOVER therefore costs 0 / 8.5. The standalone search is in synth_difference.py.
* For bias −3 the decoder differs on exactly three otherwise in-range, sign-preserving hypothetical quotients, 253056, 253057 and 253184. None occurs among the 447,326 reachable encoded quotients. The exhaustive oracle checks the required carry bit directly on every legal input, spanning 113 addresses. The formula is specific to this reachable set.
* MAIN still costs 39 / 44.75 for the prefix, 112 / 152 for full rows and 37 / 43.75 for the tail. END now retires the held w22 sign directly after its last use. Its wire provides a clean intermediate while reconstructing the final divisor digit. This removes two products without changing the later sign reconstruction. Specializing a reversible shear for q18 saves one more. The early q18 measurement and w24b identity from wave 6 save two products. The w23 program already costs four in the #34 head, so no additional head saving was counted.
* The complete END costs eight products for forward digits, 15 for the scale class, 118 for routing, two to resaturate and 15 for digit recovery. The scale encoder adds 2 / 16. All ten possible upward shifts and the unshifted case remain supported, including k = 10 on x = 1, 2 and 3.
* The lowest cyclic copy is complemented by the second low exponent bit using two CNOTs. This orientation follows the sibling 64330 study. The 33 angles were re-solved by HiGHS with full-domain separation. The independent rational build obtains the same integer margin from 34 tight input indices. Its minimum margin is 71,998,893 units of a 64-bit turn at x = 698. The largest error-to-tolerance ratio is 0.999114167636 at x = 183. The witness indices contain no angles or phase table.

## Search limits

The inverse carries in DIV2 rows 2 through 11 have six clean wires. Rows 12 through 17 have five. The previous quotient decisions stay live. Granting one free extra wire would save 5.5 products on the raw adders. Even two additional wires would save only six there. All six permutations assigning the three high exponent classes to the two lowest dividend bits had negative full-domain margins in the tested fixed-bias LP.

A search over monotone carry placements with deferred measured repairs found 10.25 and 9.5 for seven intermediate carries with three and four clean wires. Independent reversible tests exercised all 262,144 assignments per bank size from two to seven. The fourth wire would improve 12 regular reverse rows by nine products and the tail by 2.75, so an additional sign must cost less than 11.75 to reconstruct. The earlier 38.5-product restoration misses that mark by 26.75. This bound applies to that intervention and schedule family.

The binary scale coordinates have rank four and the existing inverse switch controls jointly with them have rank eight. The four added nonlinear coordinates in the present implementation meet that count for these predicates. Changing the network or its predicates could change the bound. I found no improvement to NORM in this family.

The two lower residue classes occasionally require a fourth high shift. I checked 24 cheaper word maps that replace up to four initial transpositions in each class with low interpolation. Re-solving all 33 angles over the full domain rejected every changed map. The original route is retained. The negative fits are numerical results for this family and do not establish global optimality.

At unchanged synthesis cost the analytical score would need a further reduction greater than 78.824724 expected products to break 60,000, or at least 117.7847243 to reach 58,597.44. Neither stretch milestone was reached.

## Verification

The official Kickmix reader reproduced the portable writer's KMB bytes. The local vqk run covered every input once. QHDL's all-outcome comparison between the unsimplified parent and emitted child covered four disjoint batches and zero plus two random outcome plans per batch. It found no skipped or uncovered activation targets. The two streams had no differing conditioned targets. This comparison samples outcomes.

A separate structural proof checked all 1,272 measurement signs across the full domain. It enumerated 234 external assignments over 96 conditional intervals, checked each internal sign coefficient and verified branch rejoining with zero remaining signs. The numerical checker separately compared every rotation mask, exact phase, restored input and clean scratch on all legal inputs. The proof covers the emitted instruction grammar. An isolated rebuild from the source archive reproduced both final files, the unsimplified parent and the directional ledger byte for byte.

No Kaggle upload was made.
