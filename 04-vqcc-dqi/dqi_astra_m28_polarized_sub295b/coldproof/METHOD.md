# DQI phase oracle for RS(4095,4025)

The compiler emits a fixed 70-register syndrome restoration and measurement-based uncomputation circuit over GF(2¹²). It uses the official field polynomial 0x1053 and the quadratic extension w² + w + 2048. Each test checks the restored syndrome, clean scratch and the error-mask parity. It does not expose a decoded word. The score for a full draw is the one-sided repetition factor times the square of the maximum qubit count times the measured mean number of Toffoli-like gates. See the [competition evaluation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview/evaluation).

## What the public numbers identify

The archived Maoxin123 ledger, lines 15–21 and 66–68, distinguishes the officially loaded M15 from the M28 research file. It reports 1,024 streaming checks on M28 and a parser rejection of the 22.16 GiB expanded file. It names S1 v74, S2 p14v21 and S3 v50 p50. It records 71 15-AND six-bit inversions and 16 154-gate Hensel updates in S3. Those numbers do not specify the stage interfaces, pivot treatment, individual tensors or conditional charges. If S1's 122,342 total and 10,976 reverse premium use the same accounting, the implied split is 55,683 forward and 66,659 return. That deduction says nothing about the program producing it.

The four published numbers 122,342 + 67,361 + 82,789 + 44,162.39 sum to 316,654.39. The 304.542759 billion projection at 900 wires and a zero-error draw implies about 315,614.2 charged gates. An unallocated difference of about 1,040.2 prevents an exact dynamic comparison. The lineages share an algorithm family. The on-disk files examined do not establish that each cost has the same stage boundary.

The original 889-wire width CSV has S1 = 56,535 + 6,546 + 61,569.266904 + 7,697.827656 = 132,348.094561. Its gap to the ledger is 10,006.094561. S3 = 43,096 + 48,212.182207 = 91,308.182207, a gap of 8,519.182207. The sum is 18,525.276768. The stated 132,084 and 9,742 are inconsistent with the CSV. These figures are from the earlier width study. The V2 source control separately recorded 330,565 static and 329,778.189219 mean on the three engine draws. Its cost was 310.478963 billion.

### Source comparison

* Acceleratorer includes the confluent QV2 m4 implementation, a triangular conjugate-node decoder, and the alternate short-Hankel converter with saved Euclidean predicates. The QV2 code is the working starting point. The December v74 milestone in this repository concerns chemistry. The M28 ledger is in the separate local public-discussion archive.
* Jake Damico's headroom study is about 3fb3bafb43fe. It profiles a one-sided projective chain and a 40,350 / 42,340 converter split. Its kit uses monic locator conventions and a scalar, half-degree Euclidean conversion with two payloads, a dot product and a short Hankel close. Its notes explicitly separate the profiled line from the released kit. The 35-word monic interface cannot replace the 36-word projective one without a normalization and a corresponding inverse.
* Shreyansh's December 24 experiment compresses twelve repeats into six directions. The measured savings on two V23 draws were 5.1171 and 4.5708 gates. Those sites and offsets have no authority over a newly generated gate stream.
* Quantum Voodoo supplies Syed Asad Ali's v12 source and an inverse-19 pass. This compiler instead consumes the verified v12 text and generates its own gates. Google’s compiler repository provides field and register-allocation code. Its generic Berlekamp–Massey and Forney benchmark has a different organization.
* The local Arena polarized study supplied the zero-endpoint handoff and outermost Hermite update. These were ported into the newer factor-ordered compiler. The new implementation carries two masks explicitly and shares one routine between the seven ordinary return cells and the folded one. Only the seven remaining cells enter the post-emission Hermite rewrite.
* SOURCES.json records hashes and locations for the inputs to this comparison. Historical costs are quoted as evidence limits. There is no import of a public binary or an optimizer patch indexed by third-party operation offsets.

## Extractor and terminal

The chart after the three hoisted half steps pays 84 gates per projected boundary. A remaining unaligned old double costs 84 + 99 + 3 × 62 = 369. A chart double costs 2 × (2 × 62 + 42) = 332. With the two boundary charges the per-direction model gives 168 − 37(a − 2). At 6 this loses 20 and at 7 it saves 17. The last-node adjoint fusion is a separate reduction. The search in extract_factor_order.py reorders the double nodes so all chosen projected endpoints exist while preserving the confluent modulus. The 62-term table was reproduced by replay_minor.py, checking 21,111,090 subsets, 38,640 collisions, one accepted circuit and all 144 binary basis pairs. The final projected chart uses the newly generated GF(4) outer witness.

In the zero-point terminal pass the first three derivative products contribute

    S67 ← S67 + c · (t + v · S66).

Here c = sqrt(π₃)/(κ₀κ₁²) = 1470, z = sqrt(b₀) + sqrt(κ₁) sqrt(b₁), t = z a₀ + κ₁ sqrt(a₁), and v = κ₁ sqrt(κ₀) sqrt(p₁) + κ₁ sqrt(p₀) + κ₀ z + t p₀. Both t and v are already present during the cubic hoist. This costs 42 once per direction and replaces three 42-gate updates in each direction. The net saving is 168, with 84 more in extraction and 252 fewer in the terminal passes. The formula commutes with the common F1 scale. The pass at infinity has different coefficient maps and is unchanged.

The terminal schedule holds the F8 pivot bit across the reciprocal instead of destroying and reconstructing the same decision. It shares the low-word zero test in R0, implements the measured R1 debt by a masked zero phase, and uses the F3 flag before its erasure. The F8 handoff uses the padded-tail invariant already required by the original measurement repayment. An exceptional input that violates it need not behave identically on the two circuits. The comparisons use all observed errors. The isolated Boolean tests cover the admitted class patterns. They are separate from the verifier draws.

## Converter

At the outermost frame no previous direct-cross update reads its unscaled payload. Let B be the reduced denominator, r = A/B and θ the public root. The live payloads after a linear shear are BX and BY. Form T₁ = r · BY and T₂ = r · BX in the same 24 clean wires, sequentially. The output in the sheared basis is

    V = BY + (q + θ) T₁ + T₂
    U = BX + (q + θ) T₂.

The high coefficient receives its public projection of T₁. Measuring these temporaries creates debts for AY and AX. The return cell reconstructs X and Y and settles those debts by the bilinear masked phases. The recursive reentry multiplies both payloads by B, divides the source by B and shares one norm payment. The ordinary two-payload step and terminal cell together cost 573 + 297. The fused step costs 99 + 2 × (99 + 84), saving 405 forward gates. Inner frames still need the unscaled payload for their parent. Applying the same transformation there would change the inputs of the cross update.

The GF(16) emitter uses the exact CaDiCaL solution recorded in witness.json. For three degree-one units evaluated against the same word at m points of GF(16), the Boolean correction orbit has dimension 16 at each of five places for m ≥ 5 on the chosen schedule. The shared cost is 95m + 240. The m = 7 variant loses 23 gates. The m = 9, 11, 13, 15 variants save 39, 101, 163 and 225 per direction. The inherited 1,056 saving is already in V2. The GF(4) outer rank-11 search lifts to the 154-gate centre update on sixteen frames and to the final extractor chart via a linear projection of the four component products.

## Limits of the other polarizations

The new 24-bit GF(4) emitter uses eleven GF(16) evaluations of degree-five polynomials. Three GF(4) products per evaluation give 33 places, with two mixed ANDs and one correction on each side per place. The complete quadratic map was tested on all 1,177 weight-zero, one and two inputs and an additional 4,096 random pairs. The native dirty-target tests include one-by-four, two-by-two, two-by-three and three-by-three grids.

For the specified rectangular formulas the cost differences from 99MN are 33(M+N−MN) and 44(M+N−MN). GF(4) ties on a two-by-two grid and loses on a single row. Whenever it beats the ordinary kernel, GF(16) saves strictly more. A common factor in two or more independent multiplications supplies just one axis. Neither complete rectangular formula improves the actual one-by-four carry step. A standalone multiplicative-complexity result about all possible circuits does not follow.

The new checks in site_audit.py evaluate the SAT tables over all pairs. The GF(8) square-pair table has cross cost 6 and independent self-correction dimensions 3 and 3. The GF(16) table has 10, 5 and 6. The small aligned table has 9, 5 and 6. Paying the self-functions separately gives lower bounds of 12, 21 and 20 on those specific constructions. The small aligned table also has a zero in its upper product pair for the nonzero inputs 6 and 6. The physical field product has no such zero. A direct interpretation of those two components as a field multiplication is invalid. The tests do not rule out a different joint lift.

The synthesis triangle contains 660 forward and 594 return scalar evaluations and 33 norm-preserving recoveries. One operand at each evaluation varies independently. Even granting free setup on the other side, the fixed GF(16) construction costs 45 per independent input and GF(4) costs 42. The ordinary 42-gate path remains. Each return has 340 additional static gates. The Chien scan retains its eleven-gate point test and classical mode selection. No width-900 claim is made. At 889 qubits, zero errors and 102,400 shots, the T thresholds for 310.47, 304.332 and 295 billion are 329,768.669, 323,249.133 and 313,337.061. At 900 they become 321,756.919, 315,395.776 and 305,724.518.

## Can the five GF(16) points share their remaining corrections?

The packaged correction_space.py works on the actual emitted linear forms. It asks whether extra sharing is possible if the 25 mixed gates per field product are fixed and every replacement correction lies in the span of the existing corrections for its input. It allows arbitrary linear fanout to all destinations. It does not impose a separate circuit at each evaluation point.

Modulo linear terms an AND of linear forms a and b has alternating matrix abᵀ + baᵀ. A nonzero such matrix has rank two. For a matrix M, choose i,j with Mᵢⱼ = 1. Its rank is two exactly when it is the alternating product of rows i and j. This gives a direct test without a SAT timeout.

* For the shared 12-bit input the five four-dimensional correction spaces form a direct sum of dimension 20. Of the 1,048,575 nonzero combinations, exactly 25 have rank two. Every one belongs to a single point. Projecting the desired quadratic outputs onto any one point requires dimension four. This proves a minimum of 20 ANDs within that span.
* A degree-one unit has two 12-bit coefficients. Its five 16-dimensional spaces form a direct sum of dimension 80. Restrict its inputs to (z,tz) for the 16 subfield scalars t, and to (0,z). On each restriction the images lie in a common sum of five four-dimensional spaces. An independent enumeration of that 20-dimensional sum finds 25 rank-two members, again supported at a single point.
* For each point, all 65,535 nonzero combinations of its 16 basis matrices survive at least 14 of the 17 restrictions. Any two nonzero point contributions must therefore overlap on some restriction. The direct sum and the 20-dimensional enumeration would give rank at least four on that restriction. Restricting an AND cannot increase its rank, so an AND in this 80-dimensional span can involve only one point. The output projection has rank 16 at every point by the fifth input evaluation. It remains at 16 for every longer prefix.

This leaves 80 corrections per unit and 20 per shared word. With three independent units and m independent words their spaces are on disjoint variables. A nonzero contribution from two disjoint variables would give a block diagonal matrix of rank at least four. Thus the schedule with these mixed terms and correction spans costs at least 3 × 80 + (3 × 25 + 20)m for m ≥ 5, and the emitter attains it. Allowing auxiliary quadratic forms outside the span, changing mixed terms or exploiting correlated inputs requires a separate analysis.

## Relating the remaining gap to the score

The three shared draws give 131,398.604 mean gates in S1 and 89,623.202 in S3. Their nominal gaps to the ledger are 9,056.604 and 6,834.202. The 62,646 static forward gates in S1 are unconditional. They exceed the inferred M28 forward split by 6,963 under the same-accounting assumption. Replacing 71 independent 19-gate reciprocals by 15-gate reciprocals would save only 284 gates before changes in the surrounding circuit. That counterfactual cannot explain the entire converter gap. The sixteen 154-gate centre updates are already present here.

As an accounting exercise, assigning S1 and S3 the public ledger figures while keeping this circuit's S2 and S4 means gives 313,234.759 gates. At 889 qubits that is 294.904 billion with no errors, 296.258 billion with one and 297.411 billion with two. These are projections using the measured repetition factors. No circuit attaining them was produced. A new circuit changes the sampled inputs through its digest.

## Error evidence

stage_trace.py replays all four flagged batches from their original seeds with one continuous simulator per batch. It cuts the locally built file only at compiler stage tags and checks every final flagged lane against the engine. A boundary is marked unusual if its count of changed physical qubits exceeds the maximum among the other 255 successful shots in that batch. The first such boundaries were the converter return for the default batch 23 and fusion-proof-B batch 118, the synthesis return for polarized-E batch 256, and the extraction return for default batch 377. These comparisons locate observable discrepancies. They do not identify a unique defective instruction. All 1,024 diagnostic inputs are already part of the five-draw sweep.
