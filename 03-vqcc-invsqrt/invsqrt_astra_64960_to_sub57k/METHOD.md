# Signed lift and paired phase interpolation

## Results

The final vqk screen measured **64,330.42601888** with 36 qubits, 1,549.501716 Toffoli-like gates per shot, 33 arbitrary rotations and four direct T gates. The 3,133,452 legal inputs each received one shot, all passing. The analytical mean is 1,549.5 Toffolis. The corresponding expected score is 64,330.36424. The 630.01-point gain over the supplied screen is about 0.97 percent. There is no official result. The score remains above the 62,965.17 threshold.

| Measured circuit | Mean Toffolis | vqk score |
|---|---:|---:|
| Supplied reference, regenerated binary | 1,567.00212 | 64,960.44063 |
| Folded normalizer alone | 1,567.00645 | 64,960.59662 |
| Shared scale projection and quadratic rewrite | 1,563.50447 | 64,834.52534 |
| Paired phase interpolation | 1,559.50306 | 64,690.47439 |
| Three-product signed lift | 1,549.50291 | 64,330.46899 |
| Four physical phase lines and symbolic build | 1,549.50172 | 64,330.42602 |

The supplied reference was reproduced at the pinned KMB digest `9ea185efda381bf9a676b1106a1c6e555ae8d14bb2961bbfc3dc0850d6b68739`. The last two rows have equal analytical cost. Their difference comes from sampled measurement outcomes. Lowering the raw normalization cost by one also removed one previously available affine elimination. Its net expected gain is zero.

## Expected cost after rewrites

The public comparison column uses the supplied FORENSICS.md cut interpretation of V30. Those stage boundaries were inferred from gate groups. The other two columns attribute each removed product to its own assembler interval. Only Toffoli-like gates appear here. Rotation synthesis and direct T charges follow the table.

| Stage | Reference | Current | V30 estimate | Current minus V30 |
|---|---:|---:|---:|---:|
| Normalization | 94.5 | 94.5 | 83.78125 | 10.71875 |
| Square root | 70 | 70 | 70 | 0 |
| Centering | 18 | 18 | 18 | 0 |
| First divider with residue | 333 | 333 | 332.5 | 0.5 |
| Second divider with residue | 255.5 | 255.5 | 241 | 14.5 |
| Higher-order correction | 153.75 | 143.75 | 120 | 23.75 |
| Main division | 443.25 | 443.25 | 397.375 | 45.875 |
| Endpoint and scale | 199 | 191.5 | 126 | 65.5 |
| **Total** | **1,567** | **1,549.5** | **1,388.65625** | **160.84375** |

The reference raw total was 1,581, with 14 subsequent affine eliminations. The new raw total is 1,562.5. Twelve affine changes and one exact quadratic change remove 13. The first and second divider raw totals remain 338 and 257.5. Their post-rewrite figures include five and two reductions respectively. The main division still costs 97 for the prefix, 265.5 for the full rows and 80.75 for the tail. The full-row inverse consumes 153.5, including the recovery of the held sign. The 9.5-per-row inverse schedule from the comparison was not achieved.

The new rotation synthesis charge is 236.4545623 equivalents, with 1 additional equivalent from direct T gates. The supplied V30 cost estimate is 237.6760065 plus 1.375. At fixed phase cost the first target needs another 37.9221 mean Toffolis of savings. Beating 58,597.44 needs another 159.2479. Getting below 57,800 needs more than 181.3990. The proposed 1,375 ceiling would also need a smaller rotation charge.

## Three-product lift

Write T as the signed quotient P shifted right seven bits. The correction produces U with the parity of T and the high limb T plus an increment C. Its two low carry digits are c0 and c1. For reachable inputs the signed increment ranges from −1 to 8. The positive endpoint 8 does not fit four signed bits. Its negative does. Negating the entire increment places every value in the interval −8 through 1.

Let z0, z1, z2 be bits 8, 9 and 10 of T after XOR with its sign. The same equations hold for the corrected limb. Over GF(2) the three products are

    a = (c0 + c1) z2
    b = (c0 + a) (z0 + z2 + a)
    d = (c0 + c1 + z1) (z0 + a + b)

The digits of −C in increasing weight are c0, c0 + c1, c0 + c1 + z2 + d and c0 + c1 + z2 + a. Extend the sign and complement the target before and after the add. The result is addition of C without the exceptional-direction circuit. verify_logic.py checks the identity at both ends of 523,266 in-range, sign-preserving words. The full-domain oracle checks the sign and width on every actual input. The lift fell from 42.25 to 31.25 before rewriting, for a net reduction of ten.

## Scale and endpoint

The low two bits of P encode the four saturated scale classes. One extra product of two parity vectors completes the coarse projection over 255 rows. Each of the two finer distinctions then needs just one product on the 63-row subset. When the coarse projection is measured, its extra feature is recomputed only on the active measurement branch. The scale encoder and recovery fall from 24 to 21.5 before global reductions.

For the high shift in lanes 2 and 3, the selector can take three values. Let d be the six lane digits, e_i = d_i XOR d_(i−1) and l,h the two selector bits. The correction to d_i is l e_i XOR h(e_i XOR e_(i−1)). Two adjacent corrections therefore share S = l e_i. The second correction equals S XOR (l XOR h)(e_i XOR e_(i+1)). This costs three products for the pair. Two pairs on each of two lanes save four products. The temporary is measured and its phase repaired while the factors remain available.

All 33 fine rotations act on q18, q19, q24 and q27. Singleton rotations outside the four lines are copied into a clean phase line for the duration of a rotation. The endpoint before rewriting costs 13 for digit creation, 16 for class decoding, 120 for rotation routing, 4 for reversing the class and 19 for digit recovery. Reducing the cubic-control expansion by one product leaves 171. The full endpoint including scale is consequently 191.5.

## Phase and synthesis

The unchanged production correction uses pair cutoff 13, four midpoint bits and offset −4. The phase basis comes from the actual lane masks. angles.py recomputes 34 binding rows with the integer oracle and obtains a left-null vector of their 34 by 33 mask matrix. Its nonzero weights give the active signs and a rational upper bound for the continuous fixed-wrap fit. Six zero-weight constraints select the vertex. Fraction-free elimination gives the angles, rounded once to 64-bit turn units. All 33 agree with the inherited fit. The continuous bound is 7,299,983,321,630 / 136,117 in units of 2⁻⁶⁴ turn. The integer minimum slack is 53,630,208 at x = 355,827. The maximum error divided by tolerance is 0.99983103 at x = 12.

The initial five-word 14/5 experiment with offset −2 and the previous lift passed vqk at 66,218.72732. It increased the margin to 110,077,137 and lowered the rotation charge to 231.6617877. Its five low words cost 143.25 versus 104.5 before rewriting. A sampled equality initially failed at ten inputs with P = −128. Including that boundary removed the false substitutions. The corrected screen had zero failures.

The optional study14.py applies the new signed lift and phase router to the same numerical study. The low arithmetic agreed with all 447,326 reachable encoded quotients. The intermediate reached 509 including the parity slot, or 254 after dropping parity, at x = 65,791. Both variants passed the full vqk screen. The four-direct-T build scored 65,588.83660 and the single-direct-T build scored 65,597.98435. Materializing one extra product for the quarter turn cost more than the three direct T gates it displaced. Neither variant displaced the 13/4 circuit.

Changing one tapered second-divider carry at a time to either neighboring digit yielded one viable fit out of fourteen under the original scale convention. Its 239.5910 rotation charge would offset the three-product saving. The shared scale, paired-lane and signed-lift changes in the production file preserve the original arithmetic word.

## What the checks establish

The portable writer is cross-checked byte for byte with Kickmix. vqk uses two threads. proof_rewrites.py verifies every candidate affine equality over the complete domain on the zero transcript and repeats the quadratic reduction. clifford.py propagates an affine basis through short gate intervals, verifies a common nonlinear output direction and reduces the quadratic form over GF(2). The installed rewrite combines three products into two.

branches.py checks every external assignment for each overlapping repair interval. The final circuit has 1,289 measurements and 101 intervals, with 244 assignments checked and at most two external controls per interval. Every sign coefficient vanishes and each branch rejoins. This reasoning is specific to the accepted instruction grammar. domain.py checks all 33 rotation masks and the exact fixed-point phase, input and scratch state over all 3,133,452 rows. The independent qhdl_alloutcome sweep uses activating samples and two random plans in each disjoint row batch. It is an empirical comparison of the parent and child. The separate branch proof addresses the other measurement outcomes.

The supplied score threshold for serial official verification was never crossed. No official salt receipts, ranking claim, prize determination or Kaggle upload accompany this result.
