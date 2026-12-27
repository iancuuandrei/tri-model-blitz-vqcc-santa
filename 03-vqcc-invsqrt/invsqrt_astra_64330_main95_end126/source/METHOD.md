# Inverse square root on 36 qubits

The lowest two-thread vqk screen in this run scored **63,755.59099173**, with 0 failures in 3,133,452 legal inputs. It improves the regenerated starting score by 574.8350 points. It remains 790.4210 points above 62,965.17 and 5,158.1510 above 58,597.44. The trigger for official salted verification was not reached. There is no official score or upload.

## Directional ledger

Entries under each circuit are forward / inverse mean Toffoli-like gates after rewrites. The difference columns subtract the reference total from this build. The supplied V30 forensic report inferred stage boundaries and counted endpoint plus scale inclusively. Its 126 appears on the forward side for accounting. Its actual split is unknown. The reference column comes from rebuilding the specified source and tracing the originating stage of every eliminated gate.

| Stage | #26 | This build | V30 estimate | This total | Δ #26 | Δ V30 |
|---|---:|---:|---:|---:|---:|---:|
| NORM | 51 / 43.5 | 51 / 43.5 | 46 / 37.78125 | 94.5 | 0 | +10.71875 |
| ROOT | 35 / 35 | 35 / 35 | 35 / 35 | 70 | 0 | 0 |
| CENTRE | 9 / 9 | 9 / 9 | 9 / 9 | 18 | 0 | 0 |
| DIV1 | 150 / 183 | 150 / 182 | 150 / 182.5 | 332 | −1 | −0.5 |
| DIV2 | 122 / 133.5 | 122 / 132.5 | 121 / 120 | 254.5 | −1 | +13.5 |
| HO | 60 / 83.75 | 60 / 83.75 | 56 / 64 | 143.75 | 0 | +23.75 |
| MAIN | 194 / 249.25 | 193 / 247.25 | 185 / 212.375 | 440.25 | −3 | +42.875 |
| END + scale | 173 / 18.5 | 164 / 18.5 | 126 incl. | 182.5 | −9 | +56.5 |
| **Total** | **794 / 755.5** | **784 / 751.5** | **728 / 660.65625** | **1,535.5** | **−14** | **+146.84375** |

The emitted stream contains 1,452 unconditional products, 156 half-probability products and 22 quarter-probability products. This gives 1,535.5 expected products from 1,630 static products. The independent stream count agrees with the tagged assembler ledger. The raw assembler cost is 1,547.5. Twelve all-input affine eliminations save twelve. The quadratic reducer was run and found no further reduction in the selected stream.

There are 33 arbitrary rotations on q18, q19, q24 and q27. The exact integer margin is 71,998,893 units of 2⁻⁶⁴ turn at x = 698. The highest error fraction is 0.9991141676355949 at x = 183. Rotation synthesis costs 234.4913908954 Toffoli equivalents. Four direct T gates add one. The analytical score is 36 × (1,535.5 + 234.4913908954 + 1) = 63,755.69007223. The screen sampled 1,535.4972477638 executed products per shot. Holding the angle cost fixed, beating the requested targets requires savings greater than 21.958891 and 143.284724 mean products.

## Arithmetic and sign calculations

The field remains 24 bits and the root has seven variable bits. The normalizer chooses k so that n = x × 4ᵏ is in [2²⁰, 2²²). The root gives q = floor(√n / 8). The odd divisor is d = 2q + 1 = 257 + 2v. DIV1 continues the centered square root with five fractional positions. DIV2 divides the resulting 18 decisions by d. In each divider the final step only needs the sign. It now writes that sign by carrying through a constant one while preserving the previous low positions. The reverse reconstruction consequently stops one step earlier.

The three-bit scale and two-bit quotient code retain their original numerical meaning. The encoded quotient is P. Write T = floor(P / 128). The correction uses the original pair cutoff 13, four midpoint digits and a new offset of −3. An otherwise empty carry input in triangular row two supplies the extra unit. The low parity is still the parity of T. The signed three-product lift remains unchanged.

For the inverse carry cofactor, the new offset creates three exceptions among the 523,267 in-range sign-preserving candidate words. They are P = 253056, 253057 and 253184. The independent numerical walk checks the cofactor on every actual P and explicitly counts all three exceptions. Each count is zero. This argument depends on the specified input domain.

The leading digit w23 uses a reversible change of coordinates. With its six controls denoted a,b,d,e,f,g, set p = (b+g)(d+g), q = (e+g)(f+g) over GF(2). The one-spare implementation adds q simultaneously to a,b,d. Both factors of q stay unchanged. The left factor of the last product is stored before transforming the other inputs. Reversing the change restores all controls. The construction costs five products with two spares and six with one. A second substitution computes w24 in three. The generated substitutions in shears.py select a direction annihilating the last hidden product's factors and the derivative of the output. They absorb the prior value of the borrowed line into a reduced quadratic form. Exhaustive local tests cover the complete Boolean cubes, including the dirty target for w23.

## The eleven-product inverse row

The full update has ten target bits, including the sign. The low divisor bit is one, so the first carry equals the original low target. Seven more intermediate carries use one product each and the eighth product goes directly into the top bit. The inverse works in the complemented target frame. In this frame a carry is a previous carry plus the product of two affine factors. The forward HMR sign is repaid when the inverse first reconstructs that carry.

Number the seven intermediate carries from 1 to 7, excluding the low alias. With four clean lines, use block sizes (1,3,2,1). Hold carry 1. Create 2,3,4 and erase 3,2. Create 5,6 and erase 5. Create 7, apply the top product and erase 7. The measurements of 6 and 4 need one and two conditional products respectively. The two products repairing 4 share one measurement. The mean is 8 + 1/2 + 2/2 = 9.5. The static count is eleven. Each of the two tested schedules correctly added or subtracted the divisor and restored its input on all 262,144 target, divisor and sign assignments.

The production inverse has two free lines on the first full row and three thereafter. Its regular rows use 10.25 each. In the alternate build fourbank.py releases w21 as well as w22, then derives w21 from the seven divisor bits and w20 over 192 distinct reachable high-bit patterns. Twelve rows run at 9.5. That saves nine products on full rows and 2.75 in the tail. The extra sign reconstruction costs 38.5. The alternate build therefore spends 26.75 more overall and screens at 64,718.70197476. Its 1,283 measurement signs also clear. This experiment establishes a feasible schedule and its overhead. It does not establish a lower bound for all three-line adders.

## Endpoint and fit

Endpoint cost before the 20.5 early scale charge is 10 for digits, 16 for decoding, 118 for routing and phase, two for restoring the scale and 16 for recovering the divisor. The early scale cut also repays two endpoint measurement signs. A single terminal wire survives through two conditional increments of the high selector. Writing the two low scale bits as a,b and the edge digit as q, the changes are (a+b)q + 1 + b and (1+b)q + 1 + a + b. Each uses one product. This removes two terminal re-creations. The design still uses four residue lanes. It did not reach the 126-product combined endpoint.

The lowest phase signal changes orientation for residues two and three via a single CNOT from b and its inverse. The measured margin improved from 53,630,208 to 71,998,893. The compiler constructs each angle by fraction-free elimination and exact rational back substitution on a full-rank set of 34 tight input coordinates. The optional complete LP separation independently recovered all 34 coordinates. The coordinates select constraints. No angles or precomputed input answers enter the build.

## Verification scope

The local Kickmix writer and official binary module agree byte for byte. The screen uses two threads and a single shot per x. The raw parent and optimized child agree in four disjoint batches under the independent qhdl_alloutcome activation and random-outcome checks with no uncovered or skipped targets. That comparison samples outcomes.

The separate sign proof uses all 3,133,452 inputs. It checks the coefficient of every measurement sign, handles shared conditional repairs by enumerating their external decisions, and requires every branch to rejoin on the same data. The selected stream has 1,282 measurements across 100 conditional intervals with 242 external assignments checked. There are zero residual signs. The numerical checker also verifies each fine rotation mask, exact phase, restored input and zero scratch. These results concern this generated circuit and the stated measurement grammar.

The starting archive SHA-256 is 1f32317a1ddb290b4473a84c05b06224c06a79308d04c249ca75ff76574d851a. Its binary regenerated as c66b94cb20d27d6cdd8de424ef9bed6c523ecc2f489834fa918a997f38f8f9dc. The selected binary SHA-256 is df238fec794841c9825fb09356a37e30f29330d3d6563e13e659f7714e5ea086. See expected.sha256 for both text hashes. The generator includes no compiled circuits or external lookup tables. Attribution and earlier notices accompany the Apache-2.0 license.
