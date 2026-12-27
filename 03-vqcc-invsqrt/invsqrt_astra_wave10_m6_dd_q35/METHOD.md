# Direct division for inverse square root at 35 and 36 qubits

## Result

The lowest local score is **70,177.21589131** for the 36-qubit file in **output**. It uses two fractional bits in DIV2. All four final files passed one vqk shot for each integer from 1 through 3,133,452. Their analytic means include HMR-dependent work. The sampling noise in the score is small.

None crossed 62,965.17, 58,597.44 or 55,500. The requested three-salt gate therefore remained closed. There are zero official shots and no official ranking claim. Nothing was uploaded.

| Folder | m | Q | Fractional bits | Rows per divider | Expected Toffolis | vqk mean | vqk score |
|---|---:|---:|---|---:|---:|---:|---:|
| output | 7 | 36 | 5, 2 | 18 | 1,708.75 | 1,708.756572 | 70,177.21589131 |
| dd7 | 7 | 36 | 5, 1 | 18 | 1,826.50 | 1,826.505698 | 74,555.92976514 |
| dd6 | 6 | 35 | 5, 2 | 19 | 1,980.25 | 1,980.246347 | 78,012.01650589 |
| direct6 | 6 | 35 | 5, 2 | 19 | 2,086.75 | 2,086.745539 | 81,913.58662113 |

The direct6 and dd7 circuits follow the two requested divider precisions and directions. The emitted circuits use a parity-constrained approximation for the high-order correction, finite-register MAIN tail rules and calibrated four-lane phase masks. The literal 56-pair and 42-pair formulas were implemented and verified as numerical models. I did not synthesize those exact maps as reversible gate networks. The distinction matters because a numerical injection alone supplies neither a low-cost in-place circuit nor the extra carry workspace.

## What the numerical model establishes

For nonzero x, choose k so that n = x times 4^k lies in [2^20, 2^22). Let q = floor(sqrt(n) / 2^(10-m)), v = q - 2^m, d = 2q + 1 and delta = n - d^2 times 2^(18-2m). The two direct divisions yield P close to -2^(7+2m) delta / d^2. The desired MAIN numerator is 2^27 + 2P + H.

The full-domain model in arithmetic.py regenerated the signed pair sum, including the floored negative-side offset, dropped-pair compensation and midpoint cubic, quartic and quintic. It checked the LP with exact integer phases after a floating-point HiGHS solve. With m = 6, 56 pairs and eight midpoint bits there are 803,654 distinct P values and zero collisions of 2P + H. The 32-rotation integer slack is 61,569,617 and the 33-rotation slack is 181,303,147 in units of 2^-64 turn. With m = 7 and 42 pairs there are 448,256 distinct P values and the 33-rotation slack is 100,542,764. These results refer to the unbounded recurrence and ideal shifted phase word. They reproduce the input projections. The arithmetic receipts separate the arbitrary rotation cost from the assumed direct T.

The width and reconstruction checks in blueprint.py found four limitations.

* **Signed quotient width.** At x = 1,081,599 the six-bit model reaches D1 = -263,144 and P = -522,208. The signed 19-bit limit is -262,144. A total of 4,050 legal rows overflow that width, and 81 exceed the stated magnitude bound of 520,224 for P. The circuit uses a 20-bit D1. The seven-bit model also needs the wider signed quotient. Its ideal U reaches +524,288 at 11 inputs, outside signed 20-bit U.
* **Retiring two signs.** The 24-bit field holds two remainder bits and the complement of 22 quotient bits. Define y6, y7 and y8 as quotient bits 21, 20 and 19. At m = 6, (v, y8) has 7 conflicting keys for y6 and 10 for y7. Inputs 70 and 1,089 have (v, y8) = (2, 0) and opposite y6 and y7. The first four and five additional high residue bits, respectively, resolve these conflicts in the tested prefix order. The simpler (v, y7) relation determines y6. I used that single retirement. For m = 7 both two-sign relations are collision-free, but the measured build also uses a single retirement and pays for its reconstruction.
* **Tail wrapping.** With the exact 56-pair correction, reducing the MAIN remainder after each tapered addition to the signed physical width changes 336 output words by as much as 15. The corresponding 42-pair count is 175 with changes up to 31. Even with the ideal phase masks, the fixed-wrap m = 6 LP fits after this substitution have negative margins for both rotation counts. The measured circuits keep the sign-dependent mux for DIV1 and DIV2. For tapered MAIN row j they add or subtract (d >> j) + bit(d, j-1) and wrap each remainder at m+3-j bits.
* **Fewer pairs.** At m = 6, cut 3 retains 49 pairs and produces 75 collisions. Cut 2 retains 42 pairs and produces 430. The explicitly floored negative offset in the supplied cut-4 formula has maximum zero. The raw integer implementation retains it in the numerical audit. None of these observations rules out a different approximation.

## Reversible implementation

The normalizer generates its zero-supported shift butterflies and compresses the thresholds to four binary scale controls. ROOT uses an in-place nonrestoring square root. In the exact-direction builds, the centring adder also negates the residual. With low shift h, odd addend B and frame control s, the low-adjusted unsigned addend is B times 2^h + 1 - 2s. Its low digits are one, h-1 copies of s and the complement of s at column h. This avoids a separate full-width negation. The dd6 variant divides positive delta and complements its quotient before DIV2, changing its rounding convention.

The divider stores each sign on the departing top wire. It reconstructs the lowest discarded remainder columns from the retained signs during reversal. With all four scale controls live and D1 sign extension, the first m = 6 DIV1 row has eight clean wires. Its late rows have three. DIV2 starts with five and ends with three. The proposed ten and seven were too high for these lifetimes. Before high-order correction the builds have five clean wires at Q35 and six at Q36.

The polynomial compiler expands the midpoint Taylor approximation in parities of the high limb. Write T = P >> (A-1). The low accumulator adds the signed weighted parities modulo 2^(A+1+g), with g fractional bits, a low parity slot and a carry tag. The split A and g are 6 and 1 for direct6, 7 and 1 for dd6, 7 and 2 for dd7, and 8 and 1 for output. The cube address uses eight bits for m = 6 or six for m = 7. A Walsh transform regenerates the coefficients. Signed digits are packed into addends, sharing carry inputs. The dd6 fit also adjusts the weight of the lowest high-limb digit by one half-unit.

The first guard column needs no stored qubit. Its running parity a and incoming signals b and c are affine functions of the intact limb. The carry equals a XOR ((a XOR b) AND (a XOR c)). The compiler emits that product and its phase repair directly. The higher guard column is recovered by quadratic elimination or short residue replay. In a separate experiment the narrow adder mishandled an affine frame when its pivot was also a live control. The final compiler restores that frame before any physical use of the control.

The signed lift propagates a single carry tag from split A to B. Independent parity predictors on the input and output high words obey 0 <= (U >> (A-s)) - ((2P >> A) << s) - D < 2^(s+1). The high word and known residue identify the correct lift within that interval. The post-update predictor reconstructs each erased tag for HMR phase repair. A final sign test uses the top two low-residue digits when an increment may be negative. This fixes a failed early prototype on exact squares. The winning circuit additionally XORs a linear form of the updated high limb into its parity slot. The mask is 1255 and incurs no Toffolis. All retained scale codes are (0,1,3,2) on classes 7 through 10. Two low numerator bits carry the excess class while the exponent is saturated at seven. The two decoder networks are synthesized on the relevant 255 and 63 input rows.

MAIN uses the 24-wire field, a combined constant prefix, differential frames, rolling full rows and a tapered tail. A full m = 6 row has seven forward products. Isolated exhaustive row tests give 8.00 reverse products with four clean wires and 8.50 with three, over 65,536 sign, divisor and target assignments in each case. At m = 7 those values are 9.50 and 10.25 for this emitter over 262,144 assignments. The four-wire schedules checkpoint carry 3 and carry 4, respectively. Their static reverse counts are 9 and 11. The tests confirm the local schedule. They do not give the surrounding circuit a fourth clean wire. The full row ledger includes the initial two-wire reversal and the sign reconstruction.

The four-lane router emits arbitrary phases on four physical wires. It uses 33 arbitrary rotations and four direct T-like gates in every selected build. The independent integer phase oracle computes the rounded ideal phase from isqrt(2^130 // x) and the allowed tolerance from that same integer. The generator fits the router's actual masks, including low-bit wrap effects, using HiGHS with full-domain separation, then rechecks rounded 64-bit turn angles. An LP bound in a log is a numerical solver result. The integer minimum margin is an exhaustive check.

## Post-rewrite ledger

Every cell reports expected forward / reverse Toffoli-like gates. The divider entries include residue recovery. HO includes all lifts and erasures. END includes the early scale encoder and the entire endpoint.

| Stage | direct6 | dd6 | dd7 | output |
|---|---:|---:|---:|---:|
| NORM | 51 / 43.25 | 51 / 43.25 | 51 / 43.25 | 51 / 43.25 |
| ROOT | 27 / 27 | 27 / 27 | 35 / 35 | 35 / 35 |
| CENTRE | 14 / 16.5 | 8 / 8 | 13 / 14.5 | 13 / 14.5 |
| DIV1 | 117 / 125.5 | 117 / 125.5 | 123 / 133.5 | 123 / 133.5 |
| DIV2 | 120 / 138.5 | 120 / 138.5 | 121 / 133.5 | 126 / 145.5 |
| HO | 293 / 550.5 | 272 / 478.5 | 191 / 317.75 | 155 / 222 |
| MAIN | 167 / 204.5 | 167 / 204.5 | 186 / 237 | 186 / 237 |
| END and scale | 171 / 21 | 171 / 22 | 169 / 23 | 167 / 22 |
| Expected total | 2,086.75 | 1,980.25 | 1,826.50 | 1,708.75 |
| Truncated 32-rotation margin | -73,519,727 | -48,468,666 | -43,952,176 | -58,583,673 |
| Rounded 32-rotation margin on the router word | -111,036,411 | -139,510,083 | -130,135,428 | -108,184,370 |
| 33-rotation margin | 4,727,439 | 9,970,972 | 18,656,972 | 33,402,005 |
| Arbitrary rotations in Toffoli equivalents | 252.643 | 247.668 | 243.492 | 239.611 |
| Direct T in Toffoli equivalents | 1 | 1 | 1 | 1 |

The full-stream count independently weights every controlled product by its activation probability. The affine pass removed 20, 20, 19 and 18 products in the column order above. Each substitution was checked on all inputs. The quadratic reducer found no additional rank savings. The expected output score is 70,176.97928835. The measured vqk score differs by 0.24 due to the sampled control branches.

The six-bit MAIN cost of 371.5 is within the requested range. DIV1 uses 242.5. The major miss is HO at 843.5 for direct6 and 750.5 for dd6. The best Q36 implementation spends 377, of which 250.5 is the low accumulator. At the measured non-HO costs the winning circuit would need HO below 176.672 to cross 62,965.17, or below 55.347 to cross 58,597.44. The faster Q35 variant needs HO below 320.587 and 195.795, respectively. These are conditional budgets, with no claim of optimality.

## Verification and provenance

The Apache-2.0 source archive contains only code, instructions and historical license files. No competitor stream, externally generated lookup table or reference answer cache is used. NOTICE identifies the reused local source. Source extraction into an empty directory followed by regeneration under WSL produced byte-identical KMB, KMX and unreduced KMX for all four candidates. The portable KMB writer was independently compared with the supplied Kickmix reader and writer.

The vqk checks used two threads and a single shot per x. The independent domain check verified every rotation mask, phase, restored input and clean scratch on all legal x. The branch checker tracked every HMR sign coefficient on complete input bit planes, enumerated each overlapping set of external control assignments, and checked that the resulting data states rejoined. The four measurement counts were 1,779, 1,678, 1,538 and 1,420 respectively in ledger column order, with zero residual signs. The QHDL activation check independently compared the unreduced and reduced circuits in disjoint batches covering the same 3,133,452 rows. Its activating and random measurement plans sample outcomes. The all-outcome conclusion comes from the structural branch proof for this emitted instruction grammar.

Each folder has its own vqk, domain, measurement, affine rewrite, stage and QHDL receipts. The evidence archive includes the generated calibration and the unbounded and physical-register diagnostics. See verification.json for machine-readable counts and SHA256SUMS.txt for digests.
