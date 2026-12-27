# D36-C18 inverse square root

## Measured result

The local two-thread vqk screen passed one shot at every integer x from 1 through 3,133,452. It measured **74,505.08753** at 36 qubits, 1,830.49791 Toffoli-like gates per shot, 32 synthesized rotations and one direct T. The best observed score is 15,907.65 above 58,597.44. The 54,500 objective was also missed. No official three-salt score or Kaggle result is claimed.

The output SHA-256 is 9e4ececfbb8663b7d2119e17f221d261500009731f35485b5a0309121c14ca72. The root of the source archive contains the complete Python generator and the KMB v2 writer. No external circuit, per-input answer table or binary patch is used to generate the output.

## Starting point and measurements

The supplied Neon folder held multiple revisions. Its current saved circuit used 33 rotations. The saved 32-rotation profiled circuit was the V4 revision. The older 102,305 build described in the brief was absent. The following numbers come from newly run all-input vqk screens. All use the same domain and one measurement outcome per input.

| Revision | Rotations | Mean Toffoli-like | Score |
|---|---:|---:|---:|
| Saved Neon V4 | 32 | 2,231.17848 | 88,652.50 |
| Saved Neon T12 | 33 | 1,848.13448 | 74,947.17 |
| 1. Delta divisions, packed correction and complete router | 32 | 2,092.99583 | 83,955.01 |
| 2. Delayed sign correction and shared endpoint predicates | 32 | 1,990.98947 | 80,282.78 |
| 3. CaDiCaL carry predicates | 32 | 1,900.00014 | 77,007.17 |
| 4. Affine low-slot fill and refitted angles | 32 | 1,855.00933 | 75,387.50 |
| 5. Virtual guard and reordered accumulation | 32 | 1,830.49791 | 74,505.09 |

The improvement was 14,147.41 points over V4 and 442.08 over T12. There was no speed assumption in these comparisons. The final vqk run took 10.65 seconds on the shared machine. The exact mean implied by the emitted unconditioned and half-probability operations is 1,830.5. The small difference in observed means comes from measurement outcomes.

## Stage ledger

The generator records exact expected costs at source boundaries. The separate annotated binary has the eleven requested profile regions. The raw and cleaned versions differ only by unconditioned involution cancellations. The 2,048-shot profile is recorded in evidence/profile.json and the full-domain screen in evidence/vqk.json.

| Region | Forward | Reverse | Combined |
|---|---:|---:|---:|
| NRC | 95 | 87.5 | 182.5 |
| DIV1 including its first flag | 125 | 162 | 287 |
| DIV2 | 123 | 138 | 261 |
| HO including its second flag | 163 | 263 | 426 |
| MAIN | 194 | 254 | 448 |
| END including digit preparation and return | 226 | included | 226 |
| Total | | | 1,830.5 |

The divider adder blocks cost 515 together. Residue reconstruction and scale recovery bring their full cost to 548. END includes 16 for digit preparation, 20 for class recovery, 165 for the four-lane router and phase, 6 for folding the class and 19 for digit restoration. Charging both digit operations to MAIN gives 483 for MAIN plus Y35 and 191 for the rest of END. With the measured rotation cost 238.83785025 and direct T charge 0.25, the Toffoli budget at 54,500 would be 1,274.80.

## Arithmetic and cleanup

The integer k is the least nonnegative exponent for which n = x·4^k is at least 2^20. The normalization stage uses the first-pair support restriction x < 3·2^20, extracts the leading odd bit and runs two pruned butterfly lanes. It uses 32 controlled swaps forward and 34 in reverse. The seven variable root bits give q = floor(sqrt(n)/8), d = 2q+1, and delta = n − 16d². The six-bit design's 173 figure does not carry over to these wider root and center operations.

Both non-restoring divisions execute exactly 18 rows. Their initial shifts are 5 and 8. The first retains five fractional positions. The complemented signed quotient forms the 19-bit second dividend. Its top sign is already present. The second division uses a single fractional position, initialized to zero. The first truncated carry uses the incoming sign. Later truncated carries select one of the two neighboring divisor digits using the sign. An extra virtual low position implements the selector by MAJ(a,b,a XOR s) = a XOR s(a XOR b). Its low sum is restored with a CNOT. Inverse residue recovery replays only the discarded suffix with a clean adder.

The alternative rounded rule telescopes to a cheap residue because each low bit changes by the XOR of neighboring divisor bits. At 499 isolated Toffolis the two dividers pass local round-trip checks. With this scale code they leave only 254 distinct pairs of quotient and divisor on the 255 high-scale inputs, and the 32-rotation fit fails. The nonzero-midpoint alternative also overflows. Those measurements are in analysis/alternatives.json. The released circuit uses the sign-dependent rule.

For k at least 7, three wires hold the saturated scale 7. The first Gray flag for k in {8,9} is folded into the first quotient. The second, for k in {9,10}, controls an affine permutation of the second quotient's four low bits. This frees a seventh scratch wire for the nonlinear correction. Partial degree-two Boolean systems over the 255 affected inputs recover the flags. HMR phases are paid using those reconstructed values.

For signed quotient P, the intended numerator is about 2^27 + 2P + 3P²/2^26 + 5P³/2^52. The circuit uses a truncated parity expansion on t = floor(P/128). Its correction C has low bit t mod 2. The signed accumulator is compiled modulo 2^11. The two discarded half-unit positions are rebuilt by affine and quadratic expressions plus a parity product and its borrow. The product subtracts one half-unit when two parities of t+2048, with decimal masks 3584 and 2263, are both true.

The low accumulator's guard position can be absent while it is affine. The compiler finds a direction v changing the guard while leaving every row operand fixed, then conjugates the row into that basis by CNOT. This makes the guard available as an extra carry wire. The final low row inserts the nonlinear decision g using p − a − g = (1−g) − a − (1−p). The carry lift uses two four-product circuits and four cofactored subcircuits. An exceptional negative carry is identified on both sides of the high update from the central band and the second carry bit. Delaying its correction until the upper carry wires are free reduces the reverse cost. The checks cover the entire representable quotient alphabet at the lift boundaries. The emitted carry networks are general XOR-AND DAGs with measured cleanup. No uniform depth-two or optimality claim is made.

MAIN folds the leading subtractions and synthesizes three changes of sign frame with three products each. Fourteen full rows use two ping-pong carry wires on the forward pass. A measured leading digit makes a third carry wire available during most inverse rows. Seven tapered tail rows complete the output. The endpoint rotates six quartets, advancing a two-bit group selector across four lanes. The unused positions immediately below the shifted word repeat the lowest digit XOR the high residue bit. More distant unused positions are one. This affine change of basis is undone after each lane. The sign digits are complemented into positive quotient digits before the rotations.

## Numerical fit

The earlier ideal-correction calculation is reproducible. It gives a 95,364,791-unit margin and an estimated rotation charge of 225.37015 with an ideal rounded polynomial and a free offset. The initial finite parity expansion gave −8,755,945 units in the fixed-zero-offset fit. The guard search and four-lane refit gave **11,869,612** positive units in turns scaled by 2^64. All 32 emitted angles are independently adjustable. No free phase bias is used by the final circuit.

The separation loop solves restricted HiGHS LPs, rounds the coefficients to integers, checks every input, and adds violated constraints. The C++ helpers implement the integer recurrence and separation on one native Windows worker. The final minimum margin is witnessed by x = 44,178. The largest relative error is 0.9999449542990023 of tolerance at x = 26. The two extrema use different criteria. The verifier's synthesis charge is n·(0.56 log2(n·2^64/(π·margin)) + 5.3)/4 with n = 32.

## Limits of local compression

The fixed-boundary test in witness.py uses 8,192 deterministic inputs. Each qubit is a binary column across those inputs. The affine span also contains the constant column. A Toffoli adds at most one dimension. The two outputs of a controlled swap share the same new product. An X-basis measurement followed by reset cannot increase the dimension. Fix the classical outcomes and require the same data at each measured boundary. The rank increase from adding the exit columns to the entry span is a lower bound for that window.

All 14 full forward rows gain eight dimensions each. The 28 packed lower-accumulator windows alone require at least 249 products. The corresponding MAIN windows require at least 354 before the other operations at those cuts. Across all tested windows the floor is 1,243 versus 1,484.5 charged. Preserving the other 346 expected products, the rotation basis and the direct T yields a restricted score floor of **65,811.16**. It applies only to replacements preserving these exact cuts and surrounding costs. A different representation, fused rows or a different phase basis is outside that calculation.

## Verification scope

* Every emitted complete revision passed vqk on all 3,133,452 inputs at two threads and one shot per input. The counts and hashes are in evidence/iterations.json.
* qhdl_alloutcome matched the raw source emission and the commuting cleanup on the zero outcome and two randomized full-domain passes. It found zero state and phase differences and no changed conditional targets. This test samples measurement outcomes. The separate qhdl structural single-Toffoli pass found no applicable site.
* branches.py used qhdl BitSim to verify both sides of 148 conditional repair intervals. prove.py uses its own integer bitsets, asserts the KMB bytes match the text and separately checks every classical measurement coefficient, input restoration, workspace and exact phase tolerance. It checks all 1,477 measurements, including 227 local measurements. Both checks passed on the full domain. Their scope is the grammar validated in those scripts.
* No candidate reached 58,597.44, so the three 64-shot official salt runs were not launched. Their combined 601,622,784 shots remain unmeasured. No submission was uploaded.
