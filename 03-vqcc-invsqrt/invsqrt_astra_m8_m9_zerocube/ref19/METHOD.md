# Continued-root compiler and evidence

## Measured result

For n_p = 10 the two-thread vqk screen improved by 3,878.14 points, or 5.63 percent. Each row used 3,133,452 inputs and one shot per input. These figures are local measurements. The arithmetic, phase checks and score logs are separate artifacts in the evidence archive.

| Build | Mean Toffolis | Score |
|---|---:|---:|
| Regenerated baseline | 1,676.501 | 68,838.58 |
| Five words and implicit divider multiplexers | 1,633.500 | 67,392.85 |
| Four-residue phase routing | 1,617.509 | 66,751.69 |
| Two carry cofactors and digit substitutions | 1,604.500 | 66,283.36 |
| First affine rewrite pass | 1,587.503 | 65,671.49 |
| Short lift and shared phase controls | 1,579.505 | 65,410.54 |
| Conditional carry reuse | 1,573.994 | 65,212.14 |
| Single-product small class decoding | 1,570.001 | 65,068.41 |
| Final classifier orders | 1,567.002 | 64,960.44 |

The final unsimplified stage counts include both directions. The full arithmetic costs 1,581 expected Toffolis. Six linear substitutions and eight measurement erasures remove 14 unconditional Toffolis. Rotation synthesis costs 236.45456 equivalents and four direct T gates cost one more. Holding those charges fixed, reaching 58,597.44 still requires saving about 176.75 mean Toffolis. The remaining gap to 57,000 is about 221.12.

| Stage | Baseline | Final before whole-circuit rewrites |
|---|---:|---:|
| Normalization, root, centering | 183.5 | 183.5 |
| First divider and residue | 342.5 | 338 |
| Second divider and residue | 257.5 | 257.5 |
| Scale encoding and recovery | 27 | 24 |
| Higher-order correction and carry | 213 | 158.75 |
| Main prefix | 98 | 97 |
| Main full rows | 269 | 265.5 |
| Main tail | 81 | 80.75 |
| Endpoint | 205 | 176 |

The project copy of Jake D'Amico's invsqrt model, section 5, prices the 19ac circuit at 407.65 for the complete main stage and 575.5 for both dividers. Its four-lane endpoint costs 133. The local shreyansh competition notes describe a separate V30 result. I found no corresponding V30 stage ledger establishing the more aggressive estimates. This compiler already retired the first held sign in its inverse at the starting revision. Its fourteen full rows cost 112 forward and the seven tail rows cost 37 forward before any inverse. The measured savings here are specific to these circuits.

## Arithmetic and carry representation

Normalize x by powers of four and compute Q = floor(sqrt(n)/8), d = 2Q + 1 and the centered remainder. Continue the root for 17 rows, then divide the sign register by d in 18 rows. The multiplexer x XOR ((x XOR y) AND m) is the carry of the virtual addition of x, y and x XOR m. The virtual sum is y XOR m, so a CNOT sequence restores the borrowed digit. During standalone residue replay the adder settles its own measurements.

The emitted correction uses pair cutoff 13, four cube bits and offset −4. Let T = P >> 7, with P signed on 19 bits. The accumulator is 2P plus a signed correction whose low bit is T mod 2. The signed pair expansion is 2048 minus the sum of (z_i XOR z_j) times 2^(13−i−j) for i < j and i+j ≤ 13. The first signed digit is the sign. The others are complemented magnitude-register bits. The rounded cubic at the midpoint contributes 0, 0, 0, 1, 1, 3, 4 or 7 in magnitude.

The five additions process the shortest triangle first. The last square row and the two upper cube digits share a word. The low cube bit enters through the parity slot, with the remaining pair parities in carry-ins. For the emitted representation the largest intermediate after rows 5, 4 and 3 was 509 on a nine-bit accumulator. One carry bit therefore suffices up to that point. Rows 2 and 1 retain a second carry bit. The two high carry digits use a five-product lift. Upper-word sign preservation was checked for every reachable input. Reusing the parity bit recovers the first carry by XOR. Two cofactors selected by U7 recover the other with 12 products. A measured cofactor is repaired while its internal products are still present.

The proposed cutoff 14 with five cube bits and offset −2 was tested separately in the numerical model, including its earlier f8 and f9 coding. The requested bound was reproduced at 253. With this compiler's lane convention the 33-rotation fit cost 231.66179 equivalents. The 32-rotation fit cost 234.95764 because its smaller margin increased angle cost. This test establishes numerical feasibility only. It supplies neither a 135-Toffoli emitter nor a gate-level result for that correction. All six simple permutations of two scale bits moved entirely into the first divider output failed the tested LPs for each of the three corrections tried.

## Phase and restoration

The first stage of the endpoint routes two of four residues under the low class flags. One shared product per four-digit group moves between the two pairs. The high selector advances after each lane. The equality product for that step also pays the phase of the outgoing terminal digit. The first advance supplies the saturated-class phase. The class for x ≤ 63 is recovered with one-product classifiers found by separately interpolating the two affine branches of a proposed product factor. The three larger quadratic projections use fixed column permutations found by binary rank search.

When an inverse adder must recompute a carry, an active long replay visits lower carries along the same prefix. It pays any matching shorter debt while the value is present, then cancels the later replay on that branch. The unconditioned branch keeps the shorter correction. The assembler emits BIT_STORE0 under the longer outcome. The phase checker handles overlapping intervals by exhaustively trying the controlling bit assignments in each connected group.

The affine search proposes substitutions on a sample. Before accepting the result, proof_rewrites.py verifies every proposed equality on all 3,133,452 rows of the zero transcript and reproduces the simplified file. A product equal to a live affine form is replaced by CNOTs and optional X. If the post-gate target is affine, measure the old target, repair its sign with the product and affine form, and reconstruct the target. For a controlled swap the same rule applies in the XOR-difference frame.

The branch proof checks all 1,288 measurements. It enumerates 242 external assignments across 100 repair groups, each with at most two external bits. For each assignment it checks that the data rejoin, the group pays exactly its input debts, and every local sign coefficient vanishes. It rejects escaping local outcomes and unsupported grammar. This argument relies on the emitted grammar and the qhdl simulator. The independent domain check verifies all 33 rotation masks and exact 64-bit phases and confirms clean scratch. The separate qhdl_alloutcome comparison found no disagreement and exercised all eight changed conditional targets. That comparison samples activating outcomes. No three-salt Google verification was run.

The smallest absolute slack is 53,630,208 units of 2⁻⁶⁴ turn at x = 355,827. The largest error divided by tolerance is 0.99983103 at x = 12. These two criteria select different inputs.
