# Fusion compiler for the inverse square root

The input register has 22 bits. For each integer x from 1 through 3,133,452 the target phase is 1/√x turns with relative tolerance 2⁻²⁴. Both variants have a hard 36-wire allocator. Each forward transformation has a separately compiled inverse. A measured temporary can be reused as soon as the compiler has specified where its phase will be repaired.

## Stage ledger

These are expected Toffoli-like charges for both directions, before the final cancellation pass. The rotation synthesis charge and direct T charges are separate. The first column was regenerated locally from the parent source.

| Stage | Parent | Continued root | Delta division |
|---|---:|---:|---:|
| Normalization, root, centering | 185.5 | 183.5 | 183.5 |
| First divider and residue recovery | 342.5 | 342.5 | 265.5 |
| Second divider and residue recovery | 257.5 | 257.5 | 254.5 |
| Scale encoding and recovery | 27 | 27 | 27 |
| Higher-order correction including carry recovery | 248 | 213 | 520.5 |
| Main division prefix | 156 | 98 | 98 |
| Main division full rows | 270.5 | 269 | 269 |
| Main division tail | 81 | 81 | 81 |
| Endpoint | 229.5 | 205 | 205 |
| Total | 1797.5 | 1676.5 | 1904 |
| Rotation synthesis equivalent | 235.4319 | 235.4319 | 237.9044 |
| Direct T charge | 0.25 | 0.25 | 0.25 |

The proposed five-stage budget omits the scale encoding charge. The listed target sum of 1,288 plus 226 would give 54,504 even before a separate direct T. At the realized continued-root angle charge, a score of 54,500 requires at most 1,278.21 expected Toffolis. This implementation is about 398.29 above that budget.

## Normalization

Let k be the least nonnegative integer for which n = x·4ᵏ ≥ 2²⁰. Seven nonconstant root digits give Q = floor(√n/8), d = 2Q+1 and δ = n−16d². The six-variable-bit Opus front end has a different divisor width. Its 34-swap pruned butterfly is used on the inverse pass. The existing leading-odd extraction takes 32 swaps on the forward pass. Computing the remaining thermometer bit as P5 = f3 XOR t21 XOR f0·(f2 XOR t21), where t21 = f2·f1, removes a product in each direction. Root and centering still cost 70 and 18.

## Division and the correction

The main build continues the centered square root with 17 absolute-position rows, then divides the encoded quotient by the odd divisor. Its 19-bit P is transformed to U = 2P+C. The low bit of C stores the pre-addition high word's parity. With T = floor(P/128) and c = floor(U/256)−T, the low bit of c can therefore be recovered by XOR. No independent carry wire crosses into the main division.

The signed-digit square has weights 2^(13−i−j) for i+j ≤ 13. In its last two words let a=z5 XOR z8, b=z5 XOR z7, d'=z5 XOR z6. Their combined subtrahend is

    a + 2b + 4d' + (b XOR d') + 1
      = a + NOT(b XOR d') + 2d' + 4(b OR d').

This is one row with a carry-in and a single temporary product. The lift decodes floor(c/4)+1 into two bits. Subtracting the bias on those two operand wires is affine. The signed four-bit operand represents the entire range −1 through 8 except that 8 maps to −8. A single predicate detects this case and complements the accumulator before and after the add. This reverses its direction. Four exact partial Boolean functions restore c's second bit. The search in carry_synth.py limits the internal products and checks every required truth row.

The alternative uses 18 non-restoring rows for δ/d beginning at d·2⁵. Its signed quotient A becomes the dividend ~A of the second divider. The second divider starts at d·2⁸ with an implicit midpoint and one fractional bit. In a newly extended first-division row, the fresh zero and the preceding one give opposite inputs to the first nontrivial majority. The other input is therefore the exact carry. Tapered product selectors are computed as an extra low majority position and the low sum is restored by CNOTs.

Four fractional bits in the first divider cost 498 including both inverses and residue recovery. Five cost 520. The four-bit divider passed the local restoration tests. Its 33-signal fit with the tested packed correction had a negative restricted LP upper bound. The five-bit version passed the complete gate-level screen. Its truncated square has coefficient 3/2 instead of 1, and its cube also changes. affine.py expands the polynomial in parity signals. packed.py uses signed binary weights and puts two independent parity signals in the first column of an adder, using the carry-in. The two discarded bits are reconstructed by degree-one and degree-two formulas. A partial Boolean lift and an explicit signed-extension repair complete the map. This correction alone costs 307.5 more than the continued-root version, exceeding its 80-Toffoli divider saving.

## Folded decisions and endpoint

The main division starts from 2²⁷+U and uses 19 untapered and seven tapered decisions. The new prefix works modulo 2²⁴. Bit 23 stays outside the sign frame. At t=16,15,14 only the difference between adjacent signs is needed. decisions.py synthesizes each difference as three products of linear forms on four high divisor bits and bit 23. A CNOT fanout uses a data wire as the destination and leaves two wires for intermediate products. The corresponding inverse also pays the phases of two sign digits measured at the endpoint. The low part of a two-scratch inverse adder can keep carries on the divisor before handing off to a checkpointed upper adder. Other inverse rows still pay a substantial workspace premium.

The endpoint recovers four flags, applies the reflection router, rotates and undoes the permutation. The high scale bit can be measured and paid when the original flag reappears during the inverse. wrap_synth.py searches one reversible change of coordinates followed by a quadratic form on the legal class and digit patterns. A measured token is paid by conditional Z and CZ operations in that frame. The resulting endpoint charges 16 for digits, 20 for class recovery, 144 for routing and phase operations, 6 for restoring the class representation and 19 for digit restoration.

lanes.py implements a separate four-lane router. It passed 8,192 randomized word and class tests. Its rotation section costs 159 expected Toffolis before endpoint encoding. It repeats the low digit in the unused positions. The resulting 32- and 33-rotation fits failed the tested LP constraints. These tests are specific to those masks.

## Validation scope

The vqk screen uses two threads and one outcome per input. The qhdl comparison is between a raw generated parent and its simplified child. Its sampled comparisons do not enumerate all measurement outcomes. branches.py verifies the restricted grammar independently by checking both sides of each data repair interval and the vanishing sign coefficient of each HMR. domain.py checks the full numerical model, every phase token and scratch restoration for the zero transcript.

The continued-root build has 1,304 fresh measurements and 129 conditional data intervals. The small signature containing the top six folded bits, bit seven of U and the seven divisor bits has 6,306 keys with conflicting carries. Replacing the divisor by the recovered parity resolves all these particular conflicts. Reading the entire U except bit zero together with the divisor also has no carry conflicts, but that larger signature alone supplies no low-cost circuit.

The parent rational witnesses were rechecked on this build's 33 rotation signals. The [angle proof](ANGLE_PROOF.md) excludes deleting a rotation while keeping this basis. The other LP tests in ablate.py use numerical bounds from HiGHS and are separate from that proof. None of these results excludes a different arithmetic representation or phase basis.
