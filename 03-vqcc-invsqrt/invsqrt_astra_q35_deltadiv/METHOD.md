# Fixed-width inverse square root

## What the projection leaves open

The numerical idea is sound at ideal precision. Running projection.py on all 3,133,452 legal inputs gives worst error ratios of 0.3661800767 and 0.3712120651. The supplied Experiment 9 starts at 16. The extension to the first 15 inputs gives worst ratios of 0.171373 and 0.312750 respectively.

Two details matter when building the actual circuit.

- At powers of four from 1 through 1,048,576, the ideal numerator correction is 1,048,576 at m=6 and 2,097,152 at m=5. Each exceeds the positive end of its respective 21- or 22-bit signed word by one. The generated circuit handles these eleven inputs within tolerance.
- For m=6, x=1,114,239 and x=1,183,323 both give rounded P*=−973,665, but the floating correction rounds to 10,468 and 10,469 respectively. A correction that sees only the rounded digit word cannot reproduce that calculation identically. The same issue arises at m=5. These examples concern the exact projection only. Other rounding choices can still meet the tolerance.

The correction circuitry, finite-precision division, carry cleanup, initial quotient encoding and routing must be priced together. The empirical cost of this implementation is well above either target. Its cost does not provide a lower bound on other implementations.

## Center and quotient recurrence

There is one 22-wire little-endian x register. Conditional shifts by 16, 8, 4 and 2 places normalize x to n = x·4^k with 2^20 ≤ n < 2^22. All four binary exponent flags remain live. This includes k = 10 on x = 1, 2, 3. No exceptional-input lookup is used.

Write q = floor(sqrt(n) / 2^(10−m)), d = 2q + 1 and c = 2^(9−m)d. The m variable bits of q live above the signed 22−m bit remainder Δ = n − c². The target phase is 2^(k+m−36)(2^27+U)/d, where

    U = 2^27 (c / sqrt(n) − 1)
    P* = −2^26 Δ/c² = −2^(8+2m) Δ/d²

DIV1 approximates floor(2^s1 Δ/d), with s1 = m+5. Propagating the bin midpoint into DIV2 is important. With θ the signed DIV1 result and s2 = 8+2m−s1−1, DIV2 divides −2θ−1 by d after scaling by 2^(s2−1). Its result P is in units of two U steps. The midpoint entering the correction is 2P+1.

The non-restoring divisions subtract the aligned odd divisor for a positive remainder and add it for a negative remainder. At the bottom the divisor is tapered with an explicit one-bit carry rule. See model.div and primitives.tail_control. The high remainder sign is reused as a quotient digit. Dividend zeros enter only when reached. On DIV1 and DIV2 the low three and two remainder bits respectively are removed by undoing just the affected rows modulo 8 or 4. Their incoming values are known, including the fixed midpoint bit.

A direct carry bank is selected when all interior carries fit. The final carry XORs into the target. For other rows the upstream solver schedules early X-basis measurement and exact conditioned phase corrections, or the emitter borrows ordinary operand wires for a Cuccaro chain. This implementation incurs an undo premium. The projection's zero premium does not follow from the nominal divider width.

## Reversible correction

We solve the inverse equation. With v = U/2^27, use

    P* = 2^26 (1 − (1+v)^−2)
    H(U) = U − P* = Uv(1.5+v)/(1+v)²

At step j, subtract a signed power of two from the current residual and add the difference H(prefix_new) − H(prefix_old). Each decision stays on its own former sign wire. Walsh coefficients of H on centered prefix grids produce sums of linear Boolean parities. Coefficients and offsets are quantized on a half-unit grid. Differences between successive grids telescope, so rounding is applied to the cumulative function. Prefixes use significance down to bit 5 for m=6 and bit 4 for m=5. Below those cuts the residual steps are affine. All table construction is over sign strings, independent of input x.

pack.py groups independent parities into contiguous words, complements words to absorb constants and performs dirty additions with exact restoration. After the last step, both extra low residual bits are functions of the stored signs. Modulo four, the low bit of a sum of parities is affine and the second bit is quadratic. correction.erase_fraction computes these expressions, factors the quadratic form over GF(2), and clears the two wires. The resulting signed U has 27−m bits.

A large number of sparsely populated words must be added to long targets. Extending those words with dirty data and subtracting the dirty contribution is expensive. In this implementation the correction costs 7,517 expected Toffolis at Q=35 and 16,648 at Q=34 before the optional qhdl pass. Reducing the number of parity words and eliminating long carry propagation are open problems.

## MAIN and endpoint

MAIN uses 24 wires and a single free carry at either target width. The high five decisions are folded. For each q, the scaled quotient lies in one or two consecutive bins of 2^22. mainstage.prefix uses the closed normalized root interval plus 16 U units of slack, clipped at the representable endpoints. The analytical interval is a synthesis aid. The final gate check over every input is the admission test for the chosen approximation.

If the lower bin is i, first subtract 2(i+1)d·2^(21−m) modulo 2^24. For a single bin, add d·2^(21−m). Across two bins the temporary remainder has magnitude strictly smaller than that addend. Add it when negative and subtract it otherwise. This flips the sign and leaves the information needed to erase the choice wire. MAIN emits 22 low quotient bits and holds two low remainder bits. A small reversible permutation conditioned on the low divisor bits and the highest one or two retained quotient bits encodes the remaining three variable quotient bits into the top divisor wires. END rotates those 25 slots by k modulo 25 and routes the wrap and the implicit leading 1 onto the spare wire. Every gate used by the endpoint is undone except the intended phase.

## Angles and checks

The phase word is Y·2^k modulo 2^36. The most significant three positions use two Clifford rotations and one T. For the other positions, HiGHS dual simplex solves the minimax LP over the full domain by adding violated constraints. At every iteration the rounded integer corrections are evaluated on every x in units of 2^−64 turns. A floating-point upper bound and the feasible integer margin are both recorded. This is exact constraint verification after rounding, with no rational proof of optimality.

The local tests include the unmodified qhdl BitSim, qhdl_alloutcome, and an independent branch argument in branches.py. The latter requires fresh measurement bits and non-overlapping data repair intervals. At each interval qhdl evaluates both settings of its parent bit on all inputs. It checks that the two quantum basis states agree at exit and all locally measured phase coefficients cancel separately. Outside the intervals the state is independent of every measurement. HMR contributes the measured mask to the coefficient of its outcome, while a conditioned Z, CZ or NEG XORs the appropriate mask out. Every coefficient must vanish. This proof depends on the checked grammar of these circuits. The official verifier separately samples seeded outcomes.

The two lower rotation counts tested remove the least significant one and two non-Clifford rotations, respectively, and refit the other angles. They cover this specific deletion order only. All receipts identify the corresponding input model and the certified bytes separately.
