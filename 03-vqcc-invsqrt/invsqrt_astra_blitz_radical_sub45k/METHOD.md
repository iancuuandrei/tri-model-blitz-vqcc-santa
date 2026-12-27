# Inverse square root via midpoint reflection

All arithmetic in this experiment uses the full set of 3,133,452 positive input integers for the n_p = 10 benchmark. The released circuit has a single 22-qubit little-endian register named x. All other wires start and end at zero. This is a research result for the specified instance.

## B. A single fixed-denominator division

For k equal to the number of missing base-four digits, put n = 4^k x, so 2^20 ≤ n < 2^22 and 1/√x = 2^k/√n. The two high-pair tests for k ≥ 4 and k ≥ 8 share their top-eight-zero predicate. Since k ≤ 10, XOR of those flags gives the value-four bit. Reversible conditional shifts normalize the original register.

Use the 1024-integer bin midpoint B = 1024 floor(n/1024) + 512 = 512D. The odd integer D has twelve data bits plus its constant low bit. Put δ = n − B. An exact identity gives

    B²/n = 2B − n + δ²/n
    1/√n = √(2B − n + δ²/n) / B.

The reflection of n within its bin is just complementing the bottom ten bits, plus one. Fold that one into the initial root subtraction. There is no reciprocal table. Only the small positive correction δ²/n needs approximation. Set v = δ for δ ≥ 0, and v = −δ−1 otherwise. Use

    C = [n < 2²¹] (1 + 2[v ≥ 256] + 4[v ≥ 384])/32.

The first indicator is an inverted high bit. The other two are a parity and the conjunction of two parities. The fractional register is written before the increment changes the low digits. With Z = 2B − n + C,

    √Z/B · √n = √(1 + (nC − δ²)/B²).

This is the exact relative-error expression before fixed-point arithmetic and phase rounding. The low-order test on v implements a two-sided staircase with only two products. The correction-free version failed on 121,157 inputs in the nominal floating-point screen of the initial h = 26, g = 2, f = 7 prototype. Final phase and margin claims use the integer check.

### Root and division

A signed remainder 2^7 (Z − 1536²) starts in 29 bits. At root step j, record b = [remainder ≥ 0] and choose σ = 2b − 1. The root centre advances by σw with w = 2^(8−j). Subtract σ(2cw + σw²) in the seven-fractional-bit grid, using the next omitted bit for rounding, then retain the signed low part one bit narrower. Here c is the centre before the step. In binary the step magnitude divided by w² is the previous leading digits followed by b, 1−b and 1. The old sign bit becomes the output digit in place. The last decision only records the sign.

After h decisions q holds the leading one and h fractional digits of √Z/1024. The remaining g = 29 − h low wires are reused directly as the low bits of the division input. The implanted unsigned value is (q << g) + (remainder mod 2^g). The last sign is already a root digit and must be excluded from this low word. Using the full signed remainder here would change the circuit. Reuse avoids a second register for these guard bits.

Subtract the known leading quotient threshold and the first half step. Thereafter a non-restoring division appends 25 decisions y_j at weights 2^(−12−j) below a known leading 2^−11. Only D enters the divisor adders. The final 26-bit unsigned code is cyclically shifted by k. For indices i below ten, a temporary product [k > i] times the cyclic bit places it at i+26 and removes it from i. The other positions have no wrap ambiguity. A separate routing control implements each cyclic permutation by three reversals. In the actual candidate, pivot swaps implement each permutation cycle. The two routes have identical non-rotation arithmetic.

The native arithmetic model is in kernel.cpp. The gate generator in build.py constructs its own recurrence from wire positions and rounded shifted adders. The proof checker derives each of the 36 rotation-control bits from the emitted instructions. A whole-file byte comparison of the two little-endian arrays of 3,133,452 control words catches discrepancies that accurate fitted phases alone might miss.

## Measurement accounting and proof

Each addition uses the identity maj(a,b,c) = (a XOR c)(b XOR c) XOR c. A complement on every target before and after the add changes its direction. Forward processing alternates two scratch carries. A measurement erases a live carry and contributes its sign times the outcome. On the inverse pass, recovering the old operand and computing the next carry reconstructs exactly the measured Boolean value. A conditional Z pays that sign. While the predecessor is live, conditional CZ and Z gates implement the displayed majority identity to remove the sign of a newly measured carry.

The inverse splits a long chain into groups. At a group boundary, the leading carry survives the recursive call. After its measurement only outcome one needs a replay of the preceding group. Each such conditional replay uses a single fresh unbiased trigger, so the exact expected Toffoli count is the unconditional count plus half the static count inside those blocks. This also applies to the equality flags in normalization. The verifier's finite-sample mean can differ slightly.

proof.cpp accepts a limited grammar. It checks unique outcome identifiers, their definition before use, no nested replay, no phase dependence escaping a replay, and no conditional fine rotations. For every x, it propagates one Boolean coefficient for each measurement's sign. HMR records the erased bit, conditional Z, CZ and NEG XOR the relevant values into that coefficient. For a replay it checks the active block restores all data wires at the boundary, and that all coefficients vanish. The skipped case is identity and the trigger coefficient is multiplied by zero. No interior outcome can affect a different block. Induction therefore proves restoration and zero measurement-dependent sign for all choices of outcomes on the legal inputs. A failure at any qubit, sign coefficient or boundary aborts the checker. The separate qhdl_alloutcome run is an equivalence screen for the two routing realizations. It does not replace this proof.

## Angle fitting and gate cost

For each x compute r = isqrt(floor(2^130/x)), target = floor((r+1)/2) modulo 2^64 and tolerance = floor(r/2^25). For each proposed code word, let e_x be its signed nominal error and A_x its binary active-angle row. Maximize the common absolute margin M subject to

    ±(e_x + A_x Δ) + M ≤ tolerance_x.

The HiGHS solution uses constraint generation. Each separation pass evaluates every input, and the final control coefficients are rounded to integer units of 2^−64 turns and evaluated again on every input. Only this integer recheck supplies the admitted margin. LP upper bounds are numerical for the fixed local unwrapping. The charge per arbitrary rotation in Toffoli equivalents is (0.56 log2(2^64 R/(πM)) + 5.3)/4 with R the paid arbitrary-rotation count. T gates contribute another quarter each.

## A. Direct leading parity phase

For m fractional address bits let d = 2 floor(√n/2^(10−m)) + 1 and c = 2^(9−m)d. For m = 7 this is the proposed c = 4d. On the affine plane k in {2,3,4,5}, every m-bit prefix occurs. The largest x in each cell is an explicit witness. The domain of the witnesses is an affine cube of dimension m+2 in the address and exponent bits.

Restricted to this cube, each affine parity rotation contributes to at most one nonconstant Walsh character. All Clifford and T contributions are multiples of one eighth of a turn. Consequently, if a character is absent, its unnormalized signed sum of the desired leading phases must lie within the sum of the allowed errors of an integer multiple of one eighth. barriers.py allows two extra fixed-point units per witness for rounding. This rules in at least 471 nonconstant paid characters at m = 7 and 730 at m = 8. The argument needs an independently accurate leading term and affine controls on the stated bits. It does not bound nonlinear control networks or joint error cancellation with the residual.

The executable m = 7 prototype uses the full leading parity expansion and an 18-update residual division. If q is the 26-decision root, r = (2q+1)2^(9−26), then the residual 1/r − 1/c has numerator 2^19 − 2(q mod 2^19) − 1 and denominator 4d(2q+1). The product is formed with controlled additions. The residual quotient uses a sign and 18 magnitude decisions, with four low guard bits in its numerator. split.cpp generates the controls and split.py constructs the reversible gate schedule, transforms the leading angles using integer Walsh sums, then fits the residual angles with the leading phase held fixed. This is a deliberately explicit test of the split. No short-product or width optimality is assumed.

## C. Streamed affine segments

stream.py partitions x into aligned dyadic blocks of length 2^max(0,floor(log2 x)−p). For a block, use an affine phase in the low bits. The slope is the rounded secant of target minus tolerance. A midpoint of the feasible intercept bounds equalizes upper and lower slack. Convexity of the lower envelope is checked at every discrete interior point. In the real-valued relaxation, the two lower endpoint constraints force a chord at all interior rows, so one upper row and the endpoints certify a bound by HiGHS. Every stored integer coefficient is rechecked. The equality selector uses four groups of high bits and measured cleanup. The segment flags and a temporary low-bit product fit in eight ancillas. The schedule accounts for rebuilding intermediate products when deleting the group flags. This trades all coefficient storage for many distinct rotations.

## D. Rotation restriction

For the positional approach, nearest dyadic rounding into a 30-bit word with three Clifford/T positions and at most 27 arbitrary positions maps multiple incompatible x to the same full word. This remains impossible under arbitrarily refitted weights on those controls. barriers.py gives explicit pairs through width 33. sub28.py tests a distinct variant by omitting the lowest six angle positions on the selected circuit and preserving the complete compute and undo schedule. Identical control rows with disjoint intervals already give infeasible two-row HiGHS subproblems. Neither argument excludes arbitrary non-positional encodings or a different radix-four arithmetic design.
