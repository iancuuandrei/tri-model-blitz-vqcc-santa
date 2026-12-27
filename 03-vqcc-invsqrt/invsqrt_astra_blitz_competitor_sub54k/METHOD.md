# Centered odd-division experiment

The engineering goal was a complete circuit below 58,597.44 with an independently reproducible source path. The Q36 design fails that cost test. The derivative reduction in DIV1 works, but the cost of the new higher-order stage dominates it.

## Arithmetic and reversible state

Let k be the least nonnegative integer for which n = x·4^k ≥ 2²⁰. All legal x then have 2²⁰ ≤ n < 2²². The same definition covers 1, 2 and 3. Use q = floor(√n/8), d = 2q+1, Δ = n − 16d². The digit pass keeps the low seven q bits and the signed 15-bit residual. The normalization, root and centering generators are adapted local Apache components. For the m=7 divisor the combined charge is 185.5, above the 173 observed on the previous m=6 design.

[front.py](src/front.py) divides Δ by d and divides the complemented first quotient by d again. Both passes run 18 steps. The first step subtracts or adds d shifted left by 5 in DIV1 and by 8 in DIV2. The sign of the running remainder determines the direction of each step. Five low fractional positions enter DIV1, one enters DIV2. For the first omitted bit the low carry is the row sign. Later carries select between the two adjacent omitted divisor digits. Prepending a virtual position turns that selection into the first carry, using MAJ(a,b,a XOR s) = a XOR s(a XOR b). The virtual position is restored with CNOT. The last two DIV1 remainder bits are measured, and the inverse reevaluates only that suffix to pay the phases. At four guard bits only one bit needs recovery. Its 257-Toffoli round trip was tested separately. The five-guard build costs 278.5 and is the one integrated into both verified circuits.

With t = Δ/(16d²), the 19-bit P approximates −2²⁵t. The target numerator is 2²⁷(1+t)^−½. Its linear term is 2P. The quadratic coefficient on P² is 3/2²⁶, and the higher terms are material at the required tolerance. The desired intermediate word is 2²⁷+U, with U a signed 20-bit number.

## Higher-order implementation

[model.py](src/model.py) evaluates the arithmetic. [field_sweep.cpp](src/field_sweep.cpp) finds empirical admissible correction intervals by applying the actual tapered output division on the legal inputs. It screens an unshifted and a 0.35-shifted output. The screening offset and floating-point interval search are design heuristics. Neither serves as a free parameter in the final phase fit.

[search_offset.py](src/search_offset.py) constrains integer weights on affine parities of the leading five quotient bits. The quadratic expansion uses XORs of signed digits at weights down to half a numerator unit. The selected coefficients are regenerated without a public table. [accumulate.py](src/accumulate.py) packs the terms into 18 rows of simultaneous linearly independent operand signals. Gaussian elimination synthesizes each transient basis in the quotient wires. The two low output digits of the integer sum have algebraic degree at most two and are cleaned by interpolation. The original low bit of T = floor(P/128) is written into the low bit of U.

The 8-bit low update produces only the carry parity as an extra output. The integer carry lies between 0 and 12. On the union of reachable before and after points, six high sign-folded T bits, the upper low-word bit and the carry parity suffice to identify the other three carry bits. [lift.py](src/lift.py) enumerates these cases, and [net.py](src/net.py) synthesizes the partial predicates. The emitter applies the low three carry bits and the weight-eight bit separately, then restores the parity slot. No carry wire survives into the main division. This still costs 375 for the low calculation and 301.5 for the lift, compared with 120 for the complete V30 correction at the chosen cuts.

## Main division and phase

Three scale bits hold min(k,7) while the main quotient is made. Only the 255 cases with k≥7 require the extra scale code. XOR masks 0,1,3,2 on the two lowest bits of U distinguish k=7,8,9,10. The mask is inserted after the nonlinear transform to avoid an observed maximum-word overflow from direct coding in P. Both decoder predicates are synthesized from the arithmetic, with explicit phase repayment.

[division.py](src/division.py) folds the first two constant subtractions and synthesizes three leading signs using the divisor and the high field bit. Fourteen full rows then slide down a 24-bit field. The seven tapered rows implement the low carry rules of the public record family. At Q36 one early sign is erased after routing and becomes a third scratch wire in most of the reverse pass. Q35 needs to release this digit earlier and reconstruct it twice. The narrow build also uses dirty operand fills and releases an additional divisor digit. Its extra operations outweigh its one-wire advantage.

[router.py](src/router.py) rotates six four-bit groups by k modulo four. Output lane λ sees a whole-group shift floor(k/4)+[k mod 4 > λ]. The highest group is (Y₂₄,1,0,0). Lower and upper lane signals are formed and measured on scratch wires. The implementation uses X-basis measurement and conditional phase correction throughout. Its lane cost is 179. Endpoint recoding, reconstruction, scale readout and returning all lines add 144. The earlier scale encoding costs another 27.

For the emitted word W = Y·2^k, the fine rotations act on the complements of bits 0 through 32. The 1/8-turn constant restoring this convention is combined with the weight-1/8 output by complementing that signal and using a fixed quarter turn. The remaining two high bits require Clifford phases. This leaves 33 arbitrary rotations and one direct T gate.

[opt.py](src/opt.py) uses a restricted minimax LP with separation on every input. Its variables are only the adjustable angles and the margin. The target and tolerance use integer square roots and dyadic arithmetic. The LP uses a floating-point solver. The independently recomputed integer margin, as well as vqk and the official verifier, checks the rounded result. Dropping the lowest rotation in the baseline calibration before the high-scale code gives a margin of −57,713,194 units. The emitted 33-rotation solution has a margin of 48,661,761 after scale coding. For that solution x=869 also maximizes the relative error, reaching 0.9986953384 of tolerance.

## Fixed-window lower bound

[witness.py](src/witness.py) evaluates the real adder boundaries at 8,192 deterministic inputs. The span includes the constant and all available qubit columns. X and CX stay within the affine span. A Toffoli introduces at most one new column. A controlled swap introduces the same product on both outputs. A measurement can drop a column, and a phase cannot add a data column. For a fixed classical outcome string, every window therefore needs at least the rank increase between its entry span and its entry-plus-exit span. A subset of inputs suffices for a lower bound. The generated measurement identities ensure that the required endpoint data of these blocks is independent of every random outcome.

Every one of the fourteen full BM forward rows has rank increase eight. Within those entry and exit values, replacing an eight-product row by a seven-product row is impossible. The measured windows spend 1,596.5 products, with a combined floor of 1,208. Keeping the rest of the generated program fixed leaves a floor of 1,956 expected products or about 78,960.69 with the same phase charges. This is a restriction on local substitutions preserving those cuts. It leaves open a changed representation, different division arithmetic or cross-window synthesis.

[Rank records](work/witness.json) · [V30 comparison](FORENSICS.md) · [Source reproduction](SOURCE.md)

