# Implementation and cost

## What the generator computes

The input register consists of 22 little-endian qubits. The released circuit uses the exact normalized value n = x·4^k with 2²⁰ ≤ n < 2²². For every x, including 1, 2 and 3, it sets q = floor(√n/8), d = 2q+1 and Δ = n − (4d)². The seven low bits of q live above the signed 15-bit remainder. Normalization uses a thermometer prefix, an odd leading-bit extraction and a pruned butterfly. The root and centring stages use non-restoring arithmetic.

DIV1 continues the square root on absolute bit positions. The sign of Δ is the first digit. After each of the 17 decisions the active remainder shortens at the high end. Up to five low fractional positions enter only when required. For rows 7 through 16 the carry into the retained window selects one of the first two omitted operand bits by comparing the current sign to the sixth sign. The resulting 18 signs form a signed register D with its first sign complemented. DIV1 measures the two leftover low positions. The inverse reconstructs just the residual modulo four from the saved signs, pays the measurement phases and reverses the rows.

DIV2 divides D by d. Nine exact rows are followed by tapered rows. A single additional low position enters at step 12. The resulting signed quotient P has 19 bits. In terms of the normalized distance u = (√n−4d)/(4d), P approximates −2²⁶u. The low residual is measured and rebuilt by affine terms and seven products on the inverse pass.

### Scale encoding

While H1 and BM execute, the three stored flag wires contain min(k,7). For k below 7 the low two bits of P stay unchanged. For k=7,8,9,10 they are XORed with 0,1,3,2 respectively. Only the 255 inputs at x ≤ 255 ever need an additional decoder. The two syndrome bits at the entrance are the indicators of k in {8,10} and k in {8,9}. Their second bit and XOR give the two-bit code. The resulting perturbation is included in the all-input angle fit.

The emitter solves restricted GF(2) systems on the 255 input rows at two different cuts. At the P cut the variables are the stored quotient and seven divisor bits. At END they are 25 quotient digits, three low divisor bits and two residual bits. A gate for the saturated class restricts each decoder to its care set. Once the k ≥ 8 flag is known, the remaining two indicators need only the 63 inputs with x ≤ 63. Quadratic forms are factored into products of affine XORs. The inverse reconstructs the original flags before undoing the odd division. No classical outcome discloses a digit of x.

### H1

With the encoded P, let T = floor(2P/256). The first signed digit z₁ is the sign. Digits z₂ through z₁₂ are the complements of the next eleven bits, in decreasing significance. H1 implements

    B  = Σ from j=1 through 4 of (1−2z_j) 2^(19−j)
    C  = 2048 − Σ over i<j, i+j≤13 of (z_i XOR z_j) 2^(13−i−j)
         + round(B³ / 2⁵⁴) − 5
    C' = C with bit zero replaced by the low bit of T
    U  = 2P + C'.

The formula approximates the second- and third-order terms in 2²⁷/(1+u). The constant 2048 vanishes in the low ten accumulator bits. Six words hold the pair terms in contiguous decreasing-significance order. Their source is an in-place XOR frame. The first five words also absorb the constant −5. The cube on the top four signed digits has unsigned magnitudes 0, 0, 0, 1, 1, 3, 4 and 7. On Q36 the compiler generates its product controls only while they are being read. On Q35 it first writes the cube into the initial low word and borrows six divisor bits, cancelling their contribution by a shorter subtraction.

Define c = floor(U/256) − T. The low computation produces c mod 4. The upper lift recovers the remaining part of c+4 from that residue and the top three sign-folded bits. A five-product Boolean program covers the required rows. The parity slot permits a borrowed wire because the old T low bit equals the new U bit zero. Subtracting the four-unit lift bias leaves the required high word. The reverse pass recovers c mod 2 by XOR. Bit one is a partial function of the top five folded bits, the low word's high bit and the carry parity. The grouped quadratic terms in [grouped.json](analysis/grouped.json) synthesize this function. The [lift](analysis/lift.json) works both before and after the high addition. These are Boolean formulae over the quotient alphabet, with no imported values from any submitted circuit.

### BM and END

BM divides 2²⁷+U by d in 19 exact and seven tapered stages. The unrounded target is (2²⁷+U)·2⁷/d. The first two decisions are fixed subtractions. The remaining high control bits are recovered from the divisor and a short residue signature. The low 24 positions consist of 22 quotient digits and two residual bits. In the 36-wire variant an early sign remains through the rotations, then becomes the third scratch wire for the reverse pass. That sign is reconstructed only when needed. The last three nonlinear tail carry selectors enter as an additional virtual low position of each adder. For example, MAJ(a,b,a XOR z) equals a XOR z(a XOR b), and two CNOTs restore the virtual low sum b XOR z.

At END, three leading digits are recomputed while high divisor wires are retired. The emitted 26-slot word has a constant high one. Five controlled reflections route it by k. The Q36 implementation saves products on a spare wire when their entire window fits between two visits requiring an auxiliary. Their erasures use HMR and conditional CZ. Each wrapped token is also measured and repaid by its phase polynomial. A cubic term requires a conditional product. The shortened Q35 walk rotates only 25 variable digits and generates its missing leading slot explicitly. Its coded high controls advance by XORing the change of consecutive signs, which is much cheaper than independently constructing both signs in that representation.

[The angle proof](ANGLE_PROOF.md) gives the exact complementary phase convention and integer bound.

## How to read the cost

The following numbers are expected Toffolis per shot at the source stages, before commuting-gate cancellation. They omit the synthesis and direct T charges. The commuting-gate simplifier removes no charged operations in either final build. Official simulation determines the measured score.

| Stage including its inverse | Q36 | Q35 |
|---|---:|---:|
| NORM + ROOT + CENTRE | 185.5 | 185.5 |
| DIV1 including low reconstruction | 342.5 | 356 |
| DIV2 including low reconstruction | 257.5 | 264.5 |
| Scale encoding and recovery at the P cut | 27 | 27 |
| H1 including high lift and carry recovery | 248 | 363 |
| BM high decisions | 156 | 270 |
| BM full sliding rows | 270.5 | 420 |
| BM tapered rows | 81 | 133 |
| END including scale readout, rotations and unroute | 229.5 | 685 |
| Total | 1797.5 | 2704 |

With the measured synthesis cost and one direct T, the 36-qubit cost must fall below approximately 1,513.35 dynamic Toffolis to pass 62,965.17, or below 1,392.03 to pass 58,597.44. The current circuit needs roughly 284 and 405 fewer, respectively. The arithmetic and recovery paths dominate the remaining difference. The angle optimum is conditional on the fixed signals.

## Seven-Toffoli rows and the width test

[audit.py](audit.py) builds the odd six-variable-bit row with d = 129+2v. For each of its 65,536 assignments of the nine target bits, sign and six divisor bits, the forward row has seven products and its full-bank inverse has seven. The exact product count is achieved by using the toggled low input as the first carry and accumulating the top carry directly into the high target.

The emitted benchmark arithmetic uses seven variable divisor bits. It has seven-product windows in DIV1, DIV2 and BM, including both seven-product tapered BM rows. Its full divisor rows require eight. The [rank witnesses](analysis/audit.json) measure all 56 forward adder windows of DIV1, DIV2 and the sliding and tapered parts of BM. For the zero-outcome transcript, affine gates preserve or shrink the span of the input columns, including a constant. Each CCX or CSWAP can add at most one independent column. A CSWAP XORs the same product into two targets. HMR discards a column and the phase gates contribute no data columns. The span increase from the observed output columns is therefore a lower bound for implementing that window on those entry wires. A subset of inputs suffices to witness independence. All ten full DIV2 and fourteen full sliding BM windows have rank increase eight, even with every live wire available as an input. An unconditional replacement by seven products would require changing the surrounding data representation or the arithmetic.

The audit also walks the **actual reverse instruction ranges** of those 56 adders. In each direction it allows all entry wires and a constant in the input span. With these entry and exit values required at each cut for every transcript, the rank argument applies to each fixed choice of classical outcomes. The sampled inputs suffice for a lower bound. The first 256 values and 8,192 seeded draws witness 404 independent additions to the forward spans and 399 to the reverse spans, summed separately over the windows. The code spends 404 and 477.5 expected products respectively. Even perfect independent replacements could save at most **78.5** under this restriction. Keeping the rest of the circuit and the rotation charges fixed leaves at least 1,719 expected products, or a score of **70,368.55** rounded to cents. This restriction permits neither new cross-row state nor a changed quotient representation. It gives no general lower bound on inverse-square-root circuits.

The same audit greedily recolours the scratch intervals split at unconditional HMRs, with all 22 named input wires reserved. The maximum simultaneous interval counts are 36 and 35. This is a property of the two emitted schedules.

## Outcome coverage

The qhdl comparison is between a raw generated parent and its simplified child. Their differences are unconditional operations. The tool has zero changed conditional targets and no skipped or uncovered targets. Its zero and two random runs are a local equivalence screen.

[branches.py](branches.py) separately verifies the full domain. It checks unique measurement variables and a restricted gate grammar. Each conditional data interval is evaluated under both outcomes of its controlling bit. All such intervals must rejoin in the same quantum data state. The coefficient of each local HMR in the sign phase must vanish before the interval ends. Outside these intervals, the checker accumulates the measured wire's Boolean column and the repayment Z, CZ or NEG columns for every outcome. Every coefficient must vanish at its last use. The single unconditional CZ is part of the fixed phase. This gives an all-outcome argument for this grammar without enumerating exponentially many transcripts. The independent all-x verifier and the official salted verifier supply separate numerical checks.

