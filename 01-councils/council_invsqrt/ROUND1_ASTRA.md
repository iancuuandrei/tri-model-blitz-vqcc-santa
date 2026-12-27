# Round 1 · Astra · Reversible inverse square root

**Decision for the council.** I found an exact cancellation of the quadratic correction, a 34-wire arithmetic schedule, and a way to reconstruct a missing MAIN sign using the divisor and just two quotient bits. Three variants pass integer phase and inverse-data replay on every input. **I do not have a defensible sub-55,000 circuit.** At Q34 the best complete sensitivity estimate here is 60,211.02. The tempting 50,440.42 figure leaves out the prefix, correction and carry repairs. Do not start a build on that number.

The strongest reusable result is the **rounded MAIN prefix**. It works independently of how the numerator was generated. The most useful negative result is an arbitrary-angle lower bound of **24 paid rotations** on every fully correct outcome branch. Even perfect arithmetic then costs at least **158.549707** Toffoli equivalents for rotations. The proposed sub-150 rotation bill is ruled out.

## 1. What passed

Each line used all 3,133,452 legal integers. Widths below are for an explicit, expensive implementation with borrowed wires described in §5. They do not certify a fast ripple schedule at that width. The phase check uses a fixed integer value for each of the 36 angles. Direct T count is zero. No simulator shots, circuit file, placement of a fast circuit or leaderboard result are claimed.

| Grid | Q | Raw failures before angle fit | Failures after fit | Minimum margin in units of 2⁻⁶⁴ turn | Margin x | Worst error / tolerance | Worst x | Rotation charge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · 64 uniform pieces | 34 | 2 | 0 | 84,332,393 | 151 | 0.999057496284 | 151 | 255.291780 |
| B · 96 nonuniform pieces | 35 | 0 | 0 | 81,818,427 | 1,514,439 | 0.998414452557 | 454 | 255.511832 |
| C · 128 uniform pieces | 34 | 22 | 0 | 36,343,336 | 1,204,686 | 0.999530213350 | 202 | 261.412336 |

B already passes on the simple, uniformly scaled 36-bit angles, with margin **3,356,959** at x = 1,145,603. This gives a useful independent control if the optimizer changes. Exact per-angle integers and all parameters are in [A](scripts_astra/f13.json), [B](scripts_astra/f13mix.json) and [C](scripts_astra/narrow7.json). The [separate replay](scripts_astra/replay.json) rederived the signs serially, reproduced every extremum and recovered the original x on 9,400,356 architecture-input pairs. It also checked the reconstructed low residues and the prefix sign. This is a fixed-width data and phase test. A future gate generator must still establish the branch phases and scratch cleanup for its implementation.

## 2. Why the current arithmetic is costly

The local #44 method gives three salted passes, mean 62,513.671672956. The table uses its analytic ledger. A product means CCX, CCZ or CSWAP, weighted by execution probability. It is not a T gate. END includes its own round trip in the first column. The V30 column is the older stage estimate in that method. Its boundaries have not been remeasured on the 58,583.97 patch.

| Stage | Forward | Reverse | Total | V30 estimate | Payment that matters |
|---|---:|---:|---:|---:|---|
| NORM | 51 | 43.25 | 94.25 | 83.78125 | Moving live mantissa bits back accounts for 34 reverse switches. The other reverse products largely reconstruct measured predicates. |
| ROOT | 35 | 35 | 70 | 70 | The high input bits become the root decisions. Those decisions are the route back to x. |
| CENTRE | 9 | 9 | 18 | 18 | The residue supplants input bits. Its translation must be inverted. |
| DIV1 and low residue | 150 | 182.5 | 332.5 | 332.5 | Each step overwrites the next remainder. Growing trial words and low-bit replay dominate. |
| DIV2 and low residue | 122 | 132 | 254 | 241 | A shrinking remainder and departing signs occupy the old dividend. |
| MAIN | 188 | 240.5 | 428.5 | 397.375 | Prefix 39/44.75, full rows 112/152, tail 37/43.75. The full-row premium is 40. |
| Higher order | 59 | 77.25 | 136.25 | 120 | Five accumulations 46/51, lift 13/17.75, carry recovery 0/8.5. |
| END and scale | 151 | 17 | 168 | 126 | 110 routing, 23 high-digit work, 14 class work, 21 scale work. |
| Total | 765 | 736.5 | 1,501.5 | 1,388.65625 | The model gap is 112.84375 products. |

The three divisions consume **1,015**, or 67.6% of the total. Their reverse directions cost 555 against 460 forward. Dropping every bit of that 95-product premium still leaves 920. Removing all 112.84375 products of the modeled V30 gap, with #44 angle pricing, gives 58,451.315. At Q36, #44's 234.491390895 arbitrary charge and 0.5 direct charge leave **1,098.342** products for 48k. That requires saving **403.158**. The private aggregate does not identify a private inverse-square-root score.

On a fixed classical outcome string, an HMR on a function b contributes the sign (−1)^(m b). An AND of two still-available affine forms is cheap to erase because a conditioned CZ supplies precisely that sign. An in-place sum has destroyed one of those forms. Measuring its result also destroys information needed to restore x. At a cut where two legal x give the same surviving data for the same transcript, no remaining classical reversible gates can separate them. The 3,133,452 states require at least 22 bits, with log₂ of the cardinality about 21.58. There is no globally free input wire. The 1,060,852 unused basis words include the 11 quadrant, zero and 12,275 further high values. Zero support can fund local reassignment. It cannot provide a full clean bit for every x.

The genuinely unnecessary restorations are low residues that depend only on retained signs, carry values whose predecessors still exist, and selected phase masks. #44 already exploits this extensively. I explicitly reconstruct only 5 and 2–3 low bits at the first two cuts below. No unconditional credit is assigned for measuring an overwritten dividend.

## 3. Replace the quadratic by changing the continued root

Normalize n = x·4^k in [2²⁰,2²²), k = floor((21−floor(log₂ x))/2). Set h = 9−m, q = floor(√n / 2^(h+1)), d = 2q+1, a = d·2^h and Δ = n−a². For B, when q ≥ 192, replace d by 4 floor(q/2)+2. Thus B uses 64 fine bins on √n in [1024,1536) and 32 coarse bins on [1536,2048). Its breakpoint in n is 2,359,296. The smaller radius belongs at the low end, where relative sensitivity is higher.

Instead of continuing √n, continue **√(a²+3Δ)**. Put r = √(a²+3Δ)/a−1. Exactly,

    a/√n = (1 + (2r+r²)/3)^(−1/2)
          = 1 − r/3 + 0·r² + 2r³/27 − 7r⁴/162 + O(r⁵).

For a general multiplier c on Δ the quadratic coefficient is (3−c)/(2c²). Three is the unique nonzero cancellation in this family. Choosing K = 3·2²⁵ makes the linear displacement −2²⁵r. The price is a wider excursion during the root, a tripler and nonbinary phase weights. In exchange the old six-bit direct-division correction of order 12,000 becomes a correction between −96 and +94. The mixed grid brings the peak magnitude to 30. The integer check uses the exact inverse function at each midpoint, including orders above four.

| Parameter | A | B | C |
|---|---:|---:|---:|
| m, h, extra excursion e | 6, 3, 2 | 7, 2, 3 | 7, 2, 2 |
| Root fraction f, output fraction F | 5, 13 | 5, 13 | 5, 13 |
| Root word Z extrema | −198169…195822 | −197643…195822 | −98692…98088 |
| DIV2 start t, shift p, extra low bits f₂ | 10, 8, 3 | 9, 9, 3 | 8, 9, 2 |
| DIV2 word P extrema | −387188…393264 | −259446…262158 | −195067…196615 |
| Midpoint cut b, occupied addresses | 11, 383 | 12, 129 | 12, 97 |
| Correction extrema | −96…94 | −28…30 | −10…14 |
| Corrected U extrema | −774282…786432 | −518862…524288 | −390118…393220 |
| MAIN prefix shift s, low quotient length L | 14, 20 | 12, 19 | 12, 19 |

**Serial root.** Let l = h+e+F. Start with R = 3Δ·2^f, signed width 22−m+f+e+1, centre c₀ = a. For i from zero through l−1, set w = 2^(h+e−1−i), bᵢ = [R≥0], σ = 2bᵢ−1. Subtract σ times floor(2^f·w·(2cᵢ+σw)+1/2) and narrow by one signed bit. Update cᵢ₊₁ = cᵢ+σw. The leading decisions followed by the last nonnegative test form the unsigned code Z+2^l. All three checks saw zero root overflows. Dropping the extra guard is unsafe. An earlier six-bit F14, f5 run without it saw 224 wrapping events, with a large error at x = 65,367.

**Second division.** The signed initial integer is (~Z)·2^f₂ + 2^(f₂−1). The integer complement accounts for the half-ulp midpoint. Starting at t and ending at −p inclusive, subtract the signed trial at each row, keeping the previous sign on the departing top wire. For j = −f₂−t ≤ 0 the magnitude is d·2^(−j). For j > 0 use floor(d/2^j)+v. Let z denote the entering negativity and z₁ that at j = 1. Use z, then 1−z, then bit j−1 of d when z=z₁ and bit j−2 otherwise. The initial sign followed by the nonnegative decisions forms P, in two's complement. The main routine in the fitting script folds the exact prefix. The replay executes each row and checks its inverse.

**Correction and injection.** Let T = P >> b, e₀ = T mod 2, p₀ = T·2^b+2^(b−1), u = −p₀/2²⁴. Use

    V = K·((1+(2u+u²)/3)^(−1/2)−1) − 2p₀ + 2
    C(T) = e₀ + 2·round((V−e₀)/2)
    U = 2P+C(T).

The leading +2 is an arithmetic bias. The replay uses integer square roots and checks for rounding ties. With B₀ = 2^(b+1), the inverse is e₀ = U mod 2, T = e₀ + 2 floor((U−e₀B₀+128)/(2B₀)), then P = (U−C(T))/2. This follows from 0 ≤ C+128 ≤ 255 and B₀ ≥ 4096 on these grids. Off the care set use C = −128+e₀ wherever the table would leave [−128,127]. A one-bit carry suffices. Copy e₀, add (C+128−e₀)/2 into the b low P bits with one zero overflow bit, increment T by the overflow, clear overflow by the XOR of old and new T parity, append e₀ at the bottom, and remove 128. This is a reversible implementation, including for negative P.

**A counterexample to trusting a good angle fit.** F14, f4, f₂ = 2 on A appeared to pass with slack 24,645,543 and a shorter MAIN tail. Its second divider leaves three low residue bits but only two come from prescribed fractional initialization. Recovering the third needs the old dividend parity or a decoder. I withdrew that design. At F13 the retained residue width equals f₂. All low bits then follow from the known initialization and retained signs. This check is independent of phase precision.

## 4. A rounded prefix that needs only one recoverable sign

This is the part to transplant. Put D = d·2^s. Choose **any integer**, including an even integer,

    M = floor(K/D+1/2),     R₀ = K + U − M·D,     S = [R₀<0].

The physical MAIN starts with R₀. It runs from t = s−1 through −m inclusive, with f₃ = 1 extra fractional bit. Use the same signed rule as DIV2 except that after j = 2 always use bit j−1 of d. The L = s+m nonnegative decisions give Ylo. The complete word is Y = (M−S)·2^L + Ylo. No array of early signs is needed. The missing high word is a function of d and a single borrow.

For A, B and C respectively, max |R₀|/D is 0.823510291, 0.801529453 and 0.801531310 rounded up. Reducing s by one changes **5,734, 17,000 and 8,605** high-word predictions. The new field size has been tested at its edge. Choosing one sign too few really breaks this design.

Let g be the first two bits of Ylo as an integer from zero to three. An exact decoder on all three legal domains is

    S = [(2g−3+8M) D > 8K].

For intuition, use the centre (2g+1)/8 of the observed quarter and select the nearest signed representative around K/D−M. The observed |U|/D never exceeds 0.373545. Its sum with 1/8 is below 1/2. The replay checks the predicate against R₀ directly even after the fixed-width tails.

| Extra leading digits of Ylo used with d | A conflicting keys | B | C |
|---|---:|---:|---:|
| 0 | 24 | 48 | 48 |
| 1 | 4 | 10 | 7 |
| 2 | 0 | 0 | 0 |

HMR the sign S after it has served its arithmetic purpose. Use its physical qubit for every rotation mask, restoring the mask wire after each phase. Recreate S from d and g before reversing MAIN and repay its random sign by Z_IF. The decoder only has to be evaluated once for the restoration. It is also available algebraically inside the high-word mask formula. The cost of evaluating those Boolean functions matters.

This addresses all three #38 failure mechanisms. In #38 a nominal signed 19-bit first quotient overflowed on 4,050 legal rows, including −263,144 at x = 1,081,599. The two retired signs had 7 and 10 conflicting keys, including x = 70 and 1,089. Finite-width MAIN changed 336 results by up to 15. Here the Z and P widths are separately checked, the prefix sign has an explicit decoder, and all tail updates wrap at their physical widths before fitting. The six-bit cut-3 and cut-2 DD maps also collided 75 and 430 times. The parity construction above has a symbolic inverse.

## 5. Width accounting and what the price means

All four scale bits remain present. Zero-valued normalized low bits are never counted as clean just because some classes make them zero. The same 22 input wires are consumed successively by the root and its residue. On B, merge the upper 64 fine bins in pairs. Widen Δ by a signed bit. Where the upper flag is set, add (d_old²−d_new²)·16 and clear the old low q bit by the complemented new residue sign controlled on that flag. The encoded upper low address bit is then zero. The even divisor can be presented with affine changes to its two low bits.

| Cut, in physical wires | A | B | C |
|---|---:|---:|---:|
| NORM peak | 34 | 34 | 34 |
| ROOT and CENTRE peak at the chosen cap | 34 | 35 | 34 |
| After CENTRE including four k bits and merged grid | 26 | 27 | 26 |
| Tripled root including k, m and entire fixed field | 4+6+24=34 | 4+7+24=35 | 4+7+23=34 |
| After five low measurements | 29 | 30 | 29 |
| DIV2 including extensions and all fractional bits | 4+6+23=33 | 4+7+23=34 | 4+7+21=32 |
| P, then low add with carry and stored parity | 30→32 | 31→33 | 30→32 |
| MAIN including f₃ | 4+6+24=34 | 4+7+23=34 | 4+7+23=34 |
| END after releasing S, before using that qubit for phase | 33 | 33 | 33 |
| **Peak of the borrowed-wire schedule** | **34** | **35** | **34** |

A and C have **zero** guaranteed clean wires at the largest cut before releasing S. Reserving two conventional clean carries on top of that data makes the obvious fast schedule Q36. B reaches Q37 with the same rule. The 34-wire counts in the first table belong to a slow construction. Assigning them the seven-scratch carry price from a wide divider would repeat the earlier forecasting error.

### Explicit reversible fallback and local hardware

The [cell checks](scripts_astra/cells.json) use the local #44 prefix operations alone, without emitting a circuit. Omit #44's coarse phase because these designs price every angle. For C, the Q34 CENTRE reverse costs 9.5 instead of 9. This half-product is in the ledger.

**Signed tripler.** A two-wire trit t = a+2b carries into a column with bit x. Start after bit zero with output x₀ and t = x₀. For an interior column form y = x XOR a, then b' = b XOR xy, x' = x XOR b'y. The new trit is b'+2x'. Thus y+2t' = t+3x using two products. For the sign column use y = x XOR a and the two extension bits b XOR xa and x. Their weighted signed output is t−3x. The price for w signed bits is **2w−3 per direction**, no scratch beyond the two extension wires. All 32,768 and 65,536 signed words were tested for w = 15 and 16.

**Residues.** The five measured root residue bits equal the negative signed trial sum modulo 32. The known fraction of the incoming data is zero. On inverse entry replay only those five bits from d and the decisions packed into Z, repay the five HMR signs, reattach the terminal sign and reverse the rows. DIV2 similarly starts with 2^(f₂−1) modulo 2^f₂. Include the exact fractional rows t = −1 through −f₂ as well as the tapered rows in its replay. The executed replay compares these reconstructions with the actual discarded bits. No reset of input-dependent data is used.

**Width witness.** [The ledger](scripts_astra/ledger.py) also prices an intentionally literal reversible realization. Implement additions by descending controlled increments. A k-controlled X costs zero through one control, one product for two, then 4(k−2) using k−2 dirty lines when available. Otherwise split its controls into two groups via one dirty line, computing and toggling twice to cancel the old borrowed value. All gates have a spare dirty line because arithmetic excludes the scale register, and the terminal address uses at most 13 controls. Each borrowed line returns unchanged before its next use.

For the root trial after the first e+1 decisions, the high integer is d−2^e plus the first e+1 bits interpreted as an integer. Multiplying by the place value of d produces the upper part of the trial. The remaining earlier decisions occupy distinct lower columns and the last three bits encode 3+2bᵢ as (bᵢ,1−bᵢ,1). Keep the first discarded bit as an additive rounding unit. The ledger realizes the high part by equality-controlled increments and the lower part by single-control increments. It uses direct controlled adds for the correction and prefix. At END, XOR the selected low bit or high predicate into the released S wire, rotate, and undo the XOR. High predicates use k, the divisor code and g. This implements the exact binary masks, without cyclic wrap shortcuts.

| Complete textbook expansion | A | B | C |
|---|---:|---:|---:|
| Expected products under that macro count | 21,314,538.25 | 83,975,748.25 | 52,854,590.75 |
| Q times equivalent charge | 724,702,980.42 | 2,939,160,131.66 | 1,797,064,973.52 |

Those are construction bounds from counting macros, with no serialization. They show exactly why the width alone has very little predictive value. The numbers are dominated by repeated multi-controlled equality tests. They are unsuitable for a competitive implementation. Local checks exercise the signed tripler, the trial head decomposition, the restored signs and the arithmetic inverse. There is no gate-by-gate verification of the full expansion.

### What would have to be true for a fast implementation

The following is a sensitivity calculation, separated from the constructive count. A cell is charged as one product in each direction per active nonlinear carry, even at cuts with no clean bank. The model omits the cost of making the active trial addend available. In particular it gives B the odd-divisor row price despite some even rows. These assumptions deliberately favor the proposed architecture.

| Both directions in expected products | A | B | C |
|---|---:|---:|---:|
| Local NORM, ROOT and CENTRE | 164.25 | 182.25 | 182.75 |
| Grid merge allowance | 0 | 18 | 0 |
| Signed tripler | 58 | 58 | 54 |
| Root continuation cells | 374 | 376 | 358 |
| DIV2 cells | 246 | 274 | 246 |
| MAIN suffix cells | 260 | 274 | 274 |
| Endpoint allowance from older V30 estimate | 126 | 126 | 126 |
| **Incomplete subtotal** | **1,228.25** | **1,308.25** | **1,240.75** |
| Score before missing work | 50,440.42 | 54,731.66 | 51,073.52 |
| Products left for *all* omitted work at 55k | 134.105 | 7.667 | 115.485 |
| At 52k | 45.870 | −78.048 | 27.249 |
| At 48k | −71.777 | −192.333 | −90.398 |

For the exact model arithmetic, an active root target of width B−i−1 has a potential low zero span max(0,t), where t = f+min(2r,h+1+r) and r = h+e−1−i. Charge B−i−2−max(0,t)−[t≥0]. This deliberately idealizes the first carry. B here is the initial root width. A's row vector is 8,9,10,11,12,13,14,15,14,13,12,11,10,9,8,7,6,5. DIV2 charges (t_start+1+f₂)(m+1) plus the tapered sum of m+2−j. MAIN uses (s+1)(m+1) plus that sum through j = m−1. These are models, with no claim of general lower bounds.

For a separate stress test use END 168, prefix 83.75, and add 32.5+10.5+40 = 83 for inverse and residue overhead, following #44 and the first #38 divider. Allow a single fused low-to-high correction pass in each direction at 2(P_width−1) plus lookup allowances of 96, 48, 24 respectively. The lookup allowances are my assumptions. There is no synthesized lookup at those prices. The fast model can still underestimate the cost by a large amount, especially at zero clean bank.

| Stress-test projection | A | B | C |
|---|---:|---:|---:|
| Products | 1,571 | 1,603 | 1,509.5 |
| Including arbitrary rotations | 1,826.291780 | 1,858.511832 | 1,770.912336 |
| **Score at the requested narrow width** | **62,093.92** | **65,047.91** | **60,211.02** |

For C the 52k cap is 1,267.999428 products and the 48k cap is 1,150.352369. A fast version would have to erase 241.501 or 359.148 products from even this optimistic stress test. Removing all 246 modeled DIV2 products at zero replacement cost would give 51,847.02. That leaves only 4.499 products for its replacement at 52k and still requires another 113.148 saved at 48k. Removing DIV2 alone also loses the required factor of d in the linear term. This is a scale check, not a proposed omission. I would stop development of these full pipelines here unless the next round supplies a genuinely different row or state representation.

## 6. Radix four and carry-save subtraction on the actual inputs

I generalized the older binary pair witness from the local bijection experiment and checked the reachable states of these new numerators. Let n = m+3, a be the low n+1 active bits, and s the departing negativity. Consecutive rows implement

    mid = (a + (2s−1)·2d) mod 2^(n+1)
    t = bit_n(mid)
    b = 2^n·t + ((mid + (2t−1)·d) mod 2^n).

Their inverse subtracts the two terms in reverse order. For A, at MAIN positions 8 and 7, there are 98,304 distinct local states. An entire **15-dimensional affine cube** is present forward and another in reverse. The XOR of forward outputs is 256 and the XOR of reverse outputs is 512. For C the pair at positions 7 and 6 contains **17-dimensional** cubes with XORs 512 and 1,024. The original C reverse cube missed one point. XORing its input offset with one fills the cube and keeps the witness. The same argument at positions 8 and 7 for C would be invalid because 4,773 and 4,674 points were missing.

To reproduce the cubes, range u over even integers below 2^(2m+4). Set s = bit_n(u), v = u >> (n+1), d = 2^(m+1)+2v+1. Forward use a = low_n(u)+s·2^n. Reverse choose b with bit n equal to bit n−1 of u and its lower n bits equal to (low_(n−1)(u)−2^(n−2)) mod 2^n. For the C reverse cube XOR b with 1. Subtracting that fixed power on this restricted input is affine because there is only one possible borrow into a zero bit. The script tests membership of every point in the measured care set.

A nonzero XOR over a full affine cube of dimension d₀ witnesses degree at least d₀. A network of r products and unrestricted affine gates has degree at most r+1. One proof substitutes the product nodes backwards in the Boolean polynomial, using idempotence before each substitution. Each substitution raises a monomial's degree by at most one. For a fixed transcript the measurements can drop columns and the feedback is fixed. Thus a standalone update of this binary pair needs **at least 14 products each way on A and 16 each way on C**, exactly the two ordinary full-row forward counts. This argument assumes no earlier nonlinear side information. It leaves open a changed coordinate system, a persistent redundant digit or a joint forward and inverse transformation.

A signed carry-save check used S = a XOR 2d and C = 2·((a XOR (s−1)) AND 2d) modulo 2^(n+1). The ordinary intermediate is S+(2s−1)C. This identity was exact on every input. Its m variable products can be erased by HMR and CZ after restoring a by XOR. However, **at every tested prefix width from 1 to 7, two keys consisting of s and the leading bits of S and C still gave both next signs**, on both uniform grids at position 8. This precludes those specific local selection rules. Retaining m independent product lines at that full-field cut also needs more than the single free wire. A genuine redundant SRT selector can choose overlapping valid digits and is outside this test. [Pair witnesses](scripts_astra/pair.json)

## 7. A rotation lower bound that allows arbitrary real weights

The verifier prices a mean of R arbitrary rotations and T_b direct T gates at

    ε = π · min_margin / (2^64 R)
    C_rot = (T_b + R·(0.56 log₂(1/ε)+5.3))/4.

Z_POW is specified in half turns. Multiples of 1/2 half-turn are Clifford, odd multiples of 1/4 half-turn cost 0.25 equivalent, and 1/8 half-turn is already arbitrary. The simulator increments the level counter on the classical predicate before looking at the target. HMR supplies an independent random classical bit and an input-dependent sign. R dephases an occupied wire. Neither operation exposes x to the classical controller. Conditioned swaps and linear gates can act on feedback, not on a free classical exponent. Host topic 752010 requires an exact generator. The reset discussion contains a participant's observed failure, not a new host permission. The chemistry ANGLE_k ruling is task-specific.

Here is a short bound independent of any binary encoding assumption. Require correctness for all x on a fixed outcome transcript, as appropriate for a correct phase oracle. It is not a claim about exploiting a particular finite simulation seed. Quotient out the eighth-turn group by multiplying all phases by eight modulo one. On that circle all paid phases must come from subset sums of R weights, up to a common translation. Negating weights and complementing their controls lets us take every weight in [0,1/2]. Adaptive angles on other transcripts do not affect this argument.

1. Assume R ≤ 23 and pad to 23 by zero weights. For x from 1,036,000 to 3,133,452 inclusive the **2,097,453** allowed intervals lie in one arc of length δ ≤ 0.003340400. They are disjoint. At the hardest adjacent pair the difference divided by the sum of tolerances exceeds 1.33855. The 64-bit rounding allowance is negligible and explicitly padded in the script. More than one quarter of all masks must therefore hit that arc.
2. Call a weight large when it exceeds δ. Any two large weights must differ by at most δ. Otherwise, holding the other 21 bits fixed, the four sums form four points all separated by more than δ, allowing only one hit. For the sum of the two weights near one, use 1−a−b ≥ |a−b| since both are at most 1/2.
3. Every target from x = 65 to the endpoint has to be represented on this same circle. The largest possible circular gap between their selected points, including the wrap, is bounded by G = 0.012241559. For any cover by j arcs of total length W, we therefore need W+jG ≥ 1.
4. If there are at most eight large weights, subtract the smallest large weight from each large weight. All remaining distances are in [0,δ]. The sums lie in at most nine arcs of length 23δ. With no large weights one arc suffices. But 9(23δ+G) < 0.802.
5. Otherwise choose nine large weights. Some setting of the other fourteen has more than 126 hits, since 126·2¹⁴ = 2,064,384. By the antichain bound on subsets of nine elements, two hits are strictly nested. For completeness, a random maximal chain contains a subset of size j with probability 1/binomial(9,j). An antichain intersects it at most once, so an antichain has at most binomial(9,4) = 126 elements.
6. Their difference is a sum of k large weights within δ of an integer p, for 1 ≤ k ≤ 9. Every large weight differs from p/k by at most δ+δ/k, since all large weights are within δ of their mean on that subset. Small weights are within δ of zero. For all masks the sum of the signed residuals ranges over an interval of length at most the sum of their absolute values. All sums lie in at most k arcs of length 23δ(1+1/k). But 23δ(k+1)+kG ≤ 0.878466. Contradiction.

Thus **R ≥ 24** on every branch implementing the complete oracle. The verifier's minimum slack cannot exceed the last tolerance 621,138,291. Monotonicity then gives **C_rot ≥ 158.5497070712** before any direct T, even for signed, irrational or interval-dependent masks. A target of 22 rotations or under 150 equivalents is closed. This proof leaves 24–28 open. A stronger assertion that every possible set of angles needs 31 would require a justification for its assumed fine-patch width. A positional LP or a cover with dyadic patches alone does not establish that assertion.

For the three constructions the nominal angle in 2⁻⁶⁴ turn units is round(2^(30+j)/3), j = 0…35, multiplying bit j of Y·2^k. Fit small integer changes to those masks with an LP and recheck all rows after rounding. In a future emitter use the exact half-turn fraction angle/2^63 modulo two. Dividing by three is why the top weights also incur synthesis charge. The floating solver is only a way to find the angles. The separate integer replay establishes the reported margins, without a claim of global LP optimality.

## 8. Cross-examination requests

* **Fable** — Transplant the nearest-integer head into the cheapest available arithmetic. Demand the actual maxima of |U|/(d·2^s), sign conflicts after each digit, a decoder price and a paid phase router. The useful condition is a sub-3/8 radius after accounting for the rounding and bias. The critical question is whether the high-word function and the first few divisor additions can share products.
* **Neon** — Attack the full-domain arbitrary-angle argument at the fixed-transcript assumption, the gap bound and the nested-mask step. If 24–28 rotations survive, give the Boolean masks, the complete angle vector and a price for producing the masks. Independently try a nonbinary digit state that carries one extra nonlinear bit across consecutive rows. The pair witness assumes the absence of that bit.
* **For both** — A sign-dependent carry-save rule should exhibit the selected digit, a bounded next remainder, its reversible encoding and a way to restore every HMR sign on all branches. A sub-52k proposal at the C angle price needs strictly below 1,267.999429 expected products at Q34. A sub-48k proposal needs below 1,150.352370. No credit for the 126 endpoint or the favorable carry price without also supplying the wires.

## 9. Reproduction and scope

Run in [scripts_astra](scripts_astra/) under native Windows Python with NumPy, SciPy and psutil. Keep BLAS, OpenMP and HiGHS at one thread. The numerical generation uses batches of 32,768 and three compact full-domain arrays. Peak observed working set of the retained fits was under 163 MB, and the independent replay stayed under 55 MB. All computation was CPU-only. No WSL, binary circuit builds, uploads or modifications to earlier experiments. I did not consult the other Round 1 manuscripts.

    python -B series.py
    python -B replay.py
    python -B pair.py
    python -B cells.py
    python -B ledger.py

[series.py](scripts_astra/series.py) selects parameters, [root3.py](scripts_astra/root3.py) models the integers and [fit.py](scripts_astra/fit.py) finds angles. [replay.py](scripts_astra/replay.py) is independent of those modules and reads the saved parameters and angle integers. [pair.py](scripts_astra/pair.py) checks local reachability. [cells.py](scripts_astra/cells.py) alone uses the local #44 prefix modules, read-only. [ledger.json](scripts_astra/ledger.json) separates the textbook expansion, the incomplete tally and the sensitivity case. Other small diagnostics are search screens. Only f13, f13mix and narrow7 are retained candidates. The working-set field varies per process.

The decisive references are the [official verifier](D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py), [Kickmix simulator](D:/tri-model-blitz/04-google-quantum-vqcc/third_party/Qualtran/kickmix/src/kickmix/sim/sim.h), [#44](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_wave11_62837_sub58k/METHOD.md), [#38](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_wave10_m6_dd_q35/METHOD.md), [prior paradigm dossier](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_paradigm_sub50k/DOSSIER_INVSQRT_SUB50K.md), [earlier pair and packing methods](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_batshit_bijection/METHOD.md), and [forum record](D:/tri-model-blitz/00-alphaevolve-arena/public_forensics/forum_rulings_CLEAN.md). The verifier SHA-256 observed here was ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a.

The conclusions concern these specific designs and the stated oracle. Neither the expensive fallback nor the negative sensitivity test rules out an unrelated sub-48k construction.
