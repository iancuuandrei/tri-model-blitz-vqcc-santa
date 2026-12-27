# Midpoint reflection and reversible prefix compression

## Cost and state of the earlier build

The local archive reflection-research.zip had SHA-256 a25f64fc744d10484fec70c40f9585097855e9fd166b8030a80cd2d7a0ca66b5. All 43 archive members passed ZIP integrity checks and the component hashes were checked against its manifest. The original build.py and rev.py are included unchanged. The regenerated baseline uses h = 25, g = 4, f = 7 and an odd divisor. Its 21,092 operations include 1,298 HMR outcomes and 74 conditional replay blocks.

| Earlier stage | Forward | Expected undo | Sum |
|---|---:|---:|---:|
| Normalize | 77 | 65.5 | 142.5 |
| Reflect, correct, center | 22 | 26.5 | 48.5 |
| Square root | 216 | 248 | 464 |
| Divide | 283 | 347 | 630 |
| Cyclic shift | 97 | 97 | 194 |
| Read and clean | 32 | 0 | 32 |
| Total | 727 | 784 | 1,511 |

The allocation trace is in prototype.json. For every adder it records the target IDs, affine mask of each operand, available pool, forward and reverse products. The qubit_touches intervals count computational gates from zero, splitting at a stage change or measurement. They are first and last touches, so they can exclude time during which a stored bit is idle. The allocator events and register descriptions account for idle storage too.

| Original registers | Physical lifetime |
|---|---|
| q0…q21 | Input x throughout. Shifted to n, then used as the integer field, root digits and dividend. Restored in reverse order. |
| q22…q25 | Four bits of k from normalization until its inverse. |
| q26…q32 | Temporary conjunctions during normalization, released before copying the midpoint. |
| q26…q37 | Twelve bits n10…n21 from reflection until the inverse copy. The odd low bit is a constant. |
| q38…q44 | Seven fraction bits joined below q0…q21. The low four q38…q41 survive the root as guard bits. The other three become root decisions. |
| q45…q50 | Carry bank for the centered subtraction and root. After the root q45 holds the leading one of the dividend, so only q46…q50 are free during division. |
| q46…q50 at readout | q46 is the leading quotient one. Up to four more wires form the wrap test and the product used for a split phase. |

The initial field is the ordered list [38…44,0…21]. Each root decision removes its highest element and turns it into a digit. The divider takes that same 29-wire list and appends q45. Its 25 signs occupy the last 25 positions, leaving the bottom five positions unmeasured. Leading q46 makes a 26-wire phase word. Restoration runs the stages in reverse. The field, stored midpoint and exponent alone take 29 + 12 + 4 = 45 wires during the root, and the divider adds one more. There is no 21-bit multiplier or separate full-width correction divider to remove. The correction takes two products. An odd operand of 13 bits including its low constant drives the long division after the root.

## Precision and coarse bins

Let k = floor((22 − bit_length(x))/2) and n = x·4^k. Then 2^20 ≤ n < 2^22. Write B = 512D, D = 2 floor(n/1024) + 1 and δ = n−B. Algebraically

    (2B − n) n + (n−B)² = B²
    sqrt(2B − n + C) sqrt(n) / B = sqrt(1 + (n C − δ²)/B²).

A center covering relative radius r covers [B(1−r), B(1+r)]. Covering a continuous interval of ratio four with m centers therefore requires ((1+r)/(1−r))^m ≥ 4. The optimum continuous radii are 1/3 for two centers and 0.1715728753 for four. A discrete screen is needed for the benchmark's normalized inputs. Intervals were assigned to the center minimizing |n−B|/B with ties to the lower B. The code names are in the first column below, and the centers are in units of 2^18.

| Family | Centers | Largest measured radius | Equal adjacent integer outputs at fixed k and center | Nominal failures with 12-bit operands and 7 fractional bits |
|---|---|---:|---:|---:|
| 0 | 4, 6, 8 | 0.9999981 | 405,766 | 3,086,558 |
| −1 | 4, 8, 16 | 0.3333333 | 262,143 | 3,085,088 |
| 2 | 6, 12 | 0.3333333 | 131,072 | 3,055,267 |
| 4 | 5, 7, 10, 14 | 0.2 | 142,196 | 3,005,232 |

These are all-input arithmetic screens before fixed-point root, routing or fitting. intervals.csv includes other center sets and truncation widths. In families named 1000+p, the bin has 2^p integers. The magnitude |δ| is rounded to a family-wide binary grid and n is rounded on a 22-bit grid. Lower bits are retained in the linear part 2B−n. The nominal column uses floating-point square roots. The collision column uses integer nearest rounding of B²/n. For example x = 1,311,529 and 1,311,530 have k = 0, B = 1,310,720, the same sign of δ and identical rounded output 1,309,911. Strict decrease over the reals does not imply a reversible integer overwrite. One fractional bit eliminated adjacent ties for the exact four-center case. Encoding the center, avoiding overlaps between centers, and supplying a reversible gate sequence are separate requirements.

For a fixed bin, any correction C that succeeds with exact root and scaling must satisfy

    B²(1−ε)²/n − 2B + n  ≤ C ≤  B²(1+ε)²/n − 2B + n,    ε = 2^−24.

If only the divisor is shared, divide these endpoints by δ² to constrain the reciprocal coefficient multiplying the full square. If only a square approximation is shared, multiply by n to constrain that square. bounds.json contains 72 rational infeasibility pairs, covering floor and nearest quantization, 10, 11 and 12 bits, four families and all three sharing rules. The policy key includes sign and center. No common coefficient satisfies both rows of a pair. This is a restriction on exact subsequent scaling with that coefficient, not on encodings with further independent corrections or freely fitted nonlinear phase functions. A global B allows one fixed angle scale. With multiple centers, identical root bits require distinct weights across bins. A shift by a data-dependent power of two needs routing. Division by three cannot be effected by a binary wire shift.

## Exact center limits on the discrete benchmark

The normalized support consists of every integer from 1,048,576 to 3,133,452, then every multiple of four through 4,194,300. The first interval has k = 0 representatives. For each value n in the second interval, x = n/4 is legal with k = 1. No larger k can add a nonmultiple of four.

For a proposed radius r, let t be the first uncovered legal n. A center covering t has B ≤ t/(1−r). The largest admissible B reaches farthest to the right, so a greedy cover gives the smallest possible number of intervals. For grid centers, round the bound down to a multiple of 2^18. Repeat at the first legal value strictly beyond B(1+r). To disprove every smaller radius, test open intervals at r itself. Now the largest admissible grid center must be strictly below t/(1−r). With unrestricted centers the bound is a supremum. The next witness is the first legal value at or above the resulting right endpoint.

[centers_exact.py](centers_exact.py) uses bisection only to suggest candidate fractions. The closed and open traces in [centers_exact.json](centers_exact.json) certify each optimum using rational arithmetic.

| Centers | Best radius with unrestricted positive B | Best radius with B a positive multiple of 2^18 |
|---:|---:|---:|
| 2 | 2,097,149 / 6,291,451 | 1/3 |
| 4 | 1,228,481 / 7,160,119 | 1/5 |
| 8 | 561,153 / 6,492,791 | 291,271 / 2,621,440 |

A radius of 1/8 requires at least six unrestricted centers or eight on the grid. A radius of 1/16 needs twelve unrestricted centers. No number of centers on this grid can attain it. For n = 1,179,648, the best grid center is 1,310,720, giving radius 1/10.

### Eight-row truncation witnesses

For c from 1 through 16, put B = c·2^18. Consider x = 1,179,649 + 2i for i from 0 to 7, all with k = 0. For every fixed B, these eight rows have the same sign of δ and the same prefixes of both |δ| and n when keeping 10, 11 or 12 significant bits. This holds under binary floor or nearest rounding on the tested grids. Every |δ| needs at least 17 bits and every n needs 21. Checking all discarded widths from 5 and 9 respectively through 22 covers these cuts.

For each fixed center, the eight intervals for a common C from the error inequality above are pairwise disjoint. The same holds for a common square coefficient L when C = L/n. For an exact square times a shared reciprocal A, use x = 1,179,649 + 32i and C = Aδ². Their n prefixes agree, and the eight admissible A intervals again do not intersect pairwise. The certificate checks 16 centers × 28 pairs × 3 coefficient models = 1,344 positive rational gaps.

Thus, even with arbitrary assignment of rows to channels, seven or fewer such channels cannot serve these eight inputs in any one of the specified models. A channel here uses one center and one coefficient per prefix key. The proof assumes exact subsequent square root and scaling to the ordinary positive target. It does not cover additional low-bit corrections, alternative encodings, phase aliases or post-fit angle compensation.

## Final arithmetic and angle fit

The practical generator uses f = 6, h = 26, g = 1, l = 25 and mode 18 in sweep.cpp. Put v = floor(|δ+1/2|/64), which ranges from 0 to 7, and set

    S = 1 + 2[v≥4] + 2[v≥6] + 2[v=7]
    P = S if n < 2^21
        floor(S/2) if 2^21 ≤ n < 3·2^20
        0 otherwise
    Z = 2B − n + (2P−1)/64.

Complementing the low ten bits creates the reflected integer minus one. The fractional field contains (2P−1) mod 64. Its high bit is exactly the borrow indicator. Adding one minus that indicator gives the specified signed correction. The initial centered value is 64(Z−1536²). With no negative offset, the f = 6 recurrence at x = 4095 can produce +16384 in a 15-bit signed field at zero-based update 12 and wrap to −16384. The offset and high-pair treatment keep the tested candidate within tolerance.

At root step j = 0,…,25, record b = [R≥0], append b to the binary root beginning with one, and call the new integer q. Except at the final sign, round (4q + (b ? 1 : 3))·2^(22−2j) to an integer, subtract it for b=1 and add it for b=0. Keep the low 27−j bits signed. The residual after the last sign has two low data positions. Only its bit 1 survives as a guard. Its bit 0 is an affine function of the emitted digits. Every update changes the low bit by the XOR of the retained and first omitted operand bits. There is no sign dependence modulo two. The initial low bit is one. The compiler XORs this expression away and reverses it after division.

Define F = 2q + guard. The conventional divider initializes F − 3D·2^14 modulo 2^28. Each sign is complemented to give a quotient digit. For j = 0,…,23 update the low 27−j bits by subtracting or adding round(D·2^(13−j)), according to the current digit. The last sign finishes an integer Y with one leading one and 25 fractional positions. The control word is (Y << k) mod 2^36. All fixed-point roundings use the same next-bit rule. The gate-level controls and a separate C++ implementation agree on every input.

The native grid sweep screened 1,620 configurations at stride 71. screens.json lists the configurations selected for exhaustive refinement. The phase LP uses r = isqrt(floor(2^130/x)), integer target floor((r+1)/2) modulo 2^64 and tolerance floor(r/2^25). For nominal signed error e and the binary phase row A, maximize M subject to ±(e + A Δ) + M ≤ tolerance. SciPy HiGHS solves successively enlarged subproblems and separates over all x. The rounded integer angles are checked again on all x. The 32-rotation screen discards the low phase position and refits the rest. The 33-rotation solution retained it. These are two specified encodings and give no general lower bound on rotations.

| Basis on the same arithmetic | Integer margin | Maximum error / tolerance | Rotation and direct T charge |
|---|---:|---:|---:|
| 32 arbitrary rotations | 36,710,743 | 0.999666118 | 231.790246 |
| 33 arbitrary rotations | 143,142,035 | 0.998086651 | 230.161119 |

The 33-rotation version wins on charge alone and is the version emitted. Both include one direct T in the price. With r paid rotations and margin M, the charge is (r(0.56 log2(2^64 r/(πM)) + 5.3) + 1)/4. At Q = 36 the measured margin leaves 1,397.5333 Toffolis for a score of 58,597 and 1,130.9500 for 49,000. Without changing the actual width, the 47-qubit build cannot use the 36-wire budget.

## Practical schedule

| Stage | Forward | Expected undo | Sum |
|---|---:|---:|---:|
| Normalization | 52 | 44.5 | 96.5 |
| Initial reflection, correction and removal of high midpoint bits | 29 | 17 | 46 |
| Root | 205 | 233 | 438 |
| Reconstruct midpoint | 6 | 2 | 8 |
| Division including two restored quotient signs | 266 | 340 | 606 |
| Endpoint coordinate change | 3 | 8 | 11 |
| Streamed read, exchanges and their local cleanup | 117 | 0 | 117 |
| Total | 678 | 644.5 | 1,322.5 |

The 117 charged operations include both directions of the exchange network. The global inverse has no corresponding router because those operations finish locally. The arithmetic uses two alternating forward carries. The reverse sweep reconstructs the old operand and pays the sign of each earlier measurement. At a retained carry boundary the immediately preceding HMR controls a replay of a group. Such products cost one half in expectation. With limited clean space, the inverse borrows operand bits using majority and inverse majority cells, then switches to the clean suffix.

During normalization the ten thermometer bits become four flags on q22, q23, q25 and q29. The root holds 28 data wires, nine midpoint bits and four flags, leaving six carry slots. Three high midpoint bits had been erased using the preceding sum and the constant addend. Small Boolean networks recover them from root digits and the remaining address. At division the 28-position signed field, 12 midpoint bits and four flags leave three forward carry slots. During the inverse the two earliest quotient digits can also serve as scratch. They are measured after readout and reconstructed just before their first reverse use from the next sign and a prefix of D. At the endpoint nine midpoint bits, three residual bits, 26 phase positions and four flags leave five temporary wires. The five reflection layers contain 61 pairs. The router holds 27 products and cancels them by measured cleanup instead of a second exchange.

The exact layer and register lists are in invsqrt.json. The Boolean networks were regenerated on care sets of the corresponding prefixes. A conservative interval expansion in synthesis can only guide the search. Actual legality was checked on all x by gate simulation. Forty-six, 47 and 48 wires respectively give 1,357.5, 1,322.5 and 1,293 expected Toffolis for the best scored schedules tested at those widths. Their all-input branch and word checks are in frontier.json. Keeping the same prices for normalization, reflection and readout and matching 205 root and 266 divider products in reverse already gives 1,201.5 before handover, endpoint or checkpoint premiums. That conditional budget exceeds the sub-49,000 allowance at 36 wires. The premise is specific to these arithmetic rows.

## The physical 36-wire construction

The same control word has a compact representation. cuts.cpp evaluates 2,350,089 distinct normalized integers. The exact all-x generator in mapping.cpp also retains k. Two reversible changes of coordinates solve the storage problem.

1. Keep only the lowest two bits of d = D >> 1 through the 28-wire root, plus four scale flags. Two carry wires are free. After the low affine bit is removed, 27 field positions and two address bits remain. Eleven high fractional root bits with the low two bits of d determine all of d. Ten high bits fail, for example on x = 150 and 38,479. On a 15-wire block, replace the eleven bits and two address bits and two zeros by d and bits 16…18 of F. The lower 16 field bits are untouched. This leaves 19 bits of F, 12 of d and four of k, with one clean wire.
2. Choose M = clip(round(1024 / sqrt((d+1/2)/1024)),512,1023). A signed-digit expansion uses 2M = 1535 + Σ(2M_i−1)2^i for i=0…8. Compute U = F − 64MD modulo 2^19. The true sign b = [F≥64MD] can be recovered from d and the modular sign. The modular sign alone is wrong on 403 x. Then R = U + (1−2b)32D modulo 2^19, and the nine high fractional positions belong to the integer M−1+b. The temporary b can be cleared using only d and the new remainder sign. The care tables and both inverse conditions are checked directly. This folds nine initial decisions into one centered update and a variable constant subtraction.
3. Sixteen standard sign decisions finish the word. The low three positions of the 19-wire field remain as garbage for the inverse. The high nine omitted digits are recoverable from d and the next digit. Mapping d and three quotient digits to twelve leading quotient digits, two low address bits and a zero is a second injective map on 15 wires. Four scale flags, 25 quotient digits, two surviving address bits and the three residual bits use 34 wires. The leading one and a wrap product use the remaining two. The inverse reverses the transformations. In this representation, folding eleven digits instead of nine loses information even with the whole 17-bit signed remainder. One witness in cuts.csv uses x = 65,635 and 1,049,647. Replacing the first by its normalized value 1,050,160 gives a stronger pair, both with k = 0 and D = 2,051. Their fields F are 134,312,929 and 134,345,745. They share the remainder 13,449 and the lower 14 quotient bits 14,906. The respective heads are 4,092 and 4,093. Even a decoder with k cannot reconstruct this particular eleven-digit fold.

Each partial injection is closed to a permutation by connecting path ends to starts. The star decomposition exchanges basis words by changing affine coordinates, flipping a pivot under fourteen controls, and reversing the coordinate change. The multi-controlled flip uses a ladder on borrowed wires restored for every assignment. Its four sweeps cost 4·14−8 = 48 products. The actual code uses 5,104 and 7,161 swaps. Even an optimal separate list of basis transpositions with this ladder must move the 5,104 and 7,162 nonfixed keys. Each swap touches two keys. This already costs at least 294,384 one-way Toffolis before the division. It is a bound on that explicit transposition strategy only. A compact arithmetic implementation could simultaneously move many entries.

| Q36 block | Expected products including inverse |
|---|---:|
| Normalization, reflection and root | 1,459.5 |
| Root-to-midpoint change | 489,984 |
| Folded head arithmetic and its lookup controls | 344,244 |
| Remaining division rows | 540 |
| Midpoint-to-phase change | 687,456 |
| Ring and readout | 1,442 |
| Total | 1,525,125.5 |

The two-carry root uses repeated prefix reconstruction. The first independent check exposed an unpaid measurement coefficient in that fallback. The repaired emitter pays the sign of the preceding, longer prefix while its predecessor is still live. The final q36_proof.json covers the resulting 2,295,719 operations. The 47-wire generator produces the same file hash before and after the fallback repair.

## Saving the last temporary wire

The 35-wire build uses one low address bit through the root. The upper twelve fractional root digits and that bit identify d on the reachable set. Its input coordinate change is a partial permutation of sixteen wires, leaving the same nineteen positions of F, twelve bits of d and four flags. There is no separate sign temporary at the folded update.

For a signed addition, complementing the low positions before and after a positive addition reverses its direction. The highest position needs no complement. A carry into that position toggles it for positive addition and a borrow toggles it for subtraction. The incoming sign can therefore control the low frame, and the outgoing sign can control its removal. An affine CNOT fanout around a single controlled flip applies a selected complement to multiple wires. The two tables for the before and after signs are those from the 36-wire case. A separate constant-one carry in the tapered division is implemented by a sequence of controlled increments. Four tail digits and d transform into thirteen leading phase digits, one address bit and two zero positions. Those two zeros supply the phase leading one and a wrap product.

The first and second partial maps require 7,147 and 11,256 basis exchanges. A 15-control ladder takes 52 products, making the two round trips cost 743,288 and 1,170,624 products. The head costs 344,244, the remaining rows 3,246, and the ring with readout 1,442. Including 1,459.5 for normalization, reflection and root gives 2,264,303.5 expected Toffolis. This is a gate-level witness for the width, with a much higher cost than the practical build.

## Separate Toffoli experiment

lowtof.py keeps all ten thermometer positions in an affine frame. The wrap predicates are now affine and the inverse no longer rebuilds the redundant thermometer flags. In mode 25 the correction is S for n below 2^21 and zero otherwise before applying the same signed bias. The 25-decision root supplies two guard digits to the same H = 27 divider. A full carry bank reduces the 203-product root and 266-product division to their matching reverse counts. Holding 46 of the router's 61 products gives 46 + 2·15 + 10 = 86 products for routing and readout. The complete cost is 90.5 + 35 + 406 + 532 + 86 = 1,149.5. In this fixed schedule the first width reaching 1,150 is 67. The 66-qubit variant costs 1,150.5. These comparisons do not give a lower bound for other schedules. This experiment uses its own all-input angle fit and control-word check.

## Verification scope

proof.cpp parses the emitted subset independently of the Python compiler. It rejects duplicate outcome IDs, nested replays, conditional fine rotations and cross-scope sign dependencies. It tracks the coefficient of every outcome in the measurement sign for every x. HMR contributes the erased bit and the conditional Z, CZ and NEG instructions cancel the corresponding linear, quadratic or constant terms. A conditional replay is entered only on a fresh HMR. The checker executes the active case and requires exact data restoration at its boundary. The inactive case has no data effect, the trigger is zero, and no internal measurement is used outside that block. Vanishing coefficients and restoration therefore cover every branch, not just the sampled seeds. The recorded fine-angle word is compared to both native arithmetic implementations. Integer phase margins and the measured scores are checked separately.

The qhdl comparison replaces unheld CSWAPs in the 47-wire stream with an independently expanded pair of CNOTs around a product. Only unconditional gates change. Both sampled transcripts agree on all 3,133,452 rows. This checks gate equivalence. Independent sign proofs supply the universal branch checks for the listed builds. The unmodified official verifier uses 64 shots per x, two workers and batch size 5,376 for each of three salt strings on the frozen lower-score file. Receipts and hashes determine completion. No leaderboard submission is involved.
