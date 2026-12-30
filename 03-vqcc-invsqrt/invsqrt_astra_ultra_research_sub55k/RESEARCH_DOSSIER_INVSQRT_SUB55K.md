# VQCC invsqrt | Reversible arithmetic below 61,050

## Decision and reproducible baseline

The first new release to complete independent LP certification and cross-platform replay in this investigation was `cube3`. It achieved **60,741.756564** as the mean of three full runs of Google's verifier. The local `vqk` score was **60,741.391424**. The second figure is 309.326168 points below the supplied #69 local score. The first is 2,157.786564 points above 58,583.97. I found no basis for treating an isolated cost saving, a successful numerical approximation or an exact phase fit as a leaderboard win.

The release inventory and the current best verified result are in [RESULTS.json](RESULTS.json). The deliverable is the pair [source.zip](source.zip) and [invsqrt.kmb](invsqrt.kmb). The archive contains the generator under Apache-2.0 with the upstream notices and the instructions for isolated replay. The scripts under `research` record how the hypotheses were searched, measured and rejected. The generator does not read a competitor circuit. The lineage check in [lineage.json](receipts/lineage.json) covers the #56 and #69 sources. The public comparison uses only pre-existing local aggregate accounting.

| Evidence level | Criterion | What it establishes |
|---|---|---|
| Numerical search | All indicated integer rows under the stated encoding and any listed relaxations | Whether the proposed function and phase labels are accurate |
| Compiled primitive | Actual emitted gates on specified native fixtures | Cost and functionality only at that interface |
| Full native or `vqk` | Compiled circuit, 3,133,452 legal inputs, one shot each | Input coverage, restored input, clean scratch, modular phase, and sampled gate cost |
| Branch proof | Boolean phase identities, plus explicit enumeration of residual control branches | Correct sign for all the covered random outcomes |
| Official | Unchanged verifier, 64 shots per x at each of three salts | 601,622,784 observations per certified circuit. The shots alone are not a proof over all measurement strings |

### Contract

[The electronic-structure benchmark](https://arxiv.org/pdf/2308.12352#page=12) sets the mathematical task. The local `verify_submission_invsqrt.py` is authoritative for scoring. Its SHA-256 is `ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a`. I read its integer reference, register, phase, sampling and cost code and used the unmodified verifier for official replay.

For \(n_p=10\) the sole declared register contains the 22 distinct little-endian qubits of \(x\). Write \(r=\operatorname{isqrt}(\lfloor 2^{130}/x\rfloor)\). The target is \(\lfloor(r+1)/2\rfloor\bmod 2^{64}\). The allowance is \(\min(2^{63},r\gg25)\). To convert a phase of \(n/d\) **half-turns**, compute \(\lfloor(\lfloor 2^{64} n/d\rfloor+1)/2\rfloor\bmod 2^{64}\). Subtract as unsigned 64-bit integers, reinterpret the difference as signed, take its absolute value and reinterpret as unsigned. This treats the wrapped \(-2^{63}\) correctly. The reference array digest is [recorded separately](receipts/reference.json).

Let \(A\) denote executed CCX, CCZ and CSWAP gates per shot, \(D\) the executed direct T count, \(R\) other non-Clifford rotations and \(m\) the minimum **unused** tolerance in ticks. The counts in the price are means. In the nonzero rotation case the verifier uses

\[
 \epsilon={\pi m\over 2^{64} R},\qquad
 C_{\rm rot}={R\over4}\left(0.56\log_2(1/\epsilon)+5.3\right),\qquad
 S=Q(A+D/4+C_{\rm rot}).
\]

A zero margin leaves no synthesis budget. The [mixed fallback model](https://arxiv.org/pdf/2203.10064) charges for the common precision. At fixed \(R,m\) there is **no price variation** between arbitrary rational, algebraic, small, negative or near-Clifford angles that stay in the same class. The exact reduced angle can move to the Clifford or T class. The 234.49 figure in the brief applies to #56, whereas #69 pays 235.851017.

### Measured progress

| Circuit | Exhaustive local score | What changed |
|---|---:|---|
| Supplied #69 | 61,050.717592 | Clean starting point |
| delay1 | 61,032.7801 | Discharged a DIV1 measurement in the next inverse row |
| burst1 | 61,021.5209 | Moved the lowest phase ahead of END |
| adapt1 | 60,985.2128 | Conditional high-order carry repair |
| cascade2 | 60,823.4467 | Conditional cascade and earlier release of inverse columns |
| bitflow1 | 60,805.9475 | Changed a low decision using intermediate parities |
| bitflow2 | 60,789.3330 | Further calibration of the same approach |
| cube1 | 60,805.7343 | Cheaper arithmetic, precision penalty |
| cube2 | 60,762.0488 | Refit temporal parities for the changed arithmetic |
| cube3 | 60,741.3914 | Joint discrete parity search and exact phase fit |
| key1 | 60,705.8180 | Carry reuse for the saturated scale decoder |
| key2 | 60,669.6018 | Seven-product recovery |
| key3 | 60,489.7009 | Six-product recovery and the new END |
| key4 | 60,409.0127 | Compressed inverse NORM |
| key5 | 60,372.8957 | Early q18 measurement inside w23 |
| key6 | 60,336.7988 | Four-product inverse q19 |
| key7 | 60,300.8328 | Carry cofactor shared with both lift bits |
| key8 | 60,264.5922 | Fourth suffix step with the first discarded digit |
| key9 | 60,263.3905 | New parity fit and scale classifier |

All rows after the baseline have a full-run receipt in `receipts/vqk_<name>.json`. [The cube3 audit](receipts/audit_cube3.json) ties together the independently checked LP, native simulation, clean Windows replay, Linux replay and salts. The three scores were [60,741.742596](receipts/official_cube3_default.json), [60,741.767819](receipts/official_cube3_astra_sub55k_A.json) and [60,741.759277](receipts/official_cube3_astra_sub55k_B.json). Each contains 200,540,928 shots. The circuit has 36 qubits and 22,222 operations. Its KMB SHA-256 is `539e7e140f8bd7c2068cf8dd491e3c4764e3f143b929460b849fa1bf8c4c6547`.

The 1,593 product instructions in cube3 split into 1,358 unconditional, 146 at probability \(1/2\), 75 at \(1/4\) and 14 at \(1/8\). The expected \(A=1,451.5\), \(D=1\), \(R=33\) and \(C_{\rm rot}=235.521421\) give 60,741.771168. This explains the small changes with salt. The phase check is deterministic. The eight explicit assignments of the three exceptional high-order outcomes cover the entire input range, with separate identities for the remaining signs. See [the measurement proof](work/cube3/output/measurement_proof.json) and [cost proof](work/cube3/output/cost_proof.json).

## RQ1. Which phase encodings can improve the score?

### Lower bound for arbitrary palettes

Consider a fixed measurement transcript that can occur for every input and must give a correct result for all of them. The argument applies separately to every such transcript. Reduce phases modulo \(P=1/8\) turn. Clifford, direct T and sign repairs vanish. Each remaining rotation contributes either zero or its weight, even if it is applied to a temporary carry that is later erased. An arbitrary constant translation is allowed. Assume at most 23 weights and pad with zero weights. Complement individual selectors, translating the origin as needed, to put the weights in \([0,P/2]\).

* The targets from \(x=1,036,300\) through \(3,133,452\) occupy 2,097,153 disjoint intervals, each expanded by half a tick for the final rounding. They fit in an arc of width \(w=0.000417407752679\) turn. Strictly more than one quarter of all 23-bit words must land there.
* Call a weight large when it exceeds \(w\). Two large weights differing by more than \(w\) would allow at most one hit per two-dimensional face. Indeed their distances from zero, difference and sum modulo \(P\) all exceed \(w\), since both are at most \(P/2\) and their difference exceeds \(w\). This contradicts the preceding count. All the large weights therefore lie in one interval of width \(w\).
* At most eight large weights give at most nine arcs of width \(23w\), grouped by the number selected. Otherwise choose nine large weights. Some fixed assignment of all others gives over 128 hits on this face. By Sperner's theorem an antichain contains at most \({9\choose4}=126\). Two nested hits differ on \(h\) coordinates, \(1\le h\le9\), whose weights sum to within \(w\) of an integer multiple \(aP\).
* Every large weight differs from \(aP/h\) by at most \((1+1/h)w\). The signed deviations of all 23 choices span an interval of length at most the sum of their absolute values. All subset sums lie in at most \(h\) arcs of width \(23(1+1/h)w\).
* The inputs from 64 to the upper endpoint force a maximum uncovered gap \(G\le0.000965280254419\) turn, even after allowing both endpoints of each gap to move. Thus \(P\le (h+1)23w+hG\). For all possible \(h\) the right-hand side is below 0.105, which is smaller than \(P=0.125\). The case of at most eight large weights fails the same coverage test.

This proves **\(R\ge24\)** for the stated transcript model. [The certificate](receipts/universal.json) uses integer half-ticks throughout. [An independent audit](neon/exp11_universal_audit_results.json) checks the endpoints. This proof allows unrestricted selector functions and arbitrary angles. It does not supply a 24-rotation encoder. It presumes correctness for each common transcript, and makes no inference about exploiting particular seeds.

Since even zero simulation error leaves only 621,138,291 ticks at the upper endpoint, the minimum possible rotation prices for \(R=24,25,28,29,33\) are respectively 158.5497, 165.3621, 185.8464, 192.6894 and 220.1284. A fixed count of 29 already rules out 190. Reaching 160 requires 24 rotations and a margin of at least 460,525,074 ticks. With variable counts the price uses their mean.

### Real constructions

* In a signed palette, let \(H=h_0+2h_1+4h_2\), \(t=h_1h_2\), \(u=t h_0\). The coarse signed value is \(H-8h_2\). Use \(P_0=h_0\oplus t,\ N_0=h_1\oplus h_2\oplus u,\ P_1=h_1\oplus t\oplus u,\ N_1=h_2\). Jointly encode the two coarse and two fine decisions and retain 28 middle positions. The [fit](receipts/fold_inputs.json) saved a rotation. The complete Q36 replay scored [63,567.61](neon/exp8c_vqk_q36_r32_receipt.json). The second design reached [62,360.98 at R32](neon/exp13d_vqk_q36_r32_2prod_receipt.json) and [78,548.42 at R31](neon/exp13e_vqk_q36_r31_receipt.json). Selector logic and reversible storage consumed the phase saving.
* The completely streamed circuit uses Walsh parities of the three saturated scale bits while digits are live. It repairs the exceptional inputs after the inverse. It eliminated the conventional endpoint, retained 36 qubits and cost [124,893.55](receipts/vqk_zeroroute.json) at \(A=1,421.25,\ R=271\). The scale-dependent phase cannot be charged as a single rotation on a digit alone.
* One streamed low phase did pay. The lowest output bit is \(Y_0\oplus F_0\oplus F_1\), where \(F\) is the saturated scale code. Immediately before extraction, the complemented \(Y_0\) is live. CNOTs expose the selector, a single rotation applies it, and the CNOTs restore the wires. No reversed rotation is emitted. [The first screen](research/phase_stream.py) considered 2,606 affine choices.
* A useful freedom was the long idle time of the lowest dividend wire during MAIN. A sequence of CNOTs from intermediate signals changes only its value before the last division step. Mirroring the same operations clears the history for free in the product metric. [The search](research/bus.py) built a basis of 163 independent columns, then used exchange moves, separation and phase refitting. Screens are proposals. The final [cube3 basis](receipts/cube3_basis.json) uses 78 taps. This low decision absorbed the errors of a cheaper high-order correction.

### What the LP proves

For fixed binary selectors \(B_{xj}\), fixed free phases \(b_x\) and chosen whole-turn lifts \(n_x\), maximize \(m\) subject to
\[
 -t_x+m\le b_x+\sum_j B_{xj}a_j-y_x-2^{64}n_x\le t_x-m.
\]
The dual consists of nonnegative weights on signed inequalities whose signed selector sum vanishes and whose total weight is one. Equality of the primal and dual objectives certifies optimality only for those selectors and lifts. The numerical separation stage does not have to be trusted. [The independent audit](research/audit_final.py) uses rational reconstruction and full integer replay. For cube3 the optimum is \(676125073784471/10960136\) ticks with 34 support rows and 29 positive dual multipliers. The emitted integer solution is within one tick. Its minimum margin is 61,689,477 ticks at \(x=1,081,836\). Its largest error fraction is 0.999241008648 at \(x=183\). These distinct witnesses explain why a fit to maximum relative error alone can lose points.

## RQ2. Eliminating the three divisions

For a trial digit \(e\), \(w=1-xy^2,\ z=xy\) satisfy \(w'=w-2ez-e^2x,\ z'=z+ex\). This is the basic difficulty in [direct digit recurrence](https://www.acsel-lab.com/arithmetic/arith17/papers/ARITH17_Antelo-Lang-Montuschi-Nannarelli.pdf#page=2). Powers of two make the shifts cheap. They do not eliminate the operand. The identity \(x=z^2/(1-w)\) can reconstruct the mathematical value only where defined. It would bring a square and a division back into the implementation.

### A complete Q35 test

Astra built a direct digit circuit using the history of the reciprocal-square thresholds and a signed low remainder. The reachable state replaces the separate copy of the input. Its reversible sequence of comparisons, conditional subtractions, phase operations and inverses is executable. The individual threshold functions are expensive. I rebuilt [the independent source](astra/source.zip) and ran the **whole** binary on every x with `vqk`, using one thread and disabling the optional reaction-depth diagnostic. [The scored replay](receipts/vqk_direct35_score.json) gives Q35, 1,605,434 products, 45 rotations, minimum margin 127,139,503 ticks and **56,201,299.41** points. A small persistent state by itself does not predict a cheap decoder.

### Signed multiplicative recurrence

Let \(k=10-\lfloor\log_4 x\rfloor,\ N=4^kx,\ d=N/2^{22}\). Start at \(Y=3/2,\ S=2^{26},\ T=S dY^2=36N\). At each step choose \(\sigma\in\{-1,+1\}\) and multiply \(Y\) by \(1+\sigma2^{-j}\), updating the rounded \(T\) by the square of the same factor. The [BKM paper, equation 2](https://perso.ens-lyon.fr/jean-michel.muller/BKM94.pdf) motivates the multiplicative step. Use \(j=2,\ldots,27\), repeating 7 and 22. The positive branch is chosen when \(T\le\lfloor S\prod_{\ell\ge i}(1-2^{-2j_\ell})^{-1}\rfloor\), which centers the remaining interval in logarithmic coordinates.

1. [Round one](astra/ROUND1.md) found a collision-free maximum of 33 packed bits. The final history, four scale bits and a one-bit remainder distinguish all x. The numerical decoder has 213,558,312 ticks left. Deterministic continuation implies that earlier collisions would also be final collisions. This is an injectivity test with an ideal decoder.
2. The challenge for [round two](astra/ROUND2.md) was to remove the rounding tags in the actual circuit, charge the gain decoder and examine the rank of the reachable carry transitions. Decomposing \(N=4a+r\), \(K=3+2b\) gives \(T_1=9K^2 a+\lfloor(9K^2 r+2)/4\rfloor\). Feeding the offset digits into the four initial carries removed both tags. The first step fell from 742 to 609.75 products round trip. The isolated mixed gain kernel uses 182 products and 285 rotations. The complete **suffix from a prepared cut** uses 822,255 products and 605 rotations. It was checked by full packed gate replay and 1,802 native tests.
3. No full multiplicative candidate connects those distinct primitives at the required cost. On 8,192 actual legal representatives, the cheapest tested fused carry trace has rank 870 including its constant. At Q33 each traversal needs at least \(870-34\) products. Two traversals and the 24-rotation lower bound already cost \(33(1,672+158.549707)=60,408.14\). [The profiles](astra/r2_rankcheck.json) apply to the stated traces and do not rule out a different encoding.

## RQ3. Measurement-conditioned arithmetic and the gap

### Where the products went

Here a product is one executed CCX, CCZ or CSWAP. A per-stage model counts each classical branch with its actual weight. A second condition yields \(1/4\) only when both events are independent fair outcomes. The generator enumerates the joint support of each guard, including overwritten or inverted bits. It does not divide the cost by two simply because a condition was attached.

| Expected product count | #69 | cube3 | Pinned public aggregate, inferred stage boundaries |
|---|---:|---:|---:|
| NORM | 97 | 97 | 83.78125 |
| ROOT and CENTRE | 88 | 88 | 88 |
| DIV1 | 327.5 | 324.5 | 332.5 |
| DIV2 | 243.5 | 243 | 241 |
| High-order correction | 126.75 | 122 | 120 |
| MAIN | 425.5 | 425.5 | 397.375 |
| FOLD_K and END | 151.5 | 151.5 | 126 |
| Total | 1,459.75 | 1,451.5 | 1,388.65625 |

The pinned aggregate for SHA-256 `064a11bfb481ac0cfb3edc58b718b83d3b5194c1b5b1aaff5d2207570f2d6beb` gives \(44,437/32\) products, \(11/2\) direct T, 33 rotations and margin 44,650,118. Its model gives **58,597.461234**, distinct from the user-supplied **58,583.97**. The aggregate supports a stage comparison. It cannot certify the exact decomposition of the latter score. The target remains 58,583.97. At #69's fixed phase price it requires strictly more than 68.5185165 product equivalents of savings. At cube3's price the remaining cuts are greater than 59.9389213 and 159.4936435 respectively for 58,583.97 and 55,000.

### New edits used in the circuit

* An HMR on a Boolean \(g\) leaves a sign exponent \(m g\). Search for \(g\) in the affine and quadratic span of later live wires. The second carry of DIV1 row 7 has a cheap representative during the inverse of row 6. With \(a=\mathrm{cin}, b=s_5, d=s_4\), \(s\) the last target, and \(A,T,c\) the source, target and carries there, the representative is \(1\oplus\mathrm{maj}(a,b,d)\oplus s(b\oplus A_1\oplus A_2\oplus T_2\oplus c_1\oplus c_2)\). Conditional Z and CZ settle it at no product cost. [The exact test](receipts/phase_short_exact.json) separates this hit from a false positive on the initial witnesses. The saving is 0.5.
* A measured overflow can require a sign without requiring the top data bit. On the inactive branch stop early and discharge the remaining incoming sign with a quadratic form before toggling its operands. The initial FIVE change saves one expected product.
* [Neon's first pass](neon/ROUND1.md) priced fixed carry schedules. In [round two](neon/ROUND2.md), allowing the choice of schedule to depend on a known HMR outcome opened a further 1.5 products in the cascade. Releasing temporarily affine columns in inverse DIV1 rows 5, 6, 7 and DIV2 row 12 recovered another 3. The coordinator rebuilt the combined emitter from source and generated the same binary before using it as a base.
* In the cubic correction let \(A,B,D\) be the folded leading bits of \(P\gg7\). Replacing \(A\oplus B(A\oplus D)\) by \(A\oplus B\) changes the function. It saves the explicit product, its reconstruction and some inverse carry work. It was accepted only after joint calibration and all-domain replay. The combined improvement of 8.25 arithmetic products plus 0.329595 phase equivalents agrees with the model-to-model score reduction of 308.865427.

### Which lower bounds survive an architecture change?

For a fixed random transcript, view each visible wire as a Boolean column over a set of reachable inputs. If the interface is exactly \(X\) at entry and must expose \(Y\) at exit, the number of products is bounded below by
\[
 \operatorname{rank}_{2}[1,X,Y]-\operatorname{rank}_{2}[1,X].
\]
Linear gates cannot increase the span. CSWAP introduces one shared product into both outputs. A measurement clears a wire, and its fixed result gives no additional input function. Restricting to actual witness rows only weakens a lower bound. Adding bounds is justified on disjoint transitions with the specified complete interfaces.

[The #69 calculation](receipts/floor.json) uses 12,288 legal witnesses. There are 136 adder transitions giving at least 961 products and 420 isolated nonadder transitions giving another 420. With the unrestricted palette price floor, these fixed cuts imply \(36(1381+158.549707)=55,423.79\). Holding the remaining nonadder cost fixed raises this to 55,468.79. Each of the 14 full central MAIN rows costs at least eight independent new columns in each direction, so a 12–13 product round trip is impossible **at these cuts**. The two divider adder floors are 306 and 233. Savings beyond those limits require a change of state, time boundary or representation. This is not a theorem about every continued-root implementation.

Other scoped checks include the [three-clean-wire carry game](receipts/pebble_7_3_4.json) and a [nine-signal LIFT search](receipts/lift_census.log). The latter tested 9,416 normalized initial products, 3,136 retained pairs and 6,272 target assignments. No tested choice settled the final cubic dependency. The restriction on accessible signals matters.

## RQ4. One division, including the requested Padé experiment

### Accuracy and sharp segment count

Use a normalized coordinate \(h\) and a positive center \(M\). With \(z=\sqrt{h/M}\), the relative factor of the rational approximation is proportional to \(z(z^2+C)/(Cz^2+1)\). Taking \(C=3\) and the arithmetic midpoint gives Padé [1/1], with a cubic local error as proposed. Taking \(M\) to be the geometric midpoint and balancing the extrema by bisection gives a much better symmetric fit. Both can be written \(A+B/(h+c)\). If the desired scale is \(s/\sqrt h\), choose \(A=\lambda s/(C\sqrt M),\ B=AM(C-1/C),\ c=M/C\), with \(\lambda\) equal to one for Padé or chosen to balance the extrema. [The scan](receipts/pade_scan.json) compares integer stages against the exact modular reference. Segment counts cover both normalized octaves combined.

| Family | Grid | Failing x | Minimum slack in ticks |
|---|---|---:|---:|
| Padé 16 | F35, 4 guard bits | 2,249,148 | −127,315,178,684,416 |
| Padé 32 | F35, 4 guard bits | 1,364,869 | −15,695,657,983,232 |
| Padé 64 | F35, 4 guard bits | 112,417 | −1,049,045,762,048 |
| Balanced 64 | F25, exact division | 0 | 124,286,436 |
| Padé 128 | F25, exact division | 0 | 308,114,314 |
| Balanced 128 | F25, exact division | 0 | 342,259,946 |

**Thirty-six is sharp for contiguous, pole-free real one-pole pieces with a common lift.** For \(a<b<c<d\), use \(\mathrm{CR}=(a-b)(c-d)/((a-c)(b-d))\). Each nonconstant one-pole map is Möbius and preserves this cross-ratio. On disjoint strictly decreasing output intervals the minimum is attained by choosing successively the lower, upper, lower and upper endpoints. Expand for the final half-tick rounding. [Thirty-five disjoint witnesses](receipts/pade_obstruction.json) inside \(2^{18}\) to \(2^{20}-1\) each have minimum output cross-ratio strictly greater than the input value. Each requires a distinct internal breakpoint. A constant also fails on these disjoint intervals. Conversely, [36 geometrically placed segments](receipts/pade_36_real.json) have a certified lower margin of 39,652,318 ticks after allowing for the output rounding. This is a mathematical construction. The wire cost is a different question.

The second-round review caught an important scope issue. Coarse rounding can change the four-point obstruction. [Astra's independent rounded witnesses](astra/r2_pade.json) give at least 44 pieces at F24, 39 at F25, 37 at F26 and 36 at F27–30, for the enumerated exact-divider model. [A separate argument](astra/r2_taper_proof.json) gives at least 36 for the tested taper through \(g=18\). Arbitrary whole-turn changes with unbounded coefficients invalidate a blanket real-piece theorem.

### Physical QROM, divider and inverse

[Tapered search](receipts/taper_grid.json) found 29 numerically valid profiles among 72. [The emitter](research/one_div.py) includes normalization, coefficients, decision history, finite precision carries, offset, phase and full inverse. All four entries below are complete native Kickmix replays, one shot on each x. For each, the register, ancillas and unsigned phase were compared and the binary round trip checked.

| Actual design | Q | Mean products | Margin | Score |
|---|---:|---:|---:|---:|
| [Balanced 64, F26](receipts/single_minimax_64_F26_g16_u4.json) | 107 | 1,599.9972 | 14,564,249 | 197,456.75 |
| [Balanced 128, F25](receipts/single_minimax_128_F25_g18_u1.json) | 101 | 1,525.0040 | 52,704,128 | 177,200.16 |
| [Padé 128, F25](receipts/single_pade_128_F25_g18_u2.json) | 102 | 1,526.9992 | 71,052,504 | 178,961.18 |
| [Padé 256, F25](receipts/single_pade_256_F25_g18_u0.json) | 101 | 1,645.0078 | 186,125,917 | 188,496.89 |

For the best of these, QROM needs 126 products forward and 22 in erasure. The 404-product divider also needs 470 products on the way back. The register footprint dominates the score even if the arithmetic is improved. Round two independently regenerated the same Q101 binary and margin.

To test whether linear register compression alone could resolve this, [material_rank.py](research/material_rank.py) took 17,402 reachable witnesses. Let \(w\) be the largest simultaneous rank excluding the constant, \(t\) the rank of the union of required trace columns, and \(t_1\) the rank including the 22 raw input wires. Any two disjoint traversals exposing those columns require \(Q\ge w\) and at least \(t_1-22+\max(0,t-Q)\) products, even if all reverse entry wires are arbitrary nonlinear functions. Adding the palette price floor and multiplying by \(Q\) gives the minimum at \(w\), since \(t_1\ge t\) and the derivative is positive up to \(Q=t\) and beyond. The [witness file](receipts/material_rank.json) bounds the best of the 29 tested profiles by 59,132.98 if divisor, residue, segment address, scale and the specified high residue information must be accessible. Keeping the offset as well gives 84,802.18. Requiring only divisor and residue gives a weaker bound of 48,827.49. A nonlinear recoding or a traversal that omits the stated words remains outside this proof.

### Two other exact circuit trials

* [Shared feedback](receipts/vqk_feed1.json) absorbs the high-order correction into a perturbed divisor and uses 19 non-restoring rows with two low rounding choices. The fused operation uses 407 products. Eleven extra input bits survive, raising width to Q47. The complete circuit passed all x with 17,133,687 ticks of slack at 81,747.55.
* [A root-centered pole](receipts/rootpole_circuit.json) eliminates DIV1, DIV2 and the high-order stage together without a coefficient lookup. Put \(d=2q+1,\ r=N-16d^2\). The approximation \(U\approx-2^{28}r/(4N-r)\) leads to the MAIN numerator \(2^{27}+U\). Form \(D=(N\gg3)-(r\gg5)-\operatorname{bit}_4(r)\), \(V=-64r-1\), and emit 19 tapered sign updates. The complete circuit uses 1,334.5 expected products at Q66, with 65,227,683 ticks left and a score of 103,613.31. The simultaneous divisor and residue already require rank 38, or 51 with the retained root and scale. The reduced arithmetic was real, but insufficient to cover that width.

## Previously paused #64 and #65 experiments

The user subsequently reopened these lines. The separate m8 and m9 work was excluded throughout. Both ongoing specialists received the same CPU, directory, memory, cleanup and no-upload limits.

### #64 at Q36

The [short CR tests](receipts/frontier64_cr.json) include a passing full-precision control and 15 unsuccessful short, extra-tail or idealized choices. [Seventeen DD screens](receipts/frontier64_dd.json) also failed at the recorded selectors. The negative LP certificates apply to the given lifts. Where the first four values are postponed the relaxation is explicit. They cannot establish a full-domain pass.

The [DD7 divider pair](receipts/dd64_kernel.json) is executable. DIV1 uses \(124+135\) products, DIV2 uses \(122+123.5\). The pair saves 63 products against cube3's corresponding total. Merely marking the exceptional inputs by fixed low flips did not suffice. [An address-dependent reversible encoding](receipts/dd7code.json) fixes the small cases and leaves 66,485,981 ticks at \(x=844\). It uses 7 forward and 22 inverse products.

[The first complete Q36 DD7](receipts/dd64_q36_v1.json) passed all 3,133,452 legal x in native Kickmix. Its 37,919 operations scored 94,637.20255. Its expected 2,393.54296875 products include 495 in the small correction, 431.66015625 in the square rows and their inverse, 112.3828125 in LIFT and 72 in RECOVER. This is the actual cost of this implementation. The simple code can be improved. This does not constitute a lower bound against DD7. The [two-clean inverse tests](receipts/two_clean.json) include lengths 4 through 12, constants and repeated source bits. A 12-bit inverse at two clean lines costs 21.58203125 in the tested recursive schedule.

A second implementation of DD7 removes the second pass over the triangle. On the nine-bit accumulator use the factor \(171=3^{-1}\pmod{512}\). The earlier experimental code had a comment naming 341, which actually represents the negative inverse. I verified the transformation directly on all 512 possible values. If \(Q_4\) denotes the truncated diagonal sum including its signed cubic and fixed term, form \(A=8(171L\bmod512)+Q_4\bmod4096\) in the twelve-bit accumulator. Then
\[
  \lfloor(3A+1)/8\rfloor\bmod512 = (L+\lfloor(3Q_4+1)/8\rfloor)\bmod512 .
\]
This identity avoids moving the factor 3 through a floor. If \(a,b,c\) are the low three bits, the increment entering the high product is \(c+\mathrm{maj}(a,b,c)\). After measuring the low positions, the forward chain uses them for subsequent carries and copies. Its inverse regenerates the low fragment before a two-clean carry repair. For adjacent old bits \(a,b,c\) and prior carry \(d\) the two-step carry over GF(2) is
\[
 d+(a+d)(b+d)+(1+a+d)(b+d)(c+d).
\]
Both the quadratic and cubic pieces must be paid. A local sign check caught an omitted quadratic during development. The [corrected unit tests](receipts/dd_tri.json) cover every 12-bit input and its inverse. The product chain costs \(9+15.453125\) excluding regeneration of the low fragment.

[The complete second circuit](receipts/dd64_q36_v2.json) has 33,319 operations at Q36, 2,083.91015625 expected products and **83,490.94164** points. All legal inputs passed. The entire modular phase array has the same SHA-256 as version one. This saved 309.6328125 expected products in the DD implementation. The triangle alone still takes \(65+126.29296875\). A further change to the live accumulator is essential for this approach.

[An additional cut test](receipts/dd64_rank.json) bounds the second DD7 design even with free cleanup. On the recorded interfaces the six XOR rows alone require 128 products across both directions. The full sequence through modular scaling, coefficient loading, triangle, rescaling, LIFT and RECOVER requires at least 213. Holding the non-correction arithmetic at 1,282.5 and the observed phase price at 235.272342 gives a floor of **62,307.80** for that implementation. The proof assumes no unlisted nonlinear state across these cuts. Reassigning the accumulator, changing the interface or changing the arithmetic outside this block can invalidate the comparison.

### #65 scale folding

**A new carry-based classifier did save one product.** The stand-alone FOLD_K cost fell from 13 to 12 in `key1`. The [full replay](receipts/vqk_key1.json) scored 60,705.817997, Q36, 1,450.5 expected arithmetic products with 33 arbitrary rotations and the same 61,689,477-tick margin. The [independent sign proof](work/key1/output/measurement_proof.json) and [full-domain check](work/key1/output/domain.json) both passed. The unconditioned count fell by one, so the model-to-model saving is exactly 36 points.

At the last inverse DIV2 adder, let the oriented dividend bit be $B_i=D_i\oplus1\oplus D_{17}$. For the addend with odd leading low bit, $c_1=B_8$ and $c_{j+2}=\mathrm{maj}(c_{j+1},v_j,B_{j+9})$ for $j=0,1,2$. These three products already exist in the inverse. Preserve them across the boundary. The first projection separates the two exceptional classes on x through 63. Its two sides contain 132 and 123 of the 255 saturated cases. The short branch takes the product of two affine masks on the 25 original signals plus three carries. Retire $c_4,c_3$ in descending order by subtracting the previous carry and paying the remaining product with a conditioned CZ. The other branch needs only $c_2$. Drop that carry after removing the initial projection. All three are erased before the dividend changes again.

[The masks](receipts/leaf65_2b_hit.json) came from [an exhaustive split search](receipts/tree65_c1.log), a [filtered first-branch search](receipts/leaf65_h03b.log), the [affine side search](receipts/leaf65_h1a.log) and [a final rank-one solve](receipts/qfit65_h1b.log). The first 25-bit search found 364,592 split expressions. With one additional carry the corresponding count was 2,859,364. The cofactor search was restricted to promising sizes. The successful split has an affine side of 51 rows and a complementary fitted side of 72. [The integration code](research/foldkey.py) keeps the inverse time order explicit.

[Marker scans](receipts/ride65_variants.json) attempted to embed the high scale class in three retained low DIV1 wires. At the fixed cube3 angles, even granting both values for the last MAIN decision left unavoidable errors. [Inverse marker transport](receipts/unfold65.json) showed why sign wrap in the truncated rows can turn a local low-bit difference into a large change. [The scale-8 experiment](receipts/scale8_alias.json) also required incompatible exceptional masks. These are counterexamples for the tested encodings.

### Continued-root fractional precision

Reducing the regular remainder from five fractional bits to four leaves the first six steps unchanged. With \(r\) the concatenation of the root and the first seven complemented signs, the next eleven digits use a fixed operand. At step \(j\) use \(p=j+1-F\), main addend \(r\gg p\), and adjacent bits at \(p-1,p-2\). The selected carry is one or the other according to the current sign and a reference. When those adjacent bits coincide, the choice is irrelevant. [The direct comparison](receipts/fz65_scan.csv) exactly reproduced the parent dividend, P values and phase margin in its control run. The best straightforward F4 case changes 948,965 dividends and has 543 errors at the parent angles. Even assigning the better of the two U0 values separately to each input leaves 126 errors.

[An expanded search](receipts/profiles65_4.log) enumerated 2,834,352 effective reference assignments across all 16,384 leading denominators. This covered 602,888,282 input and setting pairs after suppressing duplicate choices. For fixed angles, per-denominator choices, and either low bit at each x, four denominator groups still fail. The [group results](receipts/frac_4_class.json) state the modeling assumptions. The alternative [precision-entry](receipts/fz0_hybrid.csv) and [precision-exit](receipts/fz_taper.csv) tests cover 109 and 360 schedules. The most promising last-step change has two optimistic errors at the original angles. Its [refitted numerical LP](receipts/fzedge_lp.json) reaches 42,501,907 ticks only with individually chosen low decisions. The simple fixed and untapped masks have negative optimal margins. No gate saving was credited for the ideal row choices.

### Six-product restoration of the second carry

The arithmetic state at the entrance to MAIN depends on a carry \(C=(U\gg8)-(P\gg7)\). The second bit of \(C\) is measured to save a line. Its inverse must rebuild the bit and pay the sign. [The first seven-product solution](receipts/vqk_key2.json) was found by splitting on U7, solving the low side with two hidden products followed by a rank-four quadratic, then solving the other side on the exposed product columns. I further changed the coordinates before the split. [The second search](receipts/one2.log) found a six-product implementation. For the five least-to-most significant folded digits of the high word let \(x_0,\dots,x_4\) denote the input bits, and let \(x_6=C\bmod2,\ s=U_7\). First XOR \(s\) into \(x_3\). On these new coordinates use the following equations over GF(2).

\[
\begin{aligned}
 a&=(x_0+x_1)x_3, &
 b&=(x_1+x_2)(x_4+a), &
 d&=(x_2+x_6)(x_1+x_2+a),\\
 f&=x_1+x_3+a+d+(x_1+x_2+x_3+x_4+x_6+a)(x_1+x_3+b),\\
 g&=x_2+x_4+x_6+a+b+(x_2+x_3+x_6+a+b)(x_1+x_2+x_6+d),\\
 C_1&=f+(1+s)g .
\end{aligned}
\]
Restore the projected input after the last gate. The [emitted program](research/carry6.py) holds only four hidden products at once and erases their measurement signs while their controls are still live. The independent Boolean check compares the combined expression on all 523,267 admissible expanded words, then the domain check confirms the same four out-of-support exceptions remain unreachable. The complete oracle visits 447,324 P values and 113 carry addresses.

### Joint result of the reopened #65 work

[Neon's END follow-up](neon/follow_end/REPORT.md) streamed the even terms backwards for residue zero, reused the scale-nine predicate to undo the scale code, changed the inverse q18 schedule and implemented the second scale test by an affine split with a conditioned cubic phase. Digit creation, classification, rotation routing, undoing the classification and inverse digits now take 8, 9.5, 102.5, 0 and 14.5 products. Together with the six-product recovery and carry-based FOLD_K, [key3](receipts/vqk_key3.json) uses 1,444.5 products.

[Astra's NORM follow-up](astra/follow_norm/FOLLOW_NORM.md) preserved the forward encoding. On the way back, it uses four binary scale digits and three pair products alongside seven records. At a controlled swap between data bits \(y,z\), XORing the same endpoint into a record on both sides accumulates exactly the product of the switch control and \(y\oplus z\). This allows most erased scale bits to be corrected by Z and CZ. The last required prefix is reconstructed only on the union of two independent outcomes, with probability \(3/4\). The nested outcome is explicitly enumerated by the extended local sign checker. NORM now costs 52 forward and 42.75 backward.

[The joint key4 circuit](receipts/vqk_key4.json) preserves the 61,689,477-tick margin. Its ledger is 94.75 NORM, 70 ROOT, 18 CENTRE, 324.5 DIV1, 12 FOLD_K, 243 DIV2, 84.25 FIVE, 29.75 LIFT, 6 RECOVER, 83.375 BM_HEAD, 263.875 BM, 78.25 BM_TAIL and 134.5 END. The total is 1,442.25 products. [The sign check](work/key4/output/measurement_proof.json) covers all eight exceptional branches, including the new nested control, and [the modular check](work/key4/output/domain.json) covers all x. Both independent clean rebuilds produced the same hash.

### Replacing two endpoint digit programs

The local one-shot scores went from [60,409.0127](receipts/vqk_key4.json) to [60,372.8957](receipts/vqk_key5.json) to [60,336.7988](receipts/vqk_key6.json). Two previously distinct five-product circuits now take four products each. This improves the restricted schedules in the Neon follow-up by moving the last phase repair across a register boundary. The original reported exclusions for its restricted search are compatible with these results.

I formed truth tables for `w23` and `q19` with 48 attainable addresses each. Over both, [3,047,982 first- and second-product choices](receipts/prefix65.log) left 130 possible pairs per table for an affine plus quadratic finish. I permitted one operand to be measured or overwritten early. A quadratic form of alternating rank at most four needs at most two XOR-AND products after removal of its linear and constant terms. [The resulting search](receipts/switch65.json) found 44 choices per digit. None of the tested immediate measurement orders was sufficient. The search for phase identities then admitted Z and CZ at specified later cuts.

* In [the forward program](research/pulse65.py) write \(x=(q21,q20,q19,q18,q17,w22)\), with indices starting at zero. Form \(A=(x_0+x_1+x_2)x_3+x_3\) and \(B=(x_0+x_2+x_3)(x_2+x_4+x_5)\) over GF(2). Measure q18. Its released position takes the output linear terms and the two final products. The part \((q21+q19)(q19+q17+w22)\) of the sign for B can be paid immediately. The remainder is \(q18(q19+q17+w22)\). Pay it in two pieces upon restoration of q18 and q19. A is quadratic after q21 has returned. [Four possible certificates](receipts/endpoint65.json) survived this broader schedule.
* In [the inverse program](research/pulse2.py) write \(J=w22\). Compute \(A=J+w24(w23+w25)\) and \(B=J+(q18+w21+J+w23+w24)(J+w23+w25)\). XOR two products and four linear terms into J to obtain q19. First measure \(A+B\) and use the still-live A in three CZ terms. Then measure A. The final parts of the two sign corrections are \(w22(1+q18+q19+w21)\) and \(w22\) respectively. Both are free when w22 reappears in the MAIN inverse. [The four successful schedules](receipts/extend65.json) include the complete term lists.

The old END total of 134.5 falls to 132.5, split into 7, 9.5, 102.5, 0 and 13.5 for the five substeps. The [full branch proof](work/key6/output/measurement_proof.json) covers the time displacement. Both programs leave every numerical selector unchanged.

### Sharing the carry cofactor with the lift

[The joint inverse](research/jointlift65.py) replaces 6 products in RECOVER plus 3 in the initial LIFT reconstruction with **8 total**. Its [full native replay](receipts/vqk_key7.json) passed at 60,300.832806. The label RECOVER now includes both high bits, so its value in the ledger goes up to 8. LIFT drops from 29.75 to 26.75. Including the 84.25-product triangle, the combined correction cost is 119. That is a 7.75-product improvement from #69.

[The expanded cofactor search](receipts/allcarry65.log) tested 7,935,844 projected networks. Forty gave the six-product low carry. Restricting the follow-up to the first three intermediates or the final difference did not expose a cheaper low lift digit. Four cases did when I also offered the temporary **base**. The first successful case is index 12 in [the certificate](receipts/allcarry65.json). Let \(x_0,\ldots,x_4\) be the folded high digits, \(x_5=c_0\), \(s=U_7\) and \(c_1\) the recovered bit. The projection used for the base and difference adds s to digits 2, 3 and 4. In the original coordinates and with \(f=x_4+c_0+c_1\),
\[
 h_0=f+(x_3+c_0+c_1)(x_2+c_0+\mathrm{base}),\qquad h_1=f+x_4(c_0+c_1).
\]
Use the future high sign position to hold the base. The other future sign temporarily holds the difference. Accumulate \(c_1=\mathrm{base}+(1+s)\mathrm{difference}\), erase the difference, and write \(h_0\) while the base is still live. The reverse of the base construction can then release three auxiliaries and the sign position. Write \(h_1\) there. This uses six places including the carry output at peak. The independent all-domain check covers every reachable P. The same four unreachable words recorded for the previous decoder remain excluded by actual reachability.

### Shorter fourth step in the MAIN tail

The previous emitter computed two approximate carry-ins by scanning a virtual low position at suffix steps 3 and 4. In the first new screen I replaced each one separately by either carry value. At step 4, using the first discarded bit of the odd divisor missed 13 x at the previous angles. Even assigning the better low numerator bit independently at every x left a miss of 24,236,703 ticks at x=1,571,686. [The control test](receipts/mux65.json) explains why simply deleting the old gates fails.

I kept the third step as it was and changed the fourth. For each x there are two angular constraints, one for each possible low numerator bit. The first screen retained all rows close to either boundary. Then [a reweighted linear program](research/soft65.py) penalized violations on the less favorable option while maintaining a hard margin on the better one. Reducing the number of mandatory choices matters because only 163 independent XOR columns are available. At each iteration I selected independent rows, fitted an XOR, and solved again with the resulting discrete decisions. [The full fit](receipts/soft65_129.json) reached a minimum slack of 49,322,830. A separate [pivot exchange search](receipts/air4_search.json) screened 31,999 distinct masks and improved it to [49,557,680](receipts/air4_winner.json).

The smaller adder changed both the endpoint words and the flags encoded by its final residual. I fitted a new high-scale classifier. The first test keeps 128 of the 255 cases and contains all 63 positive cases. [The second test](receipts/stump65_air4_winner.json) uses an affine base plus the product of a splitting parity with a quadratic form. Its three nonlinear controls are independent, so one conditioned CCZ repays the last cubic term. The generator expands the polynomial independently and checks every one of the 255 choices.

| Measurement | key7 | key8 | key9 |
|---|---:|---:|---:|
| BM tail, forward | 36 | 35 | 35 |
| BM tail, inverse | 42.25 | 40.75 | 40.75 |
| Whole-oracle expected arithmetic | 1,439.25 | 1,436.75 | 1,436.75 |
| Rotation equivalents | 235.521421 | 237.012613 | 236.980952 |
| Expected score including one direct T | 60,300.771168 | 60,264.454080 | 60,263.314278 |
| Full local single-shot score | [60,300.8328](receipts/vqk_key7.json) | [60,264.5922](receipts/vqk_key8.json) | [60,263.3905](receipts/vqk_key9.json) |

Thus only 1.040469 of the 2.5 arithmetic products saved survive the precision charge, using the final calibrated word. [The key9 domain check](work/key9/output/domain.json) and [the measurement proof](work/key9/output/measurement_proof.json) verify the full circuit. For key9 the active angle face has 34 support rows and 27 positive dual multipliers. The rational upper bound is \(98390584012523/1985375\) ticks. Minimum absolute slack occurs at \(x=1,799,127\), while the tightest relative error occurs at \(x=27\).

The subsequent [third-step screen](receipts/third65.json) used 17,559 real input rows and fitted the subset where toggling the low bit does not affect the word. Even those immutable rows cap the all-direct case using the second discarded digit at step 3 and the first at step 4 at 33,050,075 ticks to the nearest integer. Another promising affine selector missed only ten cases before refitting, but its immutable-subset LP is infeasible. These are restrictions on specific words and fixed whole-turn lifts.

### Further exclusions for the square correction and shift

[The correction sweep](receipts/bias65.json) tested 13 signed offsets per x, 40,734,876 pairs in total, under the key7 phase calibration. It verified the sign, the two lift values and the carry address. Even with the optimistic low decision per x, replacing any one of the four low row controls by an affine function of the twelve folded digits fails the necessary linear equations at zero margin. Retuning other controls can change this conclusion.

There is also a small [rank certificate](receipts/biasdir65.json) for the first addend alone. In coordinates \(a,b,D,B,A,s\), let \(M=AD+2AB\) using ordinary integer weights. Its contribution including the original bias is \(N=12+a+2b+M-s(1+2M)\). Offer all 64 tested integral shifts of the bias and all 128 affine conditional negations, and allow the two low bits of the source and carry-in to be exchanged arbitrarily. Their XOR is the parity of the signed addend, a new nonlinear direction over the affine inputs. On rows with odd sum they must differ, so the upper seven positions of the eight-bit addend are fixed. The parity direction has become constant on that restriction. At least three more independent directions are needed there in every tested case. This gives a four-product lower bound on forming that exact addend on all 64 Boolean tuples. It is not a bound for joint transformations of the low rows.

A wider NORM search allowed one product to update an arbitrary parity of data destinations, \(v\mapsto v+a m(k)(b^\top v)\), provided \(a^\top b=0\). [The search](research/arc65.cc) tried to replace short groups in existing words or repair approximate ones. On a segment where the discrepancy has column rank r, an r-product completion must lower the rank at every step. A separating functional \(\lambda\) obeys \(\lambda^\top a=1\). On each nonzero class projection \(\lambda^\top D_k\), solve \(b^\top X_k=\lambda^\top D_k\), where \(X_k\) is the map at that cut. [The run](receipts/arc65_1.log) visited 599,123,744 nodes across 1,844,271 segment trials, including 281,506 trials that reached their budget. It found no replacement. This experiment is incomplete as a global minimality proof.

### Additional phase code and sign checks

A local three-level rounding code used two coarse positions, two fine positions and three signed weights \(+1,+1,-1\) modulo four. This needs no full-word radix conversion. [All 972 tested assignments](receipts/trit65.json) had negative numerical bounds on the screening rows with the key4 arithmetic. The best fully separated fixed-label assignment still had a negative margin. [The MAIN projection study](receipts/highcut.json) found 22,849 reachable states at the cut just after the thirteenth-place update. Of the 1,023 nonzero parities of the ten-bit residual, only the sign alone separates the next missing quotient digit conditional on the divisor. A small degree-four formula with more inputs is possible in principle. A low reversible cost does not follow from the degree.

Three other exclusions have limited scope.

* [The terminal MAIN data](receipts/leafmain.json) give the worst signed slack for each choice of two final quotient bits per cell using only the five low residue bits and three divisor columns. Of 256 cells, 200 occur. Even at zero required margin, the low bit, the next bit and their XOR are forced on 164, 196 and 168 cells. Each partially specified function has minimum multilinear degree four in [the exact test](receipts/leafrank65.json). A three-product program can expose at most one independent degree-four term. Some nonzero linear combination of two outputs would cancel it. Hence at least four products are needed in this local model even if all legal choices on the other cells are available.
* [The adjacent-row test](receipts/adjacent65.json) grants simultaneous access to all carry columns from as many as three following inverse rows. At 12,288 independent synthetic input patterns, no fourth or higher carry of the original row is in their cubic span together with the common data. This rejects a universal three-factor sign identity on those interfaces. It does not impose arbitrary-input constraints on a specialized oracle.
* [The fixed-label elimination search](receipts/clean65.json) and [the changing-basis test](receipts/span65.json) examined the post-shift NORM records. Starting with x, permitting an adjacent-pair CCZ times any retained affine flag, and saturating all free quadratic repairs reaches \(P_2,a_2,b_2\) and then stalls. This rules out that simple scheme on the tested records. It leaves alternate records, non-adjacent terms and conditional reconstructions open.

## Verification notes and limits

The originally requested Opus pass did not supply the recurrence work. At the user's direction GPT 6.3 Astra max performed the two recurrence rounds and Gemini 4 Neon xhigh performed the two phase and arithmetic rounds. Their findings were subjected to local emitter replay or classified as partial experiments. The independent targets and cost calculations above use the official contract. No Kaggle upload was made.

One early unbatched #69 auxiliary proof reached 605,204,480 bytes RSS. One separate WSL reference sizing test reached 496,744 KiB, also above 500,000,000 bytes. Both exceptions are recorded in [RESULTS.json](RESULTS.json). Windows work thereafter used bounded batches and a hard working-set ceiling. Official WSL replay used a 960 MiB address-space limit, two workers and a memory-controlled scope. The three cube3 official peak values are in [the audit](receipts/audit_cube3.json). An earlier run for adapt1 ended under a smaller swap allowance and was rerun to a clean verdict. Q35 required disabling an optional reaction-depth diagnostic to stay under the address cap. These changes did not modify the official verifier or the submitted gates.

## Connecting the experiments to a complete phase oracle

The follow-up discussion [Publicul de 58K](t3-thread://v2/2789739d-5922-4c64-978a-f203996c5e23/f6588430-c942-47dc-960b-a326813d7464) proposes combining different normalizations, table encodings, odd divisors and phase alphabets. I treated its estimates as hypotheses. In the following experiments a surviving configuration specifies the whole path from x to an angle, through the inverse and back to the original 22-bit register. A component price only enters a total when its neighbors actually use that component's encoding. In particular a shorter divisor can increase the precision required of its input, a lower rotation count can increase the price of each rotation, and a measurement that frees a qubit can create several later sign obligations.

### A 24-bit forward projection with a 23-bit inverse

This was the first change in this series that took the measured local score below 60,000. It uses the disagreement between the two traversals of MAIN to make one more clean carry available at the four expensive leading rows.

Let \(d=2q+1\), \(R_{16}=2^{27}+U-3d\,2^{17}\), \(y_t=[R_t\ge 0]\), \(R_{t-1}=R_t-(2y_t-1)d\,2^t\). On the admitted inputs \(y_{17}=1\). The forward computation still uses a projection modulo \(2^{24}\). It writes the difference of two consecutive signs into a change of complement frame, adds the shifted positive divisor, and extracts the quotient digits. Its high column is expensive to restore when only two temporary wires remain.

On the return path only the residues modulo \(2^{23}\) are required for those additions. At this modulus the most significant single-bit toggle commutes with every fixed addition. Keep position 22 uncomplemented while the lower digits are complemented by the current orientation. Reconstruct the four changes of orientation from position 22 and a short prefix of q. The census in [wildcells.json](receipts/wildcells.json) covers all 3,133,452 original inputs and yields 22,849 distinct input pairs \((q\bmod128,U\gg12)\) at this cut. The four maps use 32, 54, 54 and 56 admitted addresses in descending order of t. Their minimum degrees in these coordinates are 5, 5, 4 and 5. The [Boolean search](research/wildmc.cc) uses three hidden products and factors the remaining quadratic on the expanded coordinates. The emitted programs for t from 16 to 13 take 4, 4, 4 and 5 products. These costs are upper bounds. The degree lower bounds apply to these particular interfaces.

Four further changes are needed for this projection to work.

1. The last carry that used to feed column 23 can still have an outstanding measurement. Its value is quadratic when the previous carry and the restored column are live. Pay each sign there, before discarding the corresponding operands.
2. Write \(g_{16}=y_{16}\) and \(g_t=y_t\oplus y_{t+1}\) for the other three rows. Each \(y_j\) is the XOR of \(g_j,\ldots,g_{16}\). For every endpoint measurement still owed, put a conditioned Z on both sides of each applicable change of frame. Their combined exponent repays the original digit even though that digit never occupies a dedicated inverse register.
3. Three of the original rounding taps have no representative in the new inverse. The [projection check](research/wildspan.py) tests the missing columns. I removed them, [fitted the remaining tap choices and angular coefficients](receipts/window0.json) and [resynthesized the exponent classifier](receipts/stump65_window0.json) from those new output words. The nominal selector has 73 taps. The final minimum slack is 47,144,902 ticks at x = 1,535,169. The rational upper certificate for these fixed phase labels is \(275035877368316/5833841\) ticks. It is local to this label choice.
4. A final refinement [uses the w22 transition itself](research/wildjoin.py). With active pivot p and \(p'=p\oplus w22\), two conditioned Z gates supply \(m(p\oplus p')=m\,w22\) in the sign exponent. Two CZ gates do the same with an extra unchanged linear factor. This covers the two endpoint signs and a remaining low-digit tap. Three clean wires are available to synthesize the change itself. Relative to explicitly recovering w22 in the asymmetric version this removes a conditional half product.

| Circuit | MAIN in both directions | Total expected products | Rotation equivalents | Expected score | All-input local vqk |
|---|---:|---:|---:|---:|---:|
| [key9](receipts/vqk_key9.json) | 423 | 1,436.75 | 236.980952 | 60,263.3143 | 60,263.3905 |
| [key10](receipts/vqk_key10.json) | 415.75 | 1,429.5 | 237.313624 | 60,014.2905 | 60,014.1374 |
| [key11](receipts/vqk_key11.json) | 415.25 | 1,429 | 237.313624 | 59,996.2905 | 59,996.4335 |

The row at t = 13 moved from BM into BM_HEAD. The table adds all three MAIN intervals on each build. Direct T stays at one and Q stays at 36. Of the 7.75 arithmetic products saved, the change in phase slack spends 0.332672 equivalent. The total expected gain is about 267.02 points. [The independent all-input sign proof](work/key11/output/measurement_proof.json) has zero residual signs for all eight assignments of the exceptional overflow outcomes. [The separate residue and phase check](work/key11/output/domain.json) has zero selector mismatches, zero phase differences and clean scratch. [The rebuilt Linux circuit](work/cleanlinux_key11/linux_roundtrip.log) gives the same local score as the original.

### Rotation density, with an explicit 31-rotation code

[The integer grid sweep](receipts/wildref.json) takes the nearest point to the official target, before any arithmetic error. B is the number of phase bits, with the three largest phase bits treated separately. These figures count the arbitrary part of the price only.

| B | R | Failures | Minimum slack in ticks | Rotation price |
|---:|---:|---:|---:|---:|
| 33 | 30 | 555,986 | −452,269,242 | infeasible |
| 34 | 31 | 0 | 84,668,825 | 218.873397 |
| 35 | 32 | 0 | 352,811,705 | 216.914729 |
| 36 | 33 | 0 | 487,061,114 | 221.749171 |

I found a [concrete signed palette](receipts/wildpalette.json) with 31 arbitrary rotations. Put \(a=(0,8,15,16,17,19,22,44)\). The sums of four distinct coordinates cover every integer from 39 through 102. In units of \(2^{-35}\) turn take the first four weights \(-(2^{29}+a_i-16)\) and the last four \(+(2^{29}+a_i-16)\). Complementing the first four selection bits in a four-subset turns its sum into an ordinary integer from 0 to 63 with no coarse part. This gives all six low positions on the central class. The rest of the code uses 23 ordinary weights for bits 6 through 28. For each of the other signed coarse classes, choose the label that minimizes the distance to the six-bit target. A T phase for bit 31 restores the signed wrap in addition to the usual T at bit 32. The [encoder](research/wildpalette.py) verifies the sum and the modular result separately for every x. With perfect upstream labels the minimum slack is 352,811,705 and the arbitrary phase price is 209.937356.

In the complete corrected Padé calculation below, R32 and R31 have the same minimum slack. The latter saves 7.193 arbitrary equivalents, adds one direct T and requires a further 502 forward and 37 inverse products for the 9-to-8 encoder. The transfer cost would have to fall below 6.943 products to win at fixed width and the same slack. That threshold applies to this comparison only.

### A single division with numerator feedback and an ANF table

The [word experiment](research/wildpade.py) and [gate implementation](research/wildemit.py) use four binary octaves per coarse step. For \(j=\lfloor\log_2 x\rfloor\), let \(p=\lfloor(21-j)/4\rfloor\), \(l=21-j-4p\) and \(q=x\,2^{4p+l}\). The address contains the two bits of l and six bits immediately below the leading one of q. The within-bin value is \(\delta=q-C\), where C is the midpoint. The numerator and denominator share this signed difference. A table gives the rounded value \(A=2^{30}512/\sqrt{C/2^l}\), its slope scale \(B\) and \(J=\operatorname{round}(2^{14} B/(4C))\). Each coefficient is rounded directly from the defining expression using integers.

For the 12-bit divisor take \(d=\lfloor(4C+3\delta+2048)/4096\rfloor\) and \(e=4C+3\delta-4096d\). The emitted circuit uses \(B'=B+\lfloor(-Je+8192)/16384\rfloor\) and
\[
Y=\left\lfloor\frac{A+\lfloor -B'\delta/d\rfloor+8}{16}\right\rfloor,\qquad w=Y\,2^{2p}.
\]
Negative half cases of the feedback are rounded toward positive infinity here. The original numerical grid tests the opposite tie convention. Both were scored independently, and the emitter is checked against its own precise convention. The integer product primitive is one signed row per digit with an exactly removable low zero. All 22 quotient decisions use the same odd-or-even d. There is only one divider.

* [128 coefficients sets](receipts/wildpade_7_12.json) at 32 addresses per octave fail on 128,371 inputs even with the long divisor in this grid. The midpoint form and the allocation of segments matter.
* [256 sets](receipts/wildpade_8_12.json) at 64 addresses per octave pass with the long divisor. Direct truncation to 12 bits fails on 1,930,150 inputs. Feedback with four guard bits restores a positive minimum slack of 121,446,083. The other grids are [256 with 13-bit divisors](receipts/wildpade_8_13.json), [512 with 12](receipts/wildpade_9_12.json) and [512 with 13](receipts/wildpade_9_13.json).
* The lookup [uses a Möbius transform](research/wildanf.py) over GF(2). Loading all nonlinear address monomials needs \(2^k-k-1\) products in this construction. For deletion, measure the data wires and form the low half's monomials once. Stream the high half in depth-first order. Every term in the measurement sign becomes a conditioned CZ, Z or sign flip, then the temporary products are erased. This gives \(4+11=15\) products for k = 7 and \(11+11=22\) for k = 8. The 22 is the price of unloading. It appears together with 247 forward products in the same eight-bit table.
* A dirty-word alternative such as [SelectCopy](https://arxiv.org/abs/2605.20334) needs the auxiliary dirty words in its own resource model. Fourteen or fifteen untouched low input bits alone do not furnish even one 30-bit word. This observation leaves other lookup layouts open. Likewise [conditionally clean ancillas](https://arxiv.org/abs/2407.17966) require a control on which the promised state holds when each gate executes.

| Real, round-tripped binary | Q | Expected products | Direct T | R | Measured local score |
|---|---:|---:|---:|---:|---:|
| [Padé with feedback](receipts/wildemit_R32.json) | 190 | 2,175 | 1 | 32 | 455,820.9400 |
| [Same arithmetic with the binomial palette](receipts/wildemit_R31.json) | 190 | 2,714 | 2 | 31 | 556,911.8128 |

Both simulations restore x, clean all other qubits and agree with the predicted phase on every legal x. The 2,175 products are 210 for normalization, 38 to prepare divisor and residue, 269 for the table, 300 for feedback, 600 for the other signed product, 528 for the division, 60 for the offset and 170 to shift the phase. This explicit schedule stores several large words simultaneously. It gives a reproducible counterexample to adding the proposed component discounts while leaving those costs out. It gives no universal lower bound on Padé.

### Smaller odd centers, the real denominator and the Wallace tree

The report's polynomial in \((N-c^2)/c^2\) and a continued root have different error variables. The [continued-root experiment](research/wildcr.py) actually propagates the error of the computed root. Let \(N=4^k x\). With the 7-bit prefix \(q_7\) and scaled signed displacement \(D_7\), set \(a=7-m\), \(b=q_7\bmod2^a\), \(q_m=q_7\gg a\). Then
\[
D_m=D_7+(2^a-1-2b)2^{17},\quad d=2q_m+1,\quad P=\lfloor 2^{m+2}D_m/d\rfloor .
\]
This change of center is exact for the stored displacement, including its rounding error. It changes signs and wire positions only. It also exposes a missing cost in treating the earlier root savings as independent. The leading root work still has to resolve the next one or two digits in the continued root. This version shares the same precision prefix with both narrower alternatives.

The square is formed from \(a'=P\oplus(P\gg31)=|P+1/2|-1/2\), using its retained triangular columns, a rounding offset and a high cubic or quartic correction. The quotient is \(Y=\lfloor 2^m(2^{27}+2P+H)/d\rfloor\), followed by the rounded shift \(w=\lfloor(2^kY+1)/2\rfloor\). The [CR6 sweep](receipts/wildcr6.json) and [CR5 sweep](receipts/wildcr5.json) evaluate 120 arithmetic settings each at two grid widths. The best R32 margin on the first CR6 sweep was just 3,709,098 ticks, costing 246.355884 arbitrary equivalents. It is unsafe to import the ideal-grid price of 216.914729 into this calculation.

A [joint LP](research/wildcrfit.py) refits the phase on the exact integer labels. The [CR6 fit](receipts/wildcrfit6.json) closes 13 errors with a six-bit cubic address. Its margin is 102,269,608 ticks. The [CR5 fit](receipts/wildcrfit5.json) closes 66 errors for the smaller of the emitted quartic tables with a margin of 56,665,506 ticks. Each fit contains the active rows and rational dual.

In the [physical Wallace tree](research/wildwall.py), the majority is \(d\oplus(a\oplus d)(b\oplus d)\). Each carry therefore costs one product when written on a clean line. The tree preserves the necessary operands and erases each product via measurement and a quadratic phase when unwinding.

| Full circuit | H.O. table with inverse | Triangle | Compressors | Accumulate with inverse | MAIN with inverse | Q | Measured local score |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CR6](receipts/wildwall6_0.json) | 65 | 56 | 78 | 56 | 378 | 262 | 526,008.7412 |
| [CR5](receipts/wildwall5_2.json) | 539 | 90 | 102 | 56 | 324 | 328 | 808,022.5192 |

Both pass all 3,133,452 values, including the two uncomputation checks and phase comparison. The inverse products of the triangular and Wallace blocks are exactly zero. Their live controls account for much of the width. Even granting free compression of that width to 36 while preserving these product counts, the respective prices remain above 72,000 and 88,000. A new small-space schedule has to change both the arithmetic count and liveness.

The [odd-tail enumeration](receipts/wildref.json) proves the stated sign recovery for odd initial remainders strictly inside \((-d,d)\), an odd divisor and no incoming data bit. It checks 3,040, 12,224 and 49,024 odd states at m = 5, 6, 7. Admitting the even states as well causes 3,072, 12,288 and 49,152 wrong sign recoveries respectively. The leading quotient rows consume real input bits. The odd-tail identity cannot be propagated across that boundary without accounting for those bits.

### How long the freed qubits actually stay free

The ordinary two low mantissa bits and the scale occupy 14 states. The [full input census](receipts/wildref.json) gives **15** in the production normalizer. The three exceptional normalized words have low residues 1, 3 and 1 at scale 8. This matters when an encoding is reused in the next stage.

I searched the six original Boolean coordinates for a reversible 4-bit code. Let \(a,b\) be the low mantissa bits and \(u,v,w,t\) the low-to-high scale bits. Apply these steps in order, evaluating every expression on the current registers.

1. Change \(u\) to \(u\oplus b\), then \(b\) to \(b\oplus a(u\oplus t)\).
2. Toggle \(v,t\) by a. On this support \(a=v(t\oplus b)\), so a can be measured and its sign repaid with CZ.
3. Toggle \(t,b\) by w. Now \(w=tb\) can be measured and repaid in the same way.

The [complete address map](receipts/wildpack.json) distinguishes every live input combination. The [full implementation](research/wildpacked.py) costs one product to pack and three to unpack on each traversal. The first low pair is needed again in the **second** continued-root update. The measured ROOT peak falls from 35 to 33 and CENTRE from 36 to 34. DIV1 and the later stages still reach 36. [All 3,133,452 inputs pass](receipts/vqk_packed11.json), at 60,284.380052 points versus 59,996.433453 for the parent. This establishes a local width saving and a global penalty of eight expected products.

The two low numerator digits were also allowed to change together. [The test](receipts/wildduo.json) propagates the four offsets through the quotient, the scaled word and the calibrated phase. For the second digit, with the first digit free on each x and the current angles fixed, 630 zero-margin constraints have full rank 151 on the tested upstream parity library. All require the original second digit. Adding another independent linear selector on that library cannot help. This statement is specific to the stated tap positions and angular weights.

### Five measured cubic terms with a shared pair of controls

For a fixed transcript the sum of five cubic signs \(m_i a b z_i\) is the single term \(a b (\bigoplus_i m_i z_i)\). The [emitted two-way test](research/wildbilinear.py) picks the highest active measurement bit, accumulates the other selected variables on its line with conditioned CNOTs, applies CCZ once, then restores that line. Inhibition of lower branches uses BIT_STORE0. The expected cleanup changes from 2.5 to \(31/32\) products. [All 3,133,452 test inputs](receipts/wildbilinear.json) yielded zero net phase and clean outputs for both identity fixtures. The measured cleanup means were 2.499438 and 0.968624. This is a working primitive, and the denominator 32 alone cannot identify its use in an external circuit.

The adoption test compared the three-dimensional spaces of current CCZ controls, modulo constants, on 4,608 inputs under 96 prescribed transcripts of key11. All 76 sites were visited. No simultaneously active pair displayed the two common linear factors needed for this direct substitution. This is a finite support screen. A different arithmetic representation can change it.

A related search for delayed Z/CZ identities illustrates why the full-domain condition matters. On a smaller support the first classifier sign appeared to have an 866-term replacement. The [exact check](receipts/wilddebtfull_key11.json) found 7,863 disagreements, starting at x = 514. The [wider system](receipts/wilddebtwide_key11.json) then gave no replacement in that cut. The measured production circuit retains the original charge.

### The high dividend decisions and the two scale decoders

I treated each choice of early rounding as a change of the complete transfer function. The [coupled grid](research/wildgrid.cc) varies the virtual carry at DIV1 positions 7 through 16 and DIV2 positions 12 through 18. A set mask bit means “use the first discarded bit”. The reference branch retains the adaptive two-bit choice. The test included 1,024 by 128 combinations over 3,133,452 inputs, logically **410,707,820,544 input and setting pairs**. Prefixes that yield the same result can share the next evaluation. [The counter log](receipts/wgrid00.log) records 5,806,797 dividend classes, 29,448,806 branch visits, 30,468,852 quotient leaves and 10,369,382 final arithmetic evaluations. The 448,732,808 flagged pairs include small positive margins. That counter is not a failure count.

For each x and pair, the two possible values of the last numerator digit give two routed phase words. I evaluated both against the reference in unsigned 64-bit arithmetic. With the key11 angles locked, only the original branch has no failures even with an independent decision at every x. The nearest alternative changes the virtual choice at DIV1 position 16. It changes 213,005 dividends. The old selector now fails 29 times and even the individually better decision fails five times. [Grid evidence](receipts/wgrid00.json) and [the second traversal](receipts/wc_initial.log) agree.

The next test allows all 33 angular corrections to change. On rows with equal phase words for both numerator choices, use the fixed word as an immutable linear constraint in the local angular cell. Discarding all other rows can only increase the best possible minimum slack. [The rational certificates](receipts/wc_initial.json) include signed input indices and dual weights. The bounds below are in integer phase ticks, rounded down for an integer solution where relevant.

| Direct choices added relative to key11 | Upper bound on the relaxed minimum slack |
|---|---:|
| None | 63,168,181 |
| DIV1 16 | 53,615,119 |
| DIV1 15 and 16 | 18,339,757 |
| DIV1 14 through 16 | −5,833,977 |
| DIV1 7 through 16 | −219,016,625 |
| DIV2 18 | −179,173,873 |

These bounds keep the cubic correction, the other arithmetic choices and the angular cell fixed. The negative values exclude those combinations with that routing and any U0 selector. In particular the DIV2 counterexamples include related inputs 1,739, 6,956, 27,824 and 111,296 with different exponents. A test of only one scale hides a material constraint.

With only the new DIV1 choice, the [first parity search](receipts/wco_1.json) proposed 36,726,486 ticks on a support. [Separation on the entire domain](receipts/wfull1.json) cut that to 33,896,871. A further [22,181 mask exchanges](receipts/wvp1_search.json) reached **37,825,881** ticks at x = 183. The [resulting 78-tap parity and its angular fit](receipts/wvs1.json) have the fixed-label continuous optimum \(390291131920651/10318097\). The integer margin is at most two ticks below the integer upper bound for these labels.

The updated word invalidated the old scale logic. Recompute the pre-DIV2 and post-MAIN signals for x through 255. In the first decoder, [33,554,431 Gray-enumerated masks](receipts/wpre1_split.log) give 3,857,141 first projections. Filtering leaves 625,982 candidates for the complementary leaf. [82,041,142,262 tests](receipts/wpre1_eight.log) of the corresponding linear constraints produced 82 hits. The [chosen split](receipts/wpre1_hit.json) has 117 and 138 rows. On its 117-row side, choose an affine control under which an entire branch becomes affine and solve for a single product on the other branch. The [leaf solver](research/wildleaf.cc) found [a solution](receipts/wpre1_try0_3_39_22.log) after 30,033 probes, 49 splits, eight shortlisted choices and 25,265 product checks. At the other end, [the new first projection](receipts/stump65_wvs1.json) retains 130 rows and its second projection is an affine function plus an affine factor times a quadratic with one product.

The [emitter](research/wildfront16.py) carries the two virtual inputs for positions 14 and 15 and the first arithmetic carries for 15 through 17 on five lines. Eliminating the virtual input to position 16 saves one product in each direction and permits retaining the virtual input to position 14 through the reversal, saving a third product. The raw counts are 149 and 177.5. Five independently checked affine eliminations reduce the total to 321.5. The rest of the circuit keeps its product cost. Angular precision costs an extra 1.467904 equivalents relative to key11. The net expected gain is **55.1555 points**, compared with the nominal arithmetic gain of 108.

| Complete build | Expected products | Rotation equivalents | Expected score | All-input local vqk |
|---|---:|---:|---:|---:|
| [key11](receipts/vqk_key11.json) | 1,429 | 237.313624 | 59,996.290461 | 59,996.433453 |
| [key12](receipts/vqk_key12.json) | 1,426 | 238.781528 | 59,941.134997 | 59,941.216592 |

Both builds have 36 qubits, 33 arbitrary rotations and one direct T gate. The [key12 measurement proof](work/key12/output/measurement_proof.json) covers all eight exceptional assignments and every ordinary measurement coefficient. The [domain comparison](work/key12/output/domain.json) has zero disagreements on the masks and phases. [Windows](work/clean_key12/replay.log) and [Linux](work/cleanlinux_key12/linux_roundtrip.log) independently regenerated SHA-256 `a8394e92e2b78133aa2b82d186471c7ab2873d9180276655837221f8a0ea5bd4`. The maximum error ratio is 0.999534612439992 at x = 183.

### Releasing the low divisor digit at the first usable boundary

I also priced the alternative that releases the low divisor digit as soon as the endpoint decoder has finished. The inverse needs it again at tail step three. At the output, [adjacent inputs](receipts/wildeager.json) 2,958,399 and 2,958,400 give words 39,953,191 and 39,953,184. Their higher divisor bits agree but their low divisor bits differ. The high 22 of the 25 variable output bits are identical. Keeping an extra bit resolves the ambiguity in this family. This argument concerns the quotient alone. A partial remainder offers another source of information.

At the inverse cut preceding step three, form the ordered key \(((Y\gg4)\ll6)\mathbin{\lor}(R_3\bmod64)\). [The interval test](receipts/wildslice.json) gives a separator for each pair of adjacent divisor bins. After dropping four low key bits, the sign of a modular 18-bit difference distinguishes the bins. The [actual program](research/wildeageremit.py) uses 57 table products, eight on unloading and 17 carry products. Its extra free line saves only half a product in steps four through seven. The complete result is 1,510.5 expected arithmetic products with 68 qubits and [118,868.768570 points](receipts/vqk_eager11.json) on all inputs. This construction therefore increases both the maximum width and total cost.

## Tactical council · A scale correction that survives the whole cascade

The input x = 4 had been given a separate pre-DIV2 transvection, with one controlled update and one inverse update. It serves a numerical purpose. With the new continued root the ordinary code gives q = 128, D = 131,069, P = 261,119, U = 524,275 and Y = 67,108,857. The three adjacent scale classes cannot all use the same low two-bit address at a power of four. For the natural x = 4 code, dropping the external eighth and keeping the old labels gives an error of −812,856,418,280 ticks against an allowance of 549,755,813,888. Even the [LP with free U0 and adjusted angles](receipts/aliasflow_key12.json) has a negative upper bound. Replacing the two gates solely by refitting the angles therefore fails in this local angular cell.

### Correcting the phase during the switch network

On residue three, the high shift control \(h\) selects k = 8 or 9. Before this lane let \(a,b\) be the low scale bits. Immediately after the first permutation write group i as \((U_i,V_i,X_i,Z_i)\). Record the input-output difference of a controlled swap with a CNOT on either side. It equals \(a(U_i\oplus V_i)\). A similar difference from the second-controlled update, with one extra CNOT, gives \((a\oplus b)Z_i\). All original switches still operate on the original words. Combine

\[
 D_{\rm in}=a\oplus\bigoplus_{i\in\{1,4,5\}}a(U_i\oplus V_i)
 \oplus\bigoplus_{i\in\{1,5\}}(a\oplus b) Z_i .
\]

Add this parity to one operand of the **existing** h-controlled product forming phase bit 11. Do that before generating the adjacent shared product, so its slot can hold the parity temporarily. The parity itself is quadratic on the current registers and can be measured with conditioned Z and CZ cleanup. The measured phase selector leaves an additional sign \(m h D_{\rm in}\). At the final inverse permutation use one swap difference in group 1 and one second-control difference in group 0. On k = 9 they equal
\[
 D_{\rm out}=(Y_4\oplus Y_7)\oplus(Y_1\oplus Y_3).
\]
On k = 8 both parities vanish, and all lower classes have h = 0 at the two relevant instants. Two conditional CZ gates bracketing each of the two relevant inverse operations pay the outstanding phase. It suffices that \(hD_{\rm in}=hD_{\rm out}\) on reachable states, with no restriction on the two parities when h = 0.

[The search](receipts/aliasjoin.json) found 2,048 entry patterns and 4,096 exit patterns on the 12 relevant rows. Their intersection contains 2,048 patterns, four of which meet every required sign and preserve the original minimum margin. [The actual lowered circuit](work/key13/output/edges.json) toggles exactly x = 4, 7 and 10. The selected labels have the following errors in integer ticks after removing the old exceptional transformation.

| x | Before the new toggle | After the toggle | Tolerance |
|---:|---:|---:|---:|
| 4 | −812,856,418,280 | −263,101,487,272 | 549,755,813,888 |
| 7 | −358,087,228,296 | 191,667,702,712 | 415,576,332,959 |
| 10 | 232,094,492,796 | −317,660,438,212 | 347,696,105,761 |

### The arithmetic consequence of admitting a new quotient

A first physical test of this transformation failed at x = 4. The two divider results were correct. The emitted high-order correction produced U = 523,763, exactly 512 too small. The eighth-bit overflow happens before the ninth position has been allocated. The [full prior correction stress test](receipts/carryfull_key12.json) gives two exceptional quotients, P = 260,735 and 261,119. Neither belonged to the old reachable set. Introducing the new scale code brought the latter into use. This is a separate issue from the four unreachable recovery addresses in the sign proof.

The solution is to [exchange the two incoming majorities](research/aliasfix.py) of equal weight between rows three and one in FIVE. The destination has gained its extra column by row one. The final wide sum is invariant. The maximum earlier partial sum over the in-range upper envelopes falls from 256 to 255. [The corrected addition test](receipts/carryfull_key13.json) gives zero differences on all 523,267 in-range sign-preserving integer P values out of the 524,288 encodings. [The full circuit](work/key13/output/domain.json) reaches 447,308 different P values and passes all 3,133,452 legal x. The recovery conditions for the two higher lift bits and all four excluded addresses remain checked separately.

The early classification search retained 32 of 82 candidate pairs. [The final first partition](receipts/wpre21_hit.json) has 127 and 128 rows and the [later classification](receipts/stump65_alias21.json) retains 132 rows in its first projection. Both were synthesized again before pricing. The public target and the local key12 margin remained fixed throughout this change.

| Complete stage or metric | key12 | key13 |
|---|---:|---:|
| FOLD_K forward and inverse | 2 + 10 | 1 + 9 |
| High-order correction | 119 | 119 |
| END including routing | 132.5 | 132.5 |
| Expected arithmetic | 1,426 | 1,424 |
| Expected score | 59,941.134997 | 59,869.134997 |
| Local exhaustive vqk | [59,941.216592](receipts/vqk_key12.json) | [59,869.460570](receipts/vqk_key13.json) |

The two-product saving survives all subsequent costs. Both use 36 qubits, 33 arbitrary rotations, one direct T and a margin of 37,825,881 ticks. The [new sign proof](work/key13/output/measurement_proof.json) covers all 1,225 measurement sites and every exceptional assignment, with zero residual signs. The [cost ledger](work/key13/output/cost_proof.json) counts 1,335 unconditional products, 140 half-rate, 71 quarter-rate and ten eighth-rate, exactly 1,424 expected. The binary SHA-256 is `27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737`. [The Linux rebuild](work/cleanlinux_key13/linux_roundtrip.log) gives the same hash and score. The Windows archive regeneration passed the two manifests. Machine-wide commit pressure interrupted the optional proof after regeneration. [The four unfinished checks](work/clean_key13/retry_proof.log) were rerun successfully on those same files. No accuracy or resource constraint was relaxed.

One exploratory controller comparison imported the prior cubic into a new calibration and failed its own control. That batch is excluded. Configuration now occurs in a fresh process that verifies the import paths and the 4,096-entry cubic table. [The corrected screen](receipts/flowone12_exact.log) gives zero baseline misses, then compares 18 alternate controls at each of three divider configurations. This replaces any inference from the earlier incomplete-row control screen. No score was credited to the partial terminal-program sweeps on older circuits.
