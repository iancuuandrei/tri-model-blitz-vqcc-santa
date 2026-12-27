# Round 2 | Mixed gain, reversible first step and a rounded one-pole bound

**No score below 58,583.97 or 55,000.** The first digit now needs no rounding tags, and the gain can be coupled to the actual residual accurately. Preparing and phasing that gain is still too expensive. I also obtained a rank bound on the actual reachable Boolean values of several update architectures. It allows arbitrary sharing of products within a traversal.

**RQ4 verdict.** The original 35 four-point witnesses are correct for contiguous unwrapped real one-pole pieces. The same 35 point sets do not establish the result after coarse rounding. With new points I get at least **39 pieces for exact division followed by a fixed F25 grid**. A separate proof gives **at least 36 pieces with the actual tapered divisor rules through g=18**, including F25, independent of the divider's low-offset alignment. With unbounded coefficients and changes of whole-turn lift there is a mathematical counterexample. That counterexample is outside the proposed hardware.

| Experiment | Checked domain | Result |
|---|---|---|
| First step on normalized input | All 3,133,452 legal x in native Kickmix, plus symbolic all-outcome proof on all $2^{22}$ words | Q35, 609.75 expected products round trip, down 132.25, zero tags |
| Mixed gain interaction with aligned coefficient | All x in native Kickmix | 182 products, 285 rotations, 10 HMRs |
| Actual packed cut to phase and back | Full independent gate replay on all x plus 1,802 native tests | Q35, 822,255 products, 605 rotations and four direct T gates, no errors |
| Rounded one-pole source reconstruction | Full integer scan and a fresh native shot for each x | Same KMB hash, 52,704,128 minimum slack, Q101 |
| Cheapest tested bidirectional fused trace lower bound | Exact rank witness from 8,192 distinct legal x | At Q33, score greater than 59,898.63 including a conservative rotation floor |

I measured distinct components. There is no complete multiplicative circuit from raw x through the intervening j3 to j14 updates. None of the component prices qualifies as a submission. All phase slack is in units of $2^{-64}$ turns.

## 1. Retiring both first-step rounding tags

Use $k=10-\lfloor\log_4x\rfloor$, $N=4^kx$, $d=N/2^{22}$, $S=2^{26}$, and the Round 1 centered multiplicative schedule through j27 with repeats at 7 and 22. Its initial scaled test is $T_0=36N$. Write $N=4a+r$. The first choice is $b=[N\le 2,030,661]$. Put $K=3+2b$. The exact next integer is

$$T_1=\left\lfloor \frac{9K^2N+2}{4}\right\rfloor
=9K^2a+d_r,\qquad d_r=\left\lfloor\frac{9K^2r+2}{4}\right\rfloor.$$

Use the integer decomposition $d_r=((3c_1+c_2)K+c_3)K+c_4$. Feed these four digits into the initial carries for multipliers $3,3,K,K$. The carry alphabets have sizes $3,3,K,K$. Each row of the serial transducer sends a bit v and carry c to the low bit and remaining high part of $Kv+c$. This is a permutation on the valid pairs. No division by four is performed on the reversible word, so no low output bits need parking.

For K=3 the four offsets are 0, 20, 41, 61. For K=5 they are 0, 56, 113, 169. The ten initial carry wires span the six functions $r_0,r_1,r_0r_1,br_0,br_1,br_0r_1$ on the eight possible inputs. Four CCX gates and an invertible linear change of coordinates suffice. The original two low bits are part of the ten wires. After the reverse multipliers, undo the linear change, then erase those four products in reverse dependency order by HMR and conditional CZ. The first carry comparisons use groups of three bits. Each retained checkpoint is measured only when later groups are finished with it. If its result is one, recompute its short chain and apply the sign of its final product, then erase its internal carries. The reverse comparator begins by measuring b, and the entire repair is conditioned on that result.

| Part | Expected products |
|---|---:|
| Decision and forward checkpoint repairs | 25.50 |
| Prepare initial carries | 4 |
| Four multiplications | 40 + 44 + 96 + 104 |
| Reverse multiplications | 284 |
| Erase initial products | 0 |
| Erase decision and repair | 12.25 |
| **Round trip** | **609.75** |

The third multiplication's largest result is below $2^{26}$, so its top line is released. The peak is 20 data, 10 carry, one direction and four scale wires. At the output, 27 bits hold $T_1$, one holds b, four hold k and **q26, q28 and q29 are zero**. [r2_prefix.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_prefix.py) and [r2_prefix.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_prefix.json) give the physical map. The largest $T_1$ was 114,224,681. The native mean was 609.749439. The canonical KMB digest was `04252ab2a74fae84e5b8dbe413a5422fba9209cb673fb37ca56b5c425a0d2bea`.

[r2_branches.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_branches.py) checks the measured signs directly on the emitted instructions over all $2^{22}$ input words. It verifies all 52 single-CZ repairs, 13 conditional blocks with nesting up to two, equality of data at branch rejoins, and restoration of the input. All 65 measurement IDs were accounted for, with no residual sign. See [r2_branches.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_branches.json).

## 2. Coupling the prefix to the residual

The four-corner objection is correct. The Round 1 witness excluded only sums of independent prefix and suffix phases. I now compute a mixed observable directly.

At the j15 input let H be the 14 prior decision bits and $u=T-S\in[-8210,8210]$. The physical 15-bit input is $V=u-1$. The cut also holds k on four wires. Define P by starting at $3/2$, applying the 14 factors $1+(2b_i-1)2^{-j_i}$ read from H, and rounding to 40 fractional bits after each multiplication. Since $dP^2$ is close to $1+u/S$, the centered first difference in the phase is $-Pu/(2S)$. The following word was checked directly against the verifier, so no asymptotic error estimate enters its verdict.

$$
G=\operatorname{clip}_{[1024,2047]}(\operatorname{round}(1024P)),\quad
A=\operatorname{round}(2^{28}(P+G2^{-23})),\quad R=u+2^{14}.
$$
$$
\widehat\theta=A\,2^{k-39}-GR\,2^{k-48}\pmod 1.
$$

Before clipping and centering, nine fractional gain bits with a 40-bit prefix were insufficient on 1,695 inputs. Ten passed. With the actual clipped coefficient and centered offset, 25 fractional offset bits missed eight inputs, 26 passed with 5,625,784 slack, and 28 passed with **76,783,278 slack and worst ratio 0.9286636362 at x=1,043,490**. See [r2_gain.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_gain.json) and [r2_mixed_math.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_mixed_math.json).

### Gate realization

There are 5,717 reachable H values and 31,409 distinct (k,H) pairs. The 1,024 possible G values each collect at most ten reachable prefixes. Assign a distinct four-bit label inside each class and complete the resulting partial 14-bit map to a permutation. A recursive two-color switch routing algorithm realizes it with 27 single-target Boolean layers. The label is retained while G is used, then the whole routing is reversed. The emitter checks the permutation over all 16,384 addresses. It never assumes conversion to the gain is free.

1. Convert V to u in place. Phase A with its scale from H, using q33 to toggle between adjacent bit planes and q34 to select the exponent. Clear both scratch wires. Route H to the ten low gain bits and four labels.
2. Flip the signed top bit to obtain unsigned R. Rotate R cyclically to the left by k within 15 wires. With rotated bits $z_i$ the exact identity is
$$
2^kR=\sum_{i=0}^{14}2^i z_i+(2^{15}-1)\sum_{i=0}^9 2^i[k>i]z_i .
$$
3. Use the parity identity, with $G=1024+\sum_j 2^jg_j$,
$$
zG=\tfrac{3071}2 z+\sum_{j=0}^9 2^{j-1}(g_j-(z\oplus g_j)).
$$
The ten gain-only terms combine across all positions. Each wrapped term temporarily computes $[k>i]z_i$ by CCX. The parity CNOTs restore that product. HMR and conditional CZ discharge it without a second CCX.
4. Undo the cyclic shift, restore the signed convention, reverse the prefix permutation, and restore V. The labels and both work wires are cleanly accounted for.

| Part | Products | Arbitrary rotations |
|---|---:|---:|
| Center and undo | 626 | 0 |
| Offset plane lookup | 271,791 | 0 |
| Scaled offset phase | 7,920 | 320 |
| Prefix permutation and reverse | 541,736 | 0 |
| Mixed rotation routing and reverse | 112 | 0 |
| Direct, wrapped and bias terms | 70 | 285 |
| **Full decoder at cut** | **822,255** | **605** |

The 182-product interaction alone, with the gain already available, would cost 2,327.555423 equivalents when charged for its 285 rotations using the observed full-word slack. Even that optimistic component would score 81,464.44 at Q35. The full decoder would score 28,941,590.37 at this width before the prefix arithmetic. These are measurements of this construction, not lower bounds on alternative mixed phases.

[r2_decoder.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_decoder.py) emits actual KMX for the interaction and complete decoder. [r2_decoder.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_decoder.json) covers every legal encoded state in native Kickmix, with the offset term added numerically in this isolated test. [r2_replay.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_replay.py) and [r2_replay.cpp](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_replay.cpp) also replay the actual offset gates and permutation on the original V,H,k cut. Every HMR is followed by a single conditional CZ. The independent replay verifies that the measured Boolean value equals its repair product on every row before erasing it, which covers both outcomes. All 35 wires returned to their input states. The packed result and the native isolated test with numerical offset gave identical phase SHA-256 `5f1c4b4a9b3176c366c0c837b6d8a8fdf634b9bb1917eec4f48bb108e62bc369`. The decoder KMX digest is `2d0722c42aba43ee3eae9171c454d0c0dc71e23095d15490a7a18e1eb03852c8`. [r2_replay.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_replay.json) includes the separate native sample of 1,802 inputs.

## 3. Product bounds on reachable intermediate columns

I restricted exact wire-value matrices to 8,192 distinct legal x. These rows are enough for a deterministic rank lower bound because adding other rows cannot reduce rank. All passing numerical and gate constructions above still used the full domain. [r2_rankcheck.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_rankcheck.json) includes the exact witness list. [r2_rank.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_rank.py) uses sequential updates. [r2_rankcheck.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_rankcheck.py) independently obtains the minimum ranks from directly evaluating prefixes of the product and reversing the elimination order.

Fix one assignment of input-independent measurement results. Put one Boolean column over these legal x for every bit required at any time during a traversal, together with the constant one. At entry Q data wires and the constant span at most $Q+1$ dimensions. Affine maps, HMR resets, diagonal gates and fixed classical branches cannot enlarge that span. Each CCX adds at most one dimension. A CSWAP shares one nonlinear product between both outputs. A required column matrix of rank r therefore costs at least $r-Q-1$ products. This credits all sharing between adjacent times, rows and digits. It even allows arbitrary nonlinear entry bits within Q. If two disjoint traversals each expose that trace, charge them separately, allowing full entry credit again. No independence of carry values or free choice of dense input words is required.

### Exact architecture covered

Use the selected p26 schedule at j3 through j14 including the repeated j7. For each step the matrix contains the decision bit and the input to the update. Let m be the measured preceding packed width from [bkm_more.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/bkm_more.json), C the exact cut, and $\sigma=2[T\le C]-1$. I tested five input encodings v, each used throughout one profile.

* `offset` uses $T-\min T$.
* `sign` uses $(T-S)\bmod 2^m$.
* `cut` uses $(T-C-1)\bmod 2^m$.
* `cutlo` keeps the low $m-1$ bits of that last expression and the direction.
* `oneslo` uses $C-T$ on the plus branch or $T-C-1$ otherwise, reduced on $m-1$ bits, plus direction.

The last two are favorable tests that even grant any extra information needed to resolve overflow for free. The matrix requires only the stated columns. For the two serial architectures, expose binary carry words on the observed data for multiplication of v by $(2^j+\sigma)^2$ once, or by $2^j+\sigma$ twice. A carry after l bits is $\lfloor K(v\bmod 2^l)/2^l\rfloor$ for that sweep. The second sweep receives the first product. No extra cost is charged for handling the offsets separately.

The fused architecture instead forms the three shifted diagonals using
$$
c_{i+1}=\left\lfloor
(c_i+v_i+\sigma v_{i-j-1}+v_{i-2j}+\delta[i=2j-1])/2
\right\rfloor .
$$
Here $c_0=0$, out-of-range v bits are zero, and $\delta=0$ or 1 places the rounding bias outside or inside this carry. Expose both low bits of every carry through the product width. The measured values lie in $[-1,2]$, so that code is injective. This is a restriction on a particular fused adder structure. Folding an offset into the same carry, changing its encoding or avoiding its reappearance can escape the bound.

| Required trace, minimum across five encodings | Rank including 1 | Passes charged | Q33 products | Q33 score including rotation floor |
|---|---:|---:|---:|---:|
| Single squared multiplier | 2,397 | 1 | 2,363 | >82,701.63 |
| Two multiplier sweeps | 3,493 | 1 | 3,459 | >118,869.63 |
| Fused, external rounding bias | 936 | 2 | 1,804 | >64,254.63 |
| Fused, internal rounding bias | 870 | 2 | 1,672 | >59,898.63 |

The rotation bound uses only the 2,871,309 targets for $2^{18}\le x\le3,133,452$. Their verifier intervals are disjoint, with nearest separation 420,581,691 units. The entire span is less than one eighth turn. T, Clifford and measurement signs contribute only multiples of an eighth turn on a fixed branch. Every executed arbitrary rotation has at most two contributions on basis states. At least 22 such rotations must therefore be executed on every correct branch. The verifier's minimum slack cannot exceed the last tolerance 621,138,291. With $\pi<4$ its synthesis epsilon is below $2^{-37}$, so the charge exceeds $22(0.56\cdot37+5.3)/4=143.11$ equivalents. The lower bounds also exceed budget at Q34 and Q35.

The cheapest fused trace **is not ruled out in one pass**. An asymmetric inverse that pays only selected HMR signs, with no second traversal of the carry columns, is outside that result. The serial bounds already apply to one traversal. These conclusions concern the specified j3 through j14 data and schedules, not every possible shorter approximate suffix or mixed-radix encoding.

## 4. RQ4 adversarial review

### Source and numerical reconstruction

I checked [pade.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/research/pade.py), [taper.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/research/taper.py), [one_div.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/research/one_div.py), [pade_obstruction.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/receipts/pade_obstruction.json) and [single_minimax_128_F25_g18_u1.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/receipts/single_minimax_128_F25_g18_u1.json). The two named script hashes agree with their receipts. The current [research/common.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/research/common.py) hash starts `56ba841b` while both historical receipts record `0f8fd4bc`. I therefore avoided relying on that helper or its cached targets. All original file hashes checked in this round are recorded in [r2_audit.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_audit.json).

For the minimax table let $M=\sqrt{lr}$, $Z=\sqrt{r/M}$ and $f(z)=z(z^2+C)/(Cz^2+1)$. The endpoint value equals the value at the reciprocal of the inner stationary point t. Thus the cubic for $f(z)=f(Z)$ has roots $Z,1/t,1/t$. Comparing coefficients gives
$$
C=1/t^2+2Z/t=t^2+2t/Z,\qquad t^4+2t^3/Z-2Zt-1=0.
$$
I solved this quartic by bisection on $[1,Z]$ and regenerated all 128 entries at 90 and 125 decimal digits. The integer arrays agreed. The direct evaluator runs all 25 signed rows without collapsing the top seven. Its smallest and largest divisors were 2,801,664 and 5,586,942. The independent all-input phase hash and table hash match the parent receipts.

[r2_pole_run.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_pole_run.py) then supplied those independently generated entries to the six read-only assembly functions in the parent and rebuilt the original KMB in memory. Its digest matched `4c7dda9158c448b0d09a1bc475726c366a06eeb82b54f7cdd8c1a23f9d483548`. A fresh Windows Kickmix draw per x with seed 473227 plus the batch start produced **zero** phase, restoration or scratch mismatches. Mean products were 1,524.993837, native score 177,199.127397, and expected score 177,199.749845. Minimum slack 52,704,128 and worst ratio 0.9282438954 both occur at x=2,240,929. The different seed explains the small sampled price difference. See [r2_pole_native.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_pole_native.json).

### Fixed-grid proof

For $a<b<c<d$, write the cross ratio as $(a-b)(c-d)/((a-c)(b-d))$. A nonconstant real pole-free fractional linear function preserves it. Four disjoint decreasing output intervals have minimum cross ratio at low, high, low, high respectively, by monotonicity in each coordinate. A strictly larger minimum than the input ratio forces a boundary inside those four samples. Ordered spans that share at most a single endpoint require distinct boundaries.

I recomputed all 35 original witnesses in integer arithmetic. The smallest strict gap is $9.428983479275341\cdot10^{-8}$. This part checks out. At k=1 a grid unit is $s=2^{55-F}$ verifier units. If target t and tolerance e are integers, valid output codes range from $L=\lceil(t-e)/s\rceil$ through $U=\lfloor(t+e)/s\rfloor$. For nearest rounding the closed preimage is contained in $[L-1/2,U+1/2]$. For floor, use that same interval after a common translation by $-1/2$. Such a translation leaves the cross ratio unchanged.

At F25, 18 of the original 35 four-point choices lose strictness. Choosing nearby inputs with more restrictive preimages restores the proof and often strengthens it. [r2_pade.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_pade.json) supplies the new witnesses.

| Fixed fractional bits | 24 | 25 | 26 | 27 | 28 | 29 | At least 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Certified minimum number of pieces | 44 | 39 | 37 | 36 | 36 | 36 | 36 |

F23 and all coarser nested grids fail at x=1,048,157 without any restriction on the underlying function. These counts apply to a fixed output grid after exact one-pole evaluation. They are lower bounds, without an assertion of attainability.

### Internal rounding through g18

The following argument is specific to the tapered non-restoring division in the inspected source. It allows arbitrary numerator and offset per piece and requires no congruence assumption on the initial denominator. The exact starting quotient bits must fit, the signed recurrence must not wrap, and the final output must admit one common whole-turn lift on a segment. Each piece stays within one normalized b region. For k=1 its denominator is $D=D_0+s x\ge2^{21}$ with $s=8$ on the lower half and 4 on the upper half. A jump or change of denominator slope at the octave boundary counts as a new piece.

Let $q$ denote the final non-restoring integer quotient before adding A. At step j the rounded subtrahend is $m_j=\lfloor(D+2^{j-1})/2^j\rfloor$. In exact division the sign probes the midpoint of the current code interval. The rounded probe moves that midpoint by a signed sum of the subtrahend errors through j. Inductively the final interval must satisfy
$$
q-E_g(D)/D\le 2^g B/D\le q+1+E_g(D)/D,
\qquad E_g(D)=\sum_{j=1}^g2^g|m_j-D/2^j|.
$$
Indeed, the old bounds survive on the side not changed by a decision. The newly imposed side comes from the perturbed midpoint and has the displayed error bound. This induction does not require the approximate final q to equal a single rounded real quotient.

Enumeration over residues modulo $2^{18}$ shows $\max E_g=1,601,991$ for $g\le18$. The measured worst departure of the parent circuit from its unit-width quotient interval, in numerator units, was 1,244,652. Enlarge both ends of each grid preimage by $1,601,991/D$. A uniform denominator lower bound alone is wasteful. For each test interval $[l,r]$ take an interior integer m. With $f=A+2^g B/D$,
$$
\frac{f(l)-f(m)}{f(m)-f(r)}\frac{r-m}{m-l}=\frac{D(r)}{D(l)}
=1+\frac{s(r-l)}{D(l)}.
$$
Using the first coarse preimages with $D\ge2^{21}$ gives a rational upper bound J on this ratio by selecting high, low, high. Hence $D(l)\ge\lceil s(r-l)/(J-1)\rceil$. Use that stronger bound on the whole interval and repeat the four-point test inside it.

There are 17 ordered witness intervals on each half. Every interval includes a point impossible for F23 and coarser grids. It has separate strict witnesses for F24 through F29 and a common enlarged interval test for all F at least 30. Thus even a per-piece choice of F cannot cover a witness interval. Each half needs at least 18 pieces, or **36 total**. The least strict gap across the 238 tests is $1.3557686613971786\cdot10^{-7}$. [r2_taper_proof.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_taper_proof.py) produces [r2_taper_proof.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_taper_proof.json). The independent [r2_validate.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_validate.py) verifies the bounds and gaps using rational arithmetic and a separately evaluated rounding envelope. [r2_validate.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_validate.json) records the result.

This proof does not automatically cover g19, nonlinear or data-dependent divisor perturbations outside the stated rule, overflow, arbitrary segment-dependent slopes, or noncontiguous addressing.

### Why the whole-turn restriction matters

If the only condition is equality modulo one, with unbounded coefficients and freely varying whole-turn lifts, a single positive-denominator pole can reproduce a finite code table. This is a scope counterexample only. At F25 set $M=2^{35}$, so multiples of M in code units disappear after every scale shift. For the distinct normalized integers n let $a_n$ be any acceptable integer codes. Take the rational interpolant P with $P(n)=a_n+1/4$. Choose a positive C divisible by M times a common denominator of all coefficients and large enough that $0<nP(n)/(C+n)<1/4$ at every n. Put $B=C P(-C)$. The factorization of $P(-C)-P(n)$ by $-C-n$ shows
$$
B/(C+n)=P(n)-nP(n)/(C+n)+M z_n,\quad z_n\in\mathbb Z .
$$
Indeed, multiplying the rational divided difference by C clears all coefficient denominators and leaves a multiple of M. If needed, add an integer multiple of $\prod_n(n-X)$ to P to make $P(-C)>0$. Both floor and nearest rounding of the single quotient give the desired codes modulo M.

[r2_wrap.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_wrap.py) constructs that countermodel on the 106 distinct original sample points. Every point passed, but the offset took 36,939 bits and the numerator 3,913,499 bits. [r2_wrap.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_wrap.json) pins both. The finite-table argument is general. I did not construct that giant integer over the full domain. This is no counterexample to the bounded, nonwrapping Q101 emitter.

## 5. Decision and handoff

The gain is mathematically sufficient at ten fractional bits. The relevant price is dominated by recoding the prefix and placing many separate angles. I would retire this decoder and the two-way carry traces above. A new attempt needs both a nontrivial inverse that avoids the second carry trace and a prefix representation with its phase and gain already exposed. The tag-free carry initialization remains a reusable primitive.

I checked [burst1/bm.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/burst1/bm.py), [burst1/front.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/work/burst1/front.py), the branch log and [vqk_burst1.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/receipts/vqk_burst1.json). The recorded one-shot score is 61,021.520868. That circuit already streams a low sign with a linear frame and has a different quotient interface. The mixed kernel would add 285 rotations by itself. I found no useful transfer to test and made no change to that lane. No official salts, WSL work or upload were performed.

### Reproduction and integrity

[r2_run.ps1](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_run.ps1) runs the local studies serially. [r2_source.zip](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_source.zip) includes the required Round 1 source and data dependencies. Fresh extraction outside the parent tree uses the bundled fixed-grid certificate for validation and skips the external RQ4 rebuild and the original workspace audit. Rebuilding the parent KMB requires the existing parent source, receipt and r69 directories. The scripts use Python 3.13, NumPy, g++ and an existing Windows Kickmix installation. `KICKMIX_DIR` overrides the read-only module location. [r2_evidence.zip](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_evidence.zip) contains the report and machine-readable receipts. [r2_audit.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/r2_audit.json) verifies all 45 original files against the unchanged Round 1 checksum manifest. All generated files stayed in this folder. CPU runs used a single arithmetic thread and bounded batches with CUDA disabled. The largest measured process working set was 367,521,792 bytes during the intentionally unbounded counterexample. Every other recorded program stayed below 100 MB. No scratch circuit files were required.

