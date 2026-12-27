# Round 1 | Direct inverse square root digits for electronic structure

**Neither target was met.** I found a compact multiplicative recurrence with an unusually cheap second half. It has a 33-bit injective representation on the benchmark domain. The first step and suffix are separate native Kickmix experiments. Joining them and decoding the phase within budget remain open. I also emitted a complete 35-qubit circuit for a different direct recurrence. It is accurate, reversible and far too expensive.

| Result | Scope of verification | Width | Measured cost or slack |
|---|---|---:|---:|
| Centered multiplicative digits | 3,133,452 numerical outputs, all packed terminal states distinct | 33 bits at cuts | +213,558,312 units |
| First multiplicative decision | Native Kickmix on all normalized inputs and back | Q35 | 371 forward, 742 round trip |
| Last 14 exact multiplicative decisions | Native Kickmix on all legal cut states and back | Q33 | 38 X/CX, zero products forward |
| Biased last 16 decisions | Native suffix and numerical phase, all inputs | Q34 | 46 X/CX, zero products forward |
| Direct reciprocal-square threshold circuit | Full independent packed KMX replay, 8,361 native shots | Q35 | 1,605,434 products, score 56,201,299.41 |

All slack values use units of $2^{-64}$ turns. A packed state count omits transient workspace and the separate classical numerical decoder. I quote a score only for the complete circuit. No official verdict, salts, WSL check or upload. [official_ref.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/official_ref.json) records exact agreement with every output of the unmodified verifier's reference helper and its rotation price. The independent all-domain code uses $r=\lfloor\sqrt{\lfloor 2^{130}/x\rfloor}\rfloor$, target $((r+1)\gg1)\bmod 2^{64}$ and tolerance $r\gg25$. The only use of integer square root is this reference.

## Normalization and budget

Let $k=10-\lfloor\log_4 x\rfloor$, $N=4^kx$, $d=N/2^{22}\in[1/4,1)$, $y=d^{-1/2}\in(1,2]$. The phase in turns is $2^{k-11}y$ modulo 1. I keep four scale bits throughout and use the exact legal input range $1\ldots3,133,452$. At Q33 the two score limits permit strictly fewer than 1,775.271819 and 1,666.666667 Toffoli equivalents respectively. At Q35 they permit 1,673.827714 and 1,571.428571. [audit.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/audit.json) gives all intermediate budgets, file digests, and the original references.

## 1. A multiplicative recurrence with a free suffix in the score model

The real shift factor comes from the multiplicative step in [Bajard, Kla and Muller, BKM, eq. 2](https://perso.ens-lyon.fr/jean-michel.muller/BKM94.pdf). The compensated thresholds, sign schedule and packing below are benchmark experiments. No logarithms are evaluated in the circuit. The motivation for the benchmark is the momentum-space electronic interaction in [Rubin et al., arXiv 2308.12352](https://arxiv.org/abs/2308.12352). The shipped verifier defines the numerical contract.

Set $p=26$, $S=2^p$, $Y_0=3/2$, $T_0=S dY_0^2=36N$. Run $j=2,3,\ldots,27$ in order, repeating 7 and 22 immediately. There are 28 decisions. For each position $i$ with index $j$ in this list, use

$$
C_i=\left\lfloor S\prod_{\ell\ge i}(1-2^{-2j_\ell})^{-1}\right\rfloor,\quad
b_i=[T_i\le C_i],\quad \sigma_i=2b_i-1.
$$

$$
T_{i+1}=T_i+\left\lfloor
\frac{2\sigma_i T_i+\lfloor T_i/2^j\rfloor+2^{j-1}}{2^j}
\right\rfloor,\qquad
Y_{i+1}=Y_i(1+\sigma_i2^{-j}).
$$

The first line uses exact rational constants. The second rounds the squared factor $T_i(1+\sigma_i2^{-j})^2$ once, ties upward. The inner floor is exact for that rounding. The numerical phase decoder rounds each $Y$ update to 40 fractional bits with the same tie rule. It reads only the sign trace. That decoder is a classical check and has no assigned gate cost.

The threshold centers the available interval in log coordinates. From the current position through the end, all-plus and all-minus paths multiply $Y$ by factors whose geometric mean is $\sqrt{\prod(1-2^{-2j_\ell})}$. Equal log distance to their extremes gives precisely the cut above before integer rounding. The repeats add overlap. This is a finite-domain result, without a claim about continuous convergence at other precisions.

| Inputs swept for each setting | Fails | Worst ratio | Packed peak |
|---|---:|---:|---:|
| p27 through 25, no repeats, centered | 58,871 | 78,402.79 | 50 |
| p27 through 25, only repeat 7, centered | 45 | 2.77 | 36 |
| p27 through 25, repeats 7 and 22, compare directly to S | 233,140 | 651,902.83 | 54 |
| p27 through 25, repeats 7 and 22, centered | 0 | 0.7593 | 34 |
| p26 through 25, repeats 7 and 22, centered | 3 | 1.0891 | 33 |
| p26 through 26, repeats 7 and 22, centered | 0 | 0.8391 | 33 |
| **p26 through 27, repeats 7 and 22, centered** | **0** | **0.714136** | **33** |

[bkm.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/bkm.json) and [bkm_more.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/bkm_more.json) contain all 28 profiles, including the extrema at every cut. With $i$ decisions retained, I count $4+i+\operatorname{bitlength}(\max T_i-\min T_i)$ bits, i.e. a contiguous interval shifted by its known minimum. Initially $N$ itself occupies 22 wires. For the selected schedule the maximum measured packed size is 33. At the end it is $4+28+1$. The last remainder $u=T-S$ is 0 or 1. Sorting all final (scale, history, remainder) triples gave **zero collisions**. Earlier states are also injective since the forward updates are deterministic. This is an existence check for reversal on the reachable support, without a cheap inverse implied by that check.

### A real Q35 first digit

For $j=2$, $b=[N\le2,030,661]$. The new $T$ equals $\lfloor ((81+144b)N+2)/4\rfloor$. Compute the comparison with 4-bit carry checkpoints, multiply by 3 twice, then by $3+2b$ twice, initializing the last carry to 2. The little-endian bit transducer for multiplier $K$ sends an input bit $a$ and carry $c\in[0,K)$ to

$$
o=(Ka+c)\bmod2,\qquad c'=\lfloor(Ka+c)/2\rfloor .
$$

This maps $2K$ pairs bijectively to $2K$ pairs. [cellsearch.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/cellsearch.py) searches reversible changes of the linear wire basis and single products on that valid set. [cells.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/cells.json) gives explicit 2-product constant-3 and 4-product selected-3-or-5 cells. [prefix.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/prefix.py) lowers their basis changes to CNOTs and uses the comparison bit unchanged between cells.

The four sweeps cost $44+48+104+108$ products. The comparison costs 67. The data occupy q0 through q29, direction q30 and scale q31 through q34. Output bits 0 and 1 retain the two rounding tags, bits 2 through 28 contain $T_1$ and bit 29 is clear on the domain. Both tags are restored by reversing the circuit. [prefix.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/prefix.json) records every input through this block and its inverse, with zero mismatches. **These tags must be recovered or carried on the way to the suffix.** There is no claim of a glued Q33 implementation. A separate optional search for a direct selected-9-or-15 cell was stopped during depth five. No impossibility claim rests on that incomplete search.

### Exact affine suffix and longer finite-precision variants

At entry to $j=15$, the packed Q33 state consists of four scale bits, 14 history bits and $V=T-S-1$ on 15 signed wires. The cut is $C_i=S$. The sign of $V$ is exactly $b$. On all legal rows the rounded update becomes

$$
V' = V + (2b-1)2^e,\qquad e=p+1-j.
$$

For example, the input $u=T-S$ at the first such step lies in $[-8210,8210]$. The residual rounding term $-2|u|/2^j+(S+u)/2^{2j}$ lies strictly between $-1/2$ and $1/2$. Subsequent ranges shrink. The old sign becomes the next history bit. Reduce $V'$ on the remaining $w-1$ wires. If $w-1=e+2$, toggle bit $e+1$ by $1\oplus b\oplus V_e$, then flip $V_e$. If $w-1=e+1$, just flip $V_e$. Every gate is affine. The repeated $j=22$ is included.

[suffix.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/suffix.json) checks the full numerical recurrence twice, including an independent vectorized implementation, plus all 3,133,452 states using the actual Kickmix suffix and its inverse. The residual's old bits and every history bit are restored exactly. The 38 counted X/CX operations exclude two identity X gates used to declare the physical width of the isolated test. Minimum numerical slack occurs at x=2,784,030. Maximum relative error occurs at x=2,052,018.

A controlled approximation allows an earlier switch. Enter the affine rule once with $V=T-S-1-B$ and thereafter treat every update as a signed power of two. The entry bias belongs in the preceding calculation. [flat.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/flat.json) gives 20 scans. At p26, starting at j13 and B=5 misses 37 inputs. At p26, j14 and B=0 passes with margin 120,897,236. At p27, j13 and B=10 passes with margin 123,033,603. [extension.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/extension.json) checks those last two suffixes on every state in native Kickmix, both directions, including final-state injectivity. The Q34 version uses 12 prior history bits, 18 residual bits and four scale bits. It generates 16 further decisions. The bias and nonlinear prefix are outside the measured suffix.

### Three obstacles with witnesses

**The numerical transition is many-to-one on a dense word.** [folding.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/folding.json) gives explicit examples at 13 positions. At j3, $T=68,534,828$ and $68,534,829$ both take the minus branch and both round to $52,471,978$. This obstructs overwriting arbitrary $T$ with only the direction retained. It does not contradict the all-domain injectivity test. A cheaper design would need to exploit holes in the reachable set or carry enough information to undo rounding.

**Two independent phase blocks cannot decode the trace.** At the exact j15 cut, use the four legal inputs in [extension.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/extension.json). All have k=0.

| prefix | $u=-7837$ | $u=7584$ |
|---:|---:|---:|
| 13473 | 1,048,590 | 1,048,831 |
| 12970 | 1,113,808 | 1,114,064 |

For any phase $F(\text{prefix})+G(\text{suffix},\text{final remainder})$, the alternating sum on these four corners is zero modulo one. The suffix and final remainder are determined by $u$. The circular distance of the actual target sum from zero is 61,426,305,738 units. All four tolerances together permit just 4,230,875,686 units. This excludes every such additive decoder, even with arbitrary precision inside either block. A mixed observable can evade it.

**A serial numerator multiplier is too expensive.** The following bound is deliberately restricted to independent, ordinary-binary, least-significant-bit first cells with the complete $a,c$ interface above. A cell may have arbitrary affine pre- and post-processing. It must handle every carry in $[0,K)$ on the plus branch. With $a$ varied between 0 and 1, form the derivative of all output bits and remove its value at $c=0$. The rows are the bit vectors of

$$
((K+c)\mathbin{\mathrm{xor}}c)\mathbin{\mathrm{xor}}K,\quad 0\le c<K .
$$

Every purely affine output has zero row. Each CCX can add at most one independent column modulo affine functions. A CSWAP also has just one nonlinear product, and diagonal gates do not change output bits. Thus the binary rank is a product lower bound. [audit.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/audit.py) enumerates all rows for each K used below, including K=263,169. Each rank equals $h=\operatorname{bitlength}(K)$.

For j3 through j9 on the p26 path, only charge cells $h$ through $m-1$ of each sweep, granting the first $h$ cells for free. Here $m$ is the measured preceding packed residual width. Charge neither output growth nor sign selection. Two separate sweeps of $K=2^j+1$ pay at least $2h(m-h)$ products. A single sweep of $K=(2^j+1)^2$ pays $h(m-h)$ with its own $h$.

| j | 3 | 4 | 5 | 6 | 7 | 7 | 8 | 9 | Sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $m$ | 27 | 26 | 25 | 24 | 23 | 22 | 22 | 21 | |
| Two sweeps | 184 | 210 | 228 | 238 | 240 | 224 | 234 | 220 | 1,778 |
| Squared factor | 140 | 153 | 154 | 143 | 120 | 105 | 85 | 38 | 938 |

At Q33 the two-sweep forward pass alone scores at least **58,674**. Even choosing the cheaper option at each step costs at least **61,908** with literal reversal. The latter bound assumes the inverse repeats that work. These are bounds on the stated cell contract with no sharing between cells. Truncated fused updates, carry recoding, exploiting restricted legal carries or cheaper uncomputation can change the conclusion. No result here rules out a different direct algorithm.

## 2. Dual residual and its exact elimination

The conventional residual form is in [the DTU treatment, equations 5–12](https://www2.imm.dtu.dk/pubdb/edoc/imm4665.pdf#page=10). [Radix-8 digit by rounding, section II](https://www.acsel-lab.com/arithmetic/arith20/papers/ARITH20_Butts.pdf#page=2) also distinguishes the exact error from the computable residual. In unscaled notation let $W=1-dY^2$, $Z=dY$ and propose $Y'=Y+\sigma h$. Then

$$
W'=W-2\sigma h Z-h^2d,\qquad Z'=Z+\sigma h d.
$$

With the signed decision retained, $Z=Z'-\sigma h d$ and $W=W'+2\sigma h Z+h^2d$. If $d$ is dropped, then $d=Z'/Y'$ suffices algebraically. Recovering it still requires reversible work. At $Y_0=3/2$, even the k=0 subset has 2,084,877 distinct entries in each of $W_0$ and $Z_0$. Independently readable exact copies require at least 21 bits apiece.

A sharper obstruction concerns quantizing only $Z_0$. Give all later updates exact $Z$ and $d$. Keep $W_0$ exact, step first with $h=1/4$, use fixed binary midpoint decisions, charge no scale, and allow an arbitrary approximation $\widehat Z$ with no compensation later. All future comparisons now test

$$
dY^2\le 1+\sigma(Z_0-\widehat Z)/2.
$$

For each x find the smallest and largest accepted 24-bit midpoint indices $H_l,H_r$ using the exact verifier. Away from saturating endpoints, the right side must belong to $[d(1+H_l/2^{24})^2,d(1+(H_r+1)/2^{24})^2)$. This induces a rational interval of admissible $\widehat Z$ values. [dual.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/dual.py) greedily selects strictly disjoint closed hulls using only integers, recording witness hashes. The negative branch alone has **667,822 disjoint intervals**, so even arbitrary separate coding needs 20 bits. With the exact $W_0$ this is **at least 41 bits**. [dual.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/dual.json) gives both branches and nearest-grid failure counts. This argument leaves open a correlated residual, adaptive compensation, or a decoder with different midpoint semantics.

The useful elimination is to divide the residual by $Y^2$ symbolically. Then

$$
R=Y^{-2}-d,\quad Z=Y^{-1}-YR,\qquad
R'=R+(Y+\sigma h)^{-2}-Y^{-2}.
$$

That difference depends on the prefix and direction alone. The following complete circuit stores a finite version of $R$ in the same word that receives the phase digits.

## 3. Complete direct threshold circuit

For a prefix $H$ of $j$ fractional bits let $y_j(H)=1+(H+1/2)2^{-j}$. Choose $p=28$, $\alpha=3/4$, $M=\alpha2^p$ and $B_j(H)=\operatorname{round}(M/y_j(H)^2)$. Start with $w=B_0(0)-3N\,2^{p-24}$ and empty H. For each of 24 decisions take $b=[w\ge0]$ and append b to the history. The last decision only records b.

* At j0 through j11 add $B_{j+1}(2H+b)-B_j(H)$.
* At j12 through j22 set $a=\min(j,27-j)$ and $A=\lfloor H/2^{j-a}\rfloor$. Add $(1-2b)\operatorname{round}(M\,2^{-j-1}/y_a(A)^3)$. This is a rounded first difference using the center of the shorter prefix, obtained from the derivative of the reciprocal-square threshold.
* Use the old sign wire flipped as b and reduce the update modulo $2^{p-j}$ on the remaining low wires. Every mathematical sum was checked against its signed window, with **zero wraps** for the selected profile. The final phase is $(2^{25}+2H+1)2^{k-36}$ turns.

[scan.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/scan.json) includes 72 exact-integer scans. Of those, 22 passed the numerical tolerance and 15 also had zero wraps. Changing $\alpha$ to 1 with all other selected settings fixed failed 314 inputs and wrapped 538 times. Range headroom mattered more than the extra fractional resolution.

### Reversible storage and actual gates

* Four exponent bits, 29 combined data/history wires and two temporary wires make Q35. The original 22 input wires are the middle of the 29-bit word, with four low and three high zero positions. Initialize by the reversible odd multiple $3N$, complement and add the offset. The initial arithmetic uses ordinary basis permutations.
* At j, the word contains $j$ history bits and $29-j$ signed residual bits. The top sign is retained as the next bit. Look up a single increment control at a time in q33. The following control is obtained by XORing the difference of adjacent bit planes. q34 flags a high prefix match. Only on that match are the prefix wires used as known scratch for a small reversible Boolean computation. Reverse the temporary computation before clearing the flag. On the other branch the temporary computation and its inverse cancel. The borrowed-wire multiply-controlled X ladder runs twice with and without its bottom product, cancelling every initial dirty contribution.
* Addition walks upward by controlled increments. A conditional complement around a positive add gives the negative add modulo the same width. At the end 24 history bits coexist with five low residual bits and four scale bits. Apply a cyclic shift with explicit phase corrections for wrapped positions and the implicit leading bit and half-unit. Undo the cyclic shift, reverse every row, undo initialization and undo the scale permutation. No digit, carry or rounding tag is measured. All non-phase gates are self-inverse, so the exact inverse really restores x even for inputs for which a different precision might wrap.

[gates.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/gates.py) emits actual KMX lines, streaming to bound memory. [native.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/native.json) records a direct Windows Kickmix run on 8,361 unique legal inputs including both numerical extrema. Every intermediate row was compared. [replay.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/replay.json) records an independent full gate-by-gate bit-sliced replay on the same KMX SHA-256, with zero phase, input, scratch or word discrepancies over all 3,133,452 legal inputs. [replay.cpp](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/replay.cpp) evaluates every individual gate, without substituting a table oracle. There are no random measurement outcomes.

| Measured block | Toffoli-like gates |
|---|---:|
| Scale and reverse | 354 |
| Initialization and reverse | 36,856 |
| Prefix lookup and reverse | 1,346,150 |
| Increments and reverse | 220,984 |
| Phase routing and kick controls | 1,090 |
| **Total** | **1,605,434** |

The 2,386,935 operations include 1,605,068 CCX, 366 CSWAP, 446,746 CX, 334,710 X and 45 arbitrary $Z$ powers. The minimum margin is 127,139,503 and worst ratio 0.8851802180, both at x=985,989. The 45 rotations add 317.411675 equivalents. The single-register stream SHA-256 is `41528d2b30e2cedcf382921215f2068b5b983867f67b8bd724f712bb43f55d3b`. Its score from the verifier formula is **56,201,299.4086**. The baseline intentionally favors transparent reversible operations. Its large count is not a lower bound.

### Scope of the table obstruction

Here is a separate lower bound for a narrower implementation model. Within each digit row, prepare the binary word of the selected increment via independent one-bit address oracles. Permit any affine recoding, differences between planes, arbitrary order and unrestricted affine processing. The lookup must act as an XOR on a free target with all other data restored, independent of the incoming remainder. Count no cost for addition, rotation, scaling or uncomputation. Do not retain nonlinear products between independent lookups or across rows.

Represent every binary output plane in its multilinear Boolean algebraic normal form. For $q\ge2$ let $r_q$ be the rank over $\mathbb F_2$ of the coefficient matrix restricted to monomials of degree at least q. Any generating set of oracle functions must contain at least $r_q$ members of degree at least q. A Boolean output of degree e needs at least $e-1$ products. One proof expands a product term backwards through an XOR-AND circuit. Replace the latest product variable by its two affine factors and reduce repeated variables by idempotence. Each replacement increases total degree by at most one and that variable never reappears. A CSWAP introduces one product shared by its outputs. The same argument applies on fixed input-independent measurement branches when the basis action is exact.

Consequently the sum of all $r_q$ bounds the independent single-output loads from below, even if a different basis is chosen per row. All 36,830 addresses of the measured circuit occur on the legal domain. [bounds.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/bounds.json) gives the row ranks. [rank_family.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/rank_family.json) repeats this computation for **all 22 passing numerical variants**. The lowest forward cost times the packed data width is **1,840 × 33 = 60,720**, already above 58,583.97. Even with two independent outputs per call, literal reverse costs at least $2\sum_j\lceil(\sum_q r_{j,q})/2\rceil=1,852$ products for the selected word. This bound does not cover a fused update which never separately produces the increment planes or a method caching nonlinear subexpressions across calls.

## 4. Decision for the next round

**Keep the affine suffix. Retire the separate one-bit threshold loaders and the full-carry serial product cells.** A meaningful reopening would directly compile the transition on the reachable paired state $(H,T)$ for j3 through j9. In particular, try updating a centered remainder by its shifted self with a small predicate for the rounded cross term. Do not generate the full product numerator. The first falsification test is whether the implementation distinguishes both the dense-state collisions and the sparser legal representatives without accumulating tags. The second test is a common prefix-dependent gain on the suffix digits, checked against the four-corner witness. These are parts of one architecture. There is no complete implementation of that architecture here.

For an optimistic Q35 budget, keeping the measured first step and charging nothing for scale, phase routing or synthesis would leave fewer than **931.828** products for all other work at the primary threshold, or **829.429** at 55,000. With the full 33-bit data representation only two further wires are available at Q35. Allocating both to persistent rounding tags leaves no clean wires at those cuts. Spending 230 equivalents on phase synthesis as a planning assumption would reduce those remaining budgets to **701.828** and **599.429**. The first step also warrants redesign before investing in a complete decoder.

### Cross-check against the shared archive

I read the requested archive index, inverse-root bible, F-INV-01 through F-INV-10, playbook and ledger. [audit.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/audit.json) pins their digests along with the two source archives, benchmark verifier, six council reports, and prior zero-division summary.

* F-INV-01, 02, 03 and 10 describe the earlier divider widths, scale folding and higher-order workspace. Neither circuit here relies on those interfaces or treats a stored exponent bit as free. A short arithmetic state alone cannot reopen those cases.
* F-INV-04 and 07 concern older polynomial, iterative and integer-root paths. The current methods use direct threshold differences or signed multiplicative factors. I did not import the earlier multiplier estimate as a universal barrier. The measured first step and the new local-cell bounds address these recurrences specifically.
* F-INV-05, 06, 08 and 09 remain closed in their recorded scopes. I did not retune a divider, modify a prior normalization or endpoint, or infer a rotation saving from the packed numerical state. The earlier decks distinguish the official 61,334.6771 result from the local 61,050.7176 run. Neither was rerun here.

### Reproduction

The source archive contains all local Python and C++ source plus [reproduce.ps1](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/reproduce.ps1). It needs Python 3.13 with NumPy, g++ and an existing Windows Kickmix module. [common.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/common.py) uses the read-only local module directory by default and accepts `KICKMIX_DIR`. [official_ref.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/official_ref.py) accepts `INVSQRT_VERIFIER` for the unmodified helper location. Run in a fresh source extraction with

~~~powershell
.\reproduce.ps1
~~~

[gates.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/gates.py) also exposes `kmx()` as a generator of text fragments and prints the complete stream when invoked directly. The recorded SHA-256 uses ASCII with LF. [native.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/native.py) and [replay.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/replay.py) consume the fragments in memory. The isolated first digit and suffix builders are in [prefix.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/prefix.py), [suffix.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/suffix.py) and [extension.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/extension.py). Compiler output is local and disposable. The reproduction wrapper removes the four generated libraries after a successful run. No KMX or KMB file is required.

All trials used CPU only, one arithmetic thread per program and at most two concurrent programs. The final receipts report per-process working sets below 115,000,000 bytes. An earlier larger suffix batch peaked at 417,964,032 bytes and was rerun with a smaller reusable batch. The first exploratory NumPy sweep finished its calculations before failing in Windows memory reporting. I fixed the handle type and replaced that sweep with the broader native scan, whose receipt is [scan.json](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/astra/scan.json). No result depends on the failed report. There are no outstanding jobs from this round.

