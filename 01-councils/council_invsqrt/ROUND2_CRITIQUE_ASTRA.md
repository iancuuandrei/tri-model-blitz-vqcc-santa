# Round 2 · Astra cross-critique and fusion tests

**Vote in brief.** Keep the rounded head, the two-bit residue transport, late rounding and the balanced trit encoders. Reject all three advertised full scores as build forecasts. **No complete sub-52k circuit was established, and the proposed Q35 change to #44 fails before MAIN.** The most promising experiment is a four-bit direct divider with two scale bits embedded in a doubled numerator. Its actual remaining budget is in §8.

I read both [Fable](ROUND1_FABLE.md) and [Neon](ROUND1_NEON.md) in full. Their most useful results survive independently. Several proposed combinations fail precisely at the interfaces. This report separates exact integer checks from isolated product counts, sampled HMR trials, algebraic proofs, conditional budgets and a slow constructive width witness.

## 1. Decisions supported by measurements

* **Fable's odd-divisor identity holds.** With an affine tail I can decode both scale bits in place, then restore both for **2, 4, 6 or 8 products round trip** on the DD examples below. The published Q32/Q33 timeline loses the carry bank well before the scale bits enter MAIN.
* **CH is the same rounded head as mine.** On identical K, d and entry row both produce literally the same addend and borrow. The two-bit decoder from my earlier grids is conditional. On #44 it gives **6,980 wrong signs**. The first six bits work. In the tight scaled five-bit example even the complete state except the sign has 235 conflicting keys.
* **Neon's density construction is real.** I independently obtained **338,726,882** margin and **196.491007** rotation equivalents for ideal L5/R29. It kills the old 31-rotation claim. The five- and four-bit DD cost projections do not follow from it.
* **The seven-product L2 network implements the wrong trits for the fitted masks.** A corrected network costs **five products with three clean wires or six with two**. It assumes the reduced index and injection bits are already present. I also constructed a balanced L3 at **15 products** with eleven clean wires, **16.75** with eight, **17.75** with seven or **19.75** with six. A straightforward two-clean implementation is much dearer.
* **L4/R30 plus the tripled root and RPS-1 meets the rotation target.** The exact rotation charge is **214.407650**, margin **55,645,571**. Its L4 converter, numerator scaling and routing still cost products. There is no corresponding score breakthrough.
* **The six published DD Pascal margins reproduce with an unbounded remainder. All six fail in the physical field.** A doubled numerator, an affine carry rule, and rounding after the octave shift repair them. The updated numerical designs below work with the original four exponent bits through both front divisions. They do not assume undocumented small-input exceptions.

### What was executed

The phase sweeps cover every integer x from 1 through 3,133,452 per configuration. I used the official integer reference r = isqrt(2^130 // x), target = ((r+1)>>1) mod 2^64 and tolerance r>>25. Margins are in 2⁻⁶⁴ turns. I price one T when the combined coarse eighth-turn parity is present. Z and S cost zero. I checked the actual integer angles after each fit. A negative restricted LP value is evidence against that mask family in the tested local angle chart. It is not a proof against all phase encodings. Some failed fits stop at a negative restricted bound, so I report nominal failure counts and the bound separately.

The second check uses a packed Python simulator on raw forward and reverse blocks from the local arithmetic emitters. For each tested block it covers **all x with one deterministic sampled HMR plan per x**. The data and measurement-sign checks of the isolated encoders and residue identities are algebraic. There is no full all-outcome gate proof of a combined circuit, official verification, serialization or upload.

## 2. Fable's identities, and the actual cost of forcing a bit

### The continued fraction

The [independent depth sweep](scripts_astra/r2_independent.json) reproduces 5,5,4,4,3,3,3,3,2,2 at m = 3…12. At m = 7 the two- and three-level worst ratios are 127.5009766 and 0.24854086. At m = 6 depth three gives 1.97674430. This is a result for the specified recurrence initialized at zero. The first discarded term at depth L has order ε^L, so the m = 6 depth-three miss is cubic. The exact identity does not force any implementation to use three divisions. For instance a polynomial correction can remove the leading error without another continued-fraction level. The width count also assumes that a changing denominator costs the same as a fixed odd divisor.

### #44's lowest correction bit is occupied

The relevant [lift and recovery](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_wave11_62837_sub58k/src/folded.py) use T=P>>7, c=(U>>8)−T. The carry erasure stores

    U₀ = T₀
    c₀ = U₀ XOR U₈.

Among 3,133,452 actual inputs the wire is one on **1,571,363**. Replacing it by [k≥4] while leaving the decoder unchanged gives the wrong carry parity on **1,571,364**. Among 447,326 reachable P values there are **519 duplicate images** under P ↦ U>>1. The first two are −254593 and −254592. Those are P-only collisions. The champion's [domain check](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_wave11_62837_sub58k/src/output/domain.json) finds zero conflicts if the entire divisor is also provided. A new divisor-dependent decoder is possible in principle. The existing decoder cannot simply be left in place.

I rederived #44's original P, exceptional recoding for x=1,2,3, folded correction, actual last even row, actual low cyclic masks and calibrated angles. The reproduced minimum slack is **71,998,893**, with zero failures. Replacing the low bits gives these results.

| Change to U | Original-angle failures | Original minimum margin | Misclassified high marker / low exception bit | Restricted refit bound, rounded |
|---|---:|---:|---:|---:|
| Unchanged | 0 | 71,998,893 | 0 / 0 | 71,998,895 |
| Clear U₀, insert [k≥4] | 26 | −14,042,864,486 | 70 / 15 | −1,341,349,057 |
| Round up to even, insert [k≥4] | 68 | −22,974,074,517 | 145 / 32 | −281,906,626 |
| Clear two bits, insert saturated upper bits | 1,885 | −14,802,598,844 | 103 / 23 | −3,075,976,259 |

The classification tests use the actual 255- and 63-input care sets. The plain phase tests give each variant its correct class even when the old classifier is wrong. They are generous to the modification. See [floor](scripts_astra/r2_native_floor.json), [ceil](scripts_astra/r2_native_ceil.json), [two bits](scripts_astra/r2_native_two.json) and [carry witness](scripts_astra/r2_witness.json).

### What the three-product decoder buys

Write zⱼ for the entering negativity of row −j and dᵢ for divisor bit i. The low input parity equals the final r₀ XOR 1 XOR the low operand bits of rows 1…6. Row 7 contributes zero because #44's last operand is even. Each of rows 3 and 4 uses one product in

    cⱼ = dⱼ₋₁ XOR ((1 XOR zⱼ XOR z₂) AND (dⱼ₋₁ XOR dⱼ₋₂)).

Row 5 uses d₄ XOR ((1 XOR d₄) AND (z₅ XOR z₂ XOR d₃)). All other contributions are affine. This is a genuine **three-product** read into a clean qubit. After phasing, uncompute the temporary by HMR, Z_IF or NEG_IF for the affine part and three CZ_IF operations on the same live factors. The sign coefficient is the temporary XOR its formula and vanishes on both outcomes. [The test](scripts_astra/r2_rps.py) covers 32,768 assignments and both outcomes. If the decoded bit overwrites r₀ itself, inverse arithmetic needs r₀ again. Repeating the XOR costs three more. Releasing a divisor control before repayment invalidates the cheap argument. None of these operations recovers the missing lift parity.

### A cheaper two-passenger decoder for the new fusions

Use the signed power-of-two tail in §5 and let opⱼ denote its magnitude. Restore the original two input bits by adding, modulo four,

    r_final + 2d + (1−2z₀)d + Σⱼ (1−2zⱼ) opⱼ.

The rule vⱼ feeding each truncated magnitude is affine. The sign only multiplies an operand bit at the second column. The carry into that column is the XOR of all pairwise products of the first-column terms. Thus the low output is affine and the second output equals r₁ XOR a quadratic form in r₀, d and the stored signs. Factor the alternating matrix over GF(2). XOR the quadratic part into r₁ first, then update r₀. Invert that order after the phase. Each rank-two block costs one CCX on affine controls. This needs **zero additional clean wires**. For a separate clean destination each quadratic can instead be measured and paid by conditioned CZs.

| Grid, physical shift sh | Products to decode bit 1 | Round trip for both |
|---|---:|---:|
| DD4 L3, sh=2 | 1 | 2 |
| DD4 L2, sh=3 | 2 | 4 |
| DD5 L2, sh=4 | 3 | 6 |
| DD6 L2, sh=5 | 4 | 8 |
| Tripled root 6 L4, sh=5, plain rounding | 5 | 10 |

[Factor masks and exhaustive local tests](scripts_astra/r2_rps.json) use variable order d₁…dₘ,z₀…z_sh,r₀. Each retained run also checked the transported bits on every legal x. Oddness makes the offset convenient. Recovery still needs the actual row signs and magnitude rules. The perturbation of an unscaled ideal 2²⁷ numerator by p costs **p√n/(8a)** of tolerance, only approximately p/8. Scaling or rounding the numerator changes this ratio. Fable's uniform random upstream errors cannot predict the errors at the actual extremal inputs.

## 3. CH, prefix retirement and the missing carry bank

For a fixed numerator centre K and entry shift s both heads perform exactly

    D=d·2^s, H=floor(K/D+1/2), R₀=M−H·D, S=[R₀<0].
    Y₂=(H−S)·2^(s+sh)+Ylo.

There is **no strictly cheaper identity**. H is divisor-only. The high word H−S is data-dependent. The physical field already stores S. END can keep that bit without allocating another. It can also compute a single phase mask on a clean line, or retire S if a valid decoder exists. A compact END at the quoted product price needs its own schedule.

For the #44 numerator, s=12 and F=22 are legal, and the first high word agrees exactly. The quarter decoder from my first paper is conditional on the numerator excursion and the grid. For the actual #44 masks, using 1,2,3,4,5,6 leading Ylo digits gives **21,9,4,2,1,0 conflicting keys** respectively. The midpoint predicate gives 38,079 / 6,980 / 1,281 / 322 / 10 / 0 wrong signs. This corrects any impression that my two-bit rule transfers universally. Fable's initial remainder and the old quotient are compatible. That alone does not create a spare sign wire.

**Physical counterexample on the scaled DD5 L2 RPS-2 design.** Take x=1,116,792 and x=1,183,685. Both have d=67, k=0, H=34, Ylo=1,852,200 and the complete three low residue bits equal 4. Their entering numerators are 306,338,104 and 297,556,280. The only surviving distinction is S=0 versus S=1. These numerators differ by exactly 67·2¹⁷. Measuring S with no retained distinction irreversibly merges the inputs.

| Build at its tight s | Conflicts from d and all Ylo | Conflicts even including retained k and the low residue |
|---|---:|---:|
| DD4 L2 RPS-2 | 244 | 241 |
| DD4 L3 RPS-2 | 7,822 | 3,512 |
| DD5 L2 RPS-2 | 239 | 235 |
| DD5 L3 RPS-2 | 0 | 0 |
| DD6 L2 RPS-2 with bias −1 | 243 | 229 |
| Tripled root 6 L4 RPS-1 | 835 | 586 |

Counts are distinct conflicting keys for each projection. Splitting a key into several refined keys can increase their count. All listed designs have **zero input aliases with S retained**. [Full-key tests](scripts_astra/r2_edges.json) and [explicit witnesses](scripts_astra/r2_witness.json) also cover RPS-1. Neon's ideal dyadic INSEP result is a statement about one mapping and one cut. Its exception count assumes address flags already exist. In the cited exp9 code the 14/30/58 figure is literally twice (2 + the sum of exceptional lookahead widths). There is no synthesis there for the address flags or simultaneous clean-wire schedule.

### Realizing the rounded head

The bit expansion in Fable's estimate does not by itself implement arbitrary parity of H with signed rows. I used an exact signed expansion. For n=m+1, 0≤H<2^n and binary bits bᵢ of H,

    −2H = 1 − 2^n − Σᵢ(2bᵢ−1)·2^i.

Multiply by d·2^(s−1). The extra column at s−1 is ordinary live data and ends unchanged. Use fixed directions on the outer two rows. For each inner row, complement its target by bᵢ before and after the add. The chosen K changes at most the top two field bits by a constant add, an affine permutation. The two directions are counted separately.

I synthesized the Boolean frame controls by varying input polarity, lifting up to two product terms and factoring the residual quadratic part. Higher monomials use a dirty ladder. The frame toggles all relevant bits by CNOT conjugation. Two free lines are available during frame computation and again during the adder. These are constructive costs of one specific decomposition, not lower bounds. The adder tape and independently evaluated frame functions passed every local divisor and target assignment with a sampled measurement plan.

| m | Ordinary 2²⁷ head, round trip | Repaired L2 head, round trip | L2 adder component | L2 direction-function component |
|---|---:|---:|---:|---:|
| 4 | 120.25 | 124.25 | 60.25 | 64 |
| 5 | 280.50 | 284.50 | 80.50 | 204 |
| 6 | 947.75 | 1,003.75 | 103.75 | 900 |

The four-bit L3 head costs **100.25**. The raw L2 and L3 results are in [head schedules](scripts_astra/r2_head.json) and [local verification](scripts_astra/r2_framecheck.json). Large values identify a weakness of this generic synthesis. A shared frame program or a direct residue permutation could be far cheaper. Counting only the modular arithmetic and assuming every frame exists on a free wire misses most of my actual price.

## 4. Neon phase lattices and real encoders

### Which claims survive

The independently reconstructed, shifted last pair at L5/R29 gives **0 failures**, margin 338,726,882 at x=3,132,982 and 196.491006738 equivalents including one direct T. At R28 the same construction fails 31,857 inputs with margin −1,121,477,000 at x=104,475. This is exact coverage with freely chosen masks on each x. It provides no cheap way of generating those masks. [Independent search](scripts_astra/r2_independent.py)

The equal-block gain calculation is useful design guidance. The concentration theorem for exact subset sums, or for intervals shorter than the minimum step, cannot be applied to arbitrary real angular bins on a circle without a separation hypothesis. Even the equality assertion for bins fails with two unequal weights 0.4 and 0.6 in the three equal bins of [0,1] with the right endpoint included. Counts are 1,2,1. The endpoint convention and modular collisions require separate treatment. The stated density exponent 0.631 also differs from 1. I accept the R29 construction, not a proof of a universal optimal base or R28 impossibility. The outcome-by-outcome lower bound R≥24 in my first paper is compatible with this result.

The claimed Q27 information floor has two issues. There are eleven exponents, so an ordinary three-bit k loses classes, for instance on powers of four sharing a mantissa. Also the endpoint n=2²⁰ gives Y₂₅=2²⁵, outside the suggested implicit-leading-bit convention. A special code could handle that case. An injection is an upper bound on achievable representation width, not a lower bound. Overall entropy only forces 22 wires. The 72-bit polynomial remainder is one algorithm's representation. A half-ulp worst-case allowance of exactly one tolerance does not preclude correlations on a discrete grid. Nor do the fixed-width CR comparisons prove a universal dominance theorem. I agree that the central partial-root span becomes largely independent of m and that the tested low-m CR rows are expensive. The d² triangular identity is valid, but retaining all d² bits at once is again one schedule.

### Full-turn correction missing from the modular LP

Let B=3^L, f=R−2L, W the phase integer defined in §5, qtot=W>>(f+L), q=qtot mod B. Balanced digits represent qtot−B J, where **J=floor((qtot+floor(B/2))/B)**. The actual coarse pair weights are signed −1/(8·3^j) and +1/(8·3^j) plus the small interleave offset. Add **J/8 turns**, modulo one, using the three bits of J mod 8. Combine #44's special eighths with J when applicable.

This lift is essential before claiming verifier equivalence. In the unmodified DD5 L2 test J mod 8 is nonzero on **206** rows, and adding only floor(qtot/B) gets **158** wrong. L3 gives 237 and 191 respectively. The 64 wrapped inputs are only part of the task. The marks in my receipts use the full signed sums plus J, not merely the residue modulo one eighth.

Each integer angle is in 2⁻⁶⁴ turns. A future Z_POW half-turn operand is angle/2⁶³. A multiple of 2⁶² units is Clifford. An odd multiple of 2⁶¹ is a direct T. Every other angle is paid. With one combined odd-eighth mask, the nominal price is

    ε = π·minimum_integer_slack / (2^64 R)
    C = (1 + R·(0.56 log₂(1/ε)+5.3))/4.

The numerical charge includes that T. Producing the predicate is a separate Boolean cost. Keeping #44's old separate T occurrences would require repricing them. The simulator counts a Z_POW under its classical execution predicate even if its quantum target is zero. No conditioning on x can be obtained from HMR.

### L2 repair

Neon's exp16b checks ordinary base-three digits q//3 and q%3. Its exp17 fit uses balanced digits of (q+4) mod 9 followed by subtracting one from each trit. Even assigning the most favorable sign order, the exp16b outputs give **12 wrong coarse bins in 36 states**. For q=2 the unsigned code represents (0,−1), whereas the fit needs (+1,−1). The difference is one third of the eighth-turn circle. A zero-cost permutation of the two weights cannot implement that carry.

Let x,y,z,t denote bits 0…3 of q in 0…8. Use a and b for the two injection bits, most significant first. Here juxtaposition is AND and + denotes XOR. The following produces (negative,positive) masks in exactly the order used by my fitter.

    V = yz
    W = x(z+V)
    E₂ = 1+x+y+z+t+W
    T = x(y+V) + E₂b
    low pair  = (t+y+V+W+T, z+x+V+T)
    H = W + (1+y+z+V)a
    high pair = (V+H, y+z+H).

Only three temporary wires are needed. Accumulate the two products of T into one wire. After both low phases, measure it and pay the two product signs by CZ_IF on the retained factors. Update W to H in place. Measure H and pay its two products, then measure V and pay yz. Total **five products**.

With **two clean wires**, overwrite V by D=V+x(y+z)+E₂b. Read the low pair as (t+y+D,z+x+W+D). Measure D and pay its three products. Recompute V for the high pair, then proceed as above. Total **six products**. [Code and all 36 × 8 joint outcome tests](scripts_astra/r2_encoder.py). The corrected encoder still requires four reduced index bits and two injection bits simultaneously. #44's four-lane router does not already present those six bits at a common cut.

### L3 repair

Exp10 checks integer arithmetic with Python OR, ordinary adds, remainder by three and comparisons. Its 18-product subtotal excludes three injection products and does not provide sign repairs. It assigns two products each to ge9 and ge18 without giving those circuits. My construction instead decomposes q into a balanced nine and a signed remainder.

Using input bits x,y,z,a,b in increasing order, compute B=yz, F=xz, C=xB, A=B+F+C. The three thresholds [q≥5], [q≥14], [q≥23] are

    l = a+b+(a+A)(b+A)
    m = b+aB
    h = b(a+C).

These cost six products altogether. H₀=l+m+h and H₁=m encode floor((q+4)/9). One product injects the first sub-bit into h. Phase the high pair and erase that temporary. Compute r=q−9H mod 16 using three borrow products. Its signed value lies between −4 and 4. The signed two-trit formulas in [r2_l3.py](scripts_astra/r2_l3.py) need five more products including both injections.

Keeping B,F,C, both H bits, three borrows and three suffix temporaries takes eleven clean wires and **15 products**. With eight clean wires release B,F,C early. After measuring H, reconstruct no products for outcome 00, only B for the single H₁ debt, and three products when H₀ is owed. Expected premium (0+1+3+3)/4=1.75. With seven wires inject the final borrow separately into each affected mask, costing one more. With six wires perform and undo the in-place four-bit low subtraction, recreating the borrows. The two high H bits and the five original q bits are restored before H repayment. The [216-state check](scripts_astra/r2_l3.json) verifies 1,296 mask bits and every independent sign coefficient. These prices assume free access to the five reduced q lines and three injection inputs.

For comparison I priced an explicit two-clean implementation that recomputes the indicator functions using ANF, including HMR sign payment. It costs **166 products for L3 and 2,574 for L4**. This is a conservative fallback, not an optimality claim. It explains why a low angle charge does not imply a matching oracle. [Low-bank masks](scripts_astra/r2_lowbank.json)

## 5. All-input fusion method and repaired numerical results

First, I reproduced all six exp17 Pascal LP margins with the identical unbounded recurrence. The second pass narrows the signed remainder to m+3−j bits immediately after each tapered addition. The result is a different mask family.

| m, bank | Unbounded integer margin | Actual wrap events | Nominal bad x after wrap | Restricted local LP upper bound after wrap |
|---|---:|---:|---:|---:|
| 4, L2 | 118,957,352 | 1,112 | 595 | −1,836,818,888 |
| 4, L3 | 32,747,754 | 713 | 483 | −308,139,536 |
| 5, L2 | 61,816,733 | 431 | 313 | −1,636,195,618 |
| 5, L3 | 11,055,301 | 308 | 321 | −1,243,863,569 |
| 6, L2 | 77,562,273 | 236 | 158 | −3,743,040,705 |
| 6, L3 | 28,221,116 | 165 | 197 | −2,899,533,904 |

The [receipts](scripts_astra/r2_neon.json) show the same margins to within two integer units of the published fits. A wrap event is a row update, not necessarily a distinct x. A rounded phase word also cannot silently drop its guard bit. Its information must survive the inverse.

### Replacement arithmetic

Keep four k bits through the front, then move p=1 or 2 bits into a widened numerator. This avoids silently merging k=7,8,9,10. Set r=(k>>(3−p)) mod 2^p. Retain k₃ and the bottom 3−p bits. Unlike naive saturation there is no special class in the DD or tripled-root tests. For DD let N=2²⁷+2P+C(P) using the exact exp17 map. For my six-bit cancellation let N=3·2²⁵+U from the F13 construction of Round 1.

    L2 DD        scale α = 9/4,    sh = m−1, R=31
    L3 DD        scale α = 27/8,   sh = m−2, R=30
    L4 root ×3   scale α = 27/8,   sh = m−1, R=30
    M = 2^p floor((α(N+bias)−r)/2^p + 1/2) + r

The factors include a doubling relative to the original scaled numerator. The extra low column absorbs parking noise. Shifting the rounded head by one usually cancels a purported one-wire saving. A second passenger is often what gets the arithmetic back to two usable carries.

Use s from the table below. Form R₀=M−H(d)(d<<s) around the scaled centre K. Execute t=s−1 down to −sh inclusive. At the positive and zero shifts add or subtract d<<t. At t=−j take (d>>j)+v, with v=z₁ on the first row, 1−z₂ on the second and dⱼ₋₁ thereafter. The L4 root uses dⱼ₋₁ on every row. Restore every sign before inverse exit. Form Y₂ with the high integer H−S, **shift before rounding**, and take W=((Y₂<<k)+1)>>1. Then generate the balanced masks and J. This order matters. When k>0, the guard contributes a real phase bit instead of rounding the mantissa one octave too early. If k=0 the increment still costs logic.

| Arithmetic | p | Bias | s | F | Q in suffix test | Clean | Exact margin | Worst-margin x | Paid equivalents |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DD4 L2 | 2 | 0 | 19 | 26 | 34 | 2 | 110,415,183 | 2,577,139 | 217.461022 |
| DD4 L3 | 2 | 0 | 19 | 26 | 34 | 2 | 51,105,711 | 1,479 | 214.923336 |
| DD5 L2 | 1 | 0 | 17 | 25 | 34 | 1 | 92,077,143 | 919 | 218.598204 |
| DD5 L2 | 2 | 0 | 17 | 25 | 34 | 2 | 67,204,883 | 430,644 | 220.569767 |
| DD5 L3 | 2 | 0 | 18 | 26 | 34 | 1 | 16,307,303 | 779 | 221.844794 |
| DD6 L2 | 1 | −1 | 15 | 24 | 35 | 2 | 118,952,434 | 4,938 | 216.994705 |
| DD6 L2 | 2 | −1 | 15 | 24 | 34 | 2 | 92,735,712 | 168 | 218.553581 |
| DD6 L3 | 2 | 0 | 16 | 25 | 34 | 1 | 31,570,213 | 932,418 | 217.842002 |
| Root ×3, m6 L4 | 1 | −1 | 15 | 24 | 35 | 2 | 55,645,571 | 267,551 | 214.407650 |
| Root ×3, m6 L4 | 2 | −2 | 15 | 24 | 34 | 2 | 24,660,967 | 903,624 | 219.338607 |

All these rows have zero physical wraps, zero phase failures and correct transported bits. The [independent suffix replay](scripts_astra/r2_suffix_replay.json) and [six-bit repair](scripts_astra/r2_repair_replay.json) use a different serial calculation and the actual emitted row blocks. F is the single physical MAIN field s+m+3 including the original sign, all departing signs and the residual low wires. Q denotes the configured cap on that suffix. It does not certify the unimplemented fast HO and router at the same cap.

The −1 six-bit bias is important. At the zero bias the s=15 DD6 L2 head hits its boundary on eleven RPS-1 or nine RPS-2 rows. Reducing the input to scaling by one resolves all those cases. The logged clip count is zero for both selected biased variants. The six-bit tripled-root L4 result saves 40.884 equivalents over its 255.292 Round 1 angle bank. The seven-bit version's best tested doubled L4 RPS-1 charge is 224.470385. The narrower original L1/L2/L3 experiments did not achieve 215 on those root grids. [Doubled bank](scripts_astra/r2_amp.json) · [bias changes](scripts_astra/r2_repair.json) · [original cross tests](scripts_astra/r2_cross.json)

The large modified root denominator is helpful for the fine grid. It does not make scaling free. All low-order tables, shift networks and high masks must be generated from the same N. A lookup or an oracle on the ideal reference cannot be substituted for an emitted reversible mapping.

## 6. Every live cut in the direct divider

I issued only isolated operations against the existing local #38 arithmetic emitter. The forward state and restoration were checked by an independent packed implementation on all x at Q34, with sampled measurement outcomes. The table prices the exact, negative-delta direction with f₁=5, f₂=2. It includes the allocated sign extension and replays the discarded low columns. A simpler positive-delta centring changes the rounding and needs a new numerical test.

| State at Q34 before scratch | DD4 | DD5 | DD6 | Clean lines |
|---|---:|---:|---:|---:|
| x | 22 | 22 | 22 | 12 |
| NORM peak | 34 | 34 | 34 | 0 |
| Normalized n with true k | 26 | 26 | 26 | 8 |
| ROOT peak | 32 | 33 | 34 | 2 / 1 / 0 |
| Negative CENTRE peak | 34 | 34 | 34 | 0 |
| DIV1 input including one extension | 4+4+19 | 4+5+18 | 4+6+17 | 7 |
| DIV1 after each of five new low columns | 28…32 | 28…32 | 28…32 | 6…2 |
| DIV1 output after two measurements | 4+4+22 | 4+5+21 | 4+6+20 | 4 |
| DIV2 exact | 30 | 30 | 30 | 4 |
| DIV2 extensions | 31,32 | 31,32 | 31,32 | 3,2 |
| Corrected P input to HO | 4+4+22 | 4+5+21 | 4+6+20 | 4 |
| Unscaled U with a nominal extra bit | 31 | 31 | 31 | 3 |
| Scaled DD L2 head and suffix, p=1 | 33 | 33 | 33 | 1 |
| Scaled DD L2 head and suffix, p=2 | 32 | 32 | 32 | 2 |
| Scaled DD L3 suffix, p=2 | 32 | 33 | 33 | 2 / 1 / 1 |
| END after in-place RPS decode | unchanged | unchanged | unchanged | same until a justified release |

The 31-wire U row is a nominal format. Eleven DD6 inputs attain +1,048,576, one past signed 21-bit maximum. Bias −1 before the final materialization or a wider intermediate is essential. The narrow first-divider signed width quoted in the competitor ledger overflows on **16,629 / 8,457 / 4,050** rows for m=4/5/6. Actual D1 ranges are [−1064448,1040254], [−528305,522224] and [−263144,261630]. The full four-bit exponent has to live until an actual marker encoding appears. Simply choosing a three-bit saturated k makes the inputs 1,4,16,64 indistinguishable after normalization. A Gray perturbation copied from #44 is not universally safe. For instance, [one guard experiment](scripts_astra/r2_directguard.json) passes the DD4 L2 p=2 LP with 34,338,668 slack yet has **30 small-input aliases**. I discarded it.

### Actual product accounting for the priced blocks

| Both directions, Q34 | DD4 | DD5 | DD6 |
|---|---:|---:|---:|
| NORM | 94.25 | 94.25 | 94.25 |
| ROOT | 28 | 40 | 54 |
| Negative CENTRE | 36 | 33.5 | 31 |
| DIV1 with residue | 202.75 | 233 | 259.25 |
| DIV2 with residue | 209.25 | 246 | 276.25 |
| **Front total** | **570.25** | **646.75** | **714.75** |
| Same two dividers alone at Q35 | 407 | 463.5 | 515 |
| Same two dividers alone at Q34 | 412 | 479 | 535.5 |
| Same two dividers alone at Q33 | 475.25 | 563 | 642 |
| Q32 | no free tail wire | no free tail wire | no free tail wire |

Shrinking DD6 from Q35 to Q33 costs **127 products in the two dividers alone**, without HO. The original NORM allocator also fails at Q33. I bypassed that cut only in isolated post-centre pricing. At Q32 all three tested DIV1s fail because the hybrid adder has no clean line for a constant. These are failures of this emitter. They do not prove physical impossibility, and a redesigned shorter divider must be tested separately. The proposed shorter DIV2 in Fable's ledger has no such proof. [Raw blocks](scripts_astra/r2_cells_dd.json) · [packed replay](scripts_astra/r2_front_replay.json) · [bank sweep](scripts_astra/r2_narrow.json)

For an ordinary full row the available emitter returns the following exact expected products. Two clean wires give **6.25, 8.25 and 10.25 reverse** at m=4,5,6. The cited exp16b immediate table has a null entry for m=5 with two clean wires. A deferred number in the prose is not proof of an integrated schedule. The local emitter can do slightly better on that row.

| m | One wire forward / reverse | Two | Three | Four |
|---|---:|---:|---:|---:|
| 4 | 9 / 9 | 5 / 6.25 | 5 / 5.5 | 5 / 5 |
| 5 | 11 / 11 | 6 / 8.25 | 6 / 7 | 6 / 6.5 |
| 6 | 13 / 13 | 7 / 10.25 | 7 / 8.5 | 7 / 8 |
| 7 | 15 / 15 | 8 / 12.25 | 8 / 10.25 | 8 / 9.5 |

These figures matter more than an isolated rotation. For DD5 L2 at Q34 the **same 17 exact rows and four tail rows** cost 438 with one free line and **282.25** with two. DD6 L2 at s=15 falls from **480 to 316**. Neither figure includes the variable head. The best proof of available carries is the state at that particular row.

### Higher order is still the unfunded block

I reproduced zero collisions of 2P+C over the full consecutive P intervals. The minimum increment is one. Among legal inputs the exact correction error intervals are [−2,+2], [−3,+4], [−1,+2]. For m4 the larger consecutive interval includes error +3. A monotone map does not pay for its inverse or its lookup.

Exp17 evaluates its tail using a *signed* midpoint segment, a signed quantized displacement and floating-point coefficients. Exp18's cost entries are explicit literals. To price an exact conventional implementation I solved, separately in each signed segment, for integer A and B such that floor((A+B i)/2^f) reproduces the specified rounded value at every displacement index i. I tried increasing f and checked the full table. For each slope, the allowed intercepts are found by intersecting the output intervals. Opposite segments are not exact negatives because of the even higher terms.

| m | Signed segments / distinct rows | Displacement bits | Tail values | Opposite-pair sums | First common f | A signed + B unsigned bits |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 256 / 249 | 7 | −9709…10832 | 0…1123 | 12 | 27+14 |
| 5 | 64 / 61 | 5 | −1243…1313 | 0…70 | 8 | 20+10 |
| 6 | 32 / 29 | 5 | −157…161 | 0…5 | 8 | 17+8 |

Thus a simultaneous direct coefficient load, before any accumulator scratch at the 30-wire cut, reaches **71 / 60 / 55 wires** in this implementation. A signed folding trick needs extra corrections. A streamed implementation can spend fewer wires by reloading and erasing. Neither has a verified 205/80/40-product implementation here. The nine XOR strings only count their pair terms. In-place carry recovery, changing the sign frame, coefficient scaling, the term 3·S, and reconstitution of a measured non-affine table are separate tasks. The exact tripler from my first report costs 2w−3 per direction on a w-bit signed integer with extension wires. A cheaper folded multiply may exist. [Integer interpolation and monotonicity checks](scripts_astra/r2_ho.json)

## 7. The immediate #44 proposal

The unchanged frontend has a measurable width cost before any parking. At Q36 its raw DIV1 and DIV2 including low repairs cost 337.5 and 255 before the final affine simplifier. At Q35 those become 352.5 and 262, **+22 products**. The pre-HO total is **796.75**. The actual [allocator trace](scripts_astra/r2_cells_44.json) reaches 35 live wires in FIVE and fails requesting one more. Q34 fails there too. The carry reconstruction later expects five clean lines at a 31-live cut. RPS applied at the end of HO cannot repair either shortage.

I also found a passing numerical variant so that rejection does not rest on a failed rounding convention. Retain the exact old P and exception map. With N=2²⁷+U, h=[k≥4] on the recoded k, use

    M=2 floor((9N+16−4h)/8)+h.

Take L2, s=13, sh=6 with the affine tail and late rounding. Combine J with the original 6/4/3 eighth-turn offsets on x=1/2/3. There are **zero failures**, slack **95,153** at x=1,097,209, worst ratio **0.9999969281** at 1,260. The tiny margin costs **261.643966** equivalents including one combined T. The independently replayed Q35 suffix uses F=23, two stored scale bits and **three clean wires**, costs **308.5** and passes all inputs. Its two-bit predictor is wrong 25,258 times. [Fitted variant 16](scripts_astra/r2_chassistune.json) · [independent replay](scripts_astra/r2_champ_replay.json)

At Q35 the 58,583.97 target permits 1,673.827714 total equivalents. Even granting free scaling and an in-place width reduction, retaining 1,501.5 products and replacing the phase bank by 216.59 plus five encoder products gives **60,308.15**. The same calculation with the actual new fit and two-clean encoder gives **61,920.04**. Neither is a circuit score.

For the redesigned suffix, subtract 796.75, 308.5, 6 and 261.643966 from the cap. Only **300.934** products remain for HO, scaling, the head, class transformations and the rest of END. The old HO and END alone cost 304.25. If all of those old costs were retained for the sake of comparison the total is **58,700.04 before the new head**, and they do not fit as emitted. A direct claim of an exact Q35 score would be false. My vote is against an immediate #44 patch.

## 8. Full budget, construction witness and ranked vote

The table below gives head prices from §3 and measured front and suffix kernels, plus the factored RPS round trip, angle price and an isolated converter. The remaining budget must still buy higher order, scale change, the entire mask router, the late increment, assembly and reduction of the index and any additional measurement repairs. L2 uses six products with two clean wires *after* input preparation. The L3 row intentionally grants the eleven-clean 15-product implementation as a sensitivity limit. It does not fit the two available slots.

| Q34, p=2 | Front | Suffix | RPS | Head | Isolated encoder | Left at 52k | Left at 48k |
|---|---:|---:|---:|---:|---:|---:|---:|
| DD4 L2 | 570.25 | 239.50 | 4 | 124.25 | 6 | **367.951** | **250.304** |
| DD4 L3 | 570.25 | 233.50 | 2 | 100.25 | 15 | **393.488** | **275.841** |
| DD5 L2 | 646.75 | 282.25 | 6 | 284.50 | 6 | **83.342** | **−34.305** |
| DD6 L2 | 714.75 | 316.00 | 8 | 1,003.75 | 6 | **−737.642** | **−855.289** |

Using the actual two-clean L3 example consumes 151 more products, leaving 242.488 at 52k. Even before loading a head, DD5 would have 367.842 and DD6 266.108 for all outstanding work. Granting the optimistic competitor HO and END prices and a free head still gives **52,862.17** and **53,767.72** for those two L2 rows. On DD4 L3, granting a 220-product HO and 122 more products for routing gives **50,249.39**, still assuming the large-bank encoder and no other overhead. A falsifiable sub-48k gate for DD4 L2 is therefore **all outstanding work under 250.304**, or a measured reduction elsewhere.

The tripled root has a different bottleneck. Even using the very favorable first-round front model of 842.25, its Q35 p=1 row already consumes 842.25+318.75+214.40765, scoring **48,139.27 before the correction, head, L4 conversion or router**. The p=2 Q34 variant has just 21.426 products left at 48k on those assumptions. The no-extra-arithmetic promise for ternary scaling does not hold.

### Separating width from a fast circuit

For a complete costed but intentionally slow width witness I also counted a literal reversible realization. At the six selected cuts, D=Q−2 data wires suffice. After the front map, pad each source (d,k,P) to D bits. The image contains d, the retained k and the encoded M−K field. No two inputs alias in the [full-domain test](scripts_astra/r2_edges.json). Add one marker and borrow the other wire. Transpose each (source,0) with (image,1) by mapping their difference onto the marker with affine gates, then one D-controlled NOT, then undo the affine change. These transpositions are disjoint. Flip the marker at the end. Reverse the construction on return. This computes the actual formula without storing a reference phase table. It is an existence argument and an exceedingly poor arithmetic implementation.

One dirty split uses 8(D−3) products here. This alone gives 1,453,921,728 products at D=32 for both directions together. With the actual row counts, a field head, factorized passengers and a direct ANF terminal, the literal full score is approximately 49.4 billion on DD. It establishes no useful lower bound. The [ledger](scripts_astra/r2_bound.py) and [priced alternatives](scripts_astra/r2_vote.json) are explicit to prevent a false inference that an injective table can be run at its row-count estimate. Its direct ANF terminal generates the masks themselves and pays the full lift. It does not additionally use the isolated converter. I have not emitted that expansion.

### Evidence and reproduction

I used only the native Windows CPU. Batches contain 32,768 inputs. The largest observed numerical sweep process was under 224 MB working set. The raw front simulation stayed under 69 MB and the suffix replay under 127 MB. No process was killed, no WSL or Kaggle work was done, and no existing experiment was modified. Only local diagnostic scripts and small JSON receipts are retained. Run these commands in [scripts_astra](scripts_astra/) with Python, NumPy, SciPy and psutil, one thread for BLAS and OpenMP. The first step regenerates temporary local arrays from the formulas.

    python -B r2_make.py
    python -B r2_fuse.py
    python -B r2_campaign.py chassis direct cross directguard
    python -B r2_tuned.py
    python -B r2_amp.py
    python -B r2_repair.py
    python -B r2_chassistune.py
    python -B r2_native.py
    python -B r2_cells.py dd
    python -B r2_cells.py 44
    python -B r2_narrow.py
    python -B r2_verify.py front suffix repair champ
    python -B r2_edges.py
    python -B r2_witness.py
    python -B r2_independent.py
    python -B r2_encoder.py
    python -B r2_l3.py
    python -B r2_lowbank.py
    python -B r2_rps.py
    python -B r2_ho.py
    python -B r2_head.py
    python -B r2_framecheck.py
    python -B r2_bound.py
    python -B r2_summary.py

The authoritative [verifier](D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py) hash remained ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a. Relevant code is [Kickmix](D:/tri-model-blitz/04-google-quantum-vqcc/third_party/Qualtran/kickmix/src/kickmix/sim/sim.h), [#44](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_wave11_62837_sub58k/METHOD.md), [#38](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_wave10_m6_dd_q35/METHOD.md), [Fable's head](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_fable52_invsqrt_math/exp4_centered_head.py), [Fable's noisy sweep](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_fable52_invsqrt_math/exp3_rps_lp.py), [Neon exp16b](scripts_neon/exp16b_l2_encoder_and_mod4_check.py), [exp10](scripts_neon/exp10_ternary_and_ho_csa.py), [exp17](scripts_neon/exp17_zero_coll_pascal_cert.py) and [exp18](scripts_neon/exp18_master_ledger.py).

### Brutally honest ranked vote for Round 3

1. **DD4, doubled numerator, RPS-2, rounded head, L2/R31.** Keep S. This has the most room with a real two-clean encoder. Make an isolated HO and router meet the 367.951-product combined gate for 52k before attempting an integrated run. Require a second implementation to verify every class and all HMR signs.
2. **DD4 L3/R30 as a conditional challenger.** It has an excellent 100.25-product head and an exact 214.923336 rotation charge. Promote it only if the converter and its inputs fit in the actual active bank. A 15-product truth formula that needs eleven temporary lines is insufficient.
3. **DD5 L2 RPS-2 as the control experiment.** It exposes the clean-bank effect directly and has a positive margin. It needs a substantially cheaper joint head and HO. The same criticism applies more strongly to DD6 at my measured head price.
4. **Retain the tripled-root L4 result for the phase work.** It proves a real 214.407650 charge and a valid carrier. It does not fund its own L4 implementation.
5. **Do not launch #44 plus RPS-1 as a fast record attempt.** The original generator overflows in FIVE. The low wire is part of the proof of reversibility. Neither the old budget nor the new complete arithmetic supports an immediate V30 win.

The council can claim working arithmetic bridges and reusable low-wire primitives. It cannot yet claim a certified win over V30, a private ranking, or a sub-52k circuit.
