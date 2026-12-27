# Round 1 · Astra · What survives contact with the reversible circuit

**Vote to keep the certified 36-wire continued-root circuit as the implementation baseline. No tested replacement here earns a sub-52k or sub-45k build.** The most useful new primitive is an asymmetric two-clean-wire carry increment costing **8 forward and 34.5 backward**. The most useful negative result is an explicit alias in the proposed reverse cut. Fourteen pairs have identical `(d,Y,min(k,7))` in Cut 9. **One particular residual bit separates every pair.** I implemented a division-free reconstruction of `x` from that repaired 36-bit code and checked it on all inputs. It costs **1,111** products before erasing the code.

Three different claims deserve separate treatment.

* **Verified on all 3,133,452 legal x.** I ran the two existing binaries with Windows Kickmix, one independently seeded simulation draw per x, checked every scratch bit and restored input, and compared the exact 64-bit phases. I also ran separate exact integer models and bit-packed gate checks as detailed below.
* **Exact constructive costs.** In-memory gate fragments, algebraic XOR/AND circuits and repeated, counted gate templates have explicit implementations. For an XOR/AND graph, the product count is after liveness pruning. These are upper bounds for specific programs. No general complexity lower bound follows. Truth-table permutations below are counted by decomposition, without listing tens of millions of operations.
* **Projected end to end.** Only the two old binaries were executed end to end in Kickmix. New complete scores refer to priced constructions or conditional compositions. The old DD6/CR6 figures are taken from the specified [Astra ledger](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND3_ASTRA.md) and [Neon ledger](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND3_NEON.md). The latter explicitly estimates CR6 LOW. I had the V30 stage estimates and the continued-root model, with no executable V30 among the named references. There is no independent V30 binary verdict here.

## 1. Baseline, accounting and reproducibility

The [verifier](D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py) sets `r=isqrt(2^130 // x)`, `target=((r+1)>>1) mod 2^64`, `tol=r>>25`. I used the signed view of the unsigned phase difference. If the least slack in those units is `s>0`, the phase bill for R arbitrary rotations and t direct Ts is

    ( t + R · (0.56 log2(2^64 R / (π s)) + 5.3) ) / 4 .

A product is one executed CCX, CCZ or CSWAP. A fair one-bit guard costs half a product. All scores multiply the whole bill by Q. A sign proof checks the coefficient of each independent measurement outcome, which is stronger than drawing one outcome. [Native replay](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/native.json) · [KMX accounting](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/mbu.json)

| Existing binary | Q | Static products | Expected | HMR | Z_POW, arbitrary, T | Least slack | One-draw score |
|---|---:|---:|---:|---:|---|---:|---:|
| lowtof | 67 | 1,154 | 1,149.5 | 954 | 36, 33, 1 | 17,348,404 at 519 | 93,379.676061 |
| Cut 9 | 36 | 1,560 | 1,476.25 | 1,259 | 36, 33, 2 | 71,998,893 at 698 | 61,604.655353 |

Both gave zero failures. The respective one-draw product means were 1,149.499464 and 1,476.249036. The exact expectation-model scores are 93,379.711983 and 61,604.690072. Small differences from archived simulation means reflect measurement sampling. The full official three-salt evidence remains the prior team's result. The angle bill on lowtof is **244.227045**, appreciably above the dossier's illustrative 225. Keeping Cut 9's rotations and Q requires **more than 266.796946 products saved for 52k**, or **461.241391 for 45k**.

* `lowtof.kmb` SHA-256 `fc69604ca23fa9c9888e2579eba0ceb6707f94cfa2e07d7f5ee422a7fbd1aa1d`
* Cut 9 SHA-256 `828fda9ad2daee2f26a44f24d89e4ea1c8204c9df61042251f10eaee2ff472db`
* Verifier SHA-256 `ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a`

All new gate graphs use [xag.py](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/xag.py). Each node forms two affine parities in two recycled clean wires, writes one AND by CCX into a fresh qubit, then unfans the parities. The output is read by parity into a phase buffer or XORed into a declared destination. Reverse topological HMR with a CZ on the same parities exactly cancels each sign. Each graph product therefore has one CCX, one HMR and one conditional CZ. Q includes the two parity wires. This deliberate all-live schedule makes the gate count easy to audit and the qubit penalty explicit. Circuits that already exceed the product budget in this schedule cannot win merely by reusing wires at the same product count.

## 2. M1b · Reflection is reversible without saving n

The exact [lowtof source](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_reflection_inplace_sub48k/lowtof.py) retains ten scale flags. I instrumented its allocator and operation layers without calling its writer. [Layer receipt](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/pebbles.json) · [row-by-row widths, carry banks and costs](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/reflection.json)

| Stage | Entered or retained data | Peak | Forward | Reverse | HMR |
|---|---|---:|---:|---:|---:|
| Thermometer / permutation | 22 → 32 | 33 | 52 | 38.5 | 27 |
| Reflect | 10 flags + 12 address + 28 work | 50 | 24 | 11 | 31 |
| Root | 25 decisions consume the same 28 work wires | 63 | 203 | 203 | 360 |
| Handover | 25 variable q bits + 2 low bits + new top in DIV | 50 | 0 | 0 | 0 |
| Divide | 28 shared dividend, quotient and residue wires | 61 | 266 | 266 | 480 |
| Readout including return | 51 live before temporary products | 67 | 86 | included | 56 |

The 24 root additions have widths `4..15,15..4` and pools `2..13,13..2`. The 26 division additions have widths `12, 13×16, 12..4` and pools two shorter. The route retains 46 exchange products across overlapping intervals. The old [width sweep](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_reflection_inplace_sub48k/lowtof_prices.json) buys 1,170.5 products at Q60 and 1,150.5 at Q66. The 47-wire release uses different arithmetic and a different angle fit. Charging its width to the 1,149.5-product experiment is invalid.

### Exact recovery and sign cancellation

Let `k` shift in pairs, `n=x·4^k`, `A=n>>10`, `D=2A+1` and `B=512D`. Then `t=1024D−n` lies in `[1024A+1,1024A+1024]`. The root circuit sees `Z=64t+2·stair−1` with `stair` in `{0,1,3,5,7}`. Its leading one and 25 decisions give an integer q whose physical value is `q/2^15`. Over the complete legal domain the maximum `|q²−2^30 t|` was **274,596,073**, strictly less than `2^29`. Consequently

    D = round((q²/2^30 + n)/1024)
    A = (q² − 2^29) >> 40 .

Both were exact. The second uses **q alone**. Plain `q²>>40` fails 6,953 times. Dropping two q LSBs before the biased square still passes, dropping three fails 360 times. The reflected pre-root register `R=Z−64·1536²` also gives `A=((R+64·1536²−16) mod 2^28)>>16`. Its 22-product implementation recovers the address on the return path.

A concrete schedule measures the high address before ROOT, reconstructs it from q before DIV, and pays each saved sign with a conditional Z on the reconstructed bit. After inverse DIV, measure the same bits again, reverse ROOT without them, reconstruct from R and pay the second set of signs. Reverse REFLECT normally. All tested address identities and measurement coefficients matched on every x. **The n-assisted expression costs 187 products with n supplied.** Retaining n itself makes A a free copy of its top bits. The n-assisted expression is therefore a bad way to obtain A at that cut.

A cheaper square keeps b low A bits. Let `q̂` be the physical midpoint of the top p variable root bits and `a=A mod 2^b`. Use

    A >> b = floor((q̂² − 1024a + 2^(9+b) − 512 − 1/2) / 2^(10+b)) .

The spare error is about `512(2^b−1)`. [decoder.py](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/decoder.py) bounds the missing square columns by setting every omitted digit to one. It verifies the retained-column implementation directly. [Full decoder](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/full_decoder.json) · [partial decoders](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/decoder.json)

| b retained | p | Fresh products for DIV / return | Q scheduled | Total expected products | Priced score |
|---:|---:|---:|---:|---:|---:|
| 0 | 23 | 551 / 22 | 603 | 1,722.5 | 1,185,936.41 |
| 1 | 13 | 140 / 22 | 192 | 1,311.5 | 298,699.59 |
| 2 | 11 | 117 / 22 | 169 | 1,288.5 | 259,030.87 |
| 4 | 9 | 78 / 22 | 130 | 1,249.5 | 194,184.52 |
| 7 | 9 | 40 / 22 | 92 | 1,211.5 | 133,926.89 |

The two-bit variant does meet the proposed 200-product recovery allowance. **The obstructing cut is DIV.** Even giving it free carries, free recovery and four scale bits, the unchanged division needs `28+12+4=44` wires. Its hypothetical 44-wire price with the original product and phase bills is 61,323.99. Removing D during ROOT cannot remove a divisor read during DIV. A 34-wire implementation must also change the dividend representation or the row operations. The old coordinate swaps are not needed to prove the recovery identity.

## 3. M1a · Sparse preconditioning

For `z=M² n/2^(2K)=1+e` the omitted-correction approximation has relative gain `√(1−e²)`. The exact continuous tolerance condition is `e² ≤ 2^−23−2^−48`. The scale of the final result is important. Reflection of `M²n` produces the reciprocal of `M√n`. **M must still multiply the output** or be folded into the radicand. The shift alone loses a factor.

I allowed repeated signed shifts 2 through 6, with a different factorization for every x. Sort the distinct `A=2^26 M / 2^(K−10)` values. Consecutive choices a,b switch at `ceil(2^73/(a²+b²))`. Thus selection minimizes `|e|` exactly, with no floating-point bin choices. K outside 9 through 12 is dominated by nearer choices. The raw numerator `n·∏(2^s±1)²` has a real width cost. Modular multiplication is bijective for these odd factors, but interpreting a reduced residue as the unreduced real argument changes the answer. [Full sweep and repair](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/sparse.json)

| Factors and K | Distinct gains | Worst absolute e | Continuous omissions failing | Selected numerator above 34 bits | Peak bits |
|---|---:|---:|---:|---:|---:|
| 3, K10 | 219 | .0688831724 | 2,974,665 | 3,033,911 | 57 |
| 4, K10 | 705 | .0159988668 | 2,633,642 | 3,133,452 | 69 |
| 3 or 4, K10 | 825 | .0159988668 | 2,573,605 | 3,118,576 | 69 |
| 3 or 4, variable K | 2,979 | .0065838953 | 2,160,661 | 3,114,052 | 71 |

The last row still reaches 69 significant bits after stripping all actual trailing zeros. With nearest 36-bit phase quantization it fails **2,161,725** integer checks. The K10 combined choice reaches a correction of at least 17,455 units of 1/64. This rules out simply reusing lowtof's four-level nonzero staircase. It does not lower-bound every possible correction circuit.

**Complete repaired schedule.** Use the top eight normalized bits to choose among 139 sparse gains `f/2^24` at K10. Compute `f² n` exactly in 71 bits. Round `e` to Q31, evaluate `1−e/2+3e²/8−5e³/16` with rounded Horner products, then include f before the final round. The quadratic fails 404,028 inputs. The cubic passes with **386,327,153** slack. All arithmetic source bits survive until their last phase repair. The program uses a shared multiplexer table for f and f² instead of pretending that selectable signed shifts cost the same as fixed shifts.

[The complete graph](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/sparse.py) includes normalization, selection, product, Horner arithmetic, outer gain, exponent routing and HMR cleanup. I replayed all output masks and each sign coefficient. Its exact counts are **8,412 CCX, 8,412 HMR, 8,412 conditional CZ, 36 Z_POW including 33 arbitrary and one T, Q8,436**. The resulting C is 8,635.543544, score **72,849,445.33**. This costly construction establishes a valid finite repair. No valid narrow fixed-shift-only score follows from the raw failing word.


## 4. M6 · Which work can actually be ghosted?

### Register-cut MILP and stochastic carry game

I used the [spooky pebble model](https://arxiv.org/pdf/2110.08973) with an important restriction. In-place arithmetic overwrites its inputs. A previous quotient or mantissa is unavailable as a parent of a new computation unless a retained register or a priced reconstruction supplies it.

[pebbles.py](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/pebbles.py) and [account.py](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/account.py) encode the forward and matching backward interfaces as nested stages. Vertices distinguish live data and outstanding debts. An arc is a supplied reversible stage pair or a concrete delete, restore or repay transition. For binary arc variables `x_e`, minimize `Σ 8c_e x_e` with unit source-to-sink flow, conservation on every other vertex, and `x_e=0` for `peak_e>Q`. HiGHS ran with one thread and both gaps zero. An independent integer shortest-path computation checked each optimum and every infeasibility result. [Full arc lists and policies](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/pebbles.json) · [alternative two-bit carry placements](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/account.json)

| Contract | Q30–33 | Q34 | Q35 | Q36 |
|---|---|---|---|---|
| lowtof with full original readout, even allowing tested D deletions | infeasible | infeasible | infeasible | infeasible |
| lowtof with free recovery and scratch, four scale bits, full DIV | infeasible | infeasible | infeasible | infeasible |
| Cut 9 CR7, fixed blocks | infeasible | infeasible | infeasible | 1,476.25 |
| Prior DD6, fixed Q35 macro prices | infeasible | infeasible | 1,578.25 | 1,578.25 |
| Prior CR6, including projected rows | infeasible | infeasible | 1,612.75 | 1,612.75 |

The fixed Cut 9 stages have essentially one path. The earlier six-bit rows give stage budgets and interfaces, without a complete gate stream in the specified references. The MILP proves the result for these contracts only. It cannot certify a global optimum for arbitrary resynthesis, or exact gate pricing of unpublished V30 or the projected CR6 row. The independent physical MAIN requirement for this field and its current forward adder is `24 + 3 + m + 2`. At Q34 the m6 field has one clean wire. At Q35 the m7 field does too. Runtime borrowing inside another stage does not change those counts.

For an actual nontrivial carry subproblem, I also solved the stochastic game with states `(live carries, odd pending signs, top reached)`. Placement costs one and requires the predecessor. Retirement when the predecessor is present is free. Otherwise retirement branches with probability 1/2 into an unpaid phase or no phase. A restored anchor permits its successor's phase to be erased for free. I checked the Bellman equalities over exact rational numbers, including a realizing policy. A top product is paid exactly once. This models pure carries with readable operands, excluding Cuccaro overlays and algebraic shortcuts. The policy entries in the JSON are executable state transitions.

| Interior carries | C2 | C3 | C4 | C5 | C6 | C7 |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 173/16 | 8.5 | 8 | 7.5 | 7 | — |
| 7 | 435/32 | 10.25 | 9.5 | 9 | 8.5 | 8 |

In particular the seven-carry C3 answer matches the 10.25 used on the measured row. At C2 the pure game loses to some source-wire hybrids. One cannot charge the fully provisioned eight-product row for C2.

### Explicit counterexamples to deleting v and k

[The cut audit](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/cuts.json) bit-packed the possible P values by d on the whole k=0 branch. For CR7, for each bit j, two reachable v values 0 and `2^j` admit the same P. Witness P values in low-to-high order are **31, 31, 2,509, 730, 1,682, 794, 127**. Dropping even one plain v bit at this cut destroys information. The repaired DD6 model below has P=0 witnesses for all six bits. For the other direction, x in `{64,256,1024,4096,16384,65536,262144,1048576}` has the same `(d,P)=(257,261123)` and all eight k codes. HMR supplies randomness independent of x, so no later sign correction can split a merged pair of basis states. A different joint encoding remains possible.

### Montgomery duality, including the low residual

For an exact division `2^p r0=q s+r` with `p≥w` and `0≤r<s<2^w`, reduction modulo `2^w` proves `r=−qs mod 2^w` for **either parity**. My explicit truncated product/XOR eraser was checked on every assignment of q and s for each width 7–11. It costs 48, 63, 80, 99, 120 CCX and as many HMR at Q71, 89, 109, 131 respectively in the all-live graph. No inverse modulo an even divisor is required.

* In [Cut 9 DIV1](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/front.py), the first operation continues a root. Its last two low wires are already measured and reconstructed in a bundled reverse section. The 18 signs become the next dividend.
* [DIV2](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/imodel.py) has nine exact rows, then sign-dependent tapering and a late fractional injection. The model finishes with two signed residue bits. The sign equals `1−P[0]` on all x. The other bit is already retired at the interface. Even the *low two bits* of a hypothetical exact `D·2^9/d` remainder disagree with the actual final V **2,093,082** times. Substitution of `−dP mod 4` fails **2,706,875** times.
* In [MAIN](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/numeric.py), before tapering, `a=2^27+U`, `h=floor(a/(2d))`, `v=a−(2h+1)d`. Suppressing a in a 9-bit modular calculation fails **3,129,464** times. After tapering `v≡−dY mod 8` fails **2,788,730** times. Worse, v bit 1 contains information needed to invert the saturated branch.
* The [Opus DD6 contract](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_opus55_newgen_q35/README.md) already folds the DIV1 leftover constant into DIV2 and releases the final constant. The dependent sign is part of the next word. The other DD6 front in Round 3 pays for its short residual before arriving at `P20+v6+k4`. Neither interface has a spare w-bit Euclidean remainder. For the described V30-style continued-root interfaces I assign **zero saving**. Direct inspection of the exact public binary would still be needed to rule on a different internal V30 cut.

### Six-bit correction and genuine carry gates

I fixed the **6p332 integer cubic** specified by the prior Astra round. For P20 use Q10 Horner with coefficients `5·2^33` and `3·2^34`, rounding each multiplication by P with `(+2^24)>>25`. Apply the two final multiplications, round Q10 to integer C, and set `U=2P+C−1`. Exhausting the signed P20 domain gives **12,128 steps of 1, 1,023,999 of 2 and 12,448 of 3**. The map is strictly increasing without d. Its rounded version `V=U>>1` has 6,064 ambiguous addresses on the valid construction interval.

For the d-dependent test I used one exact, independently reproducible repair of the front. It fixes the arithmetic contract without assuming equality to an earlier tapered quotient. Let `d=2 floor(√n/16)+1` and

    P = nearest((64d²−n)·2^19/d²)
    Y = floor((2^27+U)·64/d) .

With `Y<<k` at phase scale `2^-36`, there are **zero failures**, slack **155,757,262**, and an ideal 33-rotation plus one-T bill of 229.598163. This model has no charged front or MAIN circuit. Never combine this margin with a tapered emitter's cost. The spacing in these units is `2^19/d²`, reaching **eight** after rounding. The often-quoted 16 uses the doubled numerator. For every integer mantissa in `[2^20,2^22)`, a superset of the legal normalized domain, `(d,V)` is injective within each d bin. The test covers **3,145,728** mantissas.

**New d-assisted low-bit decoder.** Let `B_j=P & ~(2^(j+1)−1)`, so the high part is known. The signed residue of `P d²` modulo `2^19` has magnitude at most `floor(d²/2)`. Consequently

    P[j] = bit_(17+j) of (2B_j + 2^(j+1) − 1) d² ,   j=0,1,2.

The sign is correct because odd d excludes a half-integer tie, the absolute centered product is below `2^(j+1)d² < 2^(17+j)` and the eliminated multiple is divisible by `2^20`. At j=3 the same sign rule fails **1,042,438** times. Reconstruct in order 2,1,0. A shared product graph needs 219 products for one bit, 335 for two and 462 for three, at Q251, 367 and 494. All three decoded bits and all node signs replayed correctly. [lowtag.py](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/lowtag.py) · [receipt](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/lowtag.json)

For an actual narrow repair of `U[0]` given `(V,d)`, the smallest-preimage lookup handles all singleton addresses. Only at a doubleton must we choose between p and p+1. The preceding sign test generalizes by comparing `(2p+1)d²` with the multiple of `2^20`. The program simplifies each ambiguity over the 64 d values. It gets 72 constant zeros, 20 constant ones, 2,026 affine cases and 3,946 general cases. A direct d-conditioned interval table costs 93,191,778 products per call. Factoring out the common answer reduces that to **3,057,482**, with 85,263 HMR, using a single clean MCX helper. This is an exact fallback, still impractical.

**Lift experiment.** Write `2P−1=4096H+s`, `0≤s<4096`, and `K=floor((s+C)/4096)`. On the tested domain K is 0 through 3. LOW leaves the low twelve bits of U and K. The actual upper operation is a nine-bit modular addition `H+=K`. I used [Khattar–Gidney §§4–5](https://arxiv.org/pdf/2407.17966), including the HMR saving on the clean first pair. An n-controlled X for `n≥3` costs `2n−4` CCX plus one HMR with one clean helper. Four dirty wires support a second, laddered-toggle implementation. [Gate issuer and exhaustive local tests](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/lift.py) · [complete asymmetric KMX fragments](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/asymmetric.json)

| Only the nine-bit increment, K already present | Forward | Reverse | Expected sum | HMR both | Total Q including k4,v6,U21,K2 |
|---|---:|---:|---:|---:|---:|
| One clean, conditional-clean ladder | 100 | 100 | 200 | 26 | 34 |
| One clean, four dirty | 184 | 184 | 368 | 24 | 34 |
| Two clean, asymmetric | 8 | 34.5 | **42.5** | 15 | 35 |
| Two clean, four dirty, asymmetric | 8 | 60.5 | 68.5 | 13 | 35 |

The fast forward alternates two carry wires, measuring each after the next is formed. The reverse uses `~(H+K)+K=~H` modulo the width. It recreates the carry into position two and increments the seven high bits under this carry, in descending order. The old measurement coefficient for each toggle is exactly the XOR of that target before and after the toggle, so two conditional Z gates repay it. Erasing carry two needs one guarded CCZ plus Clifford terms. Both asymmetric versions passed Kickmix on **512 × 4 × 16 = 32,768** local assignments, including arbitrary dirty data. The all-x model also checks the actual H,K and dirty states against the lift. The two-clean implementation is cheaper without using the four dirty wires.

**Why 42.5 cannot replace 249 in the old ledger.** The 249 includes prediction and recovery across a different split. The following explicit full construction demonstrates the missing work. Form `2P−1` by a 307-product decrement and a low one. For each high class, swap s with `s+C` in descending s. Strict monotonicity and nonnegative C prove correctness. A difference-vector CNOT basis change turns each swap into one 22-controlled toggle with 40 products. The counted 1,035,811 nonidentity swaps cost 41,432,440 products each direction. A dyadic interval reconstruction of K from U costs 160,140. Measure K before MAIN, reconstruct it once upon return and repay both signs. The two-clean total is **83,025,676.5 products, 2,077,287 HMR, Q35**. If testing an actual d-assisted low-bit deletion and restoration as well, the one-clean plus four-dirty variant costs **89,140,966 products, 2,247,822 HMR, Q34** for HO alone. These templates have no rotations. There is no gain in deliberately deleting a bit that MAIN must immediately read.

The [composed flow](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/account.json) chooses the K ghost at Q35 and Q36. Q37 can keep K. These are constructive upper bounds, far from an optimal compiler. The previous Q35 6p332 front and backend already consume 1,255.25 plus 227.448881 in phase cost, leaving **3.0154 products for HO at 52k** and **88.7297 at 55k**. Even the isolated 42.5 operation requires other stage savings to win at 52k. The exact cost of replacing just the prior 249-product block while preserving that block's old arithmetic is unresolved.


## 5. M7 · The inverse works after two repairs

### Direct absolute word

The strict derivative bound gives injectivity for either floor or nearest rounding on the legal interval. The tests use exact integer square roots and integer inverse rounding. At x=1 the unit turn is encoded by zero phase bits and interpreted as one full turn for inversion. [Word and inverse results](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/inverse.json)

| Encoding | Phase failures | Wrong x after nearest rational inverse | Minimum slack | Charge at nominal angles |
|---|---:|---:|---:|---:|
| `floor(2^34/√x)` | 557,579 | 59,259 | −452,225,543 | invalid |
| Floor plus half a step | 0 | 0 | 84,601,670 | 226.394158 |
| **Nearest 34-bit word** | **0** | **0** | **84,668,825** | **219.123397** |

Nearest rounding has at most `2^-35` absolute error, smaller than the least permitted error. The nearest-word bill assumes 31 arbitrary rotations and one T. The midpoint row adds an unconditional half-step phase. This gives a good specification for a direct arithmetic circuit. The cost of implementing a zero-k, in-place absolute encoder is still open.

### Calibrated continued-root word

A 26-bit Y in this implementation is scaled by `2^36` against integer n. The correct inverse is `round(2^72/Y²)`. A rescaled 16-bit Y used with `2^52` misses **3,094,994** mantissas in the ideal test. The center for `d=2q+1` is `n₀=16d²`, `Y₀=2^34/d`. Write `t=dY/2^34−1`. Then

    n = 16d² (1 − 2t + 3t² − 4t³ + …).

The series has infinitely many terms. Finite truncation needs a discrete proof. For the ideal nearest Y the quadratic sufficed. On the actual Cut 9 word the full-precision rounded quadratic misses five ordinary inputs. The rational inverse recovers every ordinary n but returns substitute values at x=1 through 4 by design. The raw `Y<<k` plus eighth-turn offsets misses 54 phase tests. Only the calibrated router masks justify the certified score.

The cubic Horner implementation uses precisions 26,19,12 from outer to inner multiplication. It passes x≥5. A six-product patch uses the saturated exponent, an affine marker in the recovered low bits, and d bits 3 and 6. The literal implementation needs 2,649 products and Q2,710 as a separate output calculation. [Special cases](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/special.json)

**Cheaper factored repair.** Let `T=1/2−t` rounded to 27 fractional bits, `B=dT` rounded to 18 fractional bits and `A=d/2−B` rounded to ten. Use

    n′ = round(32dB + 48A² + 32(T−1/2)) .

The last term approximates `−64(d t)² t` over the reachable range. It is an empirical finite-word correction. Of 256 precision/coefficient schedules screened, 168 survived the whole ordinary domain. I costed the nondominated precision choices per coefficient. All three products by d exploit

    d = 384 + Σ(j=0..6) 2^j (2v_j−1).

A signed row is implemented by complementing its operand under the sign and injecting that sign at its bottom position. The row still needs reduction carries. This is a working use of the dossier's bipolar idea. The selected four small-input outputs are `4,194,301`, `1,527,887`, `1,600,561` and `1,864,135`. They are all odd. Every ordinary input on the saturated branch has at least fourteen low zeros. Gate the marker with saturation and split it by `(d[3],d[6])`. The repaired n costs **1,000 CCX, 1,000 HMR**. [Search and selected gates](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/factor.json)

**A missing bit genuinely matters.** For example x=10 and x=40 both give `d=405, Y=42,443,373, ksat=7`. Their signed tapered residues are 3 and 1. Across all **14** such pairs, bit 1 always differs. Bit 0 never suffices. For k below saturation n and k already identify x uniquely. The [pair list](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/cuts.json) and full inverse prove this concrete 36-bit abstract code sufficient.

    v7 + Y[0..24] + ksat3 + signed_residue[1] = 36 .

Y ranges from 33,554,442 to 67,108,863. Its leading one is implicit. On the 255 saturated cases, I solved for `x≤63` and `x≤15` using affine and quadratic columns over v, Y, the residual bit and n. The systems have row rank 255. Factoring the alternating parts of ranks 20 and 22 uses 10 and 11 products. The previous patch supplies `x≤3`. Saturation gating and shared factors give **1,023** products for n and full k. A controlled right shift by `2k` completes the [backward map](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/backward.py). The [bit-packed receipt](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/backward.json) has zero output and sign failures across all x. The price is **1,111 products, 1,111 HMR, no rotations, Q1,171** with a clean 22-bit destination. The 36 bits describe the input code, not the peak working set. Materializing that code at an earlier cut and erasing it after writing x would be additional work.

The actual Cut 9 backward comparator is `240.5 MAIN + 75.75 HO + 121.5 DIV2 + 177.5 DIV1 = 615.25`. With fold, center, root and norm it is 716.25. Even the cheaper separate n calculation loses before paying for in-place conversion or any open measurement debts from the forward calculation.

## 6. M9 and M11 · What Kickmix accepts and what Cut 9 already uses

[Native API and gate experiments](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/mbu.py) · [machine results](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/mbu.json) · [Kickmix instruction set](https://github.com/quantumlib/Qualtran/blob/main/docs/kickmix/kickmix_instructions.md)

**Classical control is functionally complete.** The installed Windows environment initially lacked the module. I isolated the [PyPI 1.0.0 Windows CPython 3.13 wheel](https://pypi.org/project/kickmix/1.0.0/) beside the scripts. The loaded module reports `__version__="0.1"`. This build rejects `CCX_IF`, `CCZ_IF` and `BIT_XOR` as instruction names. Python operators `a^b`, `a&b`, `a|b` and `~a` on `km.b` raise TypeError. Worse, the string `CCX q0 q1 q2 if b0 & b1` round-trips with just `if b0`. Never use an inline Boolean tail.

```text
BIT_STORE0 b2
BIT_INVERT b2 if b0
BIT_INVERT b2 if b1
BIT_STORE0 b3
PUSH_CONDITION if b0
BIT_STORE1 b3 if b1
POP_CONDITION
CCX q0 q1 q3 if b2
CCZ q0 q1 q2 if b3
```

Here b2 is XOR and b3 is AND. OR uses two conditional `BIT_STORE1` instructions after a zero store. The full probe checked all 32 input and control assignments and verified both phase and statistics. The builder also exposes `bit_store` and `push_condition`. A stack snapshots the classical predicate when pushed.

**Measurement-based uncomputation.** [Luongo et al.](https://arxiv.org/pdf/2407.20167) formalize single-qubit MBU. I derived the following charge for this instruction set. If a degree-j monomial has lost its intermediates, HMR the result and, on outcome one, rebuild j−3 ANDs and finish by CCZ on three inputs. HMR-clean the temporary chain. For j=3,4,5,6 the mean erase prices are **0.5, 1, 1.5, 2**, confirmed by literal fragments. This formula applies to one monomial with available controls. The price of a general polynomial depends on factorization. Square bit four has ANF masks `4,6,7,9`, with one cubic term. Bits zero through three have degree at most two.

For a **phase-only** repair of a w-bit sum with a uniform outcome mask, the highest nonzero mask bit J needs only `max(J−1,0)` carry products. The final carry contributes a quadratic phase directly. The mean is `w−3+2^(2−w)`. All operand pairs and mask values at widths 3,4,5,6 cost **0.5, 1.25, 2.125, 3.0625** on average. An inverse adder that must change the data cannot omit high sum bits merely because those mask bits vanish.

Cut 9 already has `1,403 + 136/2 + 21/4 = 1,476.25` products, including twenty inhibited classical stores. Against half-charging every conditional product, the quarter charges already save 5.25. The reverse NORM has eight literal single-cubic repair patterns. Direct guarded CCZ can replace each temporary computation and cleanup, saving eight HMR and leaving the **same four expected products**. No additional score reduction is verified. For V30 the same local identities apply, with no numerical credit until a circuit-specific match exists.

**Don't-cares.** Of 1,060,852 missing inputs, 1,048,576 are top pair 11. The certified [normalizer](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/norm_root.py) and lowtof already use the affine top-pair test. The [exact four-bit ESOP search](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/care.py) minimizes clean product cost with free affine output by shortest path over truth-table cosets. The OR cost falls 1→0, the four-zero detector stays at 3 and the first root threshold falls 3→2 when restricted to normalized prefixes. Every prefix 4 through 15 occurs after normalization. The root decision is `n21 XOR (~n20 & ~n19 & ~n18)`, and the original top-pair promise cannot be applied there. These are local results, with no demonstrated extra Cut 9 saving.

A [tested one-octave recode](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/care.json) uses `c=1−n21` and shifts the other 21 wires by one if c is set. Rotate the leading one into the bottom position and clear it by XOR with c. This takes 20 CSWAPs each direction and no new wire. The top wire now carries the parity decision. Omitting its `√2` gain fails exactly **1,398,101** inputs. On ideal 36-bit words I applied 36 additional `√2−1` masks one at a time with 36 CCX and 36 HMR. The corrected and original ideal models both have slack 487,061,114. The phase charge rises from 221.999171 to 474.186857. At equal arithmetic the tested recode adds **328.187686** equivalents including shifts and masks. It needs a cheaper, integrated parity treatment to compete.

## 7. Round 2 cross-examination

* **M2.** At x=1 and the first midpoint q=65/64, the plain Cayley expression has relative error `(r−1)^3/(3r²+1)`, `r=√(x/q)`, or **−1.16464·10^−7**. The script confirms failure by a rational inequality. Require the actual minimax adjustment. Odd-D doubling does expose the quotient LSB. A radix-four step still has two quotient bits, mapped by multiplication by the known odd inverse modulo four. Charge both phase weights, numerator injection and the reverse recurrence.
* **M3.** Centered s=2048 occurs **677 times**. The nominal 1,025 centers need an endpoint code if only ten bits are allocated. The quadratic term at the low end can reach about six tolerance units. Three output bits do not imply five useful table address bits. Verify the joint dependence on s and the signed remainder.
* **M4.** The seven moduli are coprime. Their product is **301,255,361,435,875**, or 48.09798 bits. At Q30, 52k and a 350-equivalent phase bill leave only about 197.6 products per modulus before shared work. A static mod-127 rotation is free. A rotation selected by a live exponent still needs controlled routing. Show how each coefficient and reduced input are created, multiplied and released within the same wires.
* **M5.** With C=2^18 the exact centered remainder spans **−32,576 to 32,196** and is negative on **1,571,378** inputs. Sign extension can be cleared by CNOT after preserving the sign. Subtraction alone does not clear all upper bits. Independent phase windows preserve sums only when every local overflow and signed weight has a charged representation. Count coefficient restoration for each window and the guard rotations at the actual weights. [Numerical cross-checks](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/cuts.py)

## 8. Implementation decision and replay

Keep the Cut 9 arithmetic and its exact path as the control. The next narrow experiment I would fund is to replace the carry prediction and recovery around a **known low-word emitter**, testing the 42.5-product increment under its actual carry encoding. Do not book the difference from 249 until both sides expose identical K and H. A second useful implementation test is a sign-preserving use of the last MAIN residual bit as a small-branch classifier input. The verified 23-product increase for full k recovery assumes the otherwise expensive n is already available.

[Reproduction entry point](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/reproduce.ps1) · [17 receipt hashes and working sets](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/RECEIPTS.json) · [integrity check](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/receipts.py)

```powershell
Set-Location -LiteralPath 'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra'
.\reproduce.ps1 -VerifyOnly
.\reproduce.ps1
```

The first invocation validates saved receipts and their dependencies. The second runs the diagnostics sequentially using the requested native Python. The tested wheel SHA-256 is `d5ac9b393f1227011c08307063962221f0fa6b4165f9ecf09d0d2d7c39db73b2`. No shared package installation is required. The maximum measured process working set was **189,231,104 bytes**. The whole sparse replay took 861 seconds here, longer than the proposed ten-minute screen. Fresh JSON hashes will change with timing and memory readings. No WSL, GPU, multiprocessing pool, new full circuit binary, submission, active sibling directory or other blind chair's work was used.
