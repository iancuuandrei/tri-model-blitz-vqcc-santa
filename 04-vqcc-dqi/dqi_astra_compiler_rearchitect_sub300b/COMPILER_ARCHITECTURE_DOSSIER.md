# DQI compiler architecture at 889 qubits

## Decision

**The tested compiler changes miss both targets.** The new converter schedule saves 152 static T and 63 charged T on the archived branch counts. Council #49's earlier flag retirement adds 2 in a disjoint region. Under unchanged lowering, charge distribution and the zero-error factor, the combined projection is **307.405048B**. A further 3,265 uniform charged gates would be needed to beat 304.332B and 8,928 to break 299B.

The local schedules and their scratch peaks were tested. **There is no new KMB, end-to-end candidate score, official draw or qualification.** The only released binary read was #47, opened read-only. This distinction matters because a new file changes both the test inputs and measurement stream. No leaderboard access or submission was used.

| Disjoint change | Static copies removed | Charged T removed on archived controls | Local peak Q |
|---|---:|---:|---:|
| Earlier retirement of f31, already in council #49 | 2 | 2 | 889 |
| Converter leaf, forward | 35 | 35 | 889 |
| Converter leaf, return | 117 | 28 | 889 |
| In-place suffix sums inside the eight centre frames | 0 | 0 | 865 |
| Clean cache, other wide substitutions, streamed scan, separate cross-stage checkpoints | 0 | 0 | — |
| **Combined** | **154** | **65** | **889** |

The 865 figure applies to the inner loop only. Both adjacent scalar calls reach 889. The table excludes the rest of #49, including the 620 branch copies, and excludes all 4,547 proposed wide-kernel credits. The two flag credits must be counted only once if porting onto #49.

The useful new compiler transformation is to **keep a destination in its original basis when the changed word has a single nonlinear consumer**. Here an expensive multiply, temporary rescaling and inverse rescaling enclose 1,904 other T in each direction. The consumer can work on a temporary and pay its measurement mask from the untouched inputs. The source patch implements this, including the changed return phase. A second transformation accumulates suffixes in existing payload words and restores the chart before leaving the frame loop.

## Measurement boundary and inputs

The run is tied to the sibling dqi_astra_wave11_q889_sub303b release. Its source SHA-256 is 7ff5af6fe753b63a8f8d2bf8ace4601648c5c0135c677452fd42eb9558dc365a. The binary SHA-256 is ef75dc95193125531596829b2e00df9c88e15cbb9f5a9893f66cdd88aa60c501. The exact input hashes are in [inputs.json](inputs.json). The extracted source and evidence are byte-checked against the archives. The prior 32,891 construction was found in the sibling dqi_astra_batshit_chien_gf64 directory. Its proof, the cyclic Chien study, the Neon paper and the Astra council response are attributed in [NOTICE](NOTICE).

I used the archived three official 102,400-shot receipts, all on the same #47 digest, with their actual branch counts. The mean is 326,578.20045572915 charged T and 307.466243852394B. The factor 1.1912604648115832 times 889² prices one uniform T at 941,478.161810 score units. Strict improvement over a target S needs floor(T − S / price) + 1. The cutoffs are 3,330 for 304.332B, 7,931 for 300B and 8,993 for 299B. T denotes a charged three-qubit CCX, CCZ or CSWAP in this benchmark.

The new packed witness interpreter is separate from the official verifier. It uses 64 deterministic inputs with weights 0 through 34 and 29 more of weight 35, plus a separate weight-35 gauge witness in place of lane 0. No sampled zero was used as permission to borrow. The primary replay restored the scratch bank on all 64 inputs. **Its selected weights 1 through 15 failed syndrome restoration** (lane mask 0xfffe), with raw sign mismatch mask 0xf6e6. These probes are deliberately stratified and give no estimate of the official error probability. The flag witness restored its value. Its sign was not scored. The archived report also describes a selected weight-31 failure. The proposed changes do not repair singular cases. The official zero-observed-error draws pertain to #47 only.

## 1. Allocation and instruction scheduling

### What is measured

[scan.cpp](scan.cpp) reads the column streams using fixed buffers, including classical masks and condition scopes. [bind.py](bind.py) joins the path order of 327,814 raw T to 327,469 released T. It accounts for 315 jet/border copies, 22 terminal retentions, 3 merges and 5 extraction reuses. The 185 narrow inverses are identified by their actual 19-gate runs. All map to intact released intervals. Stage and operation numbers are zero-based. The first and last T of a site are inclusive. Stage and run-length spans are half-open.

[Liveness by operation](live.csv) records the state just **before** the op. The compiler tracks known zero in a rolling exact affine basis with fresh opaque nonlinear symbols. Resets clear a wire, swaps move its state, and re-basing forgets relations conservatively. Skippable branches join their active and skipped states. For the 121 outer return scopes that write quantum data and implement a phase with clean scratch, the analysis uses the source value-restoration contract at the outer pop. It checks all those entries and exits in both packed replays. Inner conditional swaps are not treated as releases.

For each wire the complementary lower bound is an input on which the wire is one. Different wires may have different witness lanes. This suffices to rule out an unconditional zero wire. It does not assert that every wire is one on a single input. [flag.cpp](flag.cpp) found an explicit valid input making q848 one, which simple generic sampling missed. Its retained syndrome is in [gauge.txt](gauge.txt).

Where the counts agree, L equals the number of wires that cannot be treated as unconditionally zero under these contracts. C = 889 − L. Where they differ, the live count lies between witness_L and L, and C in the file is a safe lower bound on clean space. **The bounds meet at all 185 narrow entries and all their interval peaks, all 1,830 endpoints of the 915 requests, every one of those 915 interval peaks, and every stage entry, exit and peak.** They also meet for every Chien operation. Across the whole program they meet on 67,586,749 of 67,835,041 operations. At 248,292 other operations the per-operation algebraic count remains bounded, not exact. The run-length data cover every operation. This is a fixed physical encoding test. Re-encoding a state in a different linear or nonlinear basis can change the result.

| Stage | Entry L | Exit L | Peak L | Op positions provably full | Dirty wires untouched for whole stage |
|---|---:|---:|---:|---:|---:|
| Extract | 840 | 865 | 889 | 132,965 | 24 |
| Terminal | 865 | 865 | 889 | 359 | 13 |
| Synthesis | 865 | 865 | 889 | 4,713,360 | 13 |
| Converter | 865 | 865 | 889 | 1,067,836 | 13 |
| Chien | 865 | 865 | 889 | 593,600 | 13 |
| Converter return | 865 | 865 | 889 | 3,198,994 | 13 |
| Synthesis return | 865 | 865 | 889 | 265,023 | 13 |
| Terminal return | 865 | 865 | 889 | 3,065 | 0 |
| Extract return | 865 | 840 | 889 | 2,843,984 | 0 |

[stage_audit.csv](stage_audit.csv) also covers the four non-arithmetic stages. Its peak_op gives a concrete witness at each peak. There are 840 syndrome wires at program input. Early uninitialized workspace is already used by the wide early pivots. The 24 idle wires in extraction belong to a future consumer but already contain data.

### All 185 substitutions

Immediately before the first charged operation of the child reciprocal, **171 sites have six clean wires and 14 have seven. None has twelve.** These first six are already required for the narrow child. Over the whole parent interval, 179 sites reach 889 and six reach 888. No site has six additional clean wires throughout. The 14 seven-wire cases split into eight streamed phases and six phase-only calls.

| Replacement family | Count | Idle dirty range | Q required by proposed schedule | Gross static T | Fits |
|---|---:|---:|---|---:|---:|
| GF24 deferred | 58 | 840–841 | 901 | 812 | 0 |
| GF12 deferred | 40 | 865 | 899 | 280 | 0 |
| Shared Hermite return | 8 | 769 | 901 | 848 | 0 |
| Stream | 32 | 744–817 | 8 at 900, 24 at 901 | 1,440 | 0 |
| Synthesis closing | 33 | 817 | 901 | 957 | 0 |
| Retained-child phase | 14 | 840–841 | 6 at 893, 8 at 894 | 210 | 0 |

[wide.csv](wide.csv) records each op and T interval, first reciprocal state, peak, clean and dirty hosts and replacement width. The wide helper counts are hypotheses from the supplied kernels. At GF24, 864 + 37 and 865 + 36 both equal 901. The streamed first charged op already has its 12-bit norm word allocated, so its replacement base is 12 below the measured first-T live count. The other helper additions are 22 at the 877-wire inverse entry, 17 at the retained-child phase entry, and 36 at the synthesis and Hermite entries. Even where one wire is freed early, these particular wider schedules cannot run. Conditional last traces also make 4,547 an inappropriate unconditional mean credit.

### Repeats and motion

| First and last uses | Pairs | C ≥ 6 at both | C ≥ 12 at both | One clean wire through the interval |
|---|---:|---:|---:|---:|
| Converter return | 339 | 339 | 339 | 0 |
| Synthesis return | 495 | 495 | 33 | 0 |
| Terminal return | 81 | 71 | 59 | 0 |
| **Total** | **915** | **905** | **431** | **0** |

[placement.csv](placement.csv) contains the actual blocking ops and a saturated cut after shortening each interval. The released circuit also has 346 remaining extraction matches and 161 new terminal-return to extract-return matches under full-program tracking. All 1,422 pairs are verified in the opaque-product algebra below.

[move.cpp](move.cpp) propagates the effect of deleting the first XOR of a product as a binary displacement on all wires. CX and SWAP transform the displacement linearly. A displaced HMR can defer the resulting sign to a classically enabled CZ on the repeated controls. The reverse scan tries bringing the last write earlier. A nonlinear read of a displaced wire, noncommuting phase or loss of the needed reverse value stops that direction. There is no direct end-to-end move. Even between the two stopping points of **every** pair lies a full-width cut. For 495 synthesis and 336 converter pairs the obstructions are a CCX read and a reverse HMR boundary. This excludes clean-host hopping too. It is not a bound for arbitrary resynthesis of the intervening nonlinear work.

A dirty bit d can toggle a target with d, be changed to d⊕P, and toggle again to supply P. The second use still has to restore d. That takes the other CCX. The two-toggle construction was checked on 32 Boolean cases, at zero net saving. Using d⊕P directly fails half the cases. Measuring it would erase unknown information and leave a sign depending on d. A structured dirty linear combination can nevertheless serve as a temporary, as the centre example demonstrates.

### The reproducible early release

The last f31 swap is op 21,793,104. The next use of q848 is HMR at 21,827,533. The 202 other HMR operations in between do not touch it. Its measurement commutes to just after the swap if the classical result is preserved until the same debt payment. The new 13-helper transform fits twice, at sites 28 and 29. The width is 876 + 7 + 6 = 889. Each cost falls by one. [retime.py](retime.py) tested 262,144 independent half-scale triples and 131,072 inverse cases over every trace-one delta. The scheduling credit is two. Altering the order of the later reverse swaps would require a new predicate proof. Simply permuting complete recurrence nodes preserves their carry and scratch requirements.

## 2. Streaming Chien tests

**At scan entry there are exactly 24 clean qubits, 852 live qubits touched by the scan, and 13 live qubits never touched in the scan.** The 13 are q840–844, q847–848, q858–862 and q869. The list of 24 clean IDs is in the Chien row of [stage_audit.csv](stage_audit.csv). The 13 idle wires hold the unused half of the carry and the chart bit. All 24 clean IDs are used. The existing ladder reserves ten, leaving 14 for state across points. The presumed 156 clean qubits do not exist.

### Recomputed rank and a runnable narrow schedule

Let q_r(x) = Tr(F4096/F4)(β_r D(x))³. For α = 2 in modulus 0x1053, β has exponent vector (0, 273, 91, 364, 182, 728). A zero test needs the six complemented bits and five combining T, the last of which may be the payload CCZ. The unrestricted 32,891 result is 12,416 + 5 × 4,095. The released gauge tests only 4,026 points. Re-eliminating on precisely those points gives rank 12,416 again, nullity 11,740 and an unrestricted total of **32,546**. The baseline for a local unshared scan in that same domain is 44,286.

For each column (x,r), [cosets.cpp](cosets.cpp) packs β_r^d x^e for d in {3,9,33} and e from 0 to 35d. These 18,936 binary rows describe the three odd Frobenius separations in the product of a relative trace and its square. Conjugates supply the other orientations. The integer intervals of exponents are full because 0…35 plus 2^j times 0…35 covers 0…35(1+2^j) for j=1,3,5. A zero sum of columns therefore cancels the full quadratic contribution. All recovery is XOR. The formula works at the zero polynomial.

The pivot with the later starting bit is kept on every collision. Each dependence has a distinct start and end. For any relation ending at a chosen bit, adding other rows that end earlier cannot cancel the earliest pivot of a combination. Hence the recovered interval has the latest feasible start for that end. This is the minimal-span property used by the earlier cyclic study. After triangularizing simultaneous endpoints, choosing replacements is a unit-weight interval scheduling problem. Process by increasing finish and use the available lane with latest free time. The exchange argument leaves the other available lanes at least as flexible. This is optimal for the fixed order, row basis, no revisits and one lane per dependency model. The same calculation with immediate reuse of an ending lane is recorded separately.

[blocked.py](blocked.py) independently expands the moment equations of the 255 selected rows. It verifies all 4,096 coordinate values, 60,390 complete indicators, and 3,825 predicted bits on 15 polynomials. The executable descriptor [chien_schedule.json](chien_schedule.json) contains the histories and pivots. For 14 through 17 parity wires all selected point contributions use row subset 61. This is the same pure cubic trace on five disjoint pairs, with the same two untouched positions as #47. The remaining pair can stay inside the nonzero-mask branch. Ending a relation makes one local pair available from the parity and the other four products. Its HMR and conditional CZ use those local pair controls. The 14-lane realization matches the 44,031 static baseline with zero incremental gain.

### Thresholds and block sizes

W counts persistent parity wires. Total clean storage is W + 10 in this lowering. Some rows below intentionally exceed the machine limit. Their numbers describe model capacity without any global width credit.

| Total clean | W | Saved vs 44,286 | Static scan | Gain vs #47 static |
|---:|---:|---:|---:|---:|
| 24 | 14 | 255 | 44,031 | 0 |
| 25 | 15 | 270 | 44,016 | 15 |
| 26 | 16 | 285 | 44,001 | 30 |
| 27 | 17 | 300 | 43,986 | 45 |
| 156 | 146 | 1,610 | 42,676 | 1,355 |
| 166 | 156 | 1,680 | 42,606 | 1,425 |
| 200 | 190 | 1,918 | 42,368 | 1,663 |
| 210 | 200 | 1,988 | 42,298 | 1,733 |
| 251 | 241 | 2,257 | 42,029 | 2,002 |
| 578 | 568 | 3,587 | 40,699 | 3,332 |
| 3,029 | 3,019 | 7,287 | 36,999 | 7,032 |

The first **static** result below 43,994 needs W=17. W=16 allows 285 checks and W=17 allows 300. For a *matched-mask charged* comparison, W=15 already improves the incumbent by 15 because the touched set and number of unconditional products per touched cell are unchanged. Increasing Q by even one for that purpose loses on Q²T. Beating 37,000 static needs W=3,019 under inclusive endpoints or at least 3,017 with immediate endpoint reuse. These thresholds do not apply to a different nonlinear encoding. Wider rows are scheduling counts without an emitted circuit or new measured charge distribution.

**A full sample cache is much less effective than streaming partial parities.** The shortest dependence in this order spans 128 points. Storing all six samples per point with 156 or 200 bits would cover only 26 or 33 points even before ladder space. With a reset at each aligned 32, 64 or 128 point boundary, the compiled dependency count is zero. Resetting at each 156-point or 200-point boundary permits only 11 or 24 checks across the scan. A 256-point reset allows 76. The exact results for larger blocks are in [chien.json](chien.json). The computation checks independence over arbitrary degree-at-most-35 locators. A different restricted locator domain could have more relations.

### A bound even after reordering points

I checked all 63 nonempty subsets of the six rows. Only mask 61 kills both higher multipliers, and its cubic coefficient is one. On a block of at most 202 distinct points the degree-315 and degree-1,155 moment systems force both higher multipliers to vanish at each point by Vandermonde independence. Any remaining check is binary on the cubic row. Its power constraints through 105 require weight at least 107 and its constant equation requires even weight, hence at least 108. The binary Griesmer sums for dimensions 3 and 4 are 189 and 203. Thus 19 blocks of 202 and one of 188 allow at most 59 internal checks. Across the 19 cuts at most W independent relation states per cut can cross, giving **19W + 59**. This reproduces the cyclic study's bound. At W=14, even a perfect new order saves at most 70 more static gates in this family. The stronger fixed-order threshold above is essential when discussing 156 or 200 hypothetical wires.

## 3. Global algebra and the new lowering

### Audit of actual fanout

[nodes.csv](nodes.csv) and [dependencies.csv](dependencies.csv) form an ordered IR of 38,327 nodes with 164,764 immediate dependency edges covering every released operation and T. Edges include last writers of classical controls and the condition context. Use the ordered ranges to retain anti-dependencies and phase order. Last-writer edges alone do not authorize a permutation. Linear gaps include changes of basis and squares. The eight reverse pairs have explicit source views for the two squarings and restorations. This is a compressed trace IR, not a reconstruction of every original Python function name from CX operations.

[paths.csv](paths.csv) joins the raw source paths. [algebra.csv](algebra.csv) lists every requested high-level call, its two ordered projected factors, operand IDs and placement. [operands.csv](operands.csv) gives every use and the canonical linear span. The direct rows cover 4,513 calls, 144 more were uniquely realigned in terminal return, five have their known retained term reconstructed, and 25 have a changed jet/border interface. For the latter I inverted the three-product charts. The first 24-bit jet product uses the changed word, the third supplies its two shift sources and the second verifies their sums. The CRT cofactor at place i is the product of i XOR j for j different from i, so its inverse supplies the two top-trace rows. These 25 identities refer to the raw program. The released calls inside the replacements are separate nodes.

The C++ pass uses linear signatures to propose equality. [equations.py](equations.py) turns proposals into 2,844 individual control comparisons and 27,948 basis-vector equalities. [back.cpp](back.cpp) propagates the corresponding binary demands backwards through all operations, assigning opaque atoms to other nonlinear values. Matching products share an atom only subject to their own earlier control equations. Acyclic induction by the later gate legitimizes those matches. Every obligation reduced to zero. The same pass independently found both expected input ranks for all 4,662 physically traceable blocks. Four remaining shared classes are the explicitly reconstructed border aliases. This model can miss identities requiring nonlinear field simplification. It preserves every guard distinction conservatively.

| Raw factor family | Calls | Distinct operand spaces within family | Spaces with fanout ≥ 2 | Largest fanout |
|---|---:|---:|---:|---:|
| GF4096, 42 terms | 3,373 | 5,407 | 925 | 24 |
| Paired, 62 terms | 798 | 1,448 | 28 | 10 |
| Extension, 99 terms | 516 | 625 | 172 | 19 |

There are 7,448 distinct operand spaces across families. Of them 1,107 repeat, including 852 with fanout two. In the stricter ordered-projection representation 1,035 classes repeat. The 798 paired calls are two per aligned block and three per jointB block. The 39 endpoint calls each supply two GF4096 products. There is no separate saving for hoisting a binary linear projection. CX has zero T cost.

Of 242,226 raw pair products, 687 repeat exactly under the traced projection representation. These are 126 in extract, 336 in converter return and 225 in extract return. They overlap the whole-circuit census and cannot be added to it. Across all released unconditional CCX, [stars.cpp](stars.cpp) normalizes the three choices of common control (x, y, x⊕y) modulo constants. It sees 1,423 affine duplicates and 672 additional dependent target candidates, including the three staggered projections of the streamed quotient. This is a screen. Repeated factors need a feasible live output, and a rank deficiency does not by itself authorize an HMR or a cancellation. No credit was assigned to those candidates.

### Two scale-related pairs that exact-control caching misses

Only 17 unordered pairs repeat both operand spaces. Fifteen have identical ordered product projections up to swapping sides. [cross.py](cross.py) checked the other two by reconstructing both 12-output bilinear matrices. Both have intersection rank 12 and a common output scaling of 2055. The call IDs are 1915 and 1934 on the way in, 2765 and 2784 on the way out. Each pair brackets an eight-frame centre walk. A naive cached product would cross a saturated interval.

At degree three, point zero of the GF16 evaluation list is the field element one. The final quadratic place has d=2055. The two-word chart on c and the one-word evaluation on e are identities. Let

    P = (q0 ⊕ q1) · (c0 ⊕ c1)
    s = (e ⊕ P) / d.

The stock schedule overwrites e with s before the recursive leaf, then restores e = d·s ⊕ P afterwards. Inside the leaf only the two-target scalar step reads s. The eight transport frames touch q, r, the payloads and the targets but leave e and c alone. The phase expressions for a measurement of s can therefore use e and the four projection inputs directly.

**Forward.** Leave e unchanged. Form s on twelve fresh wires with one 42-term multiply. Apply the existing 64-T deferred inverse in place with twelve further helpers. Transpose the tower and scale maps onto the old-input mask. Pay the linear e contribution by classically controlled Z, and the product by classically controlled CZ. Multiply both targets by the inverse, using one reused twelve-wire temporary. Measure the inverse and attach its mask to the leaf record. The original 42 + 57 + 84 + 42 becomes 42 + 64 + 84. This saves 35.

**Return.** After reversing the frames, materialize s just once. Restore the two targets with s, paying the forward target masks. The two old return masks and the pending inverse mask now require one affine quotient phase. Denote the restored targets by v0,v1. Its exponent is

    <m0, v0 / s> ⊕ <m1, v1 / s> ⊕ <mI, inv0(s)>.

The extra term is a classical unit numerator. In the 76-T phase consumer it only needs the zeroth multiplication column and classically controlled Z on the product pivot. No new quantum word is required. Measure s and pay using e and P. The old static cost was 42 + 84 + 2×62 + 27 + 42 = 319. Its actual charged cost was 230 in each archived official draw. The new cost is 42 + 84 + 76 = 202. This saves 117 static and 28 paired charged T. With both target masks zero the old branch could be cheaper. The paired mean is not a uniform per-input guarantee.

In both directions the entry is 865, the temporary has twelve bits, and the largest nested helper request is twelve. All are returned before the next owner. The old T ranges [109009,111138) and [202131,204354) together cost 4,352 static T including the two 1,904-T frame loops. The replacement costs 4,200. The 84 nominal common-product gates are already inside this account.

### The suffix basis

The old centre stored two running sums on 24 fresh wires. For frame j and payload u the needed sum is the XOR of all high halves p[k,u,1] with k≥j in their updated chart. In descending order apply the ordinary outer product, then XOR the already updated high half at j+1 into the one at j. Use that wire as the control for r[j,1] times the suffix. After the loop undo the triangular transform in ascending order. Reverse in exactly the opposite order, returning the original high half before its outer product. This is an invertible linear change on occupied wires. All sixteen 154-T outer products and 32 base multiplies remain. Across the two loops it removes 24 HMR operations and the separate sum bank. The inner peak is now 865 for 1,904 charged gates in each direction. The division still reaches 889, so the global peak remains 889.

[leaf_test.py](leaf_test.py) runs the patched scalar and phase code, the 19-T child and both repayment routines with independent symbolic HMR coefficients. The interpreter models invertible binary matrices directly and equivalent field tensors for the subfield operations. Four batches over all 4,096 denominators give 16,384 regular round trips including a zero/zero case, and 2,686,976 phase-coefficient checks. Removing the pending inverse term is detected at every nonzero denominator. A separate 4,096-lane singular test shows the old-target debt remains when s=0 and nonzero data were destroyed. [centre_test.py](centre_test.py) executes the original and new eight-frame loops on 4,096 identical packed cases, using the source 154-term emitter and a field oracle for the old scalar. It checks all frame words, both target words, peak, cleanup and another 671,744 sign coefficients. These checks cover isolated interfaces. They do not execute the full decoder or the native builder.

## 4. Checkpoints and reversal

| Stage | Forward T | Return, official mean | Excess |
|---|---:|---:|---:|
| Extract | 55,558 | 60,405.222646 | 4,847.222646 |
| Terminal | 6,347 | 7,357.023639 | 1,010.023639 |
| Synthesis | 27,720 | 36,099.943672 | 8,379.943672 |
| Converter | 41,956 | 47,141.224076 | 5,185.224076 |
| **Total premium** | | | **19,422.414033** |

The useful compiler formulation is an interval problem on values and phase debts. A quantum checkpoint of b bits from a forward producer to the matching reverse consumer requires at least b slots on every intervening cut, even if the allocator moves the host. A measurement checkpoint uses classical bits but leaves a phase obligation for the measured *function*. A later linear or quadratic expression in still-live operands can settle that obligation for zero T. Storing only its random mask does not restore the value.

All four forward-to-reverse intervals in the released nested order contain Chien op 32,439,327, with every wire witnessed live. The simultaneous-capacity inequality there is sum of new checkpoint sizes ≤ 0. This is a certificate for the optimum of the additional-storage model, including schedules with arbitrary numbers of checkpoint bits and free movement of the hosts. Multiple stage-level schedules all meet the same cut if they keep the same scan and pre/post state. Releasing measurements earlier is safe only when the caller can still pay them. The 161 cross-stage projection matches also fail their individual shortened intervals. The direct cross-stage checkpoint credit is **zero**.

Synthesis is the largest premium. For slot i from 0 to 32 let r=34−i. Forward uses 42(r+2), return uses 42r+338 static. The common point products wash out and the static excess is 33 × 254 = 8,382. The archived charge falls to 8,379.943672 after guards. In each closure the extra 15 repeated products reconstruct the six-bit norm C. A direct six-bit copy across the inverse and four scales removes 495 raw T across 33 slots, but holding the 12-bit parent, six-bit C, six-bit inverse and six-bit scale work needs 30 helpers, hence Q=895. A dirty copy cannot replace C without also repaying its prior unknown contribution. The 33 boundaries are in [checkpoint.csv](checkpoint.csv).

One could remove all 14 parity lanes from Chien. The ten-wire ladder then leaves at most 14 checkpoint bits during that scan, and the matching 255 checks disappear. The untouched converter and synthesis peaks on either side still admit zero extra persistent capacity for the outer intervals. In particular, even one whole 24-bit synthesis word cannot pass through that reduced scan. The eight-frame suffix change lowers a local pressure peak, but its two adjacent 889-wire divisions still cut off a checkpoint spanning the full centre. The earlier f31 release and the virtual denominator are examples of paying a measurement or keeping an alternate representation *inside* the cut. Their savings appear only in the first table.

These are restricted results. They place no general lower bound on reversible DQI, a rewritten decoder state, a different ordering that changes the recurrence, joint tensor synthesis, an alternative scan, conditional-clean encodings or a new treatment of singular inputs. In particular, the 19,422 T are not a pool of disposable copies. The return also performs division, value reconstruction and phase settlement.

## Integration and reproduction

[run.ps1](run.ps1) runs the serial Windows CPU checks. From this directory use PowerShell with Python 3.13, native g++ with AVX2, and Git on PATH.

~~~powershell
.\run.ps1
~~~

The script verifies the input digests, builds the diagnostic readers, recreates the flag witness and streams the release twice. The second pass binds the site list and must reproduce the first T table byte for byte. It checks the dependency graph, exact reverse identities, block ranks, movement barriers, Chien descriptor, patch application, centre arithmetic and accounting. It writes [replay.log](replay.log). The sibling release must stay at the expected relative path. The Python arithmetic scripts use the standard library and verified source helpers. No native Kickmix, simulator installation, WSL, GPU, leaderboard operation or new program file is needed.

For a **future build in a separate authorized copy**, use [combined.diff](combined.diff) against the frozen source archive. [leaf.diff](leaf.diff) contains only the new converter work and its phase counter assertions. [early_flag.diff](early_flag.diff) is the separately checked council overlap. Both the combined and separate deltas are candidate source patches. Never point a release rebuild at the original #47 tree.

1. For the combined version, check the patched centre sees exactly eight frames, d=2055, the one-word identity evaluation and the two-word identity chart. The four e-only transforms at n=3 are suppressed. Other transforms, including the low rows, stay in place. Keep the two new phase-counter assertions at 15. Validate 3 scalar prefixes, 2 returns and 1 debt paid on reappearance. The centre carries its own debt in the leaf history.
2. Keep the #47 source manifest and expected binary digest as provenance. Generate a distinct candidate manifest and candidate-specific diagnostics before a later build. The archived release checks in sites.py, rebuild.ps1 and expected.json are for #47. Expected counts to verify for this isolated combined patch include 187 narrow19 bodies, 10 fresh17, 4 reduced17, 17 retained-child erasures, 44 transformed places, 15 phase calls and inverse20 spare counts of 120, 8, 2 and 2 at 6, 7, 11 and 12. These whole-program counts are predictions. The patch changes compiler source and leaves #47 release bookkeeping untouched.
3. Check raw T=327,660 and Q≤889 before lowering. Rebind the actual 8 jet/border matches, terminal retentions, 3 merges and extraction caches from the new stream. If the original 345 credits survive, the lowered candidate would have 327,315 static T. Verify the complete new op stream and phases, the recorded singular cases and fresh official salts before any score claim. The change to measurement order prevents transplanting #47's receipts.
4. To experiment on #49, only the converter patch is relevant. The 2-T retirement already exists there. Reconcile its different scalar, inverse, routed-phase and emission assertions separately. The whole-program changes in #49 were not included in the projection here.

**Rejection criterion.** The measured arithmetic gain does not justify a prize-target build by itself. A future design needs either at least 3,265 more matched charges at this width and error factor, or a separately demonstrated reduction in Q. The highest-value unresolved change is a representation that keeps a six-bit norm or equivalent quotient information through a full-width division while replacing some of the existing state. Adding a separate cache to the current state cannot do it.

## Verification record and limits

The recorded serial run completed 31 capped commands successfully. The largest measured individual process peak was **132,861,952 bytes** and the largest combined Windows job peak was 142,565,376 bytes. The launcher now sets a 225,000,000-byte per-process limit and a 245,000,000-byte aggregate limit. A discarded exploratory Python factor-index attempt previously hit a MemoryError. That launcher's peak counter reported 357,425,152 bytes for its whole job and did not separate the Python worker from its parent. I cannot independently certify the individual peak of that failed attempt. The replacement [stars.cpp](stars.cpp) completed below 43 MB per process in the recorded run.

The separate [patch check](patchcheck.json) applied the combined patch on an isolated copy and applied #49 followed by only the new leaf patch on another. It parsed the changed files and exercised both live prefix-rewriting hooks. All five combined files and thirteen Python files in the stacked check compiled. The reproduction script now explicitly selects Git's byte-preserving line-ending mode and includes this extra check. The extraction patch retains the original CRLF body lines. The tested combined patch SHA-256 is f6dadce7b6e9b587d80d66e66445f3658a6b84cd933d478b68f8ceabe5142509. [RESULTS.json](RESULTS.json) contains the inline accounting. [capacity.html](capacity.html) provides a small interactive view of the return costs and scan capacities.

