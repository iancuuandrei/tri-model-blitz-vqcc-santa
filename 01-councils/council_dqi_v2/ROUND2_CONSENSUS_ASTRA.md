# Council 5 · Astra · Independent second-round verdict

**Build #55 at Q = 889.** The most useful immediate result is a reproducible integration fix for #49 and an exhaustively checked 59-T quotient phase. The measured reference remains **#47 at 307.466244B**. The combined 889 candidate projects to **306.848341–306.849283B**. At 900 the wider candidate projects to **311.487104–311.488069B**. Neither projection clears 304.332B. I cannot support a <290B or <270B forecast from these changes.

**The 4,307-T gap is a subtraction between models.** No public V23 circuit, matched M28 stage ledger or common set of guard counts was supplied. The priced wide package in #51 mixes widths and assumes an inverse for which the natural tower architecture is impossible at 15 ANDs. The available evidence does not establish a unique missing mechanism.

The required inputs were [Neon](ROUND1_NEON.md), [Fable](ROUND1_FABLE.md), [#51](../../04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_reinvent_sub300b/BREAKTHROUGH_DOSSIER.md) and [#53](../../04-google-quantum-vqcc/sota_strike/dqi_astra_compiler_rearchitect_sub300b/COMPILER_ARCHITECTURE_DOSSIER.md). I used my own [first-round independent replay](ROUND1_ASTRA.md), the pinned #47 archives and the prior #49 patch. I did not consult the other second-round verdicts. The numerical labels below distinguish archived qualification, checked subcircuits or source counts, and end-to-end predictions. A T denotes one charged three-quantum-wire CCX, CCZ or CSWAP.

## 1. The released ledger and the converter

[Reproduce the ledger](scripts_astra/r2_ledger.py) · [860 disjoint event spans](scripts_astra/round2/events.csv) · [1,440 nested spans](scripts_astra/round2/nested.csv) · [185 exact replacement sites](scripts_astra/round2/placements.csv) · [group totals](scripts_astra/round2/ledger.json)

I located all 327,469 T events in the 37,850,547-event dependency projection after the release edits. For every non-scan stage I joined each guarded T in order to the three recorded 102,400-shot guard counts, checked opcode tags, reconciled each stage against each draw and then reconciled all three draws including the scan. The integers in the three event columns count executions, divided by 307,200 after summation. The T intervals are zero-based and half-open. The nested table contains overlapping child calls. Only the disjoint table is additive. The scan is accounted separately. A classification as service describes the paid job, which can include products.

| Stage | Fixed product and transform T | Static service T | Mean service T |
|---|---:|---:|---:|
| Extract | 47,881 | 7,677 | 7,677 |
| Terminal | 0 | 6,347 | 6,347 |
| Synthesis | 24,948 | 2,772 | 2,772 |
| Converter | 24,843 | 17,113 | 17,113 |
| Converter return | 24,843 | 22,481 | 22,298.224076 |
| Synthesis return | 24,948 | 11,154 | 11,151.943672 |
| Terminal return | 0 | 7,747 | 7,357.023639 |
| Extract return | 47,881 | 12,803 | 12,524.222646 |
| **Total** | **195,344** | **88,094** | **87,240.414033** |

Add 44,031 static or 43,993.786423 mean scan T. The result is **327,469 static and 326,578.200456 mean**. Fable's 88,279 is 185 higher. The interim 20-T versus released 19-T difference occurs once at each of the 185 narrow reciprocal sites. The differences by direction are 30 and 59 in extraction, 23 and 40 in conversion, and 33 at synthesis return. The 193 count belongs to #49 after adding eight sequential second closings. The #53 leaf adds two more narrow services on the 889 path. No credit can be taken twice by simultaneously replacing a parent and its old child.

### S3 paid anatomy

| Group | Forward static | Return static | Combined charged |
|---|---:|---:|---:|
| Polynomial border | 1,971 | 1,971 | 3,942 |
| Scalar polynomial transforms | 10,752 | 10,752 | 21,504 |
| Three-row polarized transforms | 5,520 | 5,520 | 11,040 |
| Direct cross interpolation | 6,600 | 6,600 | 13,200 |
| First ratio and second ratio reentry | 2,312 | 2,312 | 4,624 |
| Lower three divisions and restore | 5,240 | 4,120 | 9,357.638 |
| Upper payload division and restoration | 3,997 | 4,456 | 8,453 |
| Return of source ratios | 891 | 0 | 891 |
| Final single returns | 0 | 2,536 | 2,533.640 |
| Central recurrence | 2,045 | 2,139 | 4,095 |
| Cell zero inside walk | 366 | 0 | 366 |
| Hermite cells and top traces | 2,079 | 6,584 | 8,662.947 |
| Outer scalar operations | 183 | 334 | 428 |
| **Total** | **41,956** | **47,324** | **89,097.224** |

The eight non-central walk groups for ratios and payloads cost about 25,859.28 charged T in aggregate. The cross schedule at levels 0 through 6 costs **1,458, 1,290, 1,122, 954, 786, 594, 396** in each direction. For k = 7 down to 1 subsequent places, each price is 2 × [99 + min(99k, 42(2k+1))]. The long rows already use the simultaneous two-coefficient interpolation in held_pencil.py. Scoring another blanket 99→84 split on those rows charges the same saving twice.

The exact final-cells boundary is seven forward jets at 297 each plus eight returns at 739 + 84. This is **8,663 static**, or **9,029** including the 366 already moved inside the walk at level zero. The quoted 8,925 matches 9,029 after the **104** sequential reduction. It cannot serve as a baseline for taking that reduction again. Sixteen converter streams are already inside the eight lower restorations and eight final singles. They charge **3,483.277337** of their 3,488 static T. Each original stream has 45 norm products, 15 for the child norm, 19 for its reciprocal, 3 × (15 + 25) for projected scales and phases, 15 to recreate the norm and a four-T trace.

### What the #53 interval actually buys

The eight levels in each direction use 8 × (154 + 84) = **1,904** T. The in-place suffix sums leave live width 865 throughout those products. Across 16 outer products and 32 smaller products the extra 24 slots expire before any of the adjacent full-width services. The adjacent 35-T forward and 28-T return improvements arise from the new leaf. Before the edit the centre plus its adjacent scalar transforms cost 2,045 + 84 forward and 2,050 + 84 charged on return. Afterward the corresponding totals are 1,904 + 190 and 1,904 + 202. The inner 3,808 T remain unchanged. Even removing those products entirely would not account for 4,307 T. Applying the full 63 charged T to #49 is legitimate. Applying another 152 static T would repeat one of the removed 62-T branch copies. The incremental static saving is **90**. The earlier f31 retirement is already inside #49.

### One verified narrowing and three wider substitutions

1. **59-T quotient with 21 clean helpers, including at Q = 889.** The [synthesizer and formal phase test](scripts_astra/r2_phase.py) produces a [drop-in GF64 phase component](scripts_astra/round2/phase17_component.py). In the quadratic GF64 tower write x = a + hb with h² = h + 5. Keep six raw products with GF8 masks (6,5), (2,4), (7,6), (1,3), (4,1), (5,2). The three bits of n = a² + ab + 5b² are linear in x and these raw products. Store the three pairwise products of the n bits. The coordinates of inv0(n) are linear in n and those three products. Substitute this representation into the eight final gates of inverse17.py. Contract each output against the trace dual of the live numerator via one CCZ. Linear output terms use CZ. Erase the three pair products then the six raw products with HMR and classical-mask-controlled quadratic repayment. The earlier controls still exist. The result costs 6 + 3 + 8 = **17** with nine added wires. This is a phase-only result. The enclosing dual-number tensor contributes 42 T and 12 helpers. Its relative numerator is av + bu for tower numerator u + hv. All 4,096 GF64 input pairs, the constant phase and all nine independent measurement signs passed the bit-sliced emitter. All 4,096 outer denominators × 12 numerator basis directions passed. Linearity covers all 2²⁴ outer inputs. The earlier 62-T body has 18 copies in eight mutually exclusive groups whose archived charges sum to exactly 8 × 62. The new leaf removes one active group. **Seven active groups save 21 charged T**, including three inside S3. Use this replacement before considering a larger scalar value circuit.

2. **57-T deferred GF4096 reciprocal with 22 helpers.** In fresh57 use reduced17 for the preserved six-bit input. The first 15 products deliver the six-bit norm C and five compressed correction bits. Computing W = inv0(C) needs 11 more helpers, including its answer. Repay C from the original halves. The five corrections seed the 12-bit result, which takes 25 more products. W is the norm of the result, so it retires for free. Peak extra is max(6 + 5 + 11, 6 + 12) = **22**. For the deferred interface measure the original in tower coordinates and swap in the polynomial result. Keep the zero-test hook on the same inverse_three call. At 900 this also prices a basic GF24 inverse at 42 + 57 + 84 = **183**, avoiding the 36/37-helper package.

3. **179-T stream with 35 helpers, 173 T with 36.** [Reference implementation](scripts_astra/r2_stream.py). Write N = s·bar(s), C = N·N⁶⁴, W = inv0(C), Z = N⁶⁴W. Use phase_lift.norm_paid so the 42 norm products settle their own GF4 correction phases. Form C with five raw projections, retain C and compute W with reduced17. At width 35 measure only bit zero of C and repay it against N. The twelve bits of Z now fit with N, five C bits and W. Contract the 70 terms with the selected target parity using the existing no-spare branch of pairsign. The optional constant sign uses bar(s)·Z and the scalar sign uses Z. Measure Z and settle its two halves against N and W. Recover the dropped C bit from the two live GF64 halves of N with six products. The six projection masks are **1, 32, 16, 8, 4, 2** in the archived basis. Finally pay the measured W via the four-T inverse trace of C and erase C and N quadratically. Total **42 + 15 + 17 + 25 + 70 + 6 + 4 = 179**. At entry 864 retain the bit throughout and save the six products. All 16 S3 streams enter at 865. The eight 36-helper opportunities are in extraction only.

4. **321-T closing with 30 helpers.** Each actual synthesis return costs **99 + 42 + 84 + 15 + 19 + 60 + 15 + 4 = 338**, with the final four guarded. The first 319 are value work. The older 321-value comparison used a 21-T child. The 206 sum of 71, 33, 46, 15, 6, 35 is conditional on the separate blocks, with no price for their combined cleanup. In the retained version, keep C and use reduced17 to construct W. With N, C, W and the six-bit temporary present the peak is 30. Omit the 15-T recreation and pay the same four-T scalar trace. This saves **17 × 33 = 561** static T, plus 17 at each of the eight sequential Hermite second closings. The earlier masks of N·u and inv(N) are repaid on N,u and N⁶⁴,W. In the alternative 309-T schedule, the straightforward N,Z,temporary layout needs 36. Even omitting cleanup, the 99 + 42 + 57 + 84 path costs **282**. A sub-280 claim must change one of those value blocks or share products across them. No tested sub-280 implementation survived. This is a statement about the priced schedules.

[Arithmetic checks](scripts_astra/r2_wide.py) reconstruct the exact reduced17 schedule, verify all 64 inputs and its 11 formal retirement debts, and prove the lifted products by degree-two interpolation on 172 and 667 Boolean vectors. They test all 4,096 N values, 16,384 masked target contributions, 8,191 nonsingular closing cases and the zero-safe reciprocal separately. Omitting the raw phase changes 4,090 test values. The checks do not certify every classical branch of an assembled program.

## 2. What the nonlinear witness and HMR theorem prove

**The nominated three-gate prefix cannot be extended to an eight-AND GF16 product in the stated input basis.** The conclusion allows arbitrary-depth subsequent Boolean ANDs, free affine combinations and unlimited scratch. It says nothing about an unrelated three-gate prefix. [Proof code](scripts_astra/r2_rank.py) and [full counts](scripts_astra/round2/rank.json).

* Replayed masks (186,72,117,83,163,214) give g, j and h = (l₁ + g)(l₂ + j). The ANF of h has three linear, 13 quadratic, **30 cubic** and zero quartic terms. Its quadratic truncation does have polar rank eight. The six input forms span only five dimensions. An invertible input basis with rows (186,72,117,83,163,1,4,8) reduces the truncation rank to **two**. Cubics can contribute quadratics under linear substitution when xᵢ² = xᵢ. The truncated rank is not an invariant of this Boolean circuit.
* Let B span the eight inputs and those three gate values on all 256 truth rows. Its dimension is 11. The four product outputs F remain independent modulo B. Five ANDs remain, so at least one product-output direction must be generated modulo B by the first two new gates. Affine offsets on either control contribute only earlier functions and constants. Dependent or redundant gates can be removed or padded out.
* If gate two uses the first new value w, the sum of interest, modulo earlier signals, factors as (w + A)(L + b), with A,L in B. This covers w on both sides by w² = w and covers adding w by changing b. A constant second factor reduces to the independent case. On one fiber of nonconstant L the combination must be affine in B. **All 4,094 fibers** retained rank four for F modulo the restricted B and the constant. This case is impossible.
* Two independent products on B give an alternating form of rank at most four on the formal coordinates of B. Solve on the full truth tables modulo B and enumerate the kernel. All 15 nonzero directions were reachable as formal quadratics, with 11 null generators. Among all **30,720 lifts** the minimum ranks were six for 13 directions and eight for two. None fit. This checks cancellation of all high-degree tails, including those that the quadratic truncation missed.

**A stronger local exclusion.** I independently tested the nine symmetric seed products with simultaneous left/right masks (1,12,13,14,8,6,15,4,11). The new exclusions include all 126 five-frozen and all 126 four-frozen subsets. They apply when these gate values are already available at the start of the free suffix.

| Fixed gates | Subsets | Span exceeds eight | Saturated but too few rank-two directions | Extra two-gate exclusion |
|---|---:|---:|---:|---:|
| 6 | 84 | 78 | 6 | 0 |
| 5 | 126 | 81 | 45 | 0 |
| 4 | 126 | 0 | 117 | 9 |

The span here is modulo affine functions and includes the required outputs. If its dimension is eight, every new AND must stay in this quadratic space. For quadratic f,g with quadratic fg, the four fiber indicators of (f,g) are quadratic. An empty fiber makes fg dependent on 1,f,g. Otherwise each indicator has weight at least one quarter by the degree-two Boolean minimum distance, hence exactly one quarter. Its quadratic polar rank is two by the quadratic weight formula. Therefore independent gates can span only the rank-two directions. In every saturated case those directions span at most six.

In each exceptional four-gate subset the span dimension is seven. The two-gate test now has three desired directions, 8,190 full-rank fibers, and 28,672 lifts. Only five lifts have rank four and none rank two. For each rank-four lift enumerate its 20 ordered decompositions into two rank-two wedges inside its four-dimensional column space. These give 50 possible extra truth classes modulo the fixed span and F. Every class is quadratic with a saturated rank-two span of six. That exhausts these exceptions.

### Reciprocal at 12 wires

[Independent proof driver](scripts_astra/r2_min.py) · [single-thread enumerator](scripts_astra/r2_min.cpp) · [results](scripts_astra/round2/min.json).

* The six-input GF8 product really needs six Boolean ANDs. The 651 first-gate planes split into six orbits of sizes 14,49,294,49,147,98 under separate nonzero field scales, joint Frobenius and exchange. Each representative has 2,667 second planes. After two independent products the combined space of inputs, gates and outputs already has dimension 11. A five-gate completion must stay inside it. Closing the available space under all in-span products gives 42 dependent prefixes, 15,640 stopping at dimension eight, 320 at nine and none at ten or eleven. The six-product raw construction above gives the upper bound.
* For GF64 inversion I granted **all** six raw products of a minimal bilinear GF8 multiplication and all three bits of inv0(norm₃) simultaneously, even though that is too generous at 12 wires. Every six-dimensional bilinear span containing GF8 multiplication and generated by rank-one products is obtained by adjoining a triple of the 49 rank-one tensors to the three required outputs. Deduplicate and test spanning. Exactly **105** spaces remain. The six inputs, six retained forms and three inverse-norm bits span 15 dimensions. The six requested inverse bits raise that to 21. A six-gate suffix must therefore add a new inverse direction at its first step. For each nonzero left factor u, reduce every potential partner at once by computing the rank gained by F over B + uB. All **3,440,535** left-factor tests retained all six directions. There is no 6 + 3 + 6 circuit of this form, even with unlimited width. Different nonlinear prefixes, mixed nonbilinear raw gates and different tower decompositions remain open.
* #51's uncomputation argument is sound when all parents survive. A measured AND p·q contributes sign m·p·q and a classically conditioned CZ cancels it. Reversing the dependency order is essential. Retaining six inputs, six fresh outputs and all internal products does not fit in 12 qubits. Free retirement does not construct an inverse, release its parents early or prove a 15-gate schedule. The proposed **772** saving is unsupported. Likewise neither the 291.65B nor the 285.55B extrapolation follows from the rank-eight example.

## 3. Split roots and dirty arithmetic

[Split replay with negative controls](scripts_astra/r2_split.py) · [measurements](scripts_astra/round2/split.json).

The f5 polynomial recurrence uses 35 **distinct simple pairs**, roots 1 through 70, and stores the mode externally. Its pairs (1,2), (3,4), … do not have XOR one. A separate three-example Artin–Schreier check in that script does not make the decoder a confluent double-node implementation. The oracle checks locator and evaluator values. It does not check the reversible phase.

| Replay | Accepted values | Wrong values | Skipped |
|---|---:|---:|---:|
| Weight 35, modes stored separately | 1,000 | 0 | 0 |
| Same inputs, infer the return mode from zero heads | 983 | 17 | 0 |
| Weight 34 | 0 | 0 | 80 |
| Weight 31 | 0 | 0 | 16 |
| Weight 1 and 0 | 0 | 0 | 9 |

There were 27 genuine half-singular events in the first row. At trial 74, slot 3 the ordinary pivot (n₀,d₀,n₁,d₁) = (2243,0,3319,2705) has p₀ = 0. Trial 21, slot 21 has a true half singularity (0,2201,3109,1668). The zero-bit rule confuses the charts. The lower-weight issue is more direct. The code increments the double-zero counter, sets failed and continues without charging a wrong answer. Those rows need a real terminal and tail protocol. Their omission cannot be priced as a 2⁻²⁴ collision.

**One salvageable mux.** At a later point x write a = x + r₀, b = x + r₁, m = ab, δ = r₀ + r₁. If n₀ = 0 and p = d₁/n₁, the required map is (n/a,(d+pn)/b). A regular head (0,p) instead gives ((d+pa·n/δ)/m,n). Both determinants equal 1/m, but the determinant of their difference is p/(δm), binary rank 24 for p ≠ 0. Encode the exceptional *interpolant* as the constant (p,p), with a separate control. Now compute (R,V) = ((d+pn)/m,n), then conditionally perform **(R,V) → (V/a,aR)**. Public scaling, 12 controlled bit swaps and the inverse public scaling suffice. The difference has rank 12. Reverse the root roles for the other branch. All 73,692 tests passed. This saves one conditional field transform relative to the zero-head difference. It still needs a real mode, orientation and a reversible method of paying them.

In the literal f5 evaluation loop, 2 × binom(35,2) = 1,190 later field evaluations would price just one scaled swap at **14,280 T per direction**, or 28,560 for a mirrored pair of passes. This is a cost for that implementation. The 14,592 S3 and 27,312 full-mux figures price different schedules. None is a universal lower bound. The 168-T split double-node count also loses two against the current 166 because a nonconstant linear head couples the halves. No Q = 877 or guarded split-S3 saving is booked.

**A corrected singular-jet experiment.** The forced test in #51's check_split_and_ag.py chooses sqrt(r), which is 77 for r = 2. Its own split coefficients obey D(x) = x A(x)² + Be(x)², whence s = Be(r) + sqrt(r) A(r) satisfies s² = D(r). The five supplied fixtures therefore have **nonzero** s values 3376, 1479, 779, 1397, 208. [The repaired experiment](scripts_astra/r2_root.py) forces r instead. All five now give s = 0. For the same weight-35 locator and two different nonzero error-value vectors, the incoming local pairs (u,v) = **(0,0)** and **(0,452)** produce the identical (su,sv + Au) = (0,0). The [witness](scripts_astra/round2/root.json) changes only the first square-root value from 1 to 1698. This falsifies bare local invertibility on actual legal inputs of that fixture. It does not exclude global side information or a new, joint chart. With 16 fixed nonzero roots the exact hit probability at weight 35 is 1 − binom(4079,35)/binom(4095,35) = **12.854684%**. The aggregate sampling rate and the separate walk pivot failures are different quantities. Zeroing a classical output mask cannot restore a lost quantum coordinate.

**Dirty echo.** The identity ⟨m,h+f⟩ + ⟨m,h⟩ = ⟨m,f⟩ is valid for a linear phase and a restored loan. The full stream consumes an inverse of the norm. For N ≠ 0, inv0(h+N) + inv0(h) = inv0(N) holds only for h/N in **{0,1,70,71}**. Outside the trivial ratios the equation is t² + t + 1 = 0. That leaves **4,092 wrong dirty words per nonzero norm**. For s = target = 1, h = 2 gives 2023 instead of 1, distinguished by mask 2. Thus 32 × 42 = 1,344 prices an extra toggle, with no demonstrated 12-wire release. In addition the independent 24-bit consuming product still requires its full accumulator in the preserved-controls model. The cut argument does not rule out a different joint encoding. No width discount is justified.

## 4. Head-to-head and the #55 build order

### Concrete integration findings

The [source probe](scripts_astra/r2_probe.py) applies the Python hunks of the pinned #49 candidate and #53 leaf patch, in order, against isolated original files. The first run failed on both widths. **The #49 early-pivot patch, unchanged, violates the source-record identity check.** carry_flip.forward records the old source on C. Scalar n later reappears on carry, so r2_early.py line 94 passes the right logical word on the wrong physical register to gf24_nested_norm.repay_source_masks, which checks that tuple(restored_source) equals record.source. The [four-line repair](scripts_astra/round2/early_fix.diff) asserts the original C binding and disjointness, swaps carry into C, calls the original repayment on C and swaps back. This preserves logical order and has zero T cost. Do not remove the source assertion.

The probes run the patched Python call graph with the source arithmetic and allocation logic. They count raw three-wire gates, classical guard scopes and high-water allocations. They ignore linear operations, do not serialize a circuit and stop before native reporting and lowering. A counter cannot establish the phase, native instruction support, digest or post-lowering charge. The unmodified active-point schedule is used at the specified number of lanes. The proposed dynamic shortening and nine ripple edits are priced separately.

| Raw source stage | #47 | A at 889 | B at 900 |
|---|---:|---:|---:|
| Extract | 55,560 | 55,498 | 55,318 |
| Terminal | 6,389 | 6,389 | 6,389 |
| Synthesis | 27,720 | 27,720 | 27,720 |
| Converter | 42,229 | 42,194 | 42,026 |
| Chien | 44,031 | 44,031 | 43,866 |
| Converter return | 47,324 | 47,038 | 46,120 |
| Synthesis return | 36,102 | 36,102 | 35,541 |
| Terminal return | 7,772 | 7,453 | 7,453 |
| Extract return | 60,687 | 60,111 | 59,012 |
| **Total before lowering** | **327,814** | **326,536** | **323,445** |

[889 receipt](scripts_astra/round2/probe_889.json) · [900 receipt](scripts_astra/round2/probe_900.json). A counts seven phase17 calls, 15 phase6 calls, 44 transformed places, 32 streams and all 16 centre products. B counts 107 deferred 57-T inverses, 24 streams at 179 and eight at 173, 15 replacements for phase6, and 22 phase17 calls including those 15. Both probes peak at 97,514 classical bits before any new shortening controller. The raw S3 reduction of B relative to #47 is **1,407**. Removing inactive branch copies from the comparison is essential. The converter's reduction in the conservative charge model is **1,278.224**. Even the 2,000 milestone still needs 722 more uniform savings, and the 6,000 milestone needs 4,722. The 24 clean qubits inside the new centre do not cross the relevant boundaries.

The older schedule table from #53 is accurately reproduced. At 889 zero of those 185 wider layouts fit. At 900 there are 40 deferred 12-bit inverses, 14 retained-child phases and eight streams in the old width table. All 58 old GF24 upgrades, 24 other streams, 33 old wide closings and eight old wide Hermite replacements have nominal width 901. **This filters those recipes only.** The new 22-, 30- and 35-helper substitutions change the result. The observed 900 premium is paid for the whole decoder, even at stages that use fewer wires.

### Like-for-like charged model

I used R = 1.1912604648115832 and score in billions = R·Q²·mean T / 10⁹. Here zero errors means a matched verification sample with the same factor. No new sample was generated. The archived trials overlap between official and engine receipts, and a historical weight-31 exception remains a regression case. The archived zero counts do not prove population correctness.

**Node 7 saves zero.** The actual endpoints are 84. The earlier 99s were superseded. The two complete choices cost 2 × 84 + 9 × 166 = 4 × 183 + 5 × 186 = 1,662 per direction. The unverified 60-T credit must be removed. The #49 arithmetic reduction is 273 + 168 + 2 + 104 = 547. A loss of four or five prior cache credits gives the requested 543 or 542 nominal charge improvement. The other 620 static T are redundant branch copies. They confer no further charged reduction on the recorded masks.

**Chien.** The [paired price test](scripts_astra/r2_scan.py) uses the archived relation generator with 4,026 virtualized test points, 10 ladder wires and either 14 or 25 parity lanes. Both plans touch 4,024 cells. There are exactly 255 or 420 closures, hence 44,031 or **43,866 static T**. Both widths passed 17 real-polynomial fixtures and three schedules per fixture. For inactive positions Z and selected check matrix H the shortened charge is 11(4026 − |Z|) − rows(H) + rank(H restricted to Z). On 4,096 independent paired draws the original and shortened means are 43,993.713379 and 43,968.902344 at 889, and 43,828.713379 and 43,803.903564 at 900. Keeping the archived mean as anchor gives scan charges **43,968.975387** and **43,803.976608**. Static 43,866 describes the fixed 25-lane plan. The conditional shortened controller may need up to 44,286 static T, plus unpriced classical operations. The 24.81 saving is a measured component expectation. It has no new qualification run. Do not commit the controller without checking its classical footprint and runtime.

* **A** starts with #47, subtracts 542 or 543, 63 for the leaf, 21 for the phase kernel, 24.811035 for shortening, and 4.5 for guarded ripple repayment. The f31 saving is inside #49. I used the nominal 104 Hermite credit, ignoring the small difference between four-T and 27-T guard probabilities.
* **B** takes the corresponding A arithmetic and the paired 25-lane scan delta. The 58 GF24 reductions total 364 before removing one f31 overlap. The independent extractor inverse adds six after the other overlap. The fourteen phases add 238, sixteen extractor streams give 672, and 33 retained synthesis closings give 561. This is **1,840** more S1 + S2 T. A standard 22-helper ladder can now save all nine ripple T instead of 4.5. In S3 the 39 old inverses save 273, the 16 streams save 624, the eight sequential Hermites save 192 more and the new leaf saves 24 more, totaling **1,113**. The leaf's 27-T fallback remains in the static count and its exclusive branch must not be added to the 59-T trace. The second model conservatively debits all archived skipped T on the replaced stream, synthesis-closing and Hermite spans before crediting any new mask skips. This prices discrete substitutions. Changed controls, post-lowering survival, guard distributions and controller costs still require an actual build.

| Status and scenario | Q | S1 + S2 | S3 | Chien | Mean T | Score B | More T to beat 304.332B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CERTIFIED archived #47 | 889 | 193,487.190 | 89,097.224 | 43,993.786 | 326,578.200 | 307.466244 | 3,330 |
| PROJECTED END-TO-END A, 542 | 889 | 193,026.690 | 88,927.224 | 43,968.975 | 325,922.889 | 306.849283 | 2,674 |
| PROJECTED END-TO-END A, 543 | 889 | 193,025.690 | 88,927.224 | 43,968.975 | 325,921.889 | 306.848341 | 2,673 |
| PROJECTED END-TO-END B, 542 | 900 | 191,189.022 | 87,819.000 | 43,803.977 | 322,811.998 | 311.488069 | 7,417 |
| PROJECTED END-TO-END B, 543 | 900 | 191,188.022 | 87,819.000 | 43,803.977 | 322,810.998 | 311.487104 | 7,416 |

[Pricing code](scripts_astra/r2_price.py) · [all thresholds and counterfactuals](scripts_astra/round2/prices.json). For one 102,400-shot grid the largest qualifying mean at 900 is 315,395.7758300781. The **strict** threshold is 323,249.133485 at 889 and **315,395.775833 T/shot** at 900. The rounded display 315,395.8 maps to 304.332023B and is insufficient by itself to establish the strict comparison. The displayed public billion score is also rounded. An actual leaderboard comparison needs its unrounded receipt.

### Why the M28 comparison does not isolate a mechanism

1. The #51 S1 + S2 list sums to 4,864 = 441 + 1,244 + 957 + 720 + 812 + 210 + 480. It already includes the 441 of #49. The hoist extension has no combined measurement. Three wider recipes require 901 in the published site layout. The 480 assumes the excluded natural 15-T tower path and overlaps wider changes. I cannot reproduce **188,623** as a verified 900-wire count. Our model is about 1,486 above the quoted M28 S1 + S2.
2. The #53 S3 offers on #47 sum to 39 × 7 + 16 × 45 + 8 × 106 = **1,841 gross** at mixed widths. No supplied 900-wire schedule supports the alternative 2,001 aggregate. The Hermite offer starts at 739, so counting 104 from #49 again is wrong. The subtraction 89,097.224 − 2,001 − 82,789 = **4,307.224** is conditional arithmetic. The difference to our own source-supported model is **5,030**.
3. Granting #51 its entire 188,623 and 2,001, crediting the 63 leaf, 21 new quotient saving and nine ripple T, and avoiding any second #49 credit gives **319,430.201 mean or 308.224901B**. It still needs **4,035**. Granting 82,789 as well gives 304.132455B. This latter scenario depends on both unverified allowances.
4. Subtracting the supplied M28 stage numbers from 315,395.8 leaves **42,903.8** for everything else. Our anchored 25-lane scan alone costs 43,803.977. Combining M28's two supplied stage totals with that scan gives 316,295.977 or 305.200623B, still **901** uniform T short. The two public labels cannot be equated without matched stage boundaries, scan and controls.

### Ranked vote

1. **PROJECTED END-TO-END · Build A first.** Apply the pinned Python source changes, then the early-register repair, then replace quotient_phase62.phase_trace_quotient_six with the generated 17-T body. Keep the 889 allocator. Use the existing first-nonzero routing and its all-zero fallback. Add the nine conditional ripple repayments. Establish the base ledger before enabling the dynamic scan controller. Reconcile the branch counts, 15 small phases, 44 transformed places, seven quotient bodies and 32 streams. Update the old #49 count checks and source manifest for the actual candidate. Neither the old 326,647 raw assertion nor the old 14-call assertion can be reused. Verify the actual chosen lowered digest on fresh draws and separately replay the historical weight-31 exceptional input. No posting recommendation follows from the model.
2. **CERTIFIED · Retain #47 as control. VERIFIED COMPONENT · Keep the 59-T kernel, the exact source integration receipts and the individual wider substitutions as independent regression tests.** Without dynamic scan shortening the 889 estimate loses only about 24.81 T, a reasonable fallback if classical resources or runtime are excessive.
3. **PROJECTED END-TO-END · Hold B.** The 900 candidate buys about 3,111 T relative to A and pays the width penalty everywhere. It needs about 7,416–7,417 more charged gates to challenge 304.332B. Even at 889 the better A model still needs **17,896** T to break 290B and **39,139** to break 270B. Those targets require changes beyond the implemented service stack. No 877-wire decoder, 15-AND reciprocal or eight-AND GF16 product was verified.

## Reproduction and limits

Run these commands sequentially in [scripts_astra](scripts_astra) under the same Windows Python 3.13 environment used for the first-round dependency projection. The C++ check requires g++. The ledger reuses the first-round dependency and call files described in the [reproduction guide](scripts_astra/README.md). The optional alternate paths are resolved by [the shared base](scripts_astra/r2_base.py). No additional downloads are needed for this checkout.

```powershell
python -B r2_ledger.py
python -B r2_rank.py
python -B r2_min.py
python -B r2_phase.py
python -B r2_wide.py
python -B r2_split.py
python -B r2_root.py
python -B r2_scan.py
python -B r2_probe.py 889
python -B r2_probe.py 900
python -B r2_price.py
python -B r2_check.py
```

All test runs used a single CPU core and thread limits, no GPU or multiprocessing. The largest observed Round 2 peak RSS was **159,019,008 bytes** for the 889 source probe. The resource guard also confines child process commit. The tests never open a submission binary, generate a circuit file, call WSL or the official verifier, or upload anything. The baseline qualification belongs to the archive. Keep the two new raw source totals, arithmetic evidence, delivered fixes and projections separate from an eventual certified submission. [Test and hash index](scripts_astra/round2/index.json).
