# DQI Council 5 · Astra · Blind round 1

**Verdict.** At Q = 889, a zero-error draw needs **18,552** uniform T removed to break 290B and **39,796** to break 270B. I found no qualifying architecture. The global compiler audit makes one decision fairly clear. Even a free implementation of every remaining exact product reuse in the tested IR would score **306.127462B**. Implementing a much bigger cache cannot be the main project.

I found a 24-helper scan that skips *all* work at classically inactive points while preserving an optimally shortened subset of the existing 255 trace checks. Its measured component gain is **24.8110 T per shot** over the actual full-mode selector. I also found a 4.5-mean-T repayment change for nine ripple tests. Both are component results. The more interesting clean-sheet result is a direct formula for the requested sign using two polynomial banks and a final Clifford phase. It passed all 36 weights. Even the smallest dense split tested needs **9,504 qubits** for the banks.

## What was measured

I used only the permitted [source](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_wave11_q889_sub303b/source.zip), [evidence](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_wave11_q889_sub303b/evidence.zip), [verifier](D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py), [reference](D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/dqi_reference_circuit.py) and the two permitted Council 3 consensus documents. [Checked fingerprints and resource receipts](scripts_astra/measurements/checked.json) tie the results to source 7ff5af6f…365a, evidence 7787fd64…00aa and release ef75dc95…c501.

**CERTIFIED** means an archived receipt for that particular release and draw. I re-added the integer gate-shot counts and checked the three official results against the first three engine results. The official mean is **307.466243852B** at **326,578.200455729 T/shot**. The official 307,200 shots overlap the engine's 512,000. The five scheduled draws have zero observed errors. The evidence's RESULTS.md also records a surviving weight-31 counterexample from an earlier fixed batch. It rules out claiming zero population error.

**VERIFIED COMPONENT** means the exact source dependency, bit-vector, field or test result specified below. I did not perform a native rebuild or a new official draw. **PROJECTED END-TO-END** uses the official mean as baseline and assumes the same zero-error multiplier. A change of binary changes the sampled inputs. Every mean comparison below this level requires new evidence before certification.

The [reproduction guide](scripts_astra/README.md) lists all scripts. The largest measured process working set was **162,459,648 bytes**. The scripts use one CPU lane, no GPU, no worker pools and no circuit I/O. I did not read a submission binary, emit a circuit, invoke WSL, run the verifier or upload anything.

### Release reconciliation

The Python dependency adapter ran the archived arithmetic, hook stack, fixed normalized options and LIFO qubit allocator. It omits the native inventory loader and serializer. It records every quantum access, scope and allocation event, dropping classical payloads. I rebound all eight before/after macros by quantum opcode sequence and a one-to-one wire map. The original retain and andmerge planners ran on the terminal dependency view. I matched the five cache choices against all 351 extraction proposals. No arbitrary numerical adjustment to a stage was used. All 13 scopes agree with their archived CCX, CCZ, CSWAP, HMR and guarded-T counts.

The released file has 67,835,041 operations. My released projection has **37,850,547 events**, including lifetime markers. The two clocks have different meanings. The checks establish a source-level resource and access match. They do not establish byte identity or verify every classical mask instruction.

| Stage | Raw T | Release T | Guarded static T | Official mean T | Raw T at 889 occupied wires | Unused S for whole stage | Unused entry state |
|---|---:|---:|---:|---:|---:|---|---|
| Extract | 55,560 | 55,558 | 0 | 55,558 | 742 | 816–839 | No state at entry |
| Terminal | 6,389 | 6,347 | 0 | 6,347 | 6 | None | A |
| Synthesis | 27,720 | 27,720 | 0 | 27,720 | 27,720 | None | A |
| Converter | 42,229 | 41,956 | 0 | 41,956 | 18,569 | None | A |
| Chien | 44,031 | 44,031 | 24,166 | 43,993.786423 | 18,550 | None | A |
| Converter return | 47,324 | 47,324 | 2,022 | 47,141.224076 | 20,427 | None | A |
| Synthesis return | 36,102 | 36,102 | 132 | 36,099.943672 | 6,303 | None | A |
| Terminal return | 7,772 | 7,747 | 602 | 7,357.023639 | 64 | None | None |
| Extract return | 60,687 | 60,684 | 2,516 | 60,405.222646 | 5,465 | None | None |
| **Total** | **327,814** | **327,469** | **29,438** | **326,578.200456** | | | |

The reduction is 42 at the border, 7×39 at the jets, 22 retained products, three merges and five extraction caches. The four remaining scopes have zero T. The official stage means in the [ledger](scripts_astra/measurements/stages.csv) are archived attributions. Chien is the residual after non-scan guard replay. The full-program score is calculated from simulator totals.

## 1. Global liveness, dirty storage and the width test

### A physical loan map

Syndromes are exactly q0…q839. The 25-state set at each entry from Terminal through Terminal return is **840–844, 847–848, 852–856, 858–863, 869, 874, 881–882, 884, 886–887**. Extract return replaces 848 by 885. The 13-wire subset **A = 840–844, 847–848, 858–862, 869** has no access from the start of Terminal through the end of Synthesis return. It contains the parked carry half and selection state. It is an excellent dirty loan. It supplies **zero guaranteed clean bits**. All nine stages reach allocation peak 889 and reach 889 even in the tighter first-access-through-unconditional-HMR-or-free interval model.

The complete [released gate-access map](scripts_astra/measurements/release/calls.tsv.gz) has **43,788 nonempty source or replacement invocation records**, plus the 13 scopes. Join id to [source call stack and clocks](scripts_astra/measurements/calls.tsv). The [raw lifetime map](scripts_astra/measurements/masks.tsv.gz) separates idle syndrome, idle state, other live and completely free wires. The [macro bindings](scripts_astra/measurements/rebindings.json) give the coordinates of the eight replacements. All 92 superseded inner source calls are separately identified. Nested T counts overlap. Use [lookup.py](scripts_astra/lookup.py) to inspect an individual call.

For example, converter-return stream call 28328 leaves q0–11, 24–59, 84–95, 108–119, 156–179, 192–839 and **all 25** state wires untouched. It starts at 865, reaches 889 and has no completely free wire lasting the entire call. Calls 42457 and 43431 both use syndrome q720–743, 3.8×10⁵ dependency events apart. They are the first concrete cross-stage reuse opportunity below.

| Raw source family | Calls | Unused syndrome count per call | Entry and peak |
|---|---:|---|---|
| Aligned 166 and joint B 186 | 360 + 26 | 768 | 864 or 865, unchanged |
| Double recurrence | 240 | 744 | 864 or 865, unchanged |
| Consuming 99-T prefix | 185 | 792–816 | 84 enter at 864, 101 at 865. Each adds 24 |
| Narrow six-bit inverse | 185 | 840 | 171 enter at 883, 14 at 882. Each adds six |
| Streamed quotient phase | 32 | 744–804 | 24 enter at 865, eight at 864. Peak 889 |
| Synthesis norm-preserving close | 33 | 792–804 | 865 to 889 |
| Scan point including trace closures | 4,026 | 816–828 | 889 allocated, 10 ladder and 14 parity lanes |

These ranges come from the [per-function census](scripts_astra/measurements/families.csv). An idle wire is available only under an identity-on-the-borrowed-system contract, including its phase when entangled. No current source declaration makes its contents known.

### What the toggle actually buys

For dirty h and Boolean product p, read h into each independent XOR target, toggle h by p, read h again into both, then toggle back. This restores h and costs **two CCX for two uses**. A clean retained bit would cost one. HMR after a single dirty toggle gives the sign m(h+p). Paying mp leaves mh and the old h is lost. Both faults occur in the [truth table](scripts_astra/measurements/borrow.json). A linear readout of a dirty field value can use the same difference trick. A nonlinear readout generally cannot. In particular inv₀(h+x)+inv₀(h) differed from inv₀(x) in 12,273 of 16,384 probes.

| Construction tested | Correct result and cost | What failed |
|---|---|---|
| 12/24-control AND into an arbitrary target | Double ladder restores every borrowed bit at 40/88 T with 10/22 dirty bits. The clean costs are 11/23 | Omitting the correcting sweep failed 5,101/5,142 of 16,384 probes respectively |
| 12/24-bit product | Every 144/576 basis pair and 4,096 dirty probes each passed. Direct XOR into a dirty destination costs 42/99. A restored scratch toggle pair using these kernels costs 84/198 | Reading the contaminated mask once failed 2,031/2,039 probes |
| Inv12 | All 4,096 inputs and four choices of dirty word per input passed a *linear* two-read phase test | No clean-to-dirty substitution for the 57-T fresh inverse was established. The 63/64-T deferred inverses consume their input |
| Stream | The current stream220 name denotes **218** static T, 45+15+19+3(15+25)+15+4. Its split uses 12 norm, six child and six projection bits | All 16,384 difference tests on 1–4 targets passed. A single dirty reciprocal projection failed 8,170. A second traversal and restoration are still owed |
| Dual products (su, sv+au) | 4,096 tests each for 12 and 24 bits, with dirty output and sign restored by the difference identity | Single-read errors were 2,101 and 2,065. The supplied 99/225 numbers are Council 3 witness costs. Their term files were outside this blind input set. I tested the function using three real products, without claiming a fresh verification of those ranks |

For a dirty multi-control ladder on n inputs, the two forward-and-back sweeps take 2(n−2)+1 and 2(n−3)+1 T. Their XOR cancels every initial dirty value. A final CCZ can replace the last target update when the output is a phase. The baseline uses HMR on clean intermediate products, which is why the borrowed version is so expensive.

There is a useful **hybrid zero test**. For 24 controls and r clean helpers, 12 ≤ r ≤ 22, first compute the conjunction of k = 24−r controls, keep its final bit, and erase its ladder. Finish the remaining controls in the freed space and erase that ladder. Measure the retained bit. Only if the fresh result is one, repay the k-control phase in k−2 T. Static is 23+(22−r), mean is **23+(22−r)/2**. The two measurement branches passed 22,528 tests. At r=21 this replaces the unconditional one-gate rematerialization in ripple22.py by a half-charged branch. Nine calls save **4.5 mean T**, zero static T, with no width increase. At r=12 the mean is 28. This removes a zero-ladder obstruction in isolation.

### Why host hopping cannot buy the advertised wide package

For the fixed one-pass multiply, let V be the space of remaining right-input linear forms and W the span of output directions already accumulated. At the first gate where V drops rank, choose a nonzero input direction d annihilated by all later forms. Varying the left operand x gives every output xd. Thus W immediately after this gate must span the full field. The just-used right control does not belong to V and is still present through that CCX. It is independent of the partial outputs, which are bilinear, and of the remaining controls. This costs n output dimensions, n−1 remaining right dimensions and that one surviving control. Any arbitrary borrowed variables add one dimension apiece to both capacity and required information. Mixing them by invertible linear operations cannot improve the deficit.

The same cut applies after quotienting the synthesis update qN+PD by q. Every nonzero degree-one dP is invertible modulo each irreducible quadratic. Vary D modulo q and the output difference spans 24 bits. The old N contribution adds independent dimensions outside the quotient. I checked every one of the 69,632 scalar evaluations of the seventeen moduli, all 33 actual synthesis spans and the observed product cuts. With the archived 99-term product the first retirement is gate 50. Forward and reversed orders both give 24 partial and 23 remaining dimensions, with the last control still present. See [field and cut tests](scripts_astra/borrow.py).

This argument requires separately recoverable remaining controls and accumulated outputs, including arbitrary dirty data. It covers basis changes, permutations, and overlapping disjoint computations with those interfaces. It does not cover nonlinear joint re-encoding, a joint redesign of the D recurrence, or cheaply erasing and reconstructing the parked state. The dual algebra has zero divisors, so the full-field surjectivity claim cannot be applied to all its directions.

**Result.** I found zero legal clean-for-dirty drop-ins for the proposed 4,547-T package. Even the generous assumption of replacing every 64-T and 63-T deferred inverse by 57 at no interface cost gives 64×7+42×6 = 700 T on those 106 sites. The whole proposed package would score 303.185343B at 889, 307.291644B at 895, and 307.978713B at 896. I found no complete 877–884 schedule. I would retire the old +50k figure as a universal lower bound. It prices a specific fallback. The actual obstruction here is the coherent cut at the 33 updates and the independent consuming products.

## 2. Global algebraic IR and liveness ceilings

The compiler uses affine forms over fresh symbols for operations whose nonlinear definitions are deliberately left opaque. Unconditional CCX products with equal operands share a symbol. Guarded writes and nonlinear permutations that the pass does not model are barriers. A compact signature proposes equal control pairs across the entire program, with no reset of the dictionary at stage boundaries. I replayed every proposal with exact independent bit-vector coordinates over coalesced intervals. All **1,452 raw** and **1,422 released** pairs were proved equal in that model. Fingerprints alone authorize no rewrites.

| Stage of second use | Raw | Released | Explanation |
|---|---:|---:|---|
| Extract | 126 | 124 | Only q872 crosses the raw candidate intervals |
| Converter return | 339 | 339 | Every raw interval reaches zero idle capacity |
| Synthesis return | 495 | 495 | 33 × 15 GF(64) norm products. The retained inverse and four scales intervene |
| Terminal return | 106 | 81 | 22 retentions and three merges already spent |
| Extract return, local | 225 | 222 | Only q867 crosses the raw candidates |
| Terminal return into Extract return | 161 | 161 | Seven 23-product head zero tests |
| **Total** | **1,452** | **1,422** | **915 + 346 + 161 left** |

The 161 are new *cross-stage candidates* from head_ripple to prev_flag on heads 30, 28, 26, 24, 22, 20 and 18. The ripple moves data before the reverse terminal passes consume those heads. The later flag construction still needs the predicate. None of the 161 intervals has a clean slot throughout. Even a perfect schedule reusing only one final flag per test would recover at most 161 T there. The exact [pair ledger](scripts_astra/measurements/release/certified.csv) and [reverse sweep](scripts_astra/measurements/release/flow.json) separate equality from deployability.

1. **Moving caches.** I allowed a retained product to move instantly between any available wires at any cut. Process starts in order, and whenever live intervals exceed the real capacity discard the one ending last. Exchanging that interval for any earlier-ending one cannot worsen future feasibility. This is optimal for the unit-value interval relaxation. The [full sweep](scripts_astra/measurements/flow.json) gives **27**, **86**, **136**, **235**, **333**, **627**, **908** total retentions at 0, 1, 2, 4, 6, 12, 24 extra clean wires. The 27 already exist. One additional qubit for at most 59 more retentions loses at least an order of magnitude to the width penalty.
2. **AND merges.** I propagated the toggle of either target through intervening CNOTs and SWAPs in both directions. The propagation stops on a conflicting nonlinear control, sign observation, reset or classical scope change. All 24 raw movable pairs are in the terminal return. Of these, 21 also receive a cache in the existing plan. Three remain to merge. After lowering, **zero** further affine moves pass. These savings cannot be added twice.
3. **Phase repayment.** A reverse linear sweep injects an independent dependency at nonlinear controls, noncommuting phase uses, conditional barriers and required outputs. Unconditional HMR clears a value dependency. A retained linear observation would be payable by a masked Clifford on the original pair. For every one of **320,629** released CCX targets the projected future dependency was nonzero. A linear image of zero must be zero, so this rejects direct phase-only deletion throughout this barrier model. This does not price general nonlinear sign synthesis or semantic cancellation between different phase predicates.
4. **Peak.** In the first-touch/reset lifetime model every raw T of Synthesis falls at 889. Its local 33 updates are serial because each new pair is the next pair of inputs. Moving a disjoint cleanup across a call cannot remove the single-call cut in §1. The measured fixed-order peak is 889. The minimum over arbitrary algorithm replacements is unknown.

### Shared controls do not imply shared products

On the released dependency stream the [block inventory](scripts_astra/measurements/release/blocks.tsv) contains 2,916×42, four shortened 41s, 529×99, one shortened 98, 39×84, 360×166 and 26×186. I replayed every adjacent pair with no intervening T, even across a stage boundary. For each pair, express the control forms in one exact binary basis, discard affine offsets and form the strict lower triangle of uvᵀ+vuᵀ for each product. This is its degree-two part. For two dictionaries P and Q, the dimension they can share without changing factors is rank(P)+rank(Q)−rank(P∪Q). If the input spans meet in dimension at most one, the intersection of their exterior squares is zero directly. Otherwise I eliminated the full projected columns. Products within a window can be fresh input atoms for later gates. The claim is about this particular factorization and abstraction.

| Released pair | Consecutive | Equal whole operand span | Common linear forms summed | Cross-product dependencies |
|---|---:|---:|---:|---:|
| 42 with 42 | 2,537 | 419 | 17,302 | 0 |
| 99 with 99 | 326 | 155 | 14,418 | 0 |
| 166 with 166 | 340 | 0 | 0 | 0 |
| All other | 416 | 59 | 0 | 0 |
| **Total** | **3,619** | **633** | **31,720** | **0** |

747 pairs have at least twelve shared input dimensions. 566 share literal projections. Equal spans include invertible field basis changes such as Frobenius. Splitting the physical 166s as 62+62+42 and 186s as 62+62+62 exposes 798 paired bodies. None of the 1,168 tested sub-block edges involving a 62 shares even one input subspace dimension. [Raw results](scripts_astra/measurements/adjacent.json) and [released results](scripts_astra/measurements/release/adjacent.json) differ, as expected. Sharing control preparation can reduce Clifford work. It saves zero T in this test. Multi-call refactorizations outside the given product dictionary remain open.

## 3. Chien and Forney

### Existing bill, including classical work

The 4,095-position naive charge is 45,045. The archived mask gauge omits 69 points for 759 T. There are 4,026 tested positions, including a virtual pivot. The 32-point affine FFT, scaling and parity selection are already linear or classically controlled. The actual installer in gap_kernels.py invokes mode_scan.py by default. It sorts the 4,026 words and compares runs over **all 4,096 possible labels**, retaining the smallest on ties. The older capped64 metadata is stale for this release. The added sort bank occupies 48,312 classical bits, with 38 work and 12 label bits.

Trace checks use Tr(d³) expressed as five disjoint pair products after a linear chart, plus a linear form and a constant. For deg D ≤ 35 the cube has degree at most 105. The 255 selected public binary relations annihilate every power 0 through 105, hence also the chart constant. At a closure one pair product is reconstructed by XOR instead of CCX. Exactly 4,024 cells participate. They cost 5×4,024−255 = **19,865 unconditional T**, then six T each if selected. Two others cost 11 only if selected. This yields **44,031 static**, **40,005 CCX + 4,026 CCZ**, **40,260 HMR**, **43,993.786423 official mean**. Width is 865+14+10.

Factoring a generic cell into another AND tree yields the same count. With 12 independent locator bits and a nonzero independent payload parity, its sign polynomial has degree 13. In the XOR/AND model a degree-d Boolean function requires at least d−1 multiplications. One way to see this is to substitute gates backwards into an output monomial, square-free reducing after each substitution. Each AND can increase degree by at most one. A final free quadratic phase can absorb one multiplication, or a charged cubic phase can absorb two for one T. Thus the independent-cell floor is 11 for this model. Public basis changes and coset ordering alter the cost of moving the values. They cannot change that per-cell degree. A global algebraic relation bypasses the independence assumption.

### New component — shorten the checks on inactive columns

Let H be the 255-row binary relation matrix. For the positions Z whose **transported** mask vanishes, take the row subspace C′ of C = row(H) that vanishes on Z. Its dimension is 255−rank(H restricted to Z). At each zero column delete the row with the latest start that has a one there, XORing it into all other rows with a one there. Process remaining rows from latest to earliest start and clear duplicate right endpoints by row addition. All starts and ends are now distinct, and the number of live rows cannot grow.

For a proof at position t, quotient C by its subspaces supported strictly before and strictly after t. Its dimension counts the rows spanning t in a basis with distinct starts and ends. The analogous quotient for C′ injects into it. If a shortened word separates into a left and a right word, each piece separately vanishes on Z, because the two supports are disjoint. Therefore the original 14 lanes suffice at every cut. This also proves the maximum number of retained independent checks **within the selected row code**. It does not maximize over all 3,395 available relations.

Classically choose the closing lane or none, swap its parity into ladder slot 4, reconstruct the missing pair there, fan out to the other live lanes, and use the original selected parity phase. Skip the whole cell on Z. Erase all ten ladder values including the reconstructed term by the same measured-AND rule. The [source cell and routed cell test](scripts_astra/cell.py) verifies the coefficient of each HMR sign by checking the measured target equals the AND of its live controls. All 65,536 original and 81,920 routed bit-sliced cases passed value, mask, phase, charge and ancilla checks. The routed implementation uses exactly 24 quantum helpers and at most **44,286 static T** if all 4,026 fifth-product slots are present behind guards.

The exact charged law is

~~~text
T(Z) = 11(4026 − |Z|) − 255 + rank(H restricted to Z).
~~~

The [scan experiment](scripts_astra/measurements/chien.json) uses the archived modulus U. The [cell check](scripts_astra/measurements/cell.json) also verifies all 4,026 public x·U·P² divisors against the archived M polynomial. It constructs real distinct-error locators, zero-pads to degree 35, interpolates the required scan numerator at their nonzero roots, computes all 70 syndromes and performs the dual-basis mask compensation. These are valid scan fixtures. The interpolator is a test oracle for K, with no claim to implementing the converter.

| Test | Result |
|---|---|
| All chart inputs, with negative control | 4,096 passed. Omitting the linear correction broke 2,048 |
| 16 nontrivial mask fixtures at weights 0–35 plus all-zero masks | All 205,326 position visits across three variants passed. The weight-35 uniform fixture fell from 43,989 to 43,961. All-zero masks fell from 19,865 to 0 |
| 4,096 paired random normalized masks | Baseline 43,993.713379. Shortened 43,968.902344. Mean gain 24.811035, paired standard deviation 2.834712, standard error 0.0443 |
| Narrowing only the scan | 14/9/2 parity lanes give 255/180/61 closures at Q 889/884/877. Static T becomes 44,031/44,106/44,225 |

A full-mode normalized mask sample consists of one fixed zero pivot and 4,025 independent uniform words *before* mode selection. Uniform conditioning on the 70 original interpolation values leaves every other mask uniform and independent. This justifies the paired simulation and avoids incorrectly treating the final selected masks as independent.

The linear shortening controller could store 255² coefficient bits plus two 4,026×14 lane tables, or **177,753 bits** before temporary indexing and scratch. It can evaluate a coordinate from the archived sparse checks when needed. This is a storage design. I did not compile or time the full classical elimination network. Its classical operation count could make this small T gain unattractive.

**Classical agreement ceiling.** For any syndrome-only linear gauge from 70 field words, there are at most 4096⁷⁰ choices. Under uniform independent masks, the chance that *any* choice erases at least j positions is bounded by binom(4095,j)·4096^(70−j). At j=163 it is below 2⁻¹³².⁴⁵. Thus even an unbounded classical search in this gauge almost surely cannot buy 1,800 T of total omissions at 11 each, including the omissions already taken. Also, even with unlimited parity lanes, the observed 3,395 independent binary cube checks on this fixed scan order could save at most another 3,140 T over the 255. Their savings can overlap.

## 4. Official contract and architecture stress test

### Line audit of the supplied verifier

[contract.py](scripts_astra/contract.py) independently reproduces the numerical rules and checks contiguous coverage of all 501 lines. [contract.json](scripts_astra/measurements/contract.json) contains the calculations.

| Lines | Operative rule and consequence |
|---|---|
| 1–51 | Contract, examples, imports. Preserve S and all-zero auxiliary outputs and apply the requested sign. The implementation uses separate RNG streams despite the summary's abbreviated description. |
| 52–106 | Competition defaults m=4095, n=70, b=12, r=2016, N=102,400, batch 256, log₂δ=−128. Four default workers concern execution only. |
| 107–129 | The nonzero powers must form the complete cycle. The default accepted count is (4096−64)/2. No alternative basis or support distribution changes the external ABI. |
| 130–173 | One-sided binomial upper bound, 64 bisection steps when errors are nonzero. Acceptance is strict at 1/16. One failed shot changes the score materially. |
| 174–204 | Principal normalized tridiagonal eigenvector, probabilities w². The scalar sampler is separate from the batch path. Bit packing is little-endian across shots. |
| 205–235 | The exact S0…S69 quantum and E0…E4094 classical names, types, widths and within-type disjointness are enforced. No extra named registers. Every other physical qubit is checked as an ancilla. |
| 236–265 | Independent masks on 0…4095. Each chosen position is unique and the value is nonzero. Sᵢ uses powers (i+1)j. Expected sign is the parity of the bit dots, including the zero-weight case. |
| 266–292 | Parameter ranges, whole batches, optional supplied-shot dimensions. Caller-supplied shots are a local test interface. |
| 293–309 | Canonical circuit digest and optional salt determine the base seed. A modified candidate needs fresh evaluation. |
| 310–333 | Worker selection and aggregation plumbing. No circuit-level choice of work partition. |
| 334–358 | Reject Z_POW, validate registers, derive weights and field tables, fix the seed. |
| 359–393 | Each batch writes S and E, executes once, reads sign, S, junk and operation statistics. Value or junk failure takes precedence over a phase failure. E and extra classical bits have no final equality check. |
| 394–405 | A SeedSequence with pool size eight gives separate sampling and simulator seeds per batch. Counted operations are summed across batches. |
| 406–416 | Repetition multiplier applies to mean executed Toffoli-like gates. Classical guards can lower that mean when the inactive branch genuinely does no charged work. |
| 417–446 | Score uses Q², including the maximum addressed qubit extent. Static T, reaction depth, operation count and bits are reported separately. |
| 447–501 | CLI parsing, file input and PASS/FAIL handling. Alternative CLI parameters produce a different evaluation. |

**Classical budget.** The interface consumes 49,140 E bits and the released program has 97,542 total. The requested 699,050-bit engineering budget leaves 601,508 over that release. I could not verify it as an official limit from the allowed files. The verifier has no such test. The bundled Kickmix source uses MAX_NUM_BITS = 500000000 in id/id_tagging.h line 64 and checks that format bound in circuit/circuit.cc line 1136. That constant does not establish a practical competition allowance. The analysis stays within the requested design budget.

HMR supplies fresh random sign masks, with an input-dependent sign that must be repaid. It does not disclose k, a pivot, a root or a locator bit to the classical controller. In particular a zero quantum control does not suppress the cost of a CSWAP or CCX. The observation that E is not re-read allows destructive classical preprocessing when the input sign and later dependencies are preserved. It cannot turn a quantum predicate into a free classical branch.

The [36 weights](scripts_astra/measurements/weights.csv) give mean k = 31.04673733. Pr(k≤17) = 7.713×10⁻⁷, Pr(k≤20) = 5.452×10⁻⁵, Pr(k≤24) = 0.005075, Pr(k≤27) = 0.064070. The largest mass is k=32 at 0.183943. The probability of k=35 is 0.027666. Rare tails do not justify an all-green claim for a circuit with known exceptional inputs.

For f failures, solve Pr[Binomial(102400,p)≤f] = 2⁻¹²⁸. At f=0, p = 1−2^(−128/102400). Then R = ln 2 / (−ln(1/2+2√p)). The independent tail sum descends from the maximum summand on the interval p≥f/N. The largest passing count under these defaults is 5,413. The requested all-green criterion is much stronger.

| Failures | Effective p | R | Score at unchanged T and Q, billions | Mean T needed to offset the penalty |
|---:|---:|---:|---:|---:|
| 0 | 0.000866059 | 1.191260 | 307.466244 | 0 |
| 1 | 0.000910420 | 1.196731 | 308.878327 | 1,493.0004 |
| 2 | 0.000948816 | 1.201388 | 310.080193 | 2,753.03 |
| 5 | 0.001047950 | 1.213106 | 313.104409 | 5,880.79 |
| 10 | 0.001188030 | 1.229011 | 317.209597 | 10,031.12 |
| 100 | 0.002864760 | 1.388657 | 358.414662 | 46,422.89 |

### A direct sign with neither converter nor Chien

Here is a different target for the compiler. Let Xⱼ=αʲ. Write the syndrome series in a variable z as

~~~text
S(z) = Σ eⱼ Xⱼ / (1 + Xⱼ z) = N(z) / D(z)
D(z) = ∏ (1 + Xⱼ z) over occupied positions
deg N ≤ 34, deg D ≤ 35, D(0) = 1.
~~~

This N,D uses a normalized generating-function convention. A bridge from #47's projective chart would need to be priced. Convert the classical bit masks to trace duals μⱼ and let Rᵢ = Σⱼ μⱼ Xⱼ^(−i−1) for i=0…4094. The finite geometric sum over all 4,095 powers is one on equal points and zero otherwise. The desired exponent is Tr(Σᵢ Rᵢ [zⁱ] S).

In characteristic two D(z)^4096 = D(z^4096), so 1/D ≡ D^4095 mod z^4095. For b=2ʳ and h=4096/b define

~~~text
A = D^(h−1) mod z^h
B = N D^(b−1)
S ≡ B A^b mod z^4095
sign exponent = Tr(Σ_{i+bj<4095} R_{i+bj} Bᵢ Aⱼ^b).
~~~

The last operation costs **zero T once both banks exist**. Frobenius is binary linear, and a bilinear sign with classical coefficients is a network of classically controlled CZs. This identity includes all weights, repeated zero padding in the array representation and the empty word. [direct.py](scripts_astra/direct.py) computes actual syndromes, recovers D by Berlekamp–Massey, checks the product of true locator factors, derives N, and computes the classical 4,095-point transform. The b=8 and b=16 contractions matched the direct sign on one distinct test at every weight 0–35. Both contractions even agreed as field elements. Sixteen of the 36 signs were negative.

| b | A words | B words | Simultaneous bank Q | Dense forward field products | Forward T at 42 |
|---:|---:|---:|---:|---:|---:|
| 4 | 1,024 | 140 | 13,968 | 7,366 | 309,372 |
| 8 | 512 | 280 | 9,504 | 3,888 | 163,296 |
| 16 | 256 | 560 | 9,792 | 2,598 | 109,116 |
| 32 | 128 | 1,120 | 14,976 | 3,408 | 143,136 |
| 64 | 64 | 2,240 | 27,648 | 6,410 | 269,220 |

The counted schedule builds D^(2ᵗ−1) as D times the square of the previous power. It reuses the common prefix, truncates the high input and uses full interpolation for each listed multiplication. For b=16 this costs 106+246+526+4×290+560 field products. These are counts for this dense implementation, excluding normalized key generation, uncomputation, any storage required outside the banks and phase debt. A streamed implementation cannot assume the same T. The result gives a precise research problem of compressing the classical bilinear form *before* producing its two operands. No such width-competitive factorization was established.

### Stress tests for other architectures

- **Public synchronized EEA.** Reference lines 95–137 allocate two 73-word arrays, five eight-bit counters, one flag, two counter bits and an eight-bit halt counter, already **1,803 qubits**. Lines 166–215, 468–481 and 613–617 give 222 steps in each direction and 892 controlled bit swaps plus one AND per step. The swap routine alone costs **396,492 T**, hence at least 1,535.439B on the zero-error curve. This rules out that reference schedule.
- **Dense F12 BM.** A fixed full loop with 1,820 discrepancy slots and 70×35 update products in each direction costs **358,680 T** at 42 before ratios, controlled shifts, cleanup and scan. The arithmetic reference tests recover D, without implementing a reversible update. Dividing the products or fusing discrepancy and update would change this model.
- **Dense Hankel.** Straight Schur updates alone use Σ₁³⁴ i² = 13,685 field products or **574,770 T** even before a reverse sweep. This excludes the naive dense schedule. Structured Hankel solvers remain open.
- **Half-GCD.** A single dense 2×2 polynomial matrix product of degree at most 34 can use 69 scalar evaluation points and seven field products per point, **20,286 T**. This number is a construction cost for that size. The number of such products in a practical blocked algorithm depends on degree splits, normalization, singular paths and cleanup. I obtained no complete half-GCD score.
- **Deleting the converter but scanning a separate ratio at each point.** Even a hypothetical one 62-T service per active point costs roughly 249,000 T before its root tests. The existing two-way converter plus scan costs 133,091.010498. The former is a stress price for a particular implementation. There is no 62-T lower bound for all possible ways to evaluate a ratio.

## 5. Architecture ranking and score roadmap

The strict caps use B·10⁹/(R₀Q²), where B is the desired score in billions. Integer reductions assume a uniform change from the measured official mean.

| Q | Billions if T unchanged | Budget to tie #47 at new Q | Uniform saving to break 290B | Uniform saving to break 270B |
|---:|---:|---:|---:|---:|
| 889 | 307.466244 | 0 | 18,552 | 39,796 |
| 884 | 304.017407 | +3,704.77 | 15,058 | 36,542 |
| 883 | 303.3300 | +4,453.29 | 14,353 | 35,885 |
| 880 | 301.2723 | +6,714.17 | 12,220 | 33,900 |
| 877 | 299.221715 | +8,998.29 | 10,065 | 31,894 |
| 865 | 291.0892 | +18,373.67 | 1,223 | 23,662 |
| 840 | 274.506412 | +39,212.06 | Already below | 5,362 |

The often-cited 3,663.22 and 8,757.01 are savings expressed in **old-width** T units. The table correctly reprices the additional T at the destination width. Even the impossible removal of every ancilla with unchanged charge cannot reach 270B. At 889 one charged T costs 941,478.16 score units. The 304.332B reference supplied in the brief requires 3,330 fewer uniform T.

**Ranked by value for the next implementation effort**

1. **PROJECTED END-TO-END · Redesign the D,N to D,K transformation jointly with synthesis.** The measured combined converter is 89,097.224076 T. Holding everything else fixed gives strict two-way replacement budgets of **85,768.157105** to beat 304.332B, **70,545.286749** for 290B and **49,302.096188** for 270B. A genuine 70,000-T solution would score 289.486624B. A 49,000-T one would score 269.715583B. These are targets. No schedule meeting them is verified. Require proof of the inverse map, scale, phase masks, singular behavior and simultaneous peak before crediting an arithmetic reduction.
2. **VERIFIED COMPONENT · Use the direct Frobenius contraction as a mathematical test oracle.** It removes both named stages algebraically and has an explicit, independently tested sign target. Reject the dense bank implementation. At unchanged 889 and unchanged other stages, the combined replacement including all conversion, sign and cleanup has to cost less than **114,539.073171 T** for 290B or **93,295.882611 T** for 270B. The cheapest dense forward alone already costs 109,116 T.
3. **VERIFIED COMPONENT plus PROJECTED END-TO-END · Small integration candidate.** Shortened checks with the existing selector and guarded ripple repayment project to **307.438648B** at 889. Combining the 29.311-T component estimate with the earlier supplied 542–601 range would project to **306.873–306.928B** if the changes coexist. I did not validate that old range or build a combined program. Start with the small ripple edit. The classical shortening controller should justify its wall-time cost.
4. **CERTIFIED · Keep #47 as the control.** The only evidence-backed complete candidate measured here remains 307.466244B. Carry the archived weight-31 exception into any fresh qualification. No new all-green claim is justified.
5. **Reject for the target · Local caches, borrowed clean substitutes and unpriced deletions.** Freeing all 915 blocked local products gives 306.604791B. All 1,422 gives 306.127462B. Granting the full 4,547-T width package for free at 889 gives 303.185343B. Even deleting all 32×218 and 33×338 services at their gross *static* price gives **290.397245B**, still above 290B. These counterfactuals overlap. They cannot be combined into a credible score.

**No tested architecture reached the two targets.** The next decision should be driven by a reversible, width-priced replacement of a whole stage pair. The exact call masks, direct sign oracle and explicit two-way budgets make that decision falsifiable.
