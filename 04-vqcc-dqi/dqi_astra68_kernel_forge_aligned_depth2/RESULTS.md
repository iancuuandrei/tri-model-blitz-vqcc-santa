# DQI 68 · Kernel search at Q = 889

**Keep #55-Clean. Verified decoder saving is 0 T per shot.** There is no new score or full binary. The 800-T emission threshold was not reached. The optional [source patch](kernel_patch.diff) adds [kernel68.py](kernel68.py) and its source-manifest entry. It leaves the active decoder unchanged. It passed git apply --check, applied to a fresh extraction and passed the original inputs.py check on all 539 source digests.

The main research result is **exact Boolean multiplicative complexity nine for GF(16) multiplication, allowing arbitrary AND depth and unlimited scratch**. The second result excludes the requested eight-gate reduction in 645,120 specified local replacements of aligned166. The unrestricted 158-gate problem remains open. See [derivations and enumeration details](PROOFS.md) and [machine-readable results](RESULTS.json).

## Evidence boundary

The read-only #55-Clean archive reports Q = 889, B = 97,541, raw T = 326,536, lowered T = 326,192, official mean 325,943.067581 T and score 306.868280121B. Its three Google draws had zero errors in 307,200 shots. One of its five overlapping native draws had a value error and the historical weight-31 failure remains. Those measurements belong to the baseline. This run made no new claim of decoder correctness.

| Pinned artifact | SHA-256 |
|---|---|
| Baseline source.zip | 78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387 |
| Baseline binary, archived digest only | d504269242bcf1adac0a273559fffeb4d910abec948908c985bc45b881f30935 |
| Official Kickmix used for component tests | c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e |
| kernel_patch.diff | 24986f692bc038476c1b8985d164b284136877230f652440b3b1beecffd876d9 |
| kernel68.py | 7d75cea8389d62dc673c943db1ae050550399bf74a25ac6e57918afe5210f88d |

## A · Aligned joint product

The generator actually calls aligned_native.altered on 180 forward and 180 reverse half steps at nodes 7 through 16. The 48 dirty destination bits receive two 62-term contributions and a 42-term contribution. The pair table comes from minorcircuit_22187.json set by confluent_ext.py. The independent field checker tested the 180 forward tables, compared each with its return partner, and found zero discrepancies against the field formula on 103,680 basis cases and 18,432,000 seeded dirty-target cases combined. This validates the reference map for the search.

| Calls | A | B | Live Q | Clean helpers |
|---|---:|---:|---:|---:|
| Forward | 85 | 95 | 864 | 25 |
| Reverse | 70 | 77 | 865 | 24 |
| Reverse | 15 | 18 | 864 | 25 |

All 360 calls can hold 24 internal products at once if leaves are written directly to disjoint dirty targets. The optional HMR emitter preserves the parent values until reverse-order repayment and reuses a single classical bit. Even adding one bit to the released B gives highest index 97,541, below 699,050. An arbitrary borrowed output cannot be measured as a clean product. No extra storage was credited for such a loan.

The exact local search selected one of eight GF(8) mask groups in each diagonal. All 23,040 pairs fail to save one AND when implemented as their isolated joint submap. Adding one or two of the seven GF(8) cross groups gives 360 × 8 × 8 × (7 + 21) = 645,120 choices. All fail to save eight ANDs at any depth. Output dimension and the quadratic signal lemma cover 645,104. A two-control restriction followed by a second linear quotient covers the 16 remaining occurrences across four templates. [Index sets and preliminary ranks](blocks.json) · [four exceptional templates](rare.json) · [field replay](aligned_check.json).

These results leave larger rewrites, the twelve residual terms on either diagonal, access to other nonlinear values and a different factorization open. The SAT search also tried larger isolated windows with three cross groups. Its budget expired, so no saving or lower bound is inferred there.

## B · Arbitrary-depth products

* **GF(16)**. Six-variable sections have exactly 19, 560 and 4,720 candidate terminal spaces at six gates. There are no five-gate solutions. Extending to seven inputs used 11 first-plane orbits, 5,869,857 possible exiting planes and 2,894 terminal spaces. None generated the target. A second closure method agreed on all candidates after 2,635,176,756 direct pairs. All 255 first-control hyperplanes were checked, and the nine-AND upper bound passed all 256 pairs. This is a finite exhaustive program proof of impossibility at eight ANDs in the stated model. There is no SAT proof log for this conclusion. [Extension transcript](lift7.log) · [reduction](sections8.json).
* **GF(64)**. Fourteen gates are impossible if at most two distinct AND outputs feed further AND controls. This counts internal gates over the entire circuit. The proof uses 155 normalized second planes, 100,905 leaf checks and a binary code residual argument. The 15-gate construction passed all 4,096 pairs. No unrestricted lower bound of 15 is claimed. [Checks](two.json).
* **Larger circuits**. C++20 generates full Boolean AND/XOR constraints on incrementally selected input patterns. PySAT/CaDiCaL 1.9.5 solves them and the native evaluator looks for counterexamples. Full-size targets were GF(64) at 14, GF(4096) at 41 and the paired product at 60. Additional windows covered two paired groups, two ordinary GF(8) evaluations, two GF(16) extension evaluations and three larger aligned windows at both one and eight gate reductions. The local windows freeze everything outside, with no free access to its intermediate values. The control tasks passed. Of 20 research runs, 19 reached the conflict budget and one the clause budget. No candidate passed. These runs give **no UNSAT conclusion**. [Every run, seed, pattern count and limit](dag_search.json).

## C · Multi-call fusion

The [source replay](ledger.json) used the Council allocation model and the actual arithmetic generator up to circuit finalization, with diagnostic imports. Its nine nonzero stage counts exactly match the archived raw ledger. It recorded 4,499 field-tensor calls totaling 251,616 T and accounted for the other 74,920 T by call path, opcode, guard and free width. The source meter counted 97,514 classical bits. The released ledger after lowering reports 97,541. Neither a lowered circuit nor any prior binary was loaded in Python.

| Stage | Raw T | GF(8) leaf groups | GF(16) leaf groups |
|---|---:|---:|---:|
| S1 extract | 55,498 | 2,387 | 1,540 |
| Terminal | 6,389 | 1,008 | 0 |
| S2 synthesis | 27,720 | 4,620 | 0 |
| S3 converter | 42,194 | 3,766 | 1,120 |
| Chien | 44,031 | 0 | 0 |
| Converter return | 47,038 | 3,570 | 1,189 |
| Synthesis return | 36,102 | 4,851 | 363 |
| Terminal return | 7,453 | 1,029 | 2 |
| Extract return | 60,111 | 2,387 | 1,507 |

The ordinary GF(4096) count through the field-tensor route is 2,929 standalone calls plus 360 cross terms and 78 endpoint products. Seven additional 42-term calls are dual-number tensors. The released jet pass replaces the four terminal products with three and removes the separate top-trace work in seven converter jets. The quoted 3,373 multiplier should not be used as a guaranteed mean improvement for a new kernel. In particular 1,143 ordinary standalone products enter at zero free qubits, including all 660 forward synthesis calls. The same issue affects 362 of 621 standard six-bit multipliers and 254 of 509 extension calls.

[All product calls](sites.csv) · [additional charged paths](other.csv) · [allocation histogram](allocations.csv) · [shared operands and gaps](opportunities.csv) · [all candidate rectangles](rectangles.csv) · [graph counts](audit.json).

The screen propagates deterministic 128-bit labels through CNOTs and swaps. It assigns new independent labels to nonlinear writes, unknown conditional changes and reused wires. It compares reduced linear spans of the observed control forms, dropping basis orientation and treating multiplication as commutative. All matched spans are candidates pending physical lifetime and output checks. This is a structural audit of the existing schedule. It can miss recomputed equal values, equivalences requiring other bases or changed interpolation points and redesigned interleavings. A fingerprint collision could create a spurious match. No deployment decision relies on fingerprints alone.

* **GF(8)**. There are 23,618 groups of six control pairs and 1,079 candidate rectangles. Of these, 1,071 span the Chien boundary between the forward and reverse finish maps. The scan consumes the intervening transformed words. The seven adjacent terminal matches at calls 613–616 have a stronger existing 126-T Karatsuba lowering in jet_macros.border. A 7 × 23 = 161-T outer product would regress by 35. The last match involves 3746, 3747, 3814, 3815. The second right operand is recovered only after PB.reverse consumes the first and the quotient service inverts its result.
* **GF(16)**. There are 5,721 groups of nine control pairs and 55 rectangles across five sets of four extension calls. The sets are (1597,1599,1623,1626), (2496,2499,2507,2508), (2497,2500,2526,2528), (2497,2500,2533,2534), (2526,2528,2533,2534). Each set uses only 24 distinct target wires in total and zero additional free wires at every call. The direct cross routine fills a temporary, consumes it, measures and repays it, then reuses that space. A simultaneous four-result extension version would require 96 independent target bits. A different streaming or consuming schedule could change the constraint.
* **Whole words**. Of 188 candidate rectangles, 153 cross the scan, five are the extension cases above and two are the other terminal cases. The remaining 28 come from PA/PB traversals of the same heads. The second chain uses the reciprocal of the result of the first. Its head transforms also change the individual evaluation subspaces. No supported simultaneous pair was found in the extraction or synthesis stages. Chien has no field-product calls.
* **Custom mixed paths**. The 16 centre products already use 154 T at GF(4096), below 161 via GF(8) or 165 via GF(16) or GF(64). The 2 × 17 border uses 1,173 T per call, sharing unary corrections. A rectangular tiling by the supplied small-field products cannot compete. The three-row transforms use shared unary and point-specific mixed corrections, with distinct evaluations down each column. The stream and reciprocal paths involve intermediate values, measurements or contraction against classical masks. These custom charges are separated in other.csv. No blanket replacement of such costs by whole multiplication counts is assumed.

## Implemented and tested components

The module exposes outer(builder, xs, ys, targets) with disjoint dirty word outputs in row-major order. It also exposes xor_dag(builder, source, targets, gates, outputs) for arbitrary feed-forward XOR/AND circuits. The latter uses one clean helper for each distinct internal result, direct leaf fanout and reverse-order HMR with a classically conditioned CZ. Arrays of physical wire IDs must be disjoint for these interfaces.

| Component | CCX | CX | Extra Q | Exhaustive source assignments |
|---|---:|---:|---:|---:|
| 2 × 2 GF(8), imported #51 | 23 | 226 | 0 | 4,096 |
| 2 × 2 GF(16), imported #51 | 33 | 634 | 0 | 65,536 |
| 3 × 2 GF(16), #55 polarized lift | 50 | 768 | 0 | 1,048,576 |
| 2 × 2 GF(64), five GF(4) outer products | 55 | 1,310 | 0 | 16,777,216 |

The 50-T construction uses six cross terms of cost five, plus four unary terms per operand across five operands. The 55-T construction evaluates a quadratic over GF(4) at five projective points and applies the #55 rank-11 outer product at each. These are implementations of existing algebraic ideas. No optimality is claimed.

The four emitted networks passed 17,895,424 assignments in a separate bit-sliced checker and again on the official Kickmix extension with Q filled to 889. All value, phase and source-restoration checks passed. Arbitrary dirty outputs are covered by the linear action on a basis of initial target differences. None of these circuits measures a wire or uses scratch. These are component tests with idle padding and the real-site checks above determine actual deployment eligibility.

The nonlinear control recovered from the third six-variable catalog has three quadratic internal ANDs and three cubic leaves. It multiplies a GF(4) element by a GF(16) element in six ANDs, matching the ordinary cost. Its HMR test covers all 64 inputs × 16 dirty outputs × 8 measurement strings. All 8,192 combinations passed. Omitting CZ corrections gives 2,304 negative-control phase errors. Native Kickmix also passed all 1,024 value/target assignments on 16 seeds with three helpers and one classical bit. [Native receipts](native_checks.json) · [direct emitted gates](patch_checks.json) · [all measurement strings](hmr_checks.json) · [nonlinear witness](witness.json).

## Reproduction

Run replay68.ps1 from this workspace with PowerShell 7, the existing Windows Python 3.13 environment including NumPy and PySAT, g++ 13 with C++20 and BMI2, Git, and the existing WSL Ubuntu venv for Kickmix. Its -ProofOnly option repeats the GF(16) catalogs, lifting, hyperplane checks, two-internal-gate test and witness extraction. Assertions must stay enabled. The full script expects the pinned #55 archive alongside this folder and the official data tree at the existing project location. It generates component receipts and source metadata only. The stages were run and checked individually.

The search and validation were CPU-only with CUDA_VISIBLE_DEVICES empty, one logical processor per job and at most two concurrent jobs. Peak recorded search RSS was 278,183,936 bytes. The native simulator ran under a 390,000,000-byte address-space limit. No KMB or KMX files were created, no full verifier was run, and nothing was uploaded. The score threshold applies to integrated mean savings, so none of the isolated costs is booked.

The #55 notices and vendor attributions are retained. The two small outer tensors come from #51 verify_all_breakthroughs.py. The GF(4) and polarized GF(16) ingredients come from #55. The allocation model in wires.py and diagnostic setup adapt Council 5 Astra's wiremodel.py and project.py. The full decoder and upstream sources are available in their original read-only locations. The research archive omits their copies and compiler outputs.

