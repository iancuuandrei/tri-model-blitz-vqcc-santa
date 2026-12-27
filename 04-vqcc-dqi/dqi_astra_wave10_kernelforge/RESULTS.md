# DQI Wave 10 kernel results

The smallest new arithmetic schedule used **327,673 static Toffolis at Q = 889**. Its five-draw native mean was **308.223391627 billion**, with 2 value or scratch errors and 0 phase errors in 512,000 shots. This misses the zero-error qualification rule. **There is no new Google-certified result.**

The numerical milestones remain open. Holding the final native gate mean fixed and applying the zero-error 102,400-shot repetition factor gives 307.658205926 billion. At that factor, a uniform integer saving per shot of 3,533, 13,446 or 29,378 more gates would cross 304.332, 295 or 280 billion, respectively. These are arithmetic projections.

The unqualified circuit is [folded/dqi.kmb](folded/dqi.kmb). The [candidate source](research/candidate-source.zip) was rebuilt in isolation. The [evidence archive](research/evidence.zip) contains the tests and measurements. No root release circuit or source archive was promoted. SHA256SUMS.txt lists the delivered files. Nothing was submitted to Kaggle.

## Scope and comparison

The final build starts from the supplied Wave 10 #39 source archive, SHA-256 bbdf6669480f3d0598711ab3cb34d77efe8c9527bd897b15bd84229e283ca53d, following the revised integration instruction. Its circuit SHA-256 was 164f700eac81b46da8ef1086d3b179b616059a2e7f166a0b2dc814e94e2c19bf. Its reported five-draw native mean was 308.412467306 billion with two value errors, and its three-draw Google mean was 308.761546807 billion with two value errors. The frequently quoted 307.889 billion was an individual clean draw. #36's supplied reference mean was 309.052676722 billion. Earlier builds on #36 are retained in the campaign history below.

The new circuit contains 67,811,702 operations in 600,341,585 bytes at an emitted and serialized peak of 889 qubits. Its static count is **245 lower** than #39. Its five-draw mean charge is **245.096064 gates lower** than #39's reported 327,027.190865. The circuit hash affects the test samples. The base used different named salts. The score difference cannot be attributed entirely to circuit cost or generalized to an error-rate improvement.

## Measurements

### Native Kickmix engine

| Salt | Shots | Value or scratch errors | Phase errors | Mean charged gates | Score in billions |
|---|---:|---:|---:|---:|---:|
| empty | 102,400 | 0 | 0 | 326,782.243476562 | 307.658345901 |
| wave10-kf-A | 102,400 | 0 | 0 | 326,781.991083984 | 307.658108278 |
| wave10-kf-B | 102,400 | 0 | 0 | 326,782.113076172 | 307.658223131 |
| wave10-kf-C | 102,400 | 1 | 0 | 326,782.044033203 | 309.071122299 |
| wave10-kf-D | 102,400 | 1 | 0 | 326,782.082333984 | 309.071158524 |
| **Combined counts and means** | **512,000** | **2** | **0** | **326,782.094800781** | **308.223391627** |

These are kickmix-engine 0.6.0 AVX-512 draws in WSL using two threads. The default draw self-checked two sampler batches. The engine scope peaked at 651,235,328 bytes. Value errors include incorrect syndrome bits or nonzero scratch. Phase mismatches are counted on value-correct shots. The score is the arithmetic mean of per-draw scores. Each draw uses its own confidence bound and repetition factor. No pooled-shot rescore was used.

### Official Google verifier

The five-draw screen did not meet the required zero-error condition. No call to Google verify was made. A native PASS status can include a nonzero error count. Eligibility here requires zero on all five draws.

SHA-256 of verify_submission_dqi.py was f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65. SHA-256 of kickmix.so was c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e. The raw draw receipts are in folded/receipts/c5e3d34797b6ed2f in the evidence archive.

## Gate accounting

All figures charge CCX, CCZ and quantum CSWAP, including charged cleanup. A classically conditioned CZ on two quantum wires is free in the Toffoli metric. HMR alone is never taken as proof of clean erasure.

* Of 175 deferred GF(64) calls, 135 have six work bits and 36 have seven. Those 171 calls and 14 retained-child calls drop from 21 to 20 gates, saving 185. The six-helper circuit extracts one correction bit from the norm products and completes the low and high halves with five and six products.
* Four deferred calls have eleven or twelve work bits beyond their six input wires. They drop from 21 to 17, saving 16. The original 17-gate formula is inherited from #39. Its new schedule needs 11 extra wires instead of 13. It uses quadratic relations on surviving physical wires to correct phases. The eleven already-wide calls remain unchanged.
* A transformed GF(4) evaluation in 28 enclosing GF(4096) inversions removes one more scale product each, saving 28. Each uses 64 charged gates and 13 work wires. Its 20-gate child is already included above.
* Sixteen retained GF(8) child retirements use two charged gates instead of three, saving 16. Fourteen are in the quotient phases and two are in terminal return. The total is 185 + 16 + 28 + 16 = 245. The terminal zero-flag and the full-width 17-gate and 57-gate kernels remain inherited.

| Region | #39 | Revised | Saved |
|---|---:|---:|---:|
| extract | 55,648 | 55,604 | 44 |
| terminal | 6,355 | 6,347 | 8 |
| synthesis | 27,720 | 27,720 | 0 |
| converter | 42,002 | 41,979 | 23 |
| chien | 44,031 | 44,031 | 0 |
| converter return | 47,404 | 47,364 | 40 |
| synthesis return | 36,168 | 36,135 | 33 |
| terminal return | 7,757 | 7,747 | 10 |
| extract return | 60,833 | 60,746 | 87 |
| **Total** | **327,918** | **327,673** | **245** |

The initial emission was 328,013 gates. The jet pass brought it to 327,698, terminal retention to 327,676 and three terminal merges to 327,673. The 33 synthesis closings now cost 339 each above the point products. Each of the 32 streamed quotient phases costs 219. The census includes 3,107 separately metered 42-product multiplications and 360 embedded in the aligned schedule. Its 360 aligned halves each use two paired kernels, with another 26 direct three-pair blocks. This gives 720 aligned slots and 78 additional slots. The 42 and 62 gate prices did not change. These counts describe the current trace, without assuming that every potential substitution would survive lowering or a classical guard.

## Arithmetic checks

The field modulus is 0x1053 for the 12-bit polynomial basis and 0x43 for the six-bit polynomial basis. Inversion sends zero to zero. The exact gate lists, coordinate changes and phase identities are in kernels/verified/KERNELS.md and kernels/PROOFS.md.

| Circuit | Charged gates | Physical inputs checked | Measurement validation |
|---|---:|---:|---|
| In-place inv6 with six work wires, tested with a source copy | 20 | 64 | All 9 HMR bits |
| Same inverse in its quadratic parent | 35 including norm | 4,096 | All 9 HMR bits |
| Fused zero debts | 20 | 64 × 4 debt patterns | All 10 HMR bits |
| Source-preserving rescheduled inv6 | 17 | 64 | All 11 HMR bits |
| Deferred rescheduled inv6 | 17 | 64 | All 17 HMR bits |
| Deferred rescheduled inv6 in its parent | 32 including norm | 4,096 | All 17 HMR bits |
| Intermediate compact inv6 and its parent | 19 and 34 | 64 and 4,096 | All 11 HMR bits |
| Lifted 12-bit reciprocal | 64 | 4,096 | All 27 HMR bits |
| Retained-child erasure | 2 | 64 | All 3 HMR bits |
| Two-target quotient phase | 77 | 4,096 denominators, both 12-bit numerators and masks | All 61 HMR bits |
| Retained paired product | 62 | 16,777,216 | No HMR or helpers, Q=48 |
| Retained scalar product | 42 | 16,777,216 | No HMR or helpers, Q=36 |

All listed positive tests had zero value, scratch and residual phase errors. Native Kickmix executed the arithmetic witnesses with seeded HMR outcomes. The C++ replay independently propagated every measurement bit symbolically through each emitted KMX file. This checks all measurement assignments without sampling each assignment separately. For the quotient phase, phase.cpp checked all 8,704,000 entries of the relative phase matrices against GF(4096) inversion and multiplication. It asserted that the representation remained affine in the numerators and linear in the classical masks and measurement outcomes for each denominator. The two retained products were executed in native Kickmix for all input pairs with deterministic dirty XOR accumulators. Their inputs are unchanged.

Negative controls omitted specific payments. The rescheduled 17-gate circuit produced 444 phase errors in 1,024 seeded cases with correct values. The six-helper circuit produced 228 in 512. The 77-gate quotient phase produced 4,108 in 32,768. The streamed quotient test produced 1,008 in 12,288. These deliberately broken controls are excluded from all positive totals. Each terminal division test also passed 65,536 cases. The inherited 24-bit zero flag passed all 16,777,216 inputs. These arithmetic checks do not prove complete decoder correctness.

## Search bounds and remaining questions

* The unrestricted 15-Toffoli GF(64) inverse and the 18-Toffoli inverse fitting 12 total wires remain open. The 6 + 3 + 6 tower family is excluded across 9,408 norm decompositions, 8,904 spans and 29 orbits, even with arbitrary final-layer dependencies. With at most two independent retained raw coordinates and a single final product layer, all 18,879 representative cases exclude 18 or fewer. The eight general six-bit CaDiCaL runs at 14 and 15 gates reached their conflict budgets. They establish no global lower bound. A separate cubic-tower proof establishes exact one-layer cost eight for the adjugate x^20. All 1,120 optimal spans fail the first norm-gate test. A first layer producing the adjugate followed by a circuit that materializes the GF(4) norm and inverse needs at least 17 products. Interleaved alternatives remain open.
* For a depth-one circuit allowing arbitrary mixing and cancellation of pure quadratics, the proven ranges are **45 to 62** for (xy, xy²) and **33 to 42** for xy. In the weaker cross-only relaxation the paired lower bound is 35. The proof uses alternating rank and integer-checked binary code certificates.
* A reduction to 61 or 41 is impossible if all chosen quadratic directions together add at most one dimension to the relevant seed span. The scalar proof covers 69 rank-42 seeds, 145,800 exact consistency tests and 1,320 SAT exclusions. The paired proof enumerates 16,769,025 nonzero factor pairs. It resolves all 335 larger cosets, including 2,923 small quotient spaces. The initial paired coefficient SAT run closed 23 of 25 reduction cases. A second dual encoding closed all 25 with 25 positive controls. No global optimum follows from these local results.
* Even allowing completely mixed terms, the designated 12-term paired block cannot be replaced by 11 while the other 50 remain fixed. Across ordinary and exterior-product graph runs on 73 scalar and nine paired seeds, 534,750,318 moves and 112,286 coefficient audits produced no smaller witness. Moves include revisits. Additional GF(64) Karatsuba, GF(16), three-by-four and elliptic GF(8) constructions started at 45, 45, 54 and 48 gates. They were not assumed to be rank 42.

## Campaign history

The lowest measured five-draw mean was **308.188968366 billion** on the preceding 327,681-gate integration. It had two value errors in the same draw. The revised 327,673-gate build had two errors on separate draws. One error on each of two draws incurred more total confidence penalty than two errors on one draw, outweighing the eight-gate reduction. Both missed the zero-error condition. The preceding unqualified binary remains in integrated/dqi.kmb.

Each listed row covers 512,000 native shots with the same five salt names. The first four use #36. The last two use #39. Intermediate emit-only layouts without a five-draw measurement have no assigned scores.

| Arithmetic revision | SHA-256 prefix | Static | Mean charged | Value errors | Phase errors | Mean in billions |
|---|---|---:|---:|---:|---:|---:|
| Early 20-gate inverse | 68977f90f6d76af7 | 329,315 | 328,221.227361 | 1 | 0 | 309.296955132 |
| Added compact 19-gate path | 6767594c5f6c44d6 | 329,311 | 328,217.162730 | 1 | 0 | 309.293124997 |
| Six-helper schedule | a4e66a40593f2835 | 329,161 | 328,067.276418 | 1 | 0 | 309.151880563 |
| Added parent product sharing | 720aec25a811a664 | 329,131 | 328,037.231584 | 1 | 0 | 309.123568105 |
| Port to #39 with child retirement | 5c920ae3b62dc631 | 327,681 | 326,790.202602 | 2 | 0 | 308.188968366 |
| Rescheduled 17-gate inverse on #39 | c5e3d34797b6ed2f | 327,673 | 326,782.094801 | 2 | 0 | 308.223391627 |

Diagnostic replay used the original sampled inputs and HMR seed for each selected failure on the earlier builds. The first four failing batches reproduced on #36. Both failures of the intermediate #39 port reproduced on #39 with identical bit differences, 403 and 440 respectively. Changing only the measurement tape cleared those examples. This is diagnostic evidence on selected cases. It gives no population error estimate or assurance against future failures. For the final schedule, 2 of 2 selected failing batches reproduced the same bit differences on #39. The wave10-kf-C failure occurred in batch 187, lane 160 with 400 wrong bits. The wave10-kf-D failure occurred in batch 306, lane 73 with 432 wrong bits. Both cleared on each of two alternative measurement streams. See receipts/paired-summary.json.

## Reproduction and integrity

The final archive contains 519 hashed source members plus SOURCES.sha256. The build checked nested archives for circuit inputs, regenerated the source tree and coefficients, ran the kernel tests and emitted a fresh circuit in an isolated directory. The full, jet, retained, merged and final binaries all matched byte for byte. The earlier integration's isolated writer hit its memory cap before qualification of the archive. The final source streams KMB sections and hashes, and the complete revised build passed under the cap. The final isolated WSL build peaked at 1,378,996,224 bytes. Its Windows lowering job peaked at 769,138,688 bytes. No GPU was used.

* Circuit SHA-256 is c5e3d34797b6ed2f71ceb88cf1942567388492e0f3b3941eb101f912d96117c2.
* Source SHA-256 is f52bcd4105a127ef187b0f1f905f81aa98181dfbd68e6c1f0c21c3d159a4808f.
* The rebuild receipt is receipts/rebuild-folded.json. The build log is receipts/isolated-folded.log. Source rebuild commands and the external dependencies are documented in the archive's README.md. Search and unit-test commands are in kernels/README.md. The gate census and per-build receipts are in the evidence archive.
