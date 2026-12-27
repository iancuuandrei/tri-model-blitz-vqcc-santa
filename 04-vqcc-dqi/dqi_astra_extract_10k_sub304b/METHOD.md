# DQI factor ordering and hoist lifetime

The new circuit scored **312.096209260 billion** across three independent Google verifier draws, with **889 qubits**, **332,149 static Toffoli-like gates** and **331,495.962327 mean gates**. All 307,200 shots restored the syndromes and returned every ancillary qubit to zero. There were zero phase failures.

The previous circuit averaged 312.344791530 billion. The improvement is 248.582 million, or 264.034027 mean gates at unchanged width. The 304.51, 304 and 300 billion goals remain open. No leaderboard submission was made.

## Certification

| Salt | Shots | Value errors | Phase errors | Mean gates | Score in billions |
|---|---:|---:|---:|---:|---:|
| Default | 102,400 | 0 | 0 | 331,496.036523 | 312.096279114 |
| fusion-proof-A | 102,400 | 0 | 0 | 331,495.943574 | 312.096191604 |
| fusion-proof-B | 102,400 | 0 | 0 | 331,495.906885 | 312.096157062 |

Reported means are arithmetic means of three full scores. Each uses the confidence penalty for 102,400 shots. Rust checks used the same file and salts, so the two engines tested the same inputs. Their shots are counted once. Google's official verifier counted a changed syndrome or any nonzero scratch bit as a value error and checked the phase on value-correct shots. The upstream decoder has exceptional pivot and tail cases. A finite zero-error test does not guarantee universal correctness.

The unmodified verifier and native library were checked by SHA-256 before use. Rust used kickmix-engine 0.6.0 with AVX-512 and two threads. The official runs used three workers. Hard physical RAM limits of 7,600 MiB covered each process tree. Recorded cgroup peaks were 0.582 GiB for Rust and 4.617 GiB for Google. The guard audit checks the charged counts using an independent replay of conditional decisions. The default score alone is 312.096279114 billion.

## Changes that saved gates

The compiler uses field elements of F = GF(2¹²) and K = GF(2²⁴), written as pairs in F. A bar denotes conjugation over F. The extractor works through one single quadratic factor and sixteen double factors. I kept the original factor multiset and changed the order of the double factors. The exact U polynomial is asserted equal before and after the change. The geometry, head evaluation, query views, charts, terminal chains and synthesis residues use the same order.

The original order left slots 13, 15 and 16 without a rank-one endpoint satisfying every required half-step in the tested chart family. For each prospective last slot, the search enumerates the 4,097 elements c of K of norm one, then intersects the splitting conditions for the remaining earlier slots. The two hoisted nodes require only ordinary queries. A backwards search removes an admissible last factor and continues with the remaining set. It selected the following order.

~~~text
0 1 2 3 4 5 7 8 9 10 11 14 15 12 13 16 6
~~~

For each aligned node the chart map g(z) = cz + bar(z) has one-dimensional image over F. This follows from norm(c) = 1 and the existence of a nonzero solution of bar(z)/z = c. Each boundary therefore needs two F products at 42 gates each, replacing a 99-gate K product at each of the three newly eligible nodes. Entry and exit occur in both traversals. The total reduction is 3 × 2 × 2 × 15 = **180 static gates**. All 198 half-steps passed all 114,048 combined binary basis pairs and the eleven boundary maps passed another 6,336 pairs.

The three-head cubic hoist computes m′(0) = xB₁(0) PA₁(0) + κ₁ √a₁ in a 12-bit temporary. The old implementation erased it before applying the fifteen K updates, then recomputed it to undo the constant coefficient. Those updates do not touch the temporary. Retaining it until after the inverse update costs no additional allocation. Each hoist drops from 2,031 to 1,989 gates, saving **84 gates across both passes**. A separate native comparison checked 16,384 inputs, including zero and all-one words, after mapping the factors to the same physical order. Output, scratch and phase matched.

Together these changes reduce forward extraction by 132 gates and return extraction by 132. All other static stage counts are unchanged. The new file changes the verifier's hash-derived inputs and measurement masks. Small differences in the charged means of other stages reflect the different draws. The four-stage extraction and terminal subtotal fell from 132,348.009958 to **132,084.012002**. This leaves 10,084.012002 gates to the 122,000 goal. The comparison with M28's reported 122,342 assumes the same placement of the end node and compatible accounting. Its detailed boundaries and conditional charges have not been independently established.

## Remaining cost

Three effects account for most of the return premium. Seventeen closed reciprocals add 1,343 static gates in extraction. Fifteen shared affine phases add another 3,585. In synthesis the 33 missing pairs cost 340 gates each to recover, with 84 fewer evaluation gates per pair. The net synthesis premium is 8,448 static gates. The detailed operation counts, zero tests, flags and guard discounts appear in ANATOMY.md.

Even if both extraction and terminal returns could be made as cheap as their forward paths, this intervention alone would leave an estimated 325,309.950 mean gates and 306.272 billion at 889 qubits. This is a counterfactual, with no executable circuit claimed for it. That leaves another 1,871.752 gates to the 304.51 billion threshold.

| Strict score goal in billions | Mean gates must be below | Further saving must exceed |
|---|---:|---:|
| 304.51 | 323,438.197881 | 8,057.764447 |
| 304 | 322,896.496521 | 8,599.465806 |
| 300 | 318,647.858409 | 12,848.103918 |

At fixed mean gates, 880 qubits would give 305.809038 billion. Reaching 304.51 by width alone would require 878 qubits or fewer. The deployed circuit still reaches 889 in every arithmetic stage. The current repeated-product windows do not provide this storage. The separate rank certificate also proves that the 166-term aligned half-step cannot be shortened within the specified 168-dimensional input-product space. For its 62-term paired multiplication, exhaustive classification of 16,769,025 nonzero binary rank-one products rules out every one-dimensional extension of the specified 63-dimensional space. This leaves unrestricted tensor rank open.

## Reproduction and evidence

The parent source archive SHA-256 is 2b7d55a64700d786bd47080653dbe9839868dc34481d6df1dc54a4fb3a5ca7b0. A new compilation of that archive reproduced the parent's raw and lowered SHA-256 values, including the final 52a43ab6a02f3be98ebf64aa7da2988f72f0447f548f63f841d414cada44e750. The parent comparison uses the supplied Google receipts bound to that digest. The new circuit's three Google receipts were generated in this study.

Unpack source.zip into a clean directory and follow REBUILD.md. The second build used exactly this archive, including the root replay.ps1 runner. I compared the 592,336,698 bytes in full and checked the archive contents again after the rebuild. Both outputs have SHA-256 cfde18c9012e19c7178e0acedcf5b814c61d8126f6019d6f2f910f18c486312e. The source and evidence archives have separate checksums in SHA256SUMS.txt. The generator emits the decoder locally and uses only its own freshly built IR and generated arithmetic macros for lowering. No third-party circuit file is read. An early diagnostic run that loaded the end node before installing the terminal guard was discarded. The final generator asserts the correct load order.

The evidence archive includes the reference and candidate receipts, per-draw charges, stage ledgers, function and call tables, source-line loop paths, allocator peaks, idle-window tests, numerical witnesses and supporting scripts. In the profile tables, static_T and HMR refer to the instrumented source before local lowering. lowered_T and mean_T refer to the final artifact. Inclusive columns overlap by call nesting. The own columns sum over the disjoint charges. F10's new product of sums is assigned to the first old middle slot. The other slot is marked retired. The baseline key-only diagnostic matches the full build in every requested raw stage by gate type, HMR count and peak width.

The source is distributed with Apache-2.0 code and the upstream NOTICE files. Syed Asad Ali built the original v12 decoder. The compiler descends from Matt Liston's m4 and the Arena releases. The inherited GF(8) mathematical seed retains the separate Bartoli, Zini and Zullo attribution under CC BY 4.0. The Google verifier and native Kickmix extension are external dependencies. The local acceleratorer, manwithacat, Google compiler, Jake Damico and Shreyansh repositories supplied provenance and algorithm comparisons. No competitor netlist was used.
