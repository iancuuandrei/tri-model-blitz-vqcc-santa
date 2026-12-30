# FeMoCo76o113e B2close · Astra 97

**3/3 PASS at 261,815,013.71273735** in WSL using the unmodified Google DF-THC verifier. The new family uses **3,668 CCX per pass**, saving 149 versus the verified Astra 89 family and 7 versus Astra 96's symbolic baseline. The score improves on Astra 89 by **5,662,809.02220613 points (2.11711%)**. These are local official-verifier results. No upload or remote leaderboard run took place.

[Submission ZIP](release/best.zip) · [Apache-2.0 build kit](source.zip) · [Run summary](verify_logs/summary.json) · [Reproduction steps](REPRODUCE.md) · [File hashes](SHA256SUMS.txt)

## Official verification

| Salt | Result | Exit | Shots | Score | Peak RSS (KiB) | Elapsed |
|---|---|---:|---:|---:|---:|---:|
| "" | [PASS](verify_logs/salt0.json) | 0 | 94,272 | 261,815,013.71273735 | [955,476](verify_logs/salt0.time.txt) | 1:26.64 |
| "allgreen97-A" | [PASS](verify_logs/salt1.json) | 0 | 94,272 | 261,815,013.71273735 | [955,484](verify_logs/salt1.time.txt) | 1:14.63 |
| "allgreen97-B" | [PASS](verify_logs/salt2.json) | 0 | 94,272 | 261,815,013.71273735 | [955,512](verify_logs/salt2.time.txt) | 1:03.62 |

The three distinct input seeds produced byte-identical result JSON. The verifier reported no errors across 282,816 shots. Each run used 64 shots at each of 1,473 addresses. The [UTC ledger](verify_logs/serial.tsv) shows nonoverlapping processes. The maximum measured RSS was **955,512 KiB (933.117188 MiB)**, with 27,528 KiB of headroom under the 960 MiB ceiling. GNU time measured each verifier invocation. The [environment](verify_logs/affinity.txt) records CPU affinity 0 and 1, a 3,145,728 KiB address-space limit and one thread per numerical library.

All 29 [before](verify_logs/before.sha256) and [after](verify_logs/after.sha256) hashes match. The snapshots cover the verifier, both package initializers, all four scoring modules, the raw FCIDUMP, fixed shifts, all 19 unpacked release members and best.zip. The driver also checked verify.py immediately before and after each invocation.

## Chemistry and resources

| Measure | Official result | Acceptance condition |
|---|---:|---:|
| One-body error | 19.932032644081 mHa | ≤ 20 mHa |
| Two-body error | 19.991423784832 mHa | ≤ 20 mHa |
| Λ | 283.240681396537 | > 49 |
| Energy gap | 3.914912000000 Ha | > 3.914898 Ha |
| Gap in domain | true | true |
| Effective λ | 46.929714989623776 | Score multiplier |
| ANGLE qubits | 128 | ≤ 128 |
| Z_POW | 0 | 0 |

The smaller error margin is 0.008576215 mHa on the two-body residual. The largest absolute difference from the two errors recorded by #96 on Windows is 3.19e-13 mHa. The effective normalization is identical. The 11 × 127 × 37 table uses five seven-bit words per batch. The walk costs 335 + 4,154 + 1,950 + 2 × 3,668 = **13,775 Toffolis**. The official resource count is 118 persistent and 287 temporary qubits for a total of **405**. The score is effective λ × 13,775 × 405.

## Compiler result

| Loader | #89 | #96 | #97 | Low | High | Writes | HMR | Operations |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 284 | 282 | **281** | 4 | 181 | 96 | 185 | 67,170 |
| 1 | 271 | 271 | **270** | 4 | 170 | 96 | 174 | 65,738 |
| 2 | 271 | 271 | **270** | 4 | 170 | 96 | 174 | 65,726 |
| 3 | 272 | 270 | **270** | 4 | 170 | 96 | 174 | 65,945 |
| 4 | 238 | 237 | **237** | 11 | 79 | 147 | 90 | 44,836 |
| 5 | 238 | 237 | **237** | 11 | 79 | 147 | 90 | 44,735 |
| 6 | 272 | 270 | **270** | 4 | 170 | 96 | 174 | 66,069 |
| 7 | 238 | 237 | **237** | 11 | 79 | 147 | 90 | 44,842 |
| 8 | 238 | 237 | **237** | 11 | 79 | 147 | 90 | 44,921 |
| 9 | 272 | 271 | **270** | 4 | 170 | 96 | 174 | 65,419 |
| 10 | 238 | 183 | **183** | 11 | 82 | 90 | 93 | 32,651 |
| 11 | 238 | 271 | **270** | 4 | 170 | 96 | 174 | 66,029 |
| 12 | 271 | 183 | **183** | 11 | 82 | 90 | 93 | 32,844 |
| 13 | 238 | 272 | **270** | 4 | 170 | 96 | 174 | 65,709 |
| 14 | 238 | 183 | **183** | 11 | 82 | 90 | 93 | 32,468 |
| **Total** | **3,817** | **3,675** | **3,668** | 109 | 1,933 | 1,626 | 2,042 | 805,102 |

The #89 figures come from the supplied three-pass reference and its [loader counts](verify_logs/comparison.json). The #96 counts come from its symbolic proof, which projected 262,081,105.1967285. The new family saves 266,091.48399115 points against that projection. The compiler held every physical word and numerical array fixed.

- B0 uses eight retained phase-repair controls with the suffix starting at paired write 18. This removes one high product. The selected schedule has no conditional CCZ.
- B1, B2, B9, B11 and B13 now use the D-CHEM-0032 terminal construction at 270 CCX, matching B3 and B6. B13 saves two CCX. The other four improvements save one each. Every noninitial leader uses 96 writes, four low products and 170 high products.
- The four rank-22 followers stay at 237 and the three disjoint L=12 followers stay at 183. The [recorded schedules](src/schedules.json) are the best verified counts from the bounded trials. There is no global optimality claim.

[Per-loader savings from #89](comparison.html) · [Preflight proof](verify_logs/preflight.json) · [Selected terminal trials](verify_logs/refinements.jsonl)

## Exact checks and reproducibility

The [independent ZIP audit](verify_logs/independent_zip_audit.json) decoded the actual binary packets, checked all 22,095 forward and 22,095 reverse transitions, and rejected 315/315 mutations plus 30/30 individual faults at address 1,472. Selection, word, scratch and HMR phase errors were all zero. The phase check requires a zero coefficient for every fresh measurement bit. The proof covers all legal selectors with clean scratch at the specified adjacent word boundaries.

All eight NPY entries in the canonical submission are byte-identical to the pinned B2close entries, including the tree, physical words and both fixed-shift fields. The normalized orbital decoder gives **max_U_difference = 0.0**. An independent scalar trigonometric calculation without row normalization differs from stored U by at most 2.22e-16.

The [isolated rebuild](verify_logs/clean_rebuild.json) started with only the extracted source archive, built fresh native libraries and matched **18/18 required artifacts** byte for byte. The check covered the 15 KMBs, submission.npz, tree_edges.npy and best.zip. LICENSE and NOTICE also matched, giving 19/19 identical archive members. The source archive reproduced itself and the rebuild directory was removed. The [first build](verify_logs/build.json) and rebuild took 118.2 and 136.7 seconds.

The [input pins](verify_logs/provenance.json) and [lineage check](verify_logs/lineage.json) tie the supplied cold-start #96 table to its selected B2close fit and the #83 and #95 checkpoint manifests. This release rebuilds circuits and packaging from that numerical result. Training was outside the build. The certifier used CPU only.

## SHA-256

| Item | Digest |
|---|---|
| [Submission ZIP](release/best.zip) | 3c811fc3d1b319ee774d87772e47b53f5eafde7f4c23d7fb9d04894c48bf177a |
| [Source ZIP](source.zip) | 090c3222e5377b332755d275f97d26b94a2d190f611fec99cbb3fbde32349414 |
| [Submission NPZ](release/submission.npz) | a23aa347c0eaff49b29723c714d93b3bce724ab0b96a055a85379bf1e7b98ba1 |
| [Standalone tree](release/tree_edges.npy) | 5c64b45c6875d92ad9f0aeb24f58a8fbd3e624a786836da56daf538ace765284 |
| Official submission digest | c363d39dad732f779f600be681aac6b10015f342cc2cb7d2191653ef0c430af9 |
| [B2close input](src/inputs/B2close.npz) | 2de22fd7c36f589ce0089cb281d524e3748f84c6a102ab9ef8026119c13a98e6 |
| Physical word bytes | c1a6db1538ac29f8d702949f8a65482da3418a24686ea47f106f17680b836bd7 |
| [Verifier before](verify_logs/verifier_before.sha256) | 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d |
| [Verifier after](verify_logs/verifier_after.sha256) | 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d |
| [Full Apache License 2.0](release/LICENSE) | cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30 |
