# Astra 100 · N1final on FeMoCo76o113e

**3/3 PASS at 259,432,880.4229087** using the unmodified Google Quantum AI DF-THC verifier in WSL. The 15 loaders use **3,603 CCX per pass**. All eight numerical payloads match the pinned Astra 98 table byte for byte. The score is 967,119.58 points below the 260.40M target. This is a local certification. No competition upload or remote leaderboard run took place.

[Release](release/best.zip) · [Apache-2.0 source](source.zip) · [Reproduction steps](REPRODUCE.md) · [Verifier summary](verify_logs/summary.json) · [Comparison](comparison.html) · [File hashes](SHA256SUMS.txt)

## Improvement over the references

| Reference | Score | CCX/pass | Score change | Change (%) | CCX change |
|---|---:|---:|---:|---:|---:|
| #97 · 3/3 PASS | 261,815,013.71273735 | 3,668 | -2,382,133.28982865 | -0.90985% | -65 |
| #89 · 3/3 PASS | 267,477,822.73494348 | 3,817 | -8,044,942.31203478 | -3.00770% | -214 |
| #98 · symbolic projection | 260,801,819.03708598 | 3,639 | -1,368,938.61417728 | -0.52490% | -36 |

The score changes use the unrounded JSON values. Only #98 uses the same fixed numerical table as #100. Its projection isolates the effect of compiler changes. The #97 and #89 scores also reflect different normalization factors. [Machine-readable comparison](verify_logs/comparison.json)

## Official runs

| Salt | Result | Exit | Shots | Score | Peak RSS (KiB) | Elapsed |
|---|---|---:|---:|---:|---:|---:|
| `""` | [PASS](verify_logs/salt0.json) | 0 | 94,272 | 259,432,880.4229087 | [954,956](verify_logs/salt0.time.txt) | 0:37.70 |
| `"allgreen100-A"` | [PASS](verify_logs/salt1.json) | 0 | 94,272 | 259,432,880.4229087 | [955,172](verify_logs/salt1.time.txt) | 0:36.58 |
| `"allgreen100-B"` | [PASS](verify_logs/salt2.json) | 0 | 94,272 | 259,432,880.4229087 | [955,388](verify_logs/salt2.time.txt) | 0:36.94 |

All three seeds were distinct. Each invocation verified 64 shots at each of 1,473 addresses. The three output files match byte for byte, with 282,816 shots in total. The [UTC ledger](verify_logs/serial.tsv) records serial execution. Peak RSS was **955,388 KiB (932.996094 MiB)**, with 27,652 KiB of headroom under 960 MiB. The [environment](verify_logs/affinity.txt) records CPUs 0 and 1, the 3,145,728 KiB address-space limit and one thread per numerical library. GNU time measured each invocation.

All 29 [before](verify_logs/before.sha256) and [after](verify_logs/after.sha256) hashes match. These cover the verifier, both package initializers, all four scoring modules, the FCIDUMP, fixed shifts, the 19 unpacked files and best.zip. The harness recorded the verifier digest immediately before and after each invocation.

## Chemistry and resources

| Measure | Official result |
|---|---:|
| One-body error | 19.961023485921 mHa |
| Two-body error | 19.996646138330 mHa |
| Λ | 283.433156507020 |
| Gap | 3.914911999997 Ha |
| Effective λ | 46.94576866177339 |
| Loader width | 128 qubits |
| Total qubits | 405 |
| Toffolis per walk | 13,645 |

The closer chemistry constraint is the two-body error, 0.003353861670 mHa below 20 mHa. The in-domain gap exceeds 3.914898 Ha. The verifier counts 335 + 4,154 + 1,950 + 2 × 3,603 = 13,645 Toffolis. It uses 118 persistent and 287 temporary qubits. The score equals effective λ × Toffolis per walk × total qubits.

## Loader costs

| Batch | #89 | #97 | #98 | #100 | Low | High | Writes | HMR | Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 284 | 281 | 283 | **281** | 4 | 181 | 96 | 185 | 67,015 |
| B1 | 271 | 270 | 271 | **270** | 4 | 170 | 96 | 174 | 65,865 |
| B2 | 271 | 270 | 271 | **270** | 4 | 170 | 96 | 174 | 66,022 |
| B3 | 272 | 270 | 271 | **270** | 4 | 170 | 96 | 174 | 65,921 |
| B4 | 238 | 237 | 227 | **225** | 11 | 79 | 135 | 90 | 42,737 |
| B5 | 238 | 237 | 227 | **225** | 11 | 79 | 135 | 90 | 42,488 |
| B6 | 272 | 270 | 271 | **270** | 4 | 170 | 96 | 174 | 65,753 |
| B7 | 238 | 237 | 227 | **225** | 11 | 79 | 135 | 90 | 42,319 |
| B8 | 238 | 237 | 227 | **225** | 11 | 79 | 135 | 90 | 42,556 |
| B9 | 272 | 270 | 272 | **270** | 4 | 170 | 96 | 174 | 66,287 |
| B10 | 238 | 183 | 183 | **178** | 8 | 79 | 91 | 87 | 32,917 |
| B11 | 238 | 270 | 271 | **270** | 4 | 170 | 96 | 174 | 66,115 |
| B12 | 271 | 183 | 183 | **177** | 8 | 79 | 90 | 87 | 32,776 |
| B13 | 238 | 270 | 272 | **270** | 4 | 170 | 96 | 174 | 66,044 |
| B14 | 238 | 183 | 183 | **177** | 8 | 79 | 90 | 87 | 32,431 |
| Total | 3,817 | 3,668 | 3,639 | **3,603** | 100 | 1,924 | 1,579 | 2,024 | 797,246 |

The bounded search saved 11 CCX on the eight leaders and a further 25 on the seven followers, relative to #98. All 15 batches improved against #98. Relative to the older #89 layout, B11 and B13 each cost 32 more CCX. The other loaders save 278 combined, for a net saving of 214 CCX. The search does not establish a global minimum.

- **B0** retained eight phase-repair controls. The suffix starts at pair 18. Trial 2 reached 281 CCX without a conditional CCZ.
- **B1, B2, B3, B6, B9, B11 and B13** reached 270 CCX using the D-CHEM-0032 terminal construction on 184 complete eight-address banks and the last legal address.
- **B4, B5, B7 and B8** reached 225 CCX. A reversible change of low address coordinates and a linear basis change produced three rank-90 blocks. Each uses 45 paired writes. Two high wires become available as the final stage progresses from three to four to five nonlinear low controls.
- **B10, B12 and B14** need eight low products because three monomial coefficients vanish. Two six-term blocks use 91 writes for B10 and 90 for B12 and B14. Complementing one input of a cubic product in B12 and B14 lets both blocks reach rank 90. Two quadratic phase corrections clear the modified term.

[Selected schedules](src/schedules.json) · [Search receipts](verify_logs/preflight.json) · [Follower compiler](src/follow100.py) · [Search code](verify_logs/search_sources.zip)

## Binary audit, reproducibility and provenance

The [independent audit](verify_logs/independent_zip_audit.json) decoded the actual ZIP packets and passed 22,095 forward and 22,095 reverse transitions. It rejected 315/315 mutations and 30/30 individual word or phase faults at address 1,472. Selection, word, scratch and HMR phase errors were all zero, with zero Z_POW. The proof covers all legal selectors and measurement outcomes at the specified adjacent word boundaries with clean scratch.

The [first build](verify_logs/build.json) and [isolated rebuild](verify_logs/clean_rebuild.json) took 89.40 and 89.84 seconds. The rebuild began with only the source ZIP contents, recompiled the four native libraries, and reproduced all 15 KMBs, submission.npz, tree_edges.npy, LICENSE and NOTICE. All 19 archive entries and the ZIP itself matched by direct byte comparison and SHA-256. The source ZIP also reproduced itself. The temporary directory was removed. Windows compiler and search processes used at most two workers, with an observed peak of 389.203 MiB per process. CUDA was disabled throughout certification.

The [input manifest](verify_logs/provenance.json) links the fixed N1final export to its margin2 fit, the 227k reset trajectory and the upstream cold-start state hashes. The compiler reads only the pinned numerical table. Neither guarded.npz nor WSP was used. Reproduction starts at that table. It does not repeat the prior chemistry training. All eight NPY files are identical to the input, including both fixed-shift fields. The normalized Givens reconstruction gave **max_U_difference = 0.0**. The independent scalar calculation before normalization differed from stored U by at most 3.33e-16. [Final consistency checks](verify_logs/final_check.json)

## SHA-256

| Item | Digest |
|---|---|
| [Release](release/best.zip) | `3b7c24cf1a81085d7dfa82492a79f1f32c934dd0273824003895ce6596957aa1` |
| [Source](source.zip) | `5db2e8cb6de15c9a5dc04251346cccb8411d6267ebce980fd42010e78dd490ec` |
| [Official verifier](verify_logs/verifier_after.sha256) | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |
| [N1final](src/inputs/N1final.npz) | `2221ab4ab9bbf6bdb199cb825737fa24f282ba0f8ec577ac9c97224b6dc361b3` |
| Physical words | `b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd` |
| [Submission](release/submission.npz) | `5556476401824e1a440e97cc3e8c0da11ebdc7808955be4f6a6d89624369d292` |
| [Tree](release/tree_edges.npy) | `313d7e1de5b5637d84ded91018e750f0d5d4e340e7d1206de580ade30e8b02a3` |
| Official submission digest | `8029b94ef987db06b70e859db7238060c680c011edcfb22962fdfb9759d804d8` |
| [Apache-2.0](release/LICENSE) | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
