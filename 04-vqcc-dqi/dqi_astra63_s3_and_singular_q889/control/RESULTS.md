# DQI Council 5 build 55 Â· Q = 889

**Selected #55-Clean. Official mean 306.868280121B with zero errors on all three Google draws. Strict all-green qualification failed.** Clean had one value error in its five native draws. Both variants also reproduce the historical weight-31 failure. There were no phase errors in the native or official draws. The verifier counts phase errors only among shots with correct values.

The retained dqi.kmb has SHA-256 `d504269242bcf1adac0a273559fffeb4d910abec948908c985bc45b881f30935`. Source archive SHA-256 is `78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387`. An isolated extraction checked 538 source digests and found zero input circuits. The regenerated binary matched by SHA-256 and direct comparison of all 595,711,190 bytes. CPU only throughout. No upload or submission occurred.

## Decision and measurements

| Variant | Verifier | Shots | Value errors | Phase errors | Mean charged T | Mean score (B) | Draw time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Google | 307,200 | 0 | 0 | 325,943.067581 | 306.868280121 | 1,682.72 |
| Clean | Native | 512,000 | 1 | 0 | 325,943.087273 | 307.150165918 | 1,612.43 |
| Full | Google | 307,200 | 2 | 0 | 325,918.432510 | 307.784573312 | 1,826.08 |
| Full | Native | 512,000 | 3 | 0 | 325,918.396674 | 307.690590887 | 1,051.41 |

Full saved 24.635072 charged T per shot on the three Google draws. The Chien scan itself saved 24.756641 T, while variations in the other guarded stages offset 0.121569 T. Its measured mean score rose by 0.916293191B after the error penalty. It failed both the strict score and zero-error requirements. Its five-draw native mean also exceeded Clean's. Google reported PASS on each draw because the statistical acceptance threshold allows rare failures. Clean is the specified fallback. The binary choice followed the original error and score gates. No changes were made to the emitted programs in response to the results. The archived #47 official mean was 307.466243852B. The observed reduction was 0.597963731B. This comparison uses the archived control and different hash-seeded inputs.

| Salt | Clean T | Clean errors | Clean score (B) | Google s | Full T | Full errors | Full score (B) | Google s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 325,942.935264 | 0 | 306.868155547 | 619.73 | 325,918.324434 | 1 | 308.254214543 | 439.10 |
| council5-55-A | 325,943.229766 | 0 | 306.868432814 | 586.80 | 325,918.508301 | 0 | 306.845158095 | 978.86 |
| council5-55-B | 325,943.037715 | 0 | 306.868252003 | 476.20 | 325,918.464795 | 1 | 308.254347297 | 408.12 |
| council5-55-C | 325,943.008457 | 1 | 308.277560743 | â€” | 325,918.324814 | 0 | 306.844985347 | â€” |
| council5-55-D | 325,943.225166 | 0 | 306.868428484 | â€” | 325,918.361025 | 1 | 308.254249152 | â€” |

Every draw contains 102,400 shots. The first three rows matched between Google and the native engine for scores, charged T, error counts, register counts, reaction depth, operation counts and circuit hashes. C and D are native only. The three overlapping draws do not add independent observations to the 512,000 native shots per variant. Scores average the actual per-draw results with the verifier's own repetition factor. No pooling or salt selection was used. At zero errors that factor is 1.1912604648115832. The draw times include loading and simulation, exclude wrapper startup and replay, and vary with other host work. The mean official runtimes were 560.91 s for Clean and 608.69 s for Full. Both completed without timeouts.

The two binaries use the same arithmetic outside the scan. Native timings include compilation on the first draw. Clean ran under substantial host memory pressure. Neither runtime series is a controlled speed benchmark.

## Fixed-input replays

| Original draw | Salt | Batch | Lane | Weight | Wrong wires, both |
|---|---|---:|---:|---:|---:|
| Historic | wave10-kf-B | 249 | 211 | 31 | 426 |
| Clean | council5-55-C | 141 | 159 | 33 | 417 |
| Full | default | 364 | 9 | 31 | 411 |
| Full | council5-55-B | 40 | 206 | 34 | 419 |
| Full | council5-55-D | 101 | 154 | 32 | 426 |

Indices are zero-based. The six historical batches used their original circuit digests, salts and measurement streams. Only the single historical row listed above failed among their 1,536 shots. Its input hashes and all 426 incorrect wires matched the archived #47 receipt. The four newly failing batches were then replayed on both binaries with their original streams. The same lanes failed with the same incorrect wire sets on both builds. These replays duplicate selected shots and are excluded from the score. Different binary hashes generate different test draws. These observations point to a shared limitation and do not establish that the scan itself caused any of the failures. They also preclude a universal correctness claim.

## Binary and lowering checks

| Metric | Clean | Full |
|---|---:|---:|
| Q | 889 | 889 |
| Classical bits | 97,541 | 97,541 |
| Highest wire index | 97,540 | 97,540 |
| Z_POW | 0 | 0 |
| Bytes | 595,711,190 | 606,858,425 |
| Operations | 67,291,403 | 68,884,618 |
| Reaction depth | 23,137 | 23,129 |
| Raw T | 326,536 | 326,791 |
| Lowered static T | 326,192 | 326,447 |

Both meet the strict index limit of 699,050 and the requested stricter classical count limit. Both have exactly 70 quantum syndrome and 4,095 classical outcome registers of width 12, disjoint within their domains. The Full digest is `3f213d07bb4f66ebe2ca5affbf424c6e9f781128fc1c52d3ee083a2d73ff1a6e`. Only Clean's binary is retained. The source archive can rebuild either variant.

| Stage | Clean raw | Clean lowered | Full raw | Full lowered | Clean Google T | Full Google T |
|---|---:|---:|---:|---:|---:|---:|
| extract | 55,498 | 55,496 | 55,498 | 55,496 | 55,496.000000 | 55,496.000000 |
| terminal | 6,389 | 6,347 | 6,389 | 6,347 | 6,347.000000 | 6,347.000000 |
| synthesis | 27,720 | 27,720 | 27,720 | 27,720 | 27,720.000000 | 27,720.000000 |
| converter | 42,194 | 41,921 | 42,194 | 41,921 | 41,921.000000 | 41,921.000000 |
| chien | 44,031 | 44,031 | 44,286 | 44,286 | 43,993.783975 | 43,969.027334 |
| converter return | 47,038 | 47,038 | 47,038 | 47,038 | 47,005.716296 | 47,005.778942 |
| synthesis return | 36,102 | 36,102 | 36,102 | 36,102 | 36,099.935677 | 36,099.935339 |
| terminal return | 7,453 | 7,428 | 7,453 | 7,428 | 7,343.452331 | 7,343.503333 |
| extract return | 60,111 | 60,109 | 60,111 | 60,109 | 60,016.179303 | 60,016.187562 |

Clean's raw stage totals agree with the 889 council probe. The dynamic version adds 255 conditional gates. The jet pass removes 42 terminal and 273 converter gates. In the terminal return, retain saves 22 and andmerge saves three. Both rankmerge seeds produce zero additional edits. Measurement rewrites contribute zero static savings. Four exact cache11 certificates remove two gates in each extraction direction. Total static savings after emission are 344 on both paths. Stage costs use classical guard replay for the non-scan stages, with Chien calculated as the residual of the measured gate totals. All stage totals reconcile to the recorded counts.

The #49 physical schedule pays the third mask against T(0) before restoring its wire. The mandatory early repair restores the original C binding for repayment and retains the source identity assertion. The #53 converter leaf was applied once, without the duplicate f31 edit. The measured call census has 195 narrow reciprocals, 44 transformed places, 15 retained-child phases, 32 streams, seven 59-T quotient bodies, three 27-T alternate fallbacks and nine hybrid ripple tests. Branch copies are static costs, charged only when selected. The 59-T contraction and routing were also tested directly in Kickmix using all 4,096 denominators, numerator basis directions and all 16 presence patterns for three masks and an inverse term. The fixed-input and component checks include 16,777,216 zero-test inputs, 4,813 shortening schedules and 512 full-scan Kickmix regression shots. The exact controller uses 7,821 working bits without raising the binary's peak allocation.

## Reproduction and limits

Extract source.zip to a fresh directory. Follow README.md and run rebuild.ps1 with the external official data directory, Windows Python and WSL Python. The default variant is Clean. The build always runs the component regressions. Add `-Verify` to run qualification and the historical replay. The source contains the Apache-2.0 license, notices, modification list and checksums. Archive and patch digests appear in evidence.zip under inputs.json.

The verifier and Kickmix SHA-256 digests were `f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65` and `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e`. WSL ran the unchanged Google CLI with --format kmb, --max-workers 2, the stated salts and default sampling parameters. It used the inherited C++ file-backed allocation approach with anonymous disk mappings for large allocations. The cgroup limited each official run to 3,221,225,472 bytes with swap disabled. Peak use was 2,751,832,064 bytes on Clean and 2,751,852,544 bytes on Full. There were no OOM kills.

The per-draw JSON receipts are authoritative. The console logs contain expected phase errors on deliberate negative controls. The captured positive component results are in the Rebuild receipts. WSL interleaved allocator diagnostics with the start of the combined console logs. Separate cgroup snapshots and the per-draw command arrays preserve the limits and invocation details. In the extracted evidence directory, run `python -B check55.py` to verify receipt agreement and recover the decision. fixed-streams.json records the cross-replays. Each variant folder contains the binary ledger, compiler counts, per-draw receipts, stage tables and native replay records.
