# DQI 76 Grand Fusion · Q = 889

**The unmodified Google CLI passed all three draws. The arithmetic mean was 306,231,705,417.759 (306.231705418B), with 0 value errors and 0 phase errors in 307,200 shots.** This is 18,294,582.241 below the 306.25B target. The five native draws passed with 0 value errors and 0 phase errors in 512,000 shots. The separate historical replay passed all 4,352 shots.

Against the archived #63 Chart mean, the saving is **0.463660615B**, or 492.481540 charged T per shot. Against #55 Clean the saving is 0.636574704B. The comparison uses the same salt names. Each circuit hash produces its own sampled inputs.

## Qualification

| Draw | Native score (B) | Google score (B) | Mean charged T | Value / phase errors |
|---|---:|---:|---:|---:|
| default | 306.231693159 | 306.231693159 | 325,266.910674 | 0 / 0 |
| council5-55-A | 306.231687909 | 306.231687909 | 325,266.905098 | 0 / 0 |
| council5-55-B | 306.231735185 | 306.231735185 | 325,266.955313 | 0 / 0 |
| council5-55-C | 306.231518259 | — | 325,266.724902 | 0 / 0 |
| council5-55-D | 306.231644531 | — | 325,266.859023 | 0 / 0 |

Each row used 102,400 shots. Google repeated the first three native streams. All shot operation counts, errors, widths, reaction depths, circuit identifiers and scores matched on those streams. The five unique qualification draws comprise 512,000 shots. The extra historical batches do not enter either average. The three Google runs charged 99,921,998,959 T in total, or 325,266.923694661469 per shot. The five-draw native mean was 325,266.871001953143 T and 306.231655809B.

## The slot-5 repair

For the weight-29 failure in #63 Chart, salt council5-55-D, batch 94, lane 19, the active label changes from 7 to 10. The corresponding quadratic changes from x²+x+2138 to x²+x+2308. Replacing a factor in the prefix changes the polynomial product and raises the 12-by-11 map from rank 10 to 11. The public schedule change adds zero T. The eight converter places are rotated so their partial products change too.

All 14 historical rank witnesses recovered full column rank. All 17 original 256-lane batches passed with the original sampler seeds, including both secondary failing lanes, all five #55 failures and the #63 Chart case. The latter had zero wrong qubits. An independent polynomial calculation detected every original defect and found no new pivot defects on the fixed five draws. No salt, digest, shot or syndrome exception is built into the circuit.

**The zero counts apply to the tested inputs.** Changing the geometry moves the exceptional set. Other inputs can still have zero pivots, and the inherited low-weight boundary limitations remain. No universal correctness or private-salt guarantee follows.

## Savings after overlap

| Stage | #63 charged T | #76 charged T | Saving |
|---|---:|---:|---:|
| Extract | 55,455.000000 | 55,212.000000 | 243.000000 |
| Terminal | 6,323.000000 | 6,323.000000 | 0.000000 |
| Synthesis | 27,720.000000 | 27,720.000000 | 0.000000 |
| Converter | 41,921.000000 | 41,921.000000 | 0.000000 |
| Chien | 43,969.032646 | 43,965.040407 | 3.992240 |
| Converter return | 47,005.716423 | 47,005.763743 | -0.047321 |
| Synthesis return | 36,099.937357 | 36,099.930104 | 0.007253 |
| Terminal return | 7,290.507080 | 7,193.387555 | 97.119525 |
| Extract return | 59,975.211729 | 59,826.801885 | 148.409844 |
| Total | 325,759.405234 | 325,266.923695 | 492.481540 |

The table replays classical guards and assigns the residual to Chien. Only the overall charged totals come directly from the verifier. Negative savings denote a small measured increase.

* The 84 raw T hoist is shared by #63 and #66. The #66 forward chart saves another 243 raw T and its return saves 82. The merged extraction also carries seven 12-bit norms across query groups, replacing full zero tests. The new handoff saves 14 static T and an expected 66.5 charged T per shot. Its flag cleanup passed all 16,777,216 input words and averaged 13.501047 T. The seven norm maps passed 2,107 basis checks.
* The terminal uses #67’s quotient witnesses, shared class predicate and head-18 retention alongside #63’s controlled transfers, short escrow and flag handoff. The padding fanout is counted once in each direction. The terminal pair drops from 13,842 raw T on #55 to 13,587. The 33 synthesis closings are unchanged.
* The #63 converter transitions and dynamic shortening are retained. The #62 order gives 259 closures in 14 lanes. It saved 3.997089844 charged T on 51,200 paired mask fixtures. The full dynamic scan still emits 44,286 physical T. Its classical controller passed 4,817 schedules, and the full cell array passed 512 samples.
* The generator emits 326,113 raw T. The terminal and converter jets remove 42 and 273, and two certified repeated products remove another 2. The resulting 325,796 static T include 319,577 CCX, 5,331 CCZ and 888 CSWAP gates.

## Artifact and reproducibility

The single dqi.kmb is 573,203,919 bytes. SHA-256 is `cb87bbce768c4f85efbb8a13e436e7e2335ae5a43db02ac3b266165dee8053e6`. The isolated build reproduced the same digest at the raw, jet and final stages as the initial build. Linux cmp and a second blockwise comparison matched all bytes. The source archive has 559 verified input digests, no circuit inputs, the Apache-2.0 license, retained upstream notices, and the complete build and validation scripts.

Independent packet inspection found 64,814,448 operations, 889 qubits, 97,517 classical bits, zero Z_POW gates, 70 S registers and 4,095 E registers, each with 12 disjoint wires. The highest index is 97,516, strictly below 699,050 under rule #751951. The measured reaction depth is 23,086. The source build and public schedule use no competition binary as an input.

## Execution limits and audit trail

All work ran on CPU with CUDA hidden. The unmodified verifier ran in WSL with two workers and a 2 GiB aggregate cap. Its peak cgroup charge was 2,063,859,712 bytes. Large allocations used anonymous file backing. No Kaggle upload was made.

One preliminary lowering attempt exceeded the requested 500 MB RSS cap at 519,548 KiB. A separate preliminary component test hit a memory cap. After releasing duplicate file mappings and reducing test batch sizes, the successful isolated rebuild peaked at 397,588 KiB RSS, with 342,828 KiB for lowering. All 17 component test programs completed. The interrupted run retained five completed validation receipts. Only the missing draws were restarted. The isolated emission resumed from its verified source and previously generated local macros.

See [source.zip](source.zip) for the build instructions and [evidence.zip](evidence.zip) for unrounded receipts, before-and-after diffs, rank witnesses, tests, memory logs and an offline verification script. [RESULTS.json](RESULTS.json) records the exact counts, digests and means. Verify all five files against [SHA256SUMS.txt](SHA256SUMS.txt).
