# DQI verification results

The unmodified Google verifier accepted 3/3 local draws, with 3 value errors and 0 phase-only errors in 307,200 shots. The arithmetic mean of the three separately priced scores was 311.217010 billion. The circuit missed all three targets on that mean. Only one of the three draws was below 310.47 billion. No Kaggle upload was made.

The circuit uses 889 qubits, 329,929 static Toffoli-like gates and 329,125.564635 charged gates per shot on the three draws. It has 66,851,953 operations and reaction depth 38,957. The static reduction from V2 is 636 gates. Of these, 231 come from extraction and terminal handling and 405 from conversion.

Against the prior V2 three-draw engine sweep, the new circuit used 652.625 fewer mean gates per shot. V2 recorded zero errors and 310.478963 billion. The new mean cost was 0.738047 billion higher after the error penalty. The salt names match, but the different circuit digests produce different inputs. These observations cannot establish which circuit has a lower population error rate.

## Draws

| Salt | Checked by | Shots | Mean T | Value | Phase only | Score in billions |
|---|---|---:|---:|---:|---:|---:|
| Default | Google and engine | 102,400 | 329125.607578 | 2 | 0 | 312.498910 |
| fusion-proof-A | Google and engine | 102,400 | 329125.544648 | 0 | 0 | 309.864513 |
| fusion-proof-B | Google and engine | 102,400 | 329125.541680 | 1 | 0 | 311.287607 |
| polarized-D | Engine | 102,400 | 329125.624814 | 0 | 0 | 309.864588 |
| polarized-E | Engine | 102,400 | 329125.769121 | 1 | 0 | 311.287822 |

The first three engine draws used the same circuit bytes and salts as Google. Every Google result field agreed with the engine for these draws. Counting each draw once gives 512,000 shots, 4 value errors and 0 phase-only errors. The five-draw mean was 310.960688 billion. The averages summarize the experiment. The competition scores each draw separately.

## All failing shots

Indices start at zero. The native replay used the original input and measurement seeds. All four value failures changed syndrome bits. All scratch qubits were clean. There were no simultaneous phase differences on these four shots.

| Salt | Batch | Lane | Error weight | Wrong syndrome bits | First unusual return | Changed bits there | Max in 255 good shots |
|---|---:|---:|---:|---:|---|---:|---:|
| Default | 23 | 232 | 28 | 423 | Converter | 426 | 0 |
| Default | 377 | 106 | 33 | 433 | Extract | 396 | 0 |
| fusion-proof-B | 118 | 232 | 33 | 419 | Converter | 208 | 0 |
| polarized-E | 256 | 185 | 30 | 413 | Synthesis | 139 | 32 |

The stage replay compares physical qubit values before and after each calculation and its inverse. The table shows the first boundary at which a failing lane had more mismatches than any of the other lanes in its batch. That is a diagnostic observation. It does not identify a unique defective instruction. The earlier terminal-only control also failed the same lanes on those inputs.

## Measured functional groups

| Group | Static | Mean T | M28 ledger | Nominal difference |
|---|---:|---:|---:|---:|
| Extraction and terminal | 131,949 | 131,398.604 | 122,342 | +9,056.604 |
| Synthesis | 63,888 | 63,885.939 | 67,361 | -3,475.061 |
| Conversion | 89,806 | 89,623.202 | 82,789 | +6,834.202 |
| Chien | 44,286 | 44,217.820 | 44,162.39 | +55.430 |

Means use the first three full draws. Conditional gates outside Chien are reproduced from their classical controls. Chien is the residual of each gate-type total. All three gate-type totals reconcile on all five draws. The public M28 account supplies aggregates with uncertain stage boundaries and no reproducible full verification. METHOD.md gives the original arithmetic, the inferred forward split, source comparison and limits of the transfer.

The earlier 900-qubit width experiment raised Q²T from 262.197 to 267.479 billion. At the same repetition factor a 900-qubit alternative must now use fewer than 321,129.439 mean gates to win. This release stays at 889.

The physical extractor has 190 aligned half-steps per direction. All 190 require a determinant invariant of binary degree 12 when the two output roles are preserved. This prevents a direct coefficient lift of the proposed small model, even after reweighting within GF(4), GF(8) or GF(16). The calculation and its limits are in chart_invariants.md. It does not exclude other decompositions.

The original width CSV sums to 132,348.095 for S1. It puts the initial S1 and S3 gaps at 10,006.095 and 8,519.182 gates respectively. The current two groups are still a nominal 15,890.806 gates over the ledger. Matching both entries would price a zero-error draw at about 294.904 billion, with only 102.3 charged gates of headroom. It would miss 295 billion at either observed nonzero error count. This is a projection.

## Reproduction and evidence

Four independently emitted files matched across all 597,893,716 bytes each. The release archive contains 1,024 UTF-8 members. The clean extraction rebuilt the native Kickmix extension, replayed the search scripts and reproduced the circuit without competition files or a sibling project. Search timeouts remain unknown. The upstream 19-gate inverse uses an attributed fixed Boolean layout. The source includes its independent 64-input verification.

Circuit SHA-256  
57067af57251a87fc0b8d9fc03d846c52957050cfbffe5c56bf0e360553389b9

Source ZIP SHA-256  
0353b772682b70656ffcdfff2885c40f06b37ceea622f055eb8b6031d60f43c8

## Runtime

The engine used two threads in one WSL scope. The three Google runs each used two workers in separate sequential WSL scopes. The hard physical limit was 3,456 MiB including descendants. The competition verifier and Kickmix extension are pinned by SHA-256. All completed draws used the standard allocator. Allow 3 GiB of free Linux swap in addition to the RAM limit for reaction-depth accounting.

| Job | Peak RAM in MiB | Peak swap in MiB |
|---|---:|---:|
| Engine sweep | 597.2 | 0.0 |
| Google 0 | 3328.3 | 2953.1 |
| Google 1 | 3328.3 | 1640.8 |
| Google 2 | 3328.2 | 2555.3 |

Earlier WSL attempts were interrupted by service failures. One used an optional file-backed heap. A separate diagnostic Windows run was interrupted before it returned a report. None contributed to the results. The source package uses only the standard allocator for verification. The supplementary stage replays and unit tests add no independent competition shots. A deliberately broken phase-test control showed 1,499 phase errors out of 12,288. Its intact counterpart showed zero.

The [competition evaluation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview/evaluation) describes the cost model. The [host clarification](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065) could not be retrieved directly. Prize eligibility remains unconfirmed.
