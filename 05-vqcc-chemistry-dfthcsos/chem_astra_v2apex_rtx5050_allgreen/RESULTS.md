# V2-APEX · FeMoCo76o113e

**No table cleared the official numerical gate.** The closest trial satisfying the V2 one-body and normalization limits missed 20 mHa by **0.076984 mHa** and the 19.90 mHa target by **0.176984 mHa**. All three primary runs met the one-body and normalization targets. Two-body error blocked each one.

- At λ_eff ≤ 46.95 the [closest table](runs/R11_fixed/candidates/constraint_2/candidate.npz) gave e₁ = 19.453374 mHa, e₂ = 20.076984 mHa and λ_eff = 46.948758602. The [CPU receipt](runs/R11_fixed/candidates/constraint_2/dfthc_math.json) records SHA-256 `bb4590be1fc56526b6d7aed6f8266ba4c750b9f79b5903a69d633f0219435a91`.
- At λ_eff ≤ 46.94 the [closest table](runs/R11_fixed/candidates/constraint_1/candidate.npz) gave e₁ = 19.453374 mHa, e₂ = 20.112415 mHa and λ_eff = 46.923446970. The [CPU receipt](runs/R11_fixed/candidates/constraint_1/dfthc_math.json) records SHA-256 `edf71dba4cfd4343cb8b8f210a3d8d334c4441a0d18631cf7f03fff1dd786a23`.

The primary 11/37 result improved by 1.587 mHa relative to V1. Increasing the constraint penalty on the fixed 11/37 grid reached 20.059276 mHa but raised λ_eff to 47.052278. Recomputing offsets in a separate CPU follow-up also missed. The run-level tables below retain each optimizer's own selection, including those outside the normalization limit.

## What limited the result

- In 11/37, 10/41 and 9/45 order, the observed values of √(e₂² − e_c²) were 15.055, 16.537 and 18.850 mHa. These are descriptive differences combining rounding, weight refits and the offset correction. They do not establish independent error components. The projected 13.5–14.2 mHa range was optimistic for these fits.
- The two requested relocks and pair polish reduced e₂ by only 0.0125, 0.0115 and 0.0082 mHa before offset correction. Reopening 98.5% in a separate run made the grid worse. The trainer therefore restored the original 11/37 incumbent before applying compensated row beams.
- The 9/45 result exceeded the 21.5 mHa ceiling for a second seed. The 14/30 polar diagnostic used mask 1920 with 948 distinct two-body directions, 1,024 total addresses, 176,746 represented ordered pairs and no within-group duplicates. It stopped after the time-limited fit at 28.737024 mHa, above the 14.5 gate. This time-limited trial leaves longer runs unmeasured.
- All grids use seven-bit words with no reserved positions. No `submission.npz` was produced, so the parity branch stayed disabled. No WSL build, circuit verification, score claim or Kaggle upload was made.

## Official numerical readback

Errors are in mHa. The gap is in Ha. The gate column uses the tighter target for each shape. Follow-up rows show the original continuous error for their parent. The CPU and 400-wave follow-ups are separate experiments.

| Run | R/B/C | Rows | Continuous | e₁ | e₂ | Gap | Λ | λ_eff | Chemistry | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [R11](runs/R11/dfthc_math.json) | 11/127/37 | 1,473 | 13.40864 | 19.453374 | 20.160512 | 3.914912000 | 283.154989 | 46.92256593 | miss | miss |
| [R11_wide](runs/R11_wide/dfthc_math.json) | 11/127/37 | 1,473 | 13.40864 | 19.208477 | 20.171489 | 3.914912000 | 283.210032 | 46.92715814 | miss | miss |
| [R11_fixed](runs/R11_fixed/dfthc_math.json) | 11/127/37 | 1,473 | 13.40864 | 19.453374 | 20.059276 | 3.914912000 | 284.711809 | 47.05227750 | miss | miss |
| [R11_free](runs/R11_free/dfthc_math.json) | 11/127/37 | 1,473 | 13.40864 | 21.307251 | 20.070994 | 3.914912000 | 283.463655 | 46.94831191 | miss | miss |
| [R10](runs/R10/dfthc_math.json) | 10/127/41 | 1,346 | 14.37108 | 14.938070 | 21.909001 | 3.914912000 | 283.161093 | 46.92307521 | miss | miss |
| [R9](runs/R9/dfthc_math.json) | 9/127/45 | 1,219 | 16.53217 | 19.782204 | 25.072489 | 3.914912000 | 283.157645 | 46.92278751 | miss | miss |
| [T14](runs/T14/report.json) | 14/127/30 | 1,024 | 28.73702 | — | — | — | — | — | skipped | continuous stop |
| [R11_price](runs/R11_price/dfthc_math.json) | 11/127/37 | 1,473 | 13.40864 | 17.111539 | 20.333867 | 3.914912000 | 283.311343 | 46.93560927 | miss | miss |

The numerical checker requires both errors at or below 20 mHa, a valid gap above 3.914898 Ha, raw Λ above 49 and finite λ_eff. The common V2 target is 19.90 mHa and λ_eff ≤ 46.95. The tighter per-shape limits are 19.60 and 46.94 for 11/37, 19.85 and 46.93 for 10/41, and 19.90 and 46.93 for 9/45.

## Cold starts and signed fitting

| Run | Cone | γ₁ | γ₂ | γ₃ | γ₄ | Signed steps | Evals | e_out | Peak drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R11 | 19.1897 | 17.3899 | 15.2592 | 14.0824 | 13.4086 | 45,500 | 49,940 | 5.6220 | 9.634e-09 |
| R10 | 20.0603 | 19.3891 | 16.5620 | 15.1219 | 14.3711 | 45,500 | 48,668 | 6.4284 | 1.31e-07 |
| R9 | 22.5534 | 21.9980 | 19.0135 | 17.4560 | 16.5322 | 45,500 | 48,749 | 8.0102 | 7.516e-08 |
| T14 | 30.6629 | 30.7900 | 28.7370 | — | — | 8,450 | 9,261 | 14.5017 | 1.184e-08 |

The γ columns show continuous errors after each annealing phase. The measured residual discrepancy is in mHa. Large increments use direct FP64 values, which are also used for the anchor comparison.

## Tree selection and locking

The three primary SHL 40 probes choose the tree by strict minimum hard e₂. A fourth, guided SHL 40 on the winner selects whether to use the periodic penalty. All of these have provisional one-body words.

| Run | Pooled | Huffman | Cluster | Winner | Guided | Used | Polished e_c |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: |
| R11 | 25.0781 | 26.3808 | 23.8205 | cluster | 23.7981 | yes | 13.4227 |
| R10 | 27.9723 | 28.1783 | 27.0387 | cluster | 27.1151 | no | 14.4001 |
| R9 | 31.2155 | 32.6966 | 30.4607 | cluster | 30.4342 | yes | 16.5637 |

| Run | SHL 320 | Reopen 50% | Reopen 35% | Pairs | Final e₂ | V1 e₂ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R11 | 20.15811 | 20.14851 | 20.14591 | 20.14558 | 20.16051 | 21.74762 |
| R10 | 21.91157 | 21.90344 | 21.90063 | 21.90009 | 21.90900 | 22.57087 |
| R9 | 25.07196 | 25.06583 | 25.06395 | 25.06378 | 25.07249 | 27.32915 |

R11_wide retained the stiffest 1.5% of the verified R11 grid and reopened the rest. The wider relock produced 20.426913 mHa, the compensated search on the retained parent gave 20.145196 mHa, and the final two-body readback was 20.171489 mHa.

The additional 11/37 run reused the original continuous output and the selected tree. Its 400-wave grid measured 20.250469 mHa, followed by 20.244694 mHa before the offset finish.

Only a strict improvement replaces the incumbent in the relocks and pair stage. The final gap correction can increase two-body error. V1 values are historical measurements from its stage ledger. V2 changed several variables at once, so the difference does not isolate a single change.

## Resources and files

| Run | Seconds | Sampled device peak MiB | PyTorch reservation high MiB | Archive |
| --- | ---: | ---: | ---: | --- |
| R11 | 2913.93 | 1785 | 1172 | [candidate.npz](runs/R11/candidate.npz) |
| R11_wide | 825.17 | 1802 | 1684 | [candidate.npz](runs/R11_wide/candidate.npz) |
| R11_fixed | 165.64 | 0 | 0 | [candidate.npz](runs/R11_fixed/candidate.npz) |
| R11_free | 333.80 | 0 | 0 | [candidate.npz](runs/R11_free/candidate.npz) |
| R10 | 2372.55 | 1172 | 1168 | [candidate.npz](runs/R10/candidate.npz) |
| R9 | 2219.34 | 1146 | 1128 | [candidate.npz](runs/R9/candidate.npz) |
| T14 | 605.96 | 916 | 736 | — |
| R11_price | 1373.64 | 940 | 932 | [candidate.npz](runs/R11_price/candidate.npz) |

- R11 SHA-256 `f4b051202516f64e71ff480e73743df2f4c7d252e611ade25467aa81186a6719`
- R11_wide SHA-256 `48b48d1cf40374298ccf5b6f59cde52519608fd84ded8b08c81681d0b4eb9ee5`
- R11_fixed SHA-256 `593295c9962e1323e4219f59592aa8240b4754b455e1b2b435617361a67c6ff6`
- R11_free SHA-256 `fe93c1d85690e2df6145d97423660485ed4515432f8b93c869a750a594f5ded2`
- R10 SHA-256 `3c08b795a51666f432c2d622029b342d7866acb51be3c8eea06d2685968b620a`
- R9 SHA-256 `4a8b7e8ae348ff8c885bb6607e86334dd9d537d71a50f81452c884e6df838c8b`
- R11_price SHA-256 `5fc747f570cab84b5f07fef8fa29be92b31be11e8f1012563927ba06f5d21c49`

## Verification and provenance

- The [trainer](train_v2apex.py) and [launcher](campaign.py) build each primary fit from the official raw FCIDUMP and fixed shifts. The optional experiments consume only this workspace's own outputs. [Source digests](provenance/references.txt), the [license](LICENSE), [notices](NOTICE) and [reproduction guide](REPRODUCE.md) document the code lineage and schedules. The reported fits used no external checkpoint or historical tree.
- Every saved integer grid was checked by a separate [CPU process](readback.py) using the unmodified official `evaluate_dfthc_angle_words`. A further [audit](audit.py) repeated 66 archive readbacks across 59 distinct SHA-256 values, including the byte-for-byte copies selected at run level. The maximum absolute difference across all seven official fields was 0. The [full receipts](readback.json) preserve exact values and input digests.
- The largest logged residual-anchor discrepancy was 1.309577513e-07 mHa. Large increments were replayed in FP64. The maximum sampled device usage was 1,802 MiB. The highest PyTorch reservation was 1,684 MiB. Device readings include other applications. CPU-only experiments show zero in both GPU columns.
- Only one V2 GPU trainer ran at once. R11 initially paused for other CUDA jobs, then continued under the clarified V2-only limit. The [pause log](contention.log), [process-boundary samples](gpu.csv) and [final device reading](gpu_final.csv) show the sequence. Each trainer called `torch.cuda.empty_cache()` and exited before the next one started. The last sample was 0 MiB.
- [Stages](stages.csv), [optimizer measurements](monitors.csv), [lock waves](waves.csv), [chart](errors.html), [machine-readable summary](summary.json) and [checksums](SHA256SUMS.txt) accompany the results.
