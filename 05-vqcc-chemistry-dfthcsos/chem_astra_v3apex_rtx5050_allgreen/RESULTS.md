# V3-APEX results for FeMoCo76o113e

**[submission.npz](submission.npz)** is the recommended seven-bit table at 11/127/37. The independent CPU evaluation measured e₁ = 19.041268131 mHa, e₂ = 19.888845241 mHa, gap = 3.914911999997 Ha and λ_eff = 46.925204247. Its SHA-256 is `69ab3a558ade8efbfd1881d5fa4bbf5a52a28a9a10418ea8e4100eaa6c819b5f`.

The selection minimizes the projected #48 score among completed grids meeting the shape targets and λ_eff ≤ 46.945. At J = 10, the model projects **269.337M** at 1.49× and **242.791M** at 1.20×. The exact non-loader count is 6,439 Toffolis. The qubit count is 440. To go below 265M requires at most 3,197 integer CCX per pass at this J. No circuit was built or uploaded. Beating the 312.40M reference remains unverified.

## Official CPU readbacks

Both errors are in mHa. The official gate requires errors at most 20, a valid gap above 3.914898 Ha, Λ above 49 and finite λ_eff. The V3 check uses both errors at most 19.95 and λ_eff at most 46.96. Tight and pruned variants apply their own additional limits.

| Archive | e₁ | e₂ | Gap, Ha | Λ | λ_eff | Official | V3 check |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [submission.npz](submission.npz) | 19.041268131 | 19.888845241 | 3.914911999997 | 283.186611804 | 46.925204247 | pass | pass |
| [submission_11_127_37_official.npz](submission_11_127_37_official.npz) | 16.907949425 | 19.996366678 | 3.914912000000 | 283.422740023 | 46.944900000 | pass | miss |
| [submission_11_127_37_pruned.npz](submission_11_127_37_pruned.npz) | 19.893505055 | 19.919525917 | 3.914911999997 | 283.441102030 | 46.946431252 | pass | pass |
| [submission_11_127_37_tight.npz](submission_11_127_37_tight.npz) | 19.041268131 | 19.861355734 | 3.914911999997 | 283.422740023 | 46.944900000 | pass | pass |

The archived R11 file ending in `_official` is the early, narrow pass. The tight table minimizes e₂ in the focused fit. The pruned file passes the separate limits of 19.92 mHa and 46.95. Each published NPZ has an adjacent JSON receipt with its original path and hash.

The recommended and tight tables have byte-identical angle words and use the same tree. Their weights differ. A single loader family therefore serves both. The recommended table trades some error margin for a smaller λ_eff.

## Cold fits and the quantization gate

Continuous values are recomputed against the original Hamiltonian. The gap-corrected columns refer to the same rows after adjusting offsets and weights. Continuous diagnostics use the official vector evaluator. Only integer tables count as passes.

| Shape | Rows | Initial source | Signed steps in V3 | Raw e_c | Corrected e_c | Corrected λ_eff | Forecast e_c | Raw minus forecast |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11/127/37 | 1,473 | V2 continuous from raw | 40,000 | 12.565795915 | 12.574514734 | 46.920092382 | — | — |
| 24/63/27 | 1,588 | raw FCIDUMP | 55,500 | 14.945886339 | 14.954216110 | 46.921140526 | 15.2 | -0.254114 |
| 22/63/33 | 1,462 | raw FCIDUMP | 55,500 | 16.279477248 | 16.286501393 | 46.920710193 | 14.3 | +1.979477 |
| 10/127/41 | 1,346 | V2 continuous from raw | 40,000 | 13.379085735 | 13.386234717 | 46.920108958 | — | — |

Both B = 63 screens ran through positive initialization, 7,600 cone steps and 55,500 signed steps. The 24-group shape cleared the 15.2 mHa cutoff and had the lower error. The 22-group shape did not enter locking. Its 1,386 two-body rows plus 76 one-body rows give 1,462 addresses.

| Shape | Pass 1 e₂ | Pass 2 e₂ | Pass 3 e₂ | After paired edits e₂ | Best finished e₁ | Best finished e₂ | λ_eff | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 11/127/37 | 20.271736 | 20.167203 | 20.076097 | 20.075588 | 19.041268 | 19.861356 | 46.9449000 | pass |
| 24/63/27 | 23.955774 | 23.840595 | 23.860945 | 23.840406 | 14.153635 | 23.796977 | 46.9409174 | miss |
| 10/127/41 | 21.732913 | 21.658713 | 21.659661 | 21.658016 | 19.108528 | 21.605877 | 46.9383482 | miss |

Pass values are official two-body readbacks with provisional one-body words. Each of the two relocks starts with zero frozen angles, relaxes all variables, and locks all entries in 320 waves. The last columns select the lowest finished e₂ with e₁ ≤ 19.95 mHa and λ_eff ≤ 46.95 across all trials for that shape. See [all candidate readbacks](candidates.csv) for the other tradeoffs.

### R11 follow-ups

The 40,000 extra continuous steps took R11 from 13.408645 to 12.565796 mHa and R10 from 14.371080 to 13.379086 mHa. The three complete locking passes and pair search reached 20.075588 mHa before fitting the one-body rows. The first fixed-gap fit missed at 20.015008. Pricing the augmented norm produced a first official pass at 19.996367. A separate broad periodic penalty from the continuous state failed at 31.049628 mHa and contributed no weights to the winner.

The decisive continuation began at wave 160 of the second full pass. It kept the 4,448 entries already locked, refitted the rest for 3,200 steps and locked in 260 smaller waves. This yielded 19.935672 mHa after pair polishing. The subsequent one-body solve, offset adjustment and two fixed-gap weight objectives produced the tight and lower-normalization alternatives. These are measurements of these runs, with no global optimality claim.

### Two-body error on the other fits

- At 24/63/27, the observed √(e₂² − e_c²) was 18.518008 mHa, above the 13.289864 mHa compatible with 20 mHa at this continuous error. The finished two-body error was 23.796977 mHa.
- At 10/127/41, the observed √(e₂² − e_c²) was 16.965081 mHa, above the 14.866071 mHa compatible with 20 mHa at this continuous error. The finished two-body error was 21.605877 mHa.

This difference includes rounding, subsequent weight changes and gap correction. It describes these fits and does not prove a lower bound for either shape. Only passing grids are eligible for pruning. The B = 63 and R10 fits exceeded 20 mHa, so no passing file was issued for either.

The first R10 CPU readback failed to allocate 18.1 MiB of host memory after the full grid had been saved. A fresh CPU worker verified the exact saved archive. The resume routine checked all 95,250 words, the tree and weights against wave 320, preserved the original events and ran both remaining relocks. The final audit checked that grid again. The [first log](R10_lock.log), [recovered receipt](R10_recovered_receipt.json) and [continuation log](R10_resume.log) document the interruption.

## Angle information and pruning

A sign change propagated through each Givens tree makes every cosine nonnegative and uses word 96 at a quarter turn. Bits 6 and 5 then coincide for every angle, including in the one-body rows. All 525 physical positions remain available to the loader. The active count is the GF(2) rank after removing the constant and address columns.

| Archive | Nonconstant | Equal top-bit pairs | Active | Zero words | Sum of word entropies | Sum of six-bit marginal entropies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [submission.npz](submission_entropy.json) | 525 | 75 | 450 | 7,855 | 431.532109 | 447.888781 |
| [submission_11_127_37_official.npz](submission_11_127_37_official_entropy.json) | 525 | 75 | 450 | 7,660 | 431.934688 | 447.881653 |
| [submission_11_127_37_pruned.npz](submission_11_127_37_pruned_entropy.json) | 525 | 75 | 450 | 8,415 | 430.073650 | 446.669373 |
| [submission_11_127_37_tight.npz](submission_11_127_37_tight_entropy.json) | 525 | 75 | 450 | 7,855 | 431.532109 | 447.888781 |

Entropies are empirical bits per row over valid addresses with equal weight. The sum of marginal entropies does not account for dependence across angles. [Word entropy](word_entropy.csv) and [bit entropy](bit_entropy.csv) give every column. The per-archive JSON files preserve exact histograms. [All passing grids](passing_grid_columns.json) groups results by the SHA-256 of their angle words.

The R11 pruning sweep changed 4,308 distinct words and increased the count of even words by 3,014. It tested both neighboring coarser bins, corrected the gap and kept only directly checked groups. The independent count stayed at 450. Whether these changes save Toffolis requires compilation.

## Resource estimates by batch size

The official SpinFreeData_V1 model uses N = 76, χ = 10 and β = 7. Q includes the persistent angle-word registers. For each tested J, the largest preparation workspace exceeds any free workspace of a valid 128-wire loader. The table gives exact Q and exact non-loader T. CCX and scores in the last four columns use generic loader projections. [Full CSV](costs.csv) includes component counts and budgets. [All passing candidate costs](passing_candidate_costs.csv) also includes intermediate CPU-verified files.

For A addresses, n = ceil(log₂ A), m = 7J and b = 2n + m, the Opus model uses ceil(75/J) × (√(b² + 4(A − n − 1)m) − b)/2 per pass. It includes a full-width final batch. Multiplying by 1.49 or 1.20 yields the loader estimates. The projected score is λ_eff × Q × (T + 2 × estimated CCX per pass). The model does not discount sign redundancy or measured entropy a second time.

### submission.npz

| J | Loaders | Q | T | #48 CCX/pass | #48 score, M | Neon CCX/pass | Neon score, M |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 15 | 405 | 6,439 | 4457.02 | 291.780 | 3589.55 | 258.808 |
| 6 | 13 | 412 | 6,439 | 4218.24 | 287.590 | 3397.24 | 255.845 |
| 7 | 11 | 419 | 6,439 | 3841.91 | 277.678 | 3094.16 | 248.274 |
| 8 | 10 | 426 | 6,439 | 3720.25 | 277.453 | 2996.18 | 248.505 |
| 9 | 9 | 433 | 6,439 | 3538.21 | 274.614 | 2849.56 | 246.630 |
| 10 | 8 | 440 | 6,439 | 3302.89 | 269.337 | 2660.05 | 242.791 |

### submission_11_127_37_official.npz

| J | Loaders | Q | T | #48 CCX/pass | #48 score, M | Neon CCX/pass | Neon score, M |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 15 | 405 | 6,439 | 4457.02 | 291.903 | 3589.55 | 258.917 |
| 6 | 13 | 412 | 6,439 | 4218.24 | 287.711 | 3397.24 | 255.953 |
| 7 | 11 | 419 | 6,439 | 3841.91 | 277.795 | 3094.16 | 248.378 |
| 8 | 10 | 426 | 6,439 | 3720.25 | 277.570 | 2996.18 | 248.609 |
| 9 | 9 | 433 | 6,439 | 3538.21 | 274.730 | 2849.56 | 246.733 |
| 10 | 8 | 440 | 6,439 | 3302.89 | 269.450 | 2660.05 | 242.893 |

### submission_11_127_37_pruned.npz

| J | Loaders | Q | T | #48 CCX/pass | #48 score, M | Neon CCX/pass | Neon score, M |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 15 | 405 | 6,439 | 4457.02 | 291.912 | 3589.55 | 258.925 |
| 6 | 13 | 412 | 6,439 | 4218.24 | 287.721 | 3397.24 | 255.961 |
| 7 | 11 | 419 | 6,439 | 3841.91 | 277.804 | 3094.16 | 248.386 |
| 8 | 10 | 426 | 6,439 | 3720.25 | 277.579 | 2996.18 | 248.617 |
| 9 | 9 | 433 | 6,439 | 3538.21 | 274.739 | 2849.56 | 246.741 |
| 10 | 8 | 440 | 6,439 | 3302.89 | 269.459 | 2660.05 | 242.901 |

### submission_11_127_37_tight.npz

| J | Loaders | Q | T | #48 CCX/pass | #48 score, M | Neon CCX/pass | Neon score, M |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 15 | 405 | 6,439 | 4457.02 | 291.903 | 3589.55 | 258.917 |
| 6 | 13 | 412 | 6,439 | 4218.24 | 287.711 | 3397.24 | 255.953 |
| 7 | 11 | 419 | 6,439 | 3841.91 | 277.795 | 3094.16 | 248.378 |
| 8 | 10 | 426 | 6,439 | 3720.25 | 277.570 | 2996.18 | 248.609 |
| 9 | 9 | 433 | 6,439 | 3538.21 | 274.730 | 2849.56 | 246.733 |
| 10 | 8 | 440 | 6,439 | 3302.89 | 269.450 | 2660.05 | 242.893 |

## Provenance and verification

The final CPU audit ran unmodified evaluate_dfthc_angle_words 42 times across 38 distinct file hashes without importing PyTorch. The largest absolute difference from the original independent CPU receipts was 0. The audit also used evaluate_dfthc_vectors on each continuous fit. The [full numerical receipts](readback.json), [reproduction guide](REPRODUCE.md), [references](provenance/references.txt), [continuous steps](continuous.csv), [lock waves](waves.csv), [model chart](scores.html) and [SHA-256 manifest](SHA256SUMS.txt) accompany the tables.

- FCIDUMP `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`
- shifts `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87`
- checker `ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8`
- reference `a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39`
- costs_prepare `7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da`
- verify `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`

### Released file hashes

- [submission.npz](submission.npz) `69ab3a558ade8efbfd1881d5fa4bbf5a52a28a9a10418ea8e4100eaa6c819b5f`
- [submission_11_127_37_official.npz](submission_11_127_37_official.npz) `893e8c64844ff26dcd942cb44c85c778afd2d424bb0165b6e9883c03e164e55d`
- [submission_11_127_37_pruned.npz](submission_11_127_37_pruned.npz) `ded4d82cf07c0543ff690a39871745c12da7adb779a741b2f6659c86f413b0fe`
- [submission_11_127_37_tight.npz](submission_11_127_37_tight.npz) `bce8f10aebefd4c4d81f33fa689ad414c06d6ee9c1de01b01d5ed91b5949be99`

### Device usage

One V3 GPU trainer ran at a time. The maximum PyTorch reservation was 980 MiB. The highest sampled device reading was 986 MiB. Device samples include unrelated applications and can miss short peaks. All V3 GPU workers called empty_cache before exiting. The [device log](devices.csv) covers the serial launcher, and [additional boundary samples](boundaries.csv) cover standalone GPU jobs. The [final reading](gpu_final.csv) records device usage after exit.

R11 and R10 resumed only the authorized raw-derived V2 continuous factors and their continuous-fit trees. V3 generated each cluster tree from its own extended fit. Both B = 63 shapes started directly from the official data. No external checkpoint, WSL circuit build or Kaggle upload was used.
