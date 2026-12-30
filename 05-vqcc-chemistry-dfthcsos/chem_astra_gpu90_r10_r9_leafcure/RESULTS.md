# Astra GPU Pilot 90 · FeMoCo R10 and R9

**R10 MISS**. The best finished 10/127/43 table reached **20.255641 mHa** for e₂, 16.261512 mHa for e₁ and 46.934870545 for λ_eff. The e₂ difference from the limit is +0.255641 mHa.

Best [table](runs/B/endgame_cureR/candidates/augmented4/candidate.npz) and [CPU receipt](runs/B/endgame_cureR/candidates/augmented4/dfthc_math.json). SHA-256 4fe044f07892fb057d0e0cb56d32e12b60e1d8aa72189f561ae180967bc1aa00.

No complete table met all gates. No submission was promoted. The follower sweep, symbolic CCX/pass and circuit score were gated off. No salted assessment or upload was performed.

## Finished 7-bit tables

| R/B/C | Endgame | e₁ (mHa) | e₂ (mHa) | Λ | Gap | λ_eff | Gate |
|---|---|---:|---:|---:|---:|---:|---|
| 10/127/43 | [Aligned refined](runs/B/endgame_cureR/candidates/augmented4/dfthc_math.json) | 16.261512 | 20.255641 | 283.302486625 | 3.914911999997 | 46.934870545 | MISS |
| 10/127/43 | [Refined, two locks](runs/B/endgame_L/candidates/augmented4/dfthc_math.json) | 19.242790 | 20.263086 | 283.302596611 | 3.914911999997 | 46.934879719 | MISS |
| 10/127/43 | [Refined, focused](runs/B/endgame_F/candidates/augmented3/dfthc_math.json) | 15.197608 | 20.282631 | 283.299009984 | 3.914911999997 | 46.934580552 | MISS |
| 10/127/43 | [Refined, compensated move](runs/B/endgame_coord/candidates/augmented4/dfthc_math.json) | 16.221516 | 20.297580 | 283.298976061 | 3.914911999993 | 46.934577722 | MISS |
| 10/127/43 | [Aligned protected](runs/B/endgame_cureP/candidates/null2/dfthc_math.json) | 15.165894 | 22.246491 | 283.238218701 | 3.914911999997 | 46.929509549 | MISS |
| 10/127/43 | [Protected #83](control83.json) | 16.858303 | 22.344418 | 283.239194359 | 3.914912000000 | 46.929590940 | MISS |

Each row is the selected result of its endgame. The two-lock run and the focused run have independent offset fits. The coordinate variant tests a weight correction for a discrete row change. All measured trials and their archive paths appear in [trials.csv](trials.csv).

## What changed during the first lock

The refined tree family lowered first-lock e₂ by **1.956002 mHa**. It cut the squared-error rise over waves 240–320 by **75.26%**, but entered that interval 0.532329 mHa higher. The cold gap-corrected e₂ was 12.930815 mHa, leaving 15.257589 mHa of quadrature headroom.

| R10 first lock | 80 | 120 | 160 | 240 | 320 | 240–320 rise (mHa²) | Left at 240 (mHa²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Protected #83 | 13.135721 | 13.705994 | 14.669458 | 19.049038 | 22.394286 | 138.638170 | 37.134140 |
| Refined | 13.504861 | 14.246154 | 15.649761 | 19.581367 | 20.438284 | 34.293505 | 16.570051 |
| Aligned refined | 13.324911 | 13.972740 | 14.935926 | 18.521498 | 20.327283 | 70.152548 | 56.954124 |
| Aligned protected | 13.227922 | 13.691595 | 14.701227 | 19.047280 | 22.296419 | 134.331416 | 37.201125 |

The first four checkpoints retain continuous angles. Each diagnostic was reconstructed in an isolated process at 52 bits using the official angle-word evaluator. Wave 320 was also evaluated on its actual 7-bit grid. The last two columns are differences of squared errors. The pre-lock and partially locked diagnostics cannot establish a submission pass.

## Full-row alignment

| Topology | Accepted / 20 | Weighted cost change | Direct 7-bit e₂ before | After swaps | After guidance |
|---|---:|---:|---:|---:|---:|
| refined | 15 | -12.45% | 270.11241 | 255.92317 | 88.32970 |
| protected | 8 | -5.47% | 269.93427 | 256.00911 | 103.09596 |

Direct rounding uses no locking or recovery. A tournament samples 600 common leaf swaps, with 254 held-out rows rotating over five folds. The chosen proposal must improve training cost and avoid any validation increase after refactoring the inverse diagonal. The sign rewrite is checked on acceptance. Each regularization arm starts at the same cold phase-5 U and W, refreshes the 127 conditional blocks every 250 steps, and uses α of 0.001, 0.003, 0.01 and 0.03 twice each. The two aligned arms share a 125-iteration main-wave budget. The original #83 refined schedule uses 141. These comparisons measure complete recipes and do not isolate the individual contributions of topology, regularization and ordering.

[Independent replay](independent_best.json) reparsed the official FCIDUMP and reproduced every metric exactly in both sign frames.

**R10 conclusion.** Alignment with guidance lowered refined wave-240 error by 1.059870 mHa, but the advantage fell to 0.111001 mHa at wave 320. Relative to the finished two-lock endgame the combined change was only 0.007445 mHa. The two aligned runs had equal budgets. A single seed and unequal recovery schedules across recipes limit causal conclusions.

## R9 admission and remaining scope

9/127/48 started with seed 42, pivoted Cholesky and 600 PSD steps. The solver ran 7,600 positive warm-up steps and 55,500 signed Block-Kronecker L-BFGS steps. The five stages tapered the flatness penalty. Only the last 10,000 signed steps used zero base and zero tangent weight.

| Signed steps | Continuous e₂ (mHa) |
|---:|---:|
| 11,000 | [20.718821101](results/diag_runs_C_continuous_phase1.json) |
| 23,500 | [17.852599495](results/diag_runs_C_continuous_phase2.json) |
| 34,000 | [16.320227700](results/diag_runs_C_continuous_phase3.json) |
| 45,500 | [15.268866238](results/diag_runs_C_continuous_phase4.json) |
| 55,500 | [14.755008905](results/diag_runs_C_continuous_phase5.json) |
| After gap correction | [14.762633064](results/diag_runs_C_continuous_gap_corrected.json) |

**R9 screening miss.** The gap-corrected continuous value exceeded 14.5 mHa by 0.262633 mHa. This closed the 9/127/48 locking and 48→45 continuation gate. It does not exclude other R9 fits.

The [7-bit nearest-grid control](runs/C/screen/candidates/direct/dfthc_math.json) gave e₁ = 123.069200111 mHa, e₂ = 308.193051744 mHa, Λ = 284.919377372, gap = 6.418131804454, and λ_eff = 60.134082012. It used the native tree and dual offsets without SHL or an endgame. This negative control measures direct rounding only.

The optional 11/127/36 bridge was left unmeasured because the mandatory GPU work exhausted the target window. The preparation model gives T_nl of 6,341 at that shape versus 6,439 at 11/127/37. That difference is shape arithmetic only.

## Verification and limits

The official input, shift, reference and evaluator hashes are pinned in [RESULTS.json](RESULTS.json). The reference array cache contains only the byte-checked result of the official FCIDUMP loader. Both sign frames were checked against all gates, including the λ_eff cap. Each M16 mixed count was zero.

Collected 86 isolated CPU receipts (86 distinct process IDs). CUDA was hidden with CUDA_VISIBLE_DEVICES=-1 and Torch was absent in every reader. The peak sampled device use was 1125 MiB and the peak reserved Torch allocator was 900 MiB. Maximum worker RSS was 1,247,813,632 bytes and maximum CPU helper RSS was 382,738,432 bytes. These are individual peaks. The pilot caps the GPU process working set at 1,190 MiB and the main verification reader at 365 MiB. CPU fits shrink their working set to 56 MiB during verification.

An external process occupied the GPU at initial preflight and exited before the pilot started. Another external test process overlapped part of the refined run. No external process was stopped. The first aligned GPU launch failed before fitting due to a tensor axis mismatch. The corrected run restarted from the original cold state, and its conditional prices were checked against the independent FP64 calculation. See [devices.csv](devices.csv) and [the final device receipt](gpu_final.csv).

The [official preparation-model breakdown](results/costs.json) assumes five angles per loader and a width limit of 128. No inferred loader savings are counted as measured costs. [Reproduction notes](REPRODUCE.md) document the local replay.
