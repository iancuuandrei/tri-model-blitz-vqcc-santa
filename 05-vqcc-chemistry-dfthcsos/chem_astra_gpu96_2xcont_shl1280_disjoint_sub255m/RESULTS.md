# FeMoCo76o113e · Astra 96

**PROJECTED · 262,081,105.20** on the locally verified arms/B2close table. This is 5,396,717.54 (2.0176%) below the historical incumbent. The sub-260M target was missed. The sub-253M stretch target was missed.

**VERIFIED ·** At 11/127/37, the unmodified angle-word evaluator returned e₁ 19.932032644 mHa, e₂ 19.991423785 mHa, Λ 283.240681396537, E_gap 3.914912000000 and λ_eff 46.929714989624. The independent raw parse exactly reproduced all recorded metrics. The error margins to 20 mHa are 0.067967 and 0.008576 mHa respectively.

The actual 15 symbolic traces use 3,675 CCX per pass. The local score model gives (6,439 + 2 × 3,675) × 405 × 46.929714989624. Every traced load was checked on 1,473 valid addresses in both directions. Each decoder covered 44,190 directed cases. There were 90 rejections in 90 mutations, peak width 128, no Z_POW and zero HMR phase or scratch residual. See [the trace index](proof_best.json), [the fresh CPU replay](independent_best.json) and [the exported table](best_submission.npz).

The winning follower positions are B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 L12 · B12 L12 · B14 L12. The measured CCX counts in B0 through B14 order are 282, 271, 271, 270, 237, 237, 270, 237, 237, 271, 183, 271, 183, 272, 183. At this exact normalization and shape, a sub-260M score requires at most 3,620 CCX. The remaining gap is 55 CCX. Reaching the nominal 3,668 CCX for this placement would still miss the target.

On the same words, [copy scaling](arms/B2close/report.json) reduced λ_eff from 46.961603160 to 46.957323708. The final coefficient and offset fit reached 46.929714990, above the proposed 46.916–46.921 range. The 132-CCX terminal was realized in B3fit and B3joint. Their whole-table scores exceeded the score of the three-L12 design.

The table SHA-256 is `2de22fd7c36f589ce0089cb281d524e3748f84c6a102ab9ef8026119c13a98e6`. The angle-word SHA-256 is `c1a6db1538ac29f8d702949f8a65482da3418a24686ea47f106f17680b836bd7`.

**CERTIFIED · Historical reference only.** The three supplied #89 verification records report PASS and 267,477,822.73494348 with 3,817 CCX/pass. Their file digests are identical. [Reference pins](references96.json) identify the source files. This local run did not perform official assessment, submit work or launch cloud resources.

## Continuous depth · VERIFIED

The #83 refined manifest, all source arrays and the #95 signed branch were hash-checked. The 77k receipt matched exactly when recomputed. The new 60k continuation preserved L-BFGS memory between snapshots and used β = 10⁻⁵, γ = 0 and signed W. The table gives CPU vector results after gap retraction and 140 copy rotations.

A second [raw vector replay](raw_vectors96.json) reconstructed 28 saved continuous and locking endpoints. Every field returned by evaluate_dfthc_vectors was identical to its original receipt.

| Steps | e_c (mHa) | Λ | E_gap | λ_eff | Drop (mHa) |
|---:|---:|---:|---:|---:|---:|
| 77,000 | 11.952347996 | 283.127872400 | 3.914912000 | 46.920303435 | — |
| 92,000 | 11.597665394 | 283.146273079 | 3.914912000 | 46.921838716 | 0.354683 |
| 107,000 | 11.344202623 | 283.149026864 | 3.914912000 | 46.922068477 | 0.253463 |
| 122,000 | 11.171346803 | 283.145689646 | 3.914912000 | 46.921790037 | 0.172856 |
| 137,000 | 11.055469768 | 283.129269063 | 3.914912000 | 46.920419969 | 0.115877 |

The 60k extension recovered 20.6352 mHa². Marginal gains decreased at each 15k interval. The 122k and 127k results (11.171347 and 11.120341 mHa) bracket the 124k budget for which the three forecasts were 11.41, 11.65 and 11.99 mHa. Both measurements beat all three values. No 124k sample was taken. Five points from one trajectory cannot identify a long-run error floor.

| State | γ in final segment | e_c (mHa) | 64-wave e₂ (mHa) |
|---|---:|---:|---:|
| k137 | 0 | 11.055470 | 20.157684 |
| k137reset | 0 | 11.060445 | 20.102193 |
| k137flat | 8.0319e-06 | 15.720788 | 22.704765 |
| k147flat | 8.0319e-06 | 15.783980 | 22.560556 |

The paired 137k reset and flat runs share the 127k checkpoint and both reset optimizer history. The 147k polish starts at the uninterrupted 137k state. Both long schedules used the winning reset state, selected solely on unshifted probe e₂ before the main lock trials.

## Matched 7-bit locking · VERIFIED

Both schedules use the same refined tree, physical 16-address sign gauge at readback and β. The 1,144-wave pilot used 984 waves through 11,182 locked entries and 160 more to closure. It spent 113,808 steps on the first segment versus 30,480 for SHL320 (3.73×). The full runs accepted 127,178 and 37,720 steps respectively. The early schedule took 19.69 minutes versus 5.59 on this laptop. This comparison varies wave spacing and compute together.

| Locked | #83 fit | 320 wave | 320 fit | 320 CPU e₂ | Early wave | Early fit | Early CPU e₂ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 332 | 12.613896 | 60 | 11.576447 | 11.662881 | 240 | 11.441700 | 11.529058 |
| 1,072 | 13.504096 | 120 | 13.050097 | 13.126666 | 488 | 12.641855 | 12.720545 |
| 3,462 | 15.478507 | 180 | 14.620207 | 14.688416 | 736 | 14.063214 | 14.134661 |
| 11,182 | 18.220248 | 240 | 17.207614 | 17.266142 | 984 | 16.880944 | 16.940570 |
| 25,008 | 18.673103 | 270 | 17.690782 | 17.747540 | 1044 | 17.395753 | 17.453540 |
| 104,775 | 18.965377 | 320 | 17.954744 | 18.010877 | 1144 | 17.668574 | 17.725830 |

All errors are mHa. Fit denotes the dual-shifted target used in #83's original ledger. CPU e₂ denotes the original unshifted two-body error. Intermediate vector measurements keep still-unlocked coordinates continuous. At 11,182 entries, the 17.6 fit gate passed in both runs. The measured early-wave advantage on this target was 0.326670 mHa.

Headroom is 400 − e₂² in mHa². The old first grid retained 38.3098. The deeper SHL320 grid retained 75.6083, a gain of 37.2985 over the historical first grid. The denser grid retained 85.7949, an additional 10.1866. Its excess squared error relative to the selected continuous state was 94.9586% of the matched baseline. The measured wave gain falls short of the projected 20–47 mHa². The comparison with #83 also includes the change in the continuous optimization path.

Relock 2 and focus produced 17.808517 and 17.807531 mHa. The endgame started from SHL1280_early. The best passing joint refit gave 17.639197 mHa and 88.8587 mHa², a gain of 41.3136 over the earlier endgame at 18.773781 mHa. Passing each two-body checkpoint alone does not establish one-body or loader feasibility.

## Disjoint followers · VERIFIED measurements and PROJECTED scores

Each B index denotes a follower from the immediately preceding packet. Adjacent runs have at most two links. The rank checks apply to the XOR across a transition. L12 denotes the rank-16 bank constraint with three four-address checks. The local d80 mask uses L16 = 8. Every table covers the one-body prefix and mixed bank with zero bank exemptions. The 132-CCX precedent passed on 42 copies, while the earlier 37-copy measurement missed. New tables here all have 37 copies.

The lowest projection from the selected deep grid was 262,081,105.20 in B2close. The export compares every independently replayed passing grid, including the separately labeled SHL320 controls.

Of 55 completed arm and control results, 19 passed the chemistry checks. The final terminal-functional search on the leading grid tested 7 ordinary leaders and saved 2 CCX per pass. The ranked rows below include those savings.

### Selected deep grid

| Run | Followers | e₁ | e₂ | λ_eff | CCX | Projected score |
|---|---|---:|---:|---:|---:|---:|
| [B2close](arms/B2close/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 L12 · B12 L12 · B14 L12 | 19.932033 | 19.991424 | 46.929715 | 3675 | 262,081,105.20 |
| [B2wdeep](arms/B2wdeep/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 L12 · B12 L12 · B14 L12 | 19.929655 | 19.982691 | 46.932111 | 3677 | 262,170,517.86 |
| [B1sixdeep](arms/B1sixdeep/config.json) | B3 m22 · B4 m22 · B6 m22 · B7 m22 · B9 m22 · B10 m22 · B12 L12 · B14 L12 | 19.925592 | 19.928689 | 46.931273 | 3707 | 263,306,263.06 |
| [B1sixfit](arms/B1sixfit/config.json) | B3 m22 · B4 m22 · B6 m22 · B7 m22 · B9 m22 · B10 m22 · B12 L12 · B14 L12 | 19.923612 | 19.951165 | 46.932231 | 3707 | 263,311,638.92 |
| [A1fit](arms/A1fit/config.json) | B4 m20 · B5 m20 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 19.932609 | 19.535209 | 46.926541 | 3734 | 264,306,001.34 |
| [B1fit](arms/B1fit/config.json) | B4 m20 · B6 m20 · B8 m20 · B10 m20 · B12 L12 · B14 L12 | 19.939675 | 19.687510 | 46.931279 | 3735 | 264,370,701.67 |
| [A2ninefit](arms/A2ninefit/config.json) | B2 m22 · B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 19.949622 | 19.931011 | 46.931064 | 3740 | 264,559,558.19 |
| [B1plusfit](arms/B1plusfit/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m22 · B12 L12 · B14 L12 | 19.941701 | 19.698246 | 46.929685 | 3743 | 264,665,823.26 |
| [A2fit](arms/A2fit/config.json) | B1 m22 · B2 m22 · B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m22 · B11 m22 · B13 m22 · B14 m22 | 19.859230 | 19.994964 | 46.933661 | 3745 | 264,764,278.93 |
| [B3fit](arms/B3fit/config.json) | B4 m22 · B6 m22 · B8 m20 · B10 m20 · B12 m20 · B14 d80 | 19.949787 | 19.942201 | 46.927495 | 3753 | 265,033,588.55 |
| [A2wdeep](arms/A2wdeep/config.json) | B1 m22 · B2 m22 · B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m22 · B11 m22 · B13 m22 · B14 m22 | 19.966842 | 19.990015 | 46.994304 | 3744 | 265,068,317.68 |
| [B3joint](arms/B3joint/config.json) | B4 m22 · B6 m22 · B8 m20 · B10 m20 · B12 m20 · B14 d80 | 19.965409 | 19.998762 | 46.949015 | 3754 | 265,193,152.45 |
| [B1mixsw](arms/B1mixsw/config.json) | B4 m22 · B6 m22 · B8 m20 · B10 m20 · B12 L12 · B14 L12 | 19.952672 | 19.312635 | 46.925773 | 3763 | 265,403,961.92 |
| [A1softw](arms/A1softw/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m22 · B11 m22 · B13 m22 · B14 m22 | 19.988699 | 19.954845 | 46.925988 | 3808 | 267,115,628.71 |
| [A0w](arms/A0w/config.json) | B4 m20 · B6 m20 · B8 m20 · B10 m20 · B12 m20 · B14 m20 | 19.957538 | 18.724311 | 46.928492 | 3828 | 267,890,122.36 |
| [A0](arms/A0/config.json) | B4 m20 · B6 m20 · B8 m20 · B10 m20 · B12 m20 · B14 m20 | 29.888354 | 29.016237 | 47.078522 | — | Miss |
| [A1](arms/A1/config.json) | B4 m20 · B5 m20 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 27.951252 | 28.455248 | 47.060717 | — | Miss |
| [A1mixr](arms/A1mixr/config.json) | B4 m22 · B5 m22 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 27.674089 | 27.702438 | 47.032608 | — | Miss |
| [A1mixrw](arms/A1mixrw/config.json) | B4 m22 · B5 m22 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 20.215208 | 19.849121 | 46.966214 | — | Miss |
| [A1soft](arms/A1soft/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m22 · B11 m22 · B13 m22 · B14 m22 | 25.130860 | 26.649376 | 47.021748 | — | Miss |
| [A1w](arms/A1w/config.json) | B4 m20 · B5 m20 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 20.334539 | 20.250551 | 46.957227 | — | Miss |
| [A2](arms/A2/config.json) | B1 m22 · B2 m22 · B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m22 · B11 m22 · B13 m22 · B14 m22 | 30.074406 | 30.569015 | 47.100599 | — | Miss |
| [A2mix](arms/A2mix/config.json) | B1 m22 · B2 m22 · B4 m22 · B5 m22 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 31.856693 | 23.295205 | 46.979563 | — | Miss |
| [A2nine](arms/A2nine/config.json) | B2 m22 · B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 20.304495 | 20.421970 | 46.964406 | — | Miss |
| [A2w](arms/A2w/config.json) | B1 m22 · B2 m22 · B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m22 · B11 m22 · B13 m22 · B14 m22 | 23.517882 | 21.394828 | 47.010522 | — | Miss |
| [A3](arms/A3/config.json) | B2 m18 · B4 m18 · B6 m18 · B8 m18 · B10 m18 · B12 m18 · B14 m18 | 30.472396 | 30.267600 | 47.155053 | — | Miss |
| [A3w](arms/A3w/config.json) | B2 m18 · B4 m18 · B6 m18 · B8 m18 · B10 m18 · B12 m18 · B14 m18 | 25.111359 | 22.406533 | 46.993445 | — | Miss |
| [A3wide](arms/A3wide/config.json) | B2 m16 · B4 m16 · B6 m16 · B8 m16 · B10 m16 · B12 m16 · B14 m16 | 42.282917 | 28.014185 | 47.207438 | — | Miss |
| [B1](arms/B1/config.json) | B4 m20 · B6 m20 · B8 m20 · B10 m20 · B12 L12 · B14 L12 | 30.813368 | 29.562142 | 47.128261 | — | Miss |
| [B1mixs](arms/B1mixs/config.json) | B4 m22 · B6 m22 · B8 m20 · B10 m20 · B12 L12 · B14 L12 | 28.108171 | 27.888363 | 47.078935 | — | Miss |
| [B1plus](arms/B1plus/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m22 · B12 L12 · B14 L12 | 20.230992 | 20.115144 | 46.964934 | — | Miss |
| [B1s](arms/B1s/config.json) | B4 m20 · B6 m20 · B8 m20 · B10 m20 · B12 L12 · B14 L12 | 25.663664 | 19.513503 | 46.937903 | — | Miss |
| [B1six](arms/B1six/config.json) | B3 m22 · B4 m22 · B6 m22 · B7 m22 · B9 m22 · B10 m22 · B12 L12 · B14 L12 | 23.521118 | 21.117389 | 46.983357 | — | Miss |
| [B1w](arms/B1w/config.json) | B4 m20 · B6 m20 · B8 m20 · B10 m20 · B12 L12 · B14 L12 | 22.517515 | 20.179345 | 46.974914 | — | Miss |
| [B2](arms/B2/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 L12 · B12 L12 · B14 L12 | 31.940542 | 29.635305 | 47.122973 | — | Miss |
| [B2extra](arms/B2extra/config.json) | B2 m22 · B4 m20 · B5 m20 · B7 m20 · B8 m20 · B10 L12 · B12 L12 · B14 L12 | 30.577554 | 23.437086 | 46.953088 | — | Miss |
| [B2four](arms/B2four/config.json) | B3 m22 · B4 m22 · B6 m22 · B8 L12 · B10 L12 · B12 L12 · B14 L12 | 33.372329 | 23.191452 | 46.931951 | — | Miss |
| [B2grade](arms/B2grade/config.json) | B3 m20 · B4 m20 · B6 m18 · B8 m18 · B10 L12 · B12 L12 · B14 L12 | 29.940492 | 23.213104 | 46.963126 | — | Miss |
| [B2tight](arms/B2tight/config.json) | B3 m22 · B4 m22 · B6 m20 · B8 L12 · B10 L12 · B12 L12 · B14 L12 | 28.586617 | 23.133453 | 47.055934 | — | Miss |
| [B2w](arms/B2w/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 L12 · B12 L12 · B14 L12 | 25.491808 | 20.756116 | 46.935820 | — | Miss |
| [B3](arms/B3/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 L12 · B12 L12 · B14 d80 | 38.081579 | 33.165543 | 47.263851 | — | Miss |
| [B3four](arms/B3four/config.json) | B3 m20 · B4 m20 · B6 m20 · B8 L12 · B10 L12 · B12 L12 · B14 d80 | 44.326463 | 30.945743 | 47.337520 | — | Miss |
| [B3mixs](arms/B3mixs/config.json) | B4 m22 · B6 m22 · B8 m20 · B10 m20 · B12 m20 · B14 d80 | 19.945494 | 20.291354 | 46.959752 | — | Miss |
| [B3w](arms/B3w/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 L12 · B12 L12 · B14 d80 | 31.825973 | 24.208531 | 46.952902 | — | Miss |

### SHL320 development controls

| Run | Followers | e₁ | e₂ | λ_eff | CCX | Projected score |
|---|---|---:|---:|---:|---:|---:|
| [A1fixed](development/A1fixed/config.json) | B4 m22 · B5 m22 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 19.985225 | 19.806496 | 46.932483 | 3745 | 264,757,632.69 |
| [B1fixed](development/B1fixed/config.json) | B4 m22 · B6 m22 · B8 m20 · B10 m20 · B12 L12 · B14 L12 | 19.986502 | 19.772294 | 46.932907 | 3746 | 264,798,042.35 |
| [A1soft](development/A1soft/config.json) | B4 m22 · B5 m22 · B7 m22 · B8 m22 · B10 m22 · B11 m22 · B13 m22 · B14 m22 | 19.969311 | 19.836823 | 46.932600 | 3808 | 267,153,265.75 |
| [A0](development/A0/config.json) | B4 m20 · B6 m20 · B8 m20 · B10 m20 · B12 m20 · B14 m20 | 19.991634 | 19.966056 | 46.931234 | 3816 | 267,449,603.52 |
| [A1mixr](development/A1mixr/config.json) | B4 m22 · B5 m22 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 20.677611 | 19.833509 | 46.935716 | — | Miss |
| [A1mixs](development/A1mixs/config.json) | B4 m22 · B5 m22 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 23.515257 | 19.857353 | 46.937110 | — | Miss |
| [A1r](development/A1r/config.json) | B4 m20 · B5 m20 · B7 m20 · B8 m20 · B10 m20 · B11 m20 · B13 m20 · B14 m20 | 22.915643 | 20.210810 | 46.931825 | — | Miss |
| [A3six](development/A3six/config.json) | B4 m18 · B6 m18 · B8 m18 · B10 m18 · B12 m18 · B14 m18 | 25.798567 | 21.073421 | 46.932052 | — | Miss |
| [B1mixs](development/B1mixs/config.json) | B4 m22 · B6 m22 · B8 m20 · B10 m20 · B12 L12 · B14 L12 | 20.947720 | 19.882910 | 46.955346 | — | Miss |
| [B3mixs](development/B3mixs/config.json) | B4 m22 · B6 m22 · B8 m20 · B10 m20 · B12 m20 · B14 d80 | 26.529832 | 21.042573 | 46.932343 | — | Miss |
| [B3short](development/B3short/config.json) | B4 m20 · B6 m20 · B8 m20 · B10 m20 · B12 m20 · B14 d80 | 23.521647 | 22.243485 | 46.983210 | — | Miss |

All physical passes have a raw CPU receipt and a full trace replay. Misses have no score. The recipe counts in [RESULTS.json](RESULTS.json) are planning estimates. The tables above use emitted gates only. Some nominal scores in the brief used fewer leaders than the placements require. For example, four ordinary rank-22 followers and three L12 followers leave eight leaders. Their nominal total is 281 + 7 × 270 + 4 × 237 + 3 × 183 = 3,668 CCX.

The lowest-error endgame weights had λ_eff = 46.990170. On the first ten configurations the one-body adjustment frequently degraded both errors. The w suffix marks a controlled repeat with identical projected words, starting further optimization with a coefficient fit at λ_eff = 46.927684 and e₂ = 17.683519 mHa on the very same base grid. The remaining configurations use that handoff directly. The per-row coefficient_anchor field in RESULTS.json records it. Those repeats isolate an initialization decision on the dense grid. Their initial projection, one-body sweeps and final readbacks are stored separately.

The r variant optimizes the order of commuting rotations with a stiffness-based bit allocation model. The s variant also screens parity matrices with complementary subspaces on pairs of lanes. Each two-node code uses an exact ten-word cost minimization for a chosen syndrome. For two-link islands the three five-word prices are minimized over their shared free syndrome. Row assignment, choice of code, L12 lists, local masks and angular polishing remain heuristic. The tests establish feasible tables and measured misses without proving optimality.

In the SHL320 controls, A1fixed and B1fixed continue A1mixr and B1mixs respectively. Close one-body misses sometimes stalled at an eigenvalue-assignment change. The recovery follows one fixed assignment during optimization and ranks the actual unrestricted assignment along the path. Official readback always recomputes the original assignment. Copy scaling preserves all words. A subsequent fixed-word fit can lower λ_eff further. This is separate from changing the number of CCX.

### Joint recovery and limits

The continuation solver prices both chemistry errors during discrete row updates and keeps the selected parity rules. A second search gives the softest angles a longer sweep before one-body recovery. Passing continuations are listed above after copy scaling and any accepted fixed-word coefficient fit. The table below gives intermediate misses before any further recovery. Its nominal costs are projections. The full set of intermediate receipts is in the continuations section of [RESULTS.json](RESULTS.json).

The three-L12 B2fit trajectory first stopped at e₂ = 20.000568 mHa. A discrete sweep and fixed-assignment continuation from step3.npz restored feasibility, then copy scaling and a fixed-word fit produced B2close. The separate B2wdeep continuation from the same initial grid also passed. Four L12 followers missed in B2fourdeep and B2tightfit. The terminal substitution in B3wdeep also missed. These limits apply to the tested search budgets.

| Attempt | Nominal CCX | e₁ (mHa) | e₂ (mHa) |
|---|---:|---:|---:|
| [A3wfit](extensions/A3wfit/best.json) | 3690 | 19.472510 | 21.111089 |
| [B2extrafit](extensions/B2extrafit/best.json) | 3595 | 19.851667 | 22.716037 |
| [B2fit](extensions/B2fit/best.json) | 3668 | 19.403787 | 20.000568 |
| [B2fourdeep](extensions/B2fourdeep/best.json) | 3614 | 19.596873 | 21.508692 |
| [B2gradefit](extensions/B2gradefit/best.json) | 3608 | 20.094621 | 23.019546 |
| [B2tightfit](extensions/B2tightfit/best.json) | 3604 | 19.465369 | 21.552902 |
| [B3wdeep](extensions/B3wdeep/best.json) | 3617 | 19.504040 | 22.294464 |

## Decision and resource limits

**GO for later 3/3 certification.** The rule uses an independently replayed passing table with a projected score below 265M. The local proof is symbolic. Binary generation and official scoring remain outside this run.

**GO for a controlled Colab scaling test.** The depth gate, 11,182-word gate and combined target are the decision criteria in [colab_ready_v8.json](colab_ready_v8.json). The independent wave forecast overshot the observed gain. Repeat paired seeds and retain a matched wave control at each depth. Throughput on A100 or H100 and the outcome of a 250k–500k fit remain unmeasured.

One GPU trainer ran at a time. Peak sampled GPU usage was 938 MiB. Peak recorded process working set was 1034.007812 MiB. [The final device sample](gpu_final.csv) reports 0 MiB. CPU readers used separate single-threaded interpreters with CUDA hidden. [Reproduction details](REPRODUCE.md) include source provenance and the fitted-grid limitations.
