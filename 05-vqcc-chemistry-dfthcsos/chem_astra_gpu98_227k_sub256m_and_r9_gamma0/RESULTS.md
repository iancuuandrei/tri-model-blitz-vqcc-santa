# Astra 98 · FeMoCo76o113e

**260,801,819.04 projected** at 3,639 CCX per pass. The local raw-FCIDUMP replay and both symbolic decoders passed. The difference from the #96 projection of 262,081,105.20 is -1,279,286.16 (-0.4881%). The sub-259M target was missed. The sub-254M stretch target was missed.

**N1final** came from the new 227k grid. Its followers are B4 m20 · B5 m20 · B7 m20 · B8 m20 · B10 L12 · B12 L12 · B14 L12. Actual costs from B0 through B14 are 283, 271, 271, 271, 227, 227, 271, 227, 227, 272, 183, 271, 183, 272, 183. The score uses (6,439 + 2 × 3,639) × 405 × 46.945768661773. The 405 factor is distinct from loader width.

On the [export](best_submission.npz), the [fresh CPU receipt](independent_best.json) reproduced the complete evaluator dictionary exactly. e₁ = 19.961023485921 mHa, e₂ = 19.996646138330 mHa, Λ = 283.433156507020, E_gap = 3.914911999997 Ha, λ_eff = 46.945768661773. The margins to 20 mHa are 0.038976514 and 0.003353862 mHa.

The [trace index](proof_best.json) covers 15 loaders and 1,473 valid addresses in both directions. Each decoder performed 44,190 directed checks. All 90 of 90 mutations were rejected. Peak width was 128 with zero Z_POW, phase residual, or scratch residual. No official certification, binary circuit generation, upload, or cloud run was performed.

Table SHA-256 `2221ab4ab9bbf6bdb199cb825737fa24f282ba0f8ec577ac9c97224b6dc361b3`  
Word SHA-256 `b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd`

## Decision

The best fully replayed 227k candidate was N1final at 3,639 CCX and 260,801,819.04 projected. The best new recovery on the #96 grid was PH1reorderfit at 3,656 CCX and 261,344,771.36. The 227k result saved 542,952.32 against that control. The unconstrained postfit e₂ fell by 0.219161 mHa between the two grids. Both the optimization depth and the eventual constraints changed.

At the selected normalization, sub-259M requires at most 3,591 CCX. The measured difference from that limit is +48 CCX. The nominal B2 and mixed B3 candidates each require 3,595 CCX before word-specific overhead. The H2 six-regular layout has seven ordinary batches including B0, giving 281 + 6 × 270 + 2 × 237 + 4 × 227 + 2 × 183 = 3,649 nominal CCX.

| Primary family | Best selected max(e₁, e₂) (mHa) | Run | Best compiled CCX |
|---|---:|---|---:|
| H1 | 19.927627 | H1rightfit | 3639 |
| H2 | 21.139558 | H2sixfit | — |
| H3 | 22.380621 | H3safescreen | — |
| H4 | 21.357883 | H4fit | — |
| H5 | 19.877287 | H5fit | 3704 |

The family summary compares saved initial-run selections and continuation endpoints on the new grid. Error and CCX minima may come from different tables. Full cost evidence requires a passing table. For H5fit, B10 cost 218 CCX. The B6 and B8 m18 followers in H5pairfit also cost 218 each, one above the estimate.

## Winning trajectory

The successful all-m20 trial started with the new 227k reset grid. The search used seed 966, six assignment cycles, one start, 39 discrete sweeps and the imp8 edge ordering with seven exchange sweeps. It let terminal and regular rotations trade positions subject to the original tree dependencies. After the first six fixed-assignment cycles, the solver reopened the L12 parity groups, refit W block by block and restored the one-body solution twice. The final normalization search kept every angle word fixed.

| Stage | e₁ (mHa) | e₂ (mHa) | λ_eff | Chemistry |
|---|---:|---:|---:|---|
| [Standard H1 assignment](arms/H1/result.cpu.json) | 28.854654158 | 22.288457213 | 47.059959676 | Miss |
| [Joint edge ordering](arms/H1allordered/result.cpu.json) | 30.767126392 | 20.590147074 | 46.936085153 | Miss |
| [Six fixed-assignment cycles](extensions/H1allorderedfit/best.json) | 19.749198662 | 20.176858430 | 47.050534441 | Miss |
| [Two-body relaxation](extensions/N1final/relaxed.cpu.json) | 39.424221988 | 19.538729677 | 47.824841092 | Miss |
| [First restored fit](extensions/N1final/step0.cpu.json) | 19.743248216 | 20.084022536 | 46.935739634 | Miss |
| [Second restored fit](extensions/N1final/step1.cpu.json) | 19.847702348 | 19.966658482 | 46.972681706 | Pass |
| [Copy scaling](arms/N1final/result.cpu.json) | 19.968454355 | 19.980885603 | 46.970215125 | Pass |
| [Final fixed-word fit](independent_best.json) | 19.961023486 | 19.996646138 | 46.945768662 | Pass |

All four m20 followers cost 227 CCX each. The three L12 followers cost 183 each. The initial full trace used 3,645 CCX. The final leader search saved 6 more, leaving 11 CCX above the nominal 3,628. All nine passing promoted tables received independent chemistry and two-decoder replay.

## Continuous 11/127/37

| Label | Added steps | CPU e_c (mHa) | λ_eff | E_gap (Ha) |
|---:|---:|---:|---:|---:|
| [137k](runs/start137/cpu.json) | 0 | 11.055469768247 | 46.9204199687 | 3.9149120000 |
| [152k](runs/depth/k152/cpu.json) | 15,000 | 10.982699518647 | 46.9205182058 | 3.9149120000 |
| [167k](runs/depth/k167/cpu.json) | 30,000 | 10.929367922156 | 46.9206592712 | 3.9149120000 |
| [182k](runs/depth/k182/cpu.json) | 45,000 | 10.883600652793 | 46.9208850153 | 3.9149120000 |
| [197k](runs/depth/k197/cpu.json) | 60,000 | 10.850904099874 | 46.9211607997 | 3.9149120000 |
| [212k](runs/depth/k212/cpu.json) | 75,000 | 10.826101711544 | 46.9210616148 | 3.9149120000 |
| [227k](runs/depth/k227/cpu.json) | 90,000 | 10.797547815249 | 46.9206515891 | 3.9149120000 |

Starting state SHA-256 `f3a9915bb4bba99db8f98992def6aa5ec87070e1eee95856c5befe65c47b65d4`. The uninterrupted +90,000 steps gained 5.636373 mHa². All new continuous solves used signed W, β = 10⁻⁵ and γ = 0. Readback follows gap retraction and 140 copy rotations.

The 217k point was 10.817693177675 mHa. Restarting optimizer history there for 10,000 steps produced 10.801768738685 mHa. The 64-wave e₂ probes returned 19.942273647838 uninterrupted and 19.913925077527 reset. The lower probe selected [the lock input](probe_selection.json) at depth/k227reset.

## SHL1280 grid

The schedule consists of 984 early waves through 11,182 fixed angles and 160 closing waves. It accepted 127,178 steps. Fit measures the shifted objective. CPU e₂ uses the original two-body target. Partial checkpoints retain continuous coordinates on unlocked entries.

| Wave | Locked | Steps | Fit (mHa) | CPU e₂ (mHa) | #96 CPU e₂ | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 240 | 332 | 28,992 | 11.184944068 | 11.273908727 | 11.529057997 | -0.255149 |
| 488 | 1,072 | 57,264 | 12.351908110 | 12.432976131 | 12.720545388 | -0.287569 |
| 736 | 3,462 | 85,536 | 13.792793358 | 13.866238588 | 14.134660875 | -0.268422 |
| 984 | 11,182 | 113,808 | 16.655346527 | 16.715863947 | 16.940570377 | -0.224706 |
| 1044 | 25,008 | 118,608 | 17.169718675 | 17.228180555 | 17.453540236 | -0.225360 |
| 1144 | 104,775 | 127,178 | 17.428713863 | 17.486289189 | 17.725830092 | -0.239541 |

After the [joint refit](runs/endgame/report.json), joint0_1 gave e₂ = 17.420036102454 mHa with 96.542342 mHa² of headroom, a change of +7.683627 mHa² versus #96. Discrete recovery started from joint0_0 on identical words at λ_eff = 46.928718669776. The inherited comparison grid used λ_eff = 46.927684323110.

## Continuous 9/127/48

| Label | Added steps | CPU e_c (mHa) | λ_eff | E_gap (Ha) |
|---:|---:|---:|---:|---:|
| [62k](runs/start9/cpu.json) | 0 | 14.762633064491 | 46.9199400875 | 3.9149120000 |
| [77k](runs/depth9/k77/cpu.json) | 15,000 | 13.851799908181 | 46.9199877791 | 3.9149120000 |
| [92k](runs/depth9/k92/cpu.json) | 30,000 | 13.427230759428 | 46.9200009935 | 3.9149120000 |
| [107k](runs/depth9/k107/cpu.json) | 45,000 | 13.216521332866 | 46.9199770842 | 3.9149120000 |
| [122k](runs/depth9/k122/cpu.json) | 60,000 | 13.054224401022 | 46.9199728129 | 3.9149120000 |
| [137k](runs/depth9/k137/cpu.json) | 75,000 | 12.961047867728 | 46.9204964826 | 3.9149120000 |

**OPEN** with a threshold of ≤13.0 mHa. The final difference from the threshold was -0.038952132 mHa. 62k is the requested label. The source reports 7600 positive warm-up and 55500 signed steps. The last 10000 already used zero gamma. Starting state SHA-256 `b6432a28192acc6ca55cfead6e4721aee7215753533f3d70287157f51a0bdc77`.
The [R9 SHL320 probe](runs/R9SHL320/cpu.json) finished at 22.273566493883 mHa on 85,725 locked entries.


The 320-wave grid missed the two-body threshold by 2.273566494 mHa. R9 therefore cleared the continuous gate, while this seven-bit probe did not satisfy the grid test. The requested short campaign used SHL320 only. No longer R9 schedule or R9 loader score is inferred.

| Wave | Locked | Fit (mHa) | CPU e₂ (mHa) |
|---:|---:|---:|---:|
| 60 | 272 | 13.646831970 | 13.719400332 |
| 120 | 877 | 15.774244546 | 15.836868167 |
| 180 | 2,833 | 18.035158449 | 18.090143205 |
| 240 | 9,149 | 21.237076939 | 21.283754746 |
| 270 | 20,461 | 21.920451760 | 21.965813696 |
| 320 | 85,725 | 22.228831614 | 22.273566494 |

## Physical trials

Each B number denotes the right endpoint of a transition. A lower nominal CCX count is a search target only. The last two columns report complete symbolic counts and associated score projections where available. A failed trial shows the result at its tested budget. The [JSON receipt](RESULTS.json) includes the complete follower map and all extension results.

| Run | Base | Nominal | e₁ (mHa) | e₂ (mHa) | λ_eff | Gate | Actual | Projection |
|---|---|---:|---:|---:|---:|---|---:|---:|
| [N1final](arms/N1final/lambda/margin2.npz) | 227k | 3628 | 19.961023 | 19.996646 | 46.94576866 | Pass | 3639 | 260,801,819.04 |
| [N1mix](arms/N1mix/lambda/joint3.npz) | 227k | 3648 | 19.937944 | 19.954224 | 46.93169347 | Pass | 3660 | 261,521,934.05 |
| [H1orderedfit](arms/H1orderedfit/lambda/joint0.npz) | 227k | 3648 | 19.959163 | 19.994290 | 46.97560398 | Pass | 3660 | 261,766,620.76 |
| [H1rightfit](arms/H1rightfit/lambda/joint3.npz) | 227k | 3658 | 19.923189 | 19.927627 | 46.93260515 | Pass | 3683 | 262,401,368.68 |
| [H5fit](arms/H5fit/result.npz) | 227k | 3682 | 19.671841 | 19.877295 | 46.95334068 | Pass | 3704 | 263,315,977.89 |
| [H5pairfit](arms/H5pairfit/result.npz) | 227k | 3694 | 19.967581 | 19.975087 | 46.93388780 | Pass | 3722 | 263,891,181.57 |
| [H1](arms/H1/result.npz) | 227k | 3628 | 28.854654 | 22.288457 | 47.05995968 | Miss | — | — |
| [H1allordered](arms/H1allordered/result.npz) | 227k | 3628 | 30.767126 | 20.590147 | 46.93608515 | Miss | — | — |
| [H1mix](arms/H1mix/result.npz) | 227k | 3648 | 26.327623 | 20.950510 | 46.96973544 | Miss | — | — |
| [H1ordered](arms/H1ordered/result.npz) | 227k | 3648 | 25.281870 | 21.184827 | 46.99317464 | Miss | — | — |
| [H1right](arms/H1right/result.npz) | 227k | 3658 | 26.784291 | 20.318512 | 46.93578605 | Miss | — | — |
| [H2](arms/H2/result.npz) | 227k | 3595 | 33.941340 | 21.947085 | 46.93702796 | Miss | — | — |
| [H2B3](arms/H2B3/result.npz) | 227k | 3595 | 30.839076 | 23.242092 | 46.98366122 | Miss | — | — |
| [H2lite](arms/H2lite/result.npz) | 227k | 3635 | 26.422173 | 21.632837 | 47.00429343 | Miss | — | — |
| [H2six](arms/H2six/result.npz) | 227k | 3649 | 25.817671 | 21.543507 | 47.00690511 | Miss | — | — |
| [H3](arms/H3/result.npz) | 227k | 3577 | 34.491648 | 23.766333 | 46.94544737 | Miss | — | — |
| [H3safe](arms/H3safe/result.npz) | 227k | 3617 | 31.350473 | 22.689232 | 47.05782971 | Miss | — | — |
| [H4](arms/H4/result.npz) | 227k | 3604 | 33.170337 | 21.510923 | 46.94003371 | Miss | — | — |
| [H4full](arms/H4full/result.npz) | 227k | 3584 | 39.744542 | 21.289583 | 46.93080308 | Miss | — | — |
| [H4safe](arms/H4safe/result.npz) | 227k | 3614 | 29.314964 | 23.063200 | 47.05295720 | Miss | — | — |
| [H5](arms/H5/result.npz) | 227k | 3682 | 23.423539 | 20.614840 | 46.98074770 | Miss | — | — |
| [H5pair](arms/H5pair/result.npz) | 227k | 3694 | 24.455437 | 20.555683 | 46.99599918 | Miss | — | — |
| [PH1reorderfit](arms/PH1reorderfit/lambda/joint3.npz) | #96 | 3648 | 19.928204 | 19.966132 | 46.92718579 | Pass | 3656 | 261,344,771.36 |
| [PR1](arms/PR1/lambda/joint1.npz) | #96 | 3648 | 19.968576 | 19.994067 | 46.96705174 | Pass | 3665 | 261,909,180.86 |
| [PEright](arms/PEright/result.npz) | #96 | 3658 | 19.902061 | 19.993704 | 47.05013308 | Pass | 3684 | 263,096,580.94 |
| [PH1](arms/PH1/result.npz) | #96 | 3628 | 28.202972 | 21.568092 | 46.93399121 | Miss | — | — |
| [PH1mix](arms/PH1mix/result.npz) | #96 | 3648 | 27.798482 | 20.875011 | 46.93690949 | Miss | — | — |
| [PH1reorder](arms/PH1reorder/result.npz) | #96 | 3648 | 26.501311 | 20.304407 | 46.93298909 | Miss | — | — |
| [PH1right](arms/PH1right/result.npz) | #96 | 3658 | 28.005971 | 20.502719 | 46.93598821 | Miss | — | — |
| [PH1soft](arms/PH1soft/result.npz) | #96 | 3628 | 26.709643 | 22.123832 | 46.98056276 | Miss | — | — |
| [PH2](arms/PH2/result.npz) | #96 | 3595 | 31.801254 | 23.509187 | 46.95724629 | Miss | — | — |
| [PH2B3](arms/PH2B3/result.npz) | #96 | 3595 | 33.018027 | 22.778105 | 46.94673727 | Miss | — | — |
| [PH2lite](arms/PH2lite/result.npz) | #96 | 3635 | 28.210282 | 22.032577 | 47.02998033 | Miss | — | — |
| [PH2soft](arms/PH2soft/result.npz) | #96 | 3595 | 30.603947 | 22.577484 | 46.97440340 | Miss | — | — |
| [PH3soft](arms/PH3soft/result.npz) | #96 | 3617 | 32.334612 | 23.875361 | 46.99822772 | Miss | — | — |

### Additional recoveries

| Run | Design | Base | e₁ (mHa) | e₂ (mHa) | Gate |
|---|---|---|---:|---:|---|
| [H1allorderedfit](extensions/H1allorderedfit/best.json) | H1 | 227k | 19.749199 | 20.176858 | Miss |
| [H1fit](extensions/H1fit/best.json) | H1 | 227k | 19.748338 | 21.194462 | Miss |
| [H1mixfit](extensions/H1mixfit/best.json) | H1mix | 227k | 19.591533 | 20.150698 | Miss |
| [H1orderedfit](extensions/H1orderedfit/best.json) | H1mix | 227k | 19.301418 | 19.976033 | Pass |
| [H1rightfit](extensions/H1rightfit/best.json) | H1right | 227k | 17.421604 | 19.979628 | Pass |
| [H2B3screen](extensions/H2B3screen/best.json) | H2B3 | 227k | 22.085656 | 23.152730 | Miss |
| [H2fit](extensions/H2fit/best.json) | H2 | 227k | 20.836817 | 22.058378 | Miss |
| [H2litefit](extensions/H2litefit/best.json) | H2lite | 227k | 21.007565 | 21.346786 | Miss |
| [H2sixfit](extensions/H2sixfit/best.json) | H2six | 227k | 20.751986 | 21.139558 | Miss |
| [H3safescreen](extensions/H3safescreen/best.json) | H3safe | 227k | 22.002969 | 22.380621 | Miss |
| [H3screen](extensions/H3screen/best.json) | H3 | 227k | 22.997242 | 24.229394 | Miss |
| [H4fit](extensions/H4fit/best.json) | H4 | 227k | 21.226943 | 21.357883 | Miss |
| [H4fullscreen](extensions/H4fullscreen/best.json) | H4full | 227k | 23.678337 | 22.174822 | Miss |
| [H4safescreen](extensions/H4safescreen/best.json) | H4safe | 227k | 21.326202 | 22.715739 | Miss |
| [H5fit](extensions/H5fit/best.json) | H5 | 227k | 19.671841 | 19.877287 | Pass |
| [H5pairfit](extensions/H5pairfit/best.json) | H5pair | 227k | 19.677179 | 19.959780 | Pass |
| [N1all](extensions/N1all/best.json) | H1 | 227k | 19.902911 | 20.341378 | Miss |
| [N1cheaper](extensions/N1cheaper/best.json) | H1 | 227k | 19.967870 | 20.309114 | Miss |
| [N1final](extensions/N1final/best.json) | H1 | 227k | 19.847702 | 19.966658 | Pass |
| [N1joint](extensions/N1joint/best.json) | H1 | 227k | 19.671235 | 20.014930 | Miss |
| [N1mix](extensions/N1mix/best.json) | H1mix | 227k | 19.717863 | 19.941314 | Pass |
| [PE1](extensions/PE1/best.json) | H1mix | #96 | 19.945319 | 20.186237 | Miss |
| [PEright](extensions/PEright/best.json) | H1right | #96 | 19.902061 | 19.993704 | Pass |
| [PH1fit](extensions/PH1fit/best.json) | H1 | #96 | 19.678646 | 20.663047 | Miss |
| [PH1mixfit](extensions/PH1mixfit/best.json) | H1mix | #96 | 19.779418 | 20.231449 | Miss |
| [PH1mixsteady](extensions/PH1mixsteady/best.json) | H1mix | #96 | 19.808327 | 20.218943 | Miss |
| [PH1more](extensions/PH1more/best.json) | H1mix | #96 | 19.775400 | 20.122093 | Miss |
| [PH1reorderdeep](extensions/PH1reorderdeep/best.json) | H1mix | #96 | 19.190839 | 20.109800 | Miss |
| [PH1reorderfit](extensions/PH1reorderfit/best.json) | H1mix | #96 | 19.499855 | 19.933740 | Pass |
| [PH1rightfit](extensions/PH1rightfit/best.json) | H1right | #96 | 19.792413 | 20.000119 | Miss |
| [PH1softsteady](extensions/PH1softsteady/best.json) | H1 | #96 | 19.874195 | 21.259794 | Miss |
| [PH1steady](extensions/PH1steady/best.json) | H1 | #96 | 19.831166 | 20.562396 | Miss |
| [PH2B3fit](extensions/PH2B3fit/best.json) | H2B3 | #96 | 20.052602 | 22.448071 | Miss |
| [PH2fit](extensions/PH2fit/best.json) | H2 | #96 | 22.117529 | 23.302478 | Miss |
| [PH2litefit](extensions/PH2litefit/best.json) | H2lite | #96 | 21.088265 | 21.497507 | Miss |
| [PR1](extensions/PR1/best.json) | H1mix | #96 | 19.851072 | 19.985251 | Pass |

The B3 case uses three successive links. It allows eight common check bits on the first link and ten on the remaining links, minimizing over a free syndrome per row. The physical XORs are checked after every sweep. Whole-bank moves keep each L12 four-address check together. Their quadratic ranking omits some interactions between groups sharing W. A direct nonlinear objective check controls acceptance. The independent single-row experiment recomputes the actual eigenvalue assignment at each proposal and tracks the exact low-rank effect of gap retraction. The [weights-only diagnostic](diagnostic98.json) and internal shifted fits cannot establish table feasibility.

## Resources and evidence

Native Windows only. The [audit](audit98.json) records 938 MiB maximum device usage at logged samples, 762 MiB peak PyTorch reservation and 1034.0117 MiB maximum recorded per-process working set. Device sampling is discrete. [Final memory](gpu_final.csv) was 0 MiB. CPU scoring used separate CUDA-hidden interpreters with one BLAS thread. Both [vector replay](raw_vectors98.json) and [independent table replay](independent_best.json) reparse the molecular input. Source hashes, commands and scope are in [REPRODUCE.md](REPRODUCE.md).
