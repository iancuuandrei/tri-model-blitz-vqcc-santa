# Omega CPU co-training on FeMoCo76o113e

**Two (24,12) locks and a single (30,6) lock passed on both copy counts.** Two (22,12) locks, two (18,12) locks and a single (22,6) lock passed on 42 copies. Two (16,12) locks also passed after additional recovery. The lowest verified resource projection here is **275.991863M** from [T_37_1_30_6](receipts/T_37_1_30_6.json). Its 4,041 CCX per pass and λ_eff 46.9293706123 put it below the supplied 276.91M comparison. Neither 240M nor 195M was reached. No official salts or uploads were used.

[Best table](best_omega_cpu_table.npz) · [Chemistry and complete selected gate list index](best_omega_proof.json) · [Audit](audit.json) · [All measured rows](coupled_2lock_showdown.csv) · [Replay and trainer API](REPLAY85.md)

SHA-256 of the selected table is `dc9590e30029bdefb2945c750e83ee0ca8a9c09b58ac52285c6c8f01b0e7414d`.

## What broke the two-lock barrier

The unmodified 11/127/42 [base](receipts/submission_base_11_127_42.json) measured 16.594647 / 17.304366 mHa. The 11/127/37 [base](receipts/submission_base_11_127_37.json) measured 19.646619 / 18.967807 mHa. Each retained its own tree. The #79 comparison tree was hashed separately. Sign gauges use seed 6174, 16-row banks and zero mixed gauge. The last bank has a single legal row.

The joint D13+D14 permutation moved 977 rows between banks and 68 one-body rows in total. The [symmetry receipt](receipts/order_42_2_12_85_3.json) precedes any lock. The search considers swaps within all 127 destinations of each rho and all 76 one-body positions. It is a local permutation search, with no claim of factorial enumeration or global optimality.

Every error below comes from the unmodified official angle-word evaluator on the actual stored words, raw checked FCIDUMP and fixed shifts. Both errors must be at most 20 mHa, λ_eff at most 46.94, Λ above 49 and 3.914898 < E_gap ≤ 2Λ. Circuit width is the largest emitted loader register. System Q also includes state preparation. All chemistry and circuit claims are local to the recorded archives.

### Two L12 locks on the original 42-copy tree

| m | Frozen e₁ / e₂ | Joint e₁ / e₂ | Zero-word e₁ / e₂ | First soft e₁ / e₂ |
|---:|---:|---:|---:|---:|
| 24 | [22.599091 / 25.242632](receipts/ref_low24_02.json) | [15.630354 / 19.631099](receipts/A_42_2_24_12.json) | [57.104871 / 64.730232](receipts/B_42_2_24_12.json) | [29.038985 / 32.030241](receipts/C_42_2_24_12.json) |
| 22 | [21.759899 / 25.429019](receipts/F_42_2_22_12.json) | [16.877039 / 20.544272](receipts/A_42_2_22_12.json) | [54.125771 / 68.908132](receipts/B_42_2_22_12.json) | [26.756903 / 33.946538](receipts/C_42_2_22_12.json) |
| 18 | [26.280525 / 31.003301](receipts/F_42_2_18_12.json) | [21.940487 / 25.757093](receipts/A_42_2_18_12.json) | [59.454775 / 67.424051](receipts/B_42_2_18_12.json) | [31.824380 / 35.861291](receipts/C_42_2_18_12.json) |
| 16 | [29.098876 / 31.601666](receipts/ref_low16_02.json) | [24.681107 / 28.967056](receipts/A_42_2_16_12.json) | [61.743090 / 70.138045](receipts/B_42_2_16_12.json) | [34.835588 / 39.121228](receipts/C_42_2_16_12.json) |

The m=24 and m=16 frozen controls are the original #82 two-lock archives, re-evaluated here. For m=22 and m=18 I reproduced #82’s extension and recovery from its original paired tables and saved orders. The frozen quantity is D14. The common endpoint XOR can still change. The joint runs start independently from the #78 base. The zero-word control imposes zero at projection, then allows a shared word syndrome during common-XOR recovery. All these primary rows used the same recovery limits. The CSV gives the actual stops, including early line-search exits.

### Further recovery and soft-parity tests

| Experiment | e₁ / e₂ (mHa) | λ_eff | Λ | E_gap (Ha) | Locked CCX | Gate |
|---|---:|---:|---:|---:|---:|---|
| [A_42_2_24_12](receipts/A_42_2_24_12.json) | 15.630354 / 19.631099 | 46.929535936 | 283.238535011 | 3.914912000 | 236 236 | Pass |
| [CT_42_2_24_12](receipts/CT_42_2_24_12.json) | 15.762621 / 19.690843 | 46.929005075 | 283.232171416 | 3.914912000 | 236 236 | Pass |
| [RA_42_2_22_12](receipts/RA_42_2_22_12.json) | 16.260351 / 19.310703 | 46.929107008 | 283.233393314 | 3.914912000 | 225 225 | Pass |
| [A_42_2_18_12](receipts/A_42_2_18_12.json) | 21.940487 / 25.757093 | 46.930048768 | 283.244682549 | 3.914912000 | 201 201 | Miss |
| [X_42_2_18_12](receipts/X_42_2_18_12.json) | 18.334494 / 21.098970 | 46.935455252 | 283.309496571 | 3.914912000 | 195 195 | Miss |
| [RX_42_2_18_12](receipts/RX_42_2_18_12.json) | 15.848081 / 19.926461 | 46.932141586 | 283.269770788 | 3.914912000 | 195 195 | Pass |
| [CP_42_2_16_12](receipts/CP_42_2_16_12.json) | 24.295663 / 25.357003 | 46.946655711 | 283.443793679 | 3.914912000 | 183 183 | Miss |
| [X_42_2_16_12](receipts/X_42_2_16_12.json) | 21.311039 / 23.037352 | 46.940632448 | 283.371568833 | 3.914912000 | 183 183 | Miss |
| [RX_42_2_16_12](receipts/RX_42_2_16_12.json) | 17.785998 / 21.336711 | 46.933426595 | 283.285175744 | 3.914912000 | 183 183 | Miss |
| [ZRX_42_2_16_12](receipts/ZRX_42_2_16_12.json) | 22.041234 / 20.438413 | 46.934625484 | 283.299548663 | 3.914912000 | 183 183 | Miss |
| [V2_42_2_16_12](receipts/V2_42_2_16_12.json) | 19.620558 / 20.053837 | 46.933204528 | 283.282513535 | 3.914912000 | 183 183 | Miss |
| [V3_42_2_16_12](receipts/V3_42_2_16_12.json) | 20.534787 / 20.035791 | 46.936321478 | 283.319881753 | 3.914912000 | 183 183 | Miss |
| [V4_42_2_16_12](receipts/V4_42_2_16_12.json) | 19.800014 / 20.033668 | 46.935847177 | 283.314195339 | 3.914912000 | 183 183 | Miss |
| [V5_42_2_16_12](receipts/V5_42_2_16_12.json) | 19.641098 / 20.018017 | 46.934499215 | 283.298034858 | 3.914912000 | 183 183 | Miss |
| [V6_42_2_16_12](receipts/V6_42_2_16_12.json) | 20.444037 / 20.003427 | 46.935121909 | 283.305500173 | 3.914912000 | 183 183 | Miss |
| [V7_42_2_16_12](receipts/V7_42_2_16_12.json) | 20.428503 / 19.987385 | 46.935043184 | 283.304556360 | 3.914912000 | 183 183 | Miss |
| [V8_42_2_16_12](receipts/V8_42_2_16_12.json) | 19.672297 / 20.007789 | 46.935395672 | 283.308782275 | 3.914912000 | 183 183 | Miss |
| [V9_42_2_16_12](receipts/V9_42_2_16_12.json) | 19.657012 / 19.992561 | 46.934970702 | 283.303687383 | 3.914912000 | 183 183 | Pass |
| [VO_42_2_16_12](receipts/VO_42_2_16_12.json) | 20.396906 / 19.987385 | 46.935585257 | 283.311055192 | 3.914912000 | 183 183 | Miss |
| [V_42_2_16_12](receipts/V_42_2_16_12.json) | 20.681038 / 20.158417 | 46.940853555 | 283.374219961 | 3.914912000 | 183 183 | Miss |
| [A_37_2_24_12](receipts/A_37_2_24_12.json) | 16.263692 / 20.351446 | 46.926302926 | 283.199781024 | 3.914912000 | 244 244 | Miss |
| [RA_37_2_24_12](receipts/RA_37_2_24_12.json) | 15.941975 / 19.841776 | 46.924694149 | 283.180497666 | 3.914912000 | 236 236 | Pass |

At m=18, [RX_42_2_18_12](receipts/RX_42_2_18_12.json) reached e₂ 19.926461 mHa. It passed all chemistry gates.

At m=16, [V9_42_2_16_12](receipts/V9_42_2_16_12.json) reached e₂ 19.992561 mHa. It passed all chemistry gates.

A denotes joint projection and B the zero-word initialization. C adds four soft steps before projection. CT limits each step by curvature. RA adds a second W and offset solve plus 16 or 20 more discrete rounds. CP compares three global P bases and reopens every endpoint twice. X also reorders disjoint terminal triples. A leading R adds another refit. These extra runs have different budgets.

VO is an independent one-body repair of V7. It holds W and all 1,397 two-body rows fixed, reopens one-body words with common XOR moves, and takes damped Gauss–Newton steps on offsets tangent to the energy-gap constraint. Newton corrections restore the gap. This leaves e₂ invariant to numerical precision.

V2 continued V for 42 rounds with a higher one-body penalty. V3 independently started from V, updated both deltas twice in 32 rounds and finished with a 350-step copy rotation. V4 continued V2 for 26 rounds. V5 continued V3 for 40 rounds. V6 reopened the V4 deltas over 28 more rounds. V7 did the same for V5 over 25 rounds. V8 and V9 applied closing solves to V6 and V7 respectively. The complete sequence and hyperparameters are in the replay commands.

The X runs used the seed-87 basis selected from 82, 85 and 87 when it won the weighted projection comparison. The RX runs kept those deltas through another weight solve and 30 rounds at m=18 or 32 at m=16. The closing V fit kept both deltas, used a lower one-body penalty during integer updates and finished with a stronger one-body weight in the final W and offset solve.

For the two-lock terminal experiment I selected five disjoint triples of commuting edges. Their columns were (31,65,74), (32,59,64), (33,66,68), (34,63,71), (39,43,73). The [pre-lock control](receipts/order_42_2_12_985_3.json) retained the original errors. ZRX continued the recovered terminal fit with two additional W refits, a fresh delta update and 32 more integer rounds at lower one-body penalty.

At m=16 the joint P search chose seed 87. Successive residual projections changed [1119, 1153] and [167, 297] lane words of [D13,D14]. The ability to revise D14 is real. It did not by itself make these two locks pass. The discrete m=24 run already passed before soft training. Its bounded soft counterpart moved e₂ by +0.059744 mHa, so this test does not establish a soft-loss advantage.

## The L6 result

| Experiment | e₁ / e₂ (mHa) | λ_eff | Λ | E_gap (Ha) | Locked CCX | Gate |
|---|---:|---:|---:|---:|---:|---|
| [ref_j30_6](receipts/ref_j30_6.json) | 22.073989 / 26.577664 | 46.940754607 | 283.373033544 | 3.914912000 | 173 | Miss |
| [A_42_1_30_6](receipts/A_42_1_30_6.json) | 22.179045 / 26.249736 | 46.943174187 | 283.402045655 | 3.914912000 | 173 | Miss |
| [B_42_1_30_6](receipts/B_42_1_30_6.json) | 156.114773 / 167.653068 | 49.319553314 | 312.618122070 | 3.914912000 | 173 | Miss |
| [CG_42_1_30_6](receipts/CG_42_1_30_6.json) | 22.571213 / 27.908056 | 46.977002526 | 283.807822795 | 3.914912000 | 173 | Miss |
| [G_42_1_30_6](receipts/G_42_1_30_6.json) | 19.089217 / 22.650201 | 46.935338319 | 283.308094674 | 3.914912000 | 173 | Miss |
| [CT_42_1_30_6](receipts/CT_42_1_30_6.json) | 19.390354 / 22.662421 | 46.934683192 | 283.300240505 | 3.914912000 | 173 | Miss |
| [RCT_42_1_30_6](receipts/RCT_42_1_30_6.json) | 16.828499 / 20.049533 | 46.932031149 | 283.268446869 | 3.914912000 | 173 | Miss |
| [ERCT_42_1_30_6](receipts/ERCT_42_1_30_6.json) | 18.225620 / 19.651913 | 46.932429614 | 283.273223691 | 3.914912000 | 173 | Pass |
| [T_42_1_30_6](receipts/T_42_1_30_6.json) | 15.802986 / 18.399235 | 46.930728092 | 283.252826020 | 3.914912000 | 173 | Pass |
| [ref_j22_6](receipts/ref_j22_6.json) | 24.643593 / 27.655275 | 46.947105448 | 283.449186844 | 3.914912000 | 149 | Miss |
| [A_42_1_22_6](receipts/A_42_1_22_6.json) | 24.730649 / 27.294125 | 46.943389193 | 283.404623766 | 3.914912000 | 149 | Miss |
| [B_42_1_22_6](receipts/B_42_1_22_6.json) | 166.244569 / 173.356665 | 49.049645190 | 309.227158776 | 3.914912000 | 149 | Miss |
| [C_42_1_22_6](receipts/C_42_1_22_6.json) | 27.009224 / 33.899181 | 47.048430373 | 284.665573135 | 3.914912000 | 149 | Miss |
| [T_42_1_22_6](receipts/T_42_1_22_6.json) | 17.012470 / 19.694667 | 46.930619362 | 283.251522599 | 3.914912000 | 149 | Pass |
| [T_37_1_30_6](receipts/T_37_1_30_6.json) | 16.031994 / 19.733758 | 46.929370612 | 283.236553214 | 3.914912000 | 173 | Pass |
| [T_37_2_30_6](receipts/T_37_2_30_6.json) | 67.832228 / 61.209402 | 47.650502140 | 291.947416714 | 3.914912000 | 173 173 | Miss |

**Original order.** On the 42-copy base the bounded soft relaxation and the grid solver reached 22.662421 mHa e₂ after nine rounds. A new W and offset solve followed by 24 rounds reached 20.049533. Sixteen more integer rounds at α=0.02 reached the passing ERCT row. Its D14 was bit-identical throughout both continuations. Extra recovery is material.

At the same nine-round grid budget, bounded soft training changed e₂ by +0.012220 mHa versus G without soft training. No matched long continuation was run for G.

**Reordered terminal rotations.** T retains the same rooted topology. Only disjoint terminal rotations pass earlier rotations on disjoint vertices. The ten selected columns become the two last five-lane batches, with destination gauges replanted. The 42-copy lane pairs were (32,74), (31,59), (33,73), (34,71), (63,70), in zero-based input column numbers. The [pre-lock symmetry control](receipts/order_42_1_6_905_3.json) recovered the original errors. For m=30 the grid solver optimizes all 127 nontrivial cuts on the eight row and column labels. For m=22 the simultaneous product-code solver enforces both families of constraints. These results combine a new chart, bounded soft training and more recovery. They do not isolate the effect of differentiability.

## Scaling on one shared address order per experiment

Each row uses the same fast compiler policy across all 15 loaders. Higher-effort counts appear separately below. Each depth is fitted independently. H is the full signed-bin projection bill before and after the shared permutation with the same projection budget. It is not a physical error. The one-lock L12 row is a re-evaluated #82 reference. The L6 depth-one row uses the selected terminal chart. At greater L6 depths the solver uses that same chart with a shorter recovery budget.

| Code | Locks | e₁ / e₂ (mHa) | H drop | Full CCX | Chemistry |
|---|---:|---:|---:|---:|---|
| (24,12) | 1 | [13.665793 / 18.162360](receipts/ref_j24_12.json) | — | [4,936](results/ref_j24_12_full.json) | Pass |
| (24,12) | 2 | [15.630354 / 19.631099](receipts/A_42_2_24_12.json) | 92.84% | [4,854](results/A_42_2_24_12_full.json) | Pass |
| (24,12) | 4 | [29.719504 / 33.789361](receipts/A_42_4_24_12.json) | 92.41% | [4,681](results/A_42_4_24_12_full.json) | Miss |
| (24,12) | 6 | [46.375577 / 47.045319](receipts/A_42_6_24_12.json) | 89.07% | [4,506](results/A_42_6_24_12_full.json) | Miss |
| (24,12) | 8 | [62.181274 / 60.025203](receipts/A_42_8_24_12.json) | 87.06% | [4,334](results/A_42_8_24_12_full.json) | Miss |
| (24,12) | 11 | [127.035307 / 85.581330](receipts/A_42_11_24_12.json) | 87.47% | [4,075](results/A_42_11_24_12_full.json) | Miss |
| (30,6) | 1 | [15.802986 / 18.399235](receipts/T_42_1_30_6.json) | — | [4,872](results/T_42_1_30_6_full.json) | Pass |
| (30,6) | 2 | [73.230766 / 63.022724](receipts/T_42_2_30_6.json) | 64.68% | [4,712](results/T_42_2_30_6_full.json) | Miss |
| (30,6) | 4 | [241.187290 / 147.971073](receipts/T_42_4_30_6.json) | 62.42% | [4,392](results/T_42_4_30_6_full.json) | Miss |
| (30,6) | 6 | [518.060801 / 238.579487](receipts/T_42_6_30_6.json) | 56.10% | [4,077](results/T_42_6_30_6_full.json) | Miss |
| (30,6) | 8 | [671.299545 / 289.445520](receipts/T_42_8_30_6.json) | 58.24% | [3,764](results/T_42_8_30_6_full.json) | Miss |
| (30,6) | 11 | [1245.574458 / 483.987299](receipts/T_42_11_30_6.json) | 49.55% | [3,292](results/T_42_11_30_6_full.json) | Miss |

L12 used three permutation sweeps and 6, 3, 2, 1, 1 information-set trials for depths 2, 4, 6, 8, 11 respectively. Each fit used five conditional PSD sweeps, a 1.5% step toward their weights, up to 90 L-BFGS iterations on W and offsets with gap retraction, copy rotation, 15 one-body prefix sweeps and nine residual rounds. L6 depths ≥2 used two permutation sweeps, two trials through depth four and one thereafter, 40 L-BFGS iterations at most and four residual rounds. Each PSD solve is exact on the retained numerical span for one block while the others are fixed. The damped coupled fit is local. No failure in this sweep is an infeasibility proof.

## Emitted resources

| Table | Locked CCX | CCX per pass | Loader Q | System Q | T outside loaders | Projection |
|---|---:|---:|---:|---:|---:|---:|
| [T_37_1_30_6](receipts/T_37_1_30_6.json) | 173 | 4,041 | 128 | 405 | 6439 | 275.991863M |
| [RA_37_2_24_12](receipts/RA_37_2_24_12.json) | 236 236 | 4,063 | 128 | 405 | 6439 | 276.800559M |
| [V9_42_2_16_12](receipts/V9_42_2_16_12.json) | 183 183 | 4,728 | 128 | 407 | 6935 | 313.109620M |
| [RX_42_2_18_12](receipts/RX_42_2_18_12.json) | 195 195 | 4,756 | 128 | 407 | 6935 | 314.160424M |
| [RA_42_2_22_12](receipts/RA_42_2_22_12.json) | 225 225 | 4,814 | 128 | 407 | 6935 | 316.355727M |
| [CT_42_2_24_12](receipts/CT_42_2_24_12.json) | 236 236 | 4,838 | 128 | 407 | 6935 | 317.271845M |
| [A_42_2_24_12](receipts/A_42_2_24_12.json) | 236 236 | 4,838 | 128 | 407 | 6935 | 317.275434M |
| [T_42_1_22_6](receipts/T_42_1_22_6.json) | 149 | 4,847 | 128 | 407 | 6935 | 317.626573M |
| [T_42_1_30_6](receipts/T_42_1_30_6.json) | 173 | 4,872 | 128 | 407 | 6935 | 318.582349M |
| [ERCT_42_1_30_6](receipts/ERCT_42_1_30_6.json) | 173 | 4,872 | 128 | 407 | 6935 | 318.593899M |
| [ref_j24_12](receipts/ref_j24_12.json) | 244 | 4,936 | 128 | 407 | 6935 | 321.015839M |

The projection is λ_eff × Q × (T outside loaders + 2 × CCX per pass). The resource functions are the official SpinFreeData_V1 functions, with β=7, χ=10 and five lanes. The audit chooses the cheapest replayed implementation per transition on identical input and output words. Fast 4+7, paired-plane beam, static L6 and 3+8 leaders have different search budgets. A passing row compiled only with fast leaders is not a lower bound. Every reported CCX count comes from real operations on all 1,473 reachable addresses in both directions. Each replay checks scratch restoration, cancellation of every HMR phase coefficient, and rejection of six corruptions. A complete pass covers 44,190 directed address checks and 90 negative controls. This does not certify arbitrary incoming words or the salted file-format simulation.

Selected pass in application order — 286, 275, 275, 276, 275, 276, 277, 275, 276, 276, 276, 275, 275, 275, 173.

The selected product is 46.929370612289 × 405 × (6439 + 2 × 4041) = 275,991,863.218. The independently passing [37-copy two-lock control](tables/RA_37_2_24_12.npz) also has a [full strong trace index](results/RA_37_2_24_12_leader16.json).

At the selected shape and measured λ_eff, a score below 240M permits at most 3,094 CCX per pass. The current shortfall is 947 CCX.

At the selected shape and measured λ_eff, a score below 195M permits at most 1,910 CCX per pass. The current shortfall is 2,131 CCX.

## Why the joint method works

For a given bank let C be the three disjoint four-sums or the nine rectangle checks. Then C(Bᵢ XOR Bᵢ₋₁)=0 exactly when CBᵢ=CBᵢ₋₁. Over a connected suffix all words must share one syndrome. Setting it to zero is a strictly stronger constraint. This equivalence only handles the low checks. A change to Bᵢ can still violate the output code unless its induced change is also compatible with P.

The native solver writes Bₜ(l) = A(l) XOR cₜ XOR F(l)VₜP, relative to a free anchor word A. This is equivalent to adjacent product-code differences for a common P. The zero-word branch constrains A itself to the low code. A weighted information set chooses the most costly observations first. Coordinate flips then price complete signed words. One set of order swaps spans the full 76-row group and each 127-row rho. Destination sign frames are priced before a swap. The L12 proposal price minimizes over all 64 shared XOR values with at most one edited slot per check per node. The L6 proposal uses a maximum spanning tree of the 4 by 4 grid. The joint discrete projection checks the real product code independently through #82 materialization.

For bit b take N = 2^(b+1). The sign function is the sum over j=0…N−1 of the sampled ±1 sign times [sin(π(t−j))/(N sin(π(t−j)/N))]², evaluated by its finite Fourier series. The cardinal weights are nonnegative and sum to one. The sign is exact on the integer lattice, smooth, and bounded in magnitude by one. A parity check costs half of one minus the product of its signs. Adjacent row differences of each delta eliminate the bank intercept for the nullspace checks of P. The single tail address has no checks. Integer slopes vanish, so an exactly integral start needs bounded dither.

Across 80 finite-difference probes the largest absolute discrepancy was 1.446e-10. PyTorch CPU autograd differed from the NumPy derivative by at most 1.214e-17. The physical gradient probes differed by at most 1.608e-14. Separate permutations at both copy counts preserved both official errors to 0.000 mHa at the displayed precision. [Gradient checks](results/tests85.json) · [PyTorch](results/torch85.json) · [Trainer bridge](results/bridge85.json).

## V8-OMEGA recommendation

1. Start a 37-copy pilot with the measured terminal (30,6) chart and keep the verified two-lock (24,12) table as the paired control. Preserve the checkpoint, 76 one-body rows, original fixed shifts, explicit words on dead branches and the new-slot-to-source mapping. The first compression experiment should be a 37-copy (22,6) terminal follower. Its chemistry on 37 copies is unmeasured here.

2. In the SHL320 relock loop, transport W and every row buffer, replant M16, reset stale optimizer directions and keep the selected suffix out of ordinary per-angle snapping. Use the existing 246 early waves and 74 later waves on the remaining prefix. Feed signed bins θ × 64/π to the parity loss. The 76 one-body rows must participate even when the continuous engine only owns two-body variables.

3. At waves 1, 64, 128, 192, 246 and 320, evaluate a four-step bounded relaxation on a copy. Use μ = 0.00025, 0.001, 0.004, 0.016 for the unscaled squared residual objective with one-body weight 0.025 and rank penalty 0.35. Limit each bin to min(0.42, sqrt(10⁻¹⁰/(H+10⁻²²))) from its anchor. Compare against a no-soft projection on the same permutation and compute budget. Keep the lower feasible physical result. These wave locations are proposed, not GPU measurements.

4. Reopen all endpoints together with project_chain. Recompute W, offsets, copy frame and free prefix, then verify every adjacent factor and re-evaluate actual integer words. Only expand after a full pass. The depth curves argue against assuming eleven cheap followers from a successful first lock. Keep the 240M and 195M targets as unachieved research goals.

All work used native Windows CPU processes, at most two active numerical workers, single-thread BLAS and an empty CUDA device list. Maximum observed peak working set was 411,049,984 bytes per process. The Windows hard working-set limit was 392 MiB for numerical workers. Compiler peaks were sampled. The final process check is in the audit. No WSL, accelerator training, official salts or uploads were used.
