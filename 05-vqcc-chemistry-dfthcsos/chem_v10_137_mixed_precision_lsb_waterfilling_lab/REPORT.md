# Mixed-precision LSB water-filling on FeMoCo Givens trees

**KILL for the tested sub-200M route.** All 77 mixed refits failed the raw chemistry gate. The lowest mixed e₂ was 146.541493 mHa on 11_native_cons. The 200-bit synthetic family cost 3344.504359 CCX/pass at 1,588 addresses, 504.504 above the 2,840 target. At the replayed 24/63/22 seed normalization that projects to 218.603M. The aggressive schedule cost 4139.508688 and projects to 247.728M.

This verdict concerns the tested grids, trees and #131 compiler. Finite tests cannot exclude another compiler or a different trained solution. No mixed table earns a finite official score. A GPU patch was conditional on GO or REVISE, so none was issued. The CPU mixed-grid solver is in mixed.py.

## Decisive comparisons
Both native-tree uniform controls pass after refitting. On 11/127/37, e₂ rises from 19.726379 mHa to 146.541493 mHa under the conservative grid. On 15/95/29 it rises from 19.181007 to 171.652824 mHa. The same aggressive schedule on the original and reordered 11/127/37 chart gives 291.377405 and 256.227980 mHa.
On the 24/63/24 hybrid, e₂ is 13.471875 mHa continuously, 244.514365 on the uniform grid, 294.841749 on the conservative grid and 435.115205 on the aggressive grid. The aggressive jump is 1.824960× the uniform jump. It would have to shrink by a factor of 64.589 to reach 20 mHa. The compiler misses the target even if chemistry recovers.
The 200-bit projections for 24/63/22 and 24/63/20 fall under 220M at the source normalizations. They lack a demonstrated chemistry margin. For 24/63/22 the same widths give e₁ = 1370.274483 mHa and e₂ = 1384.005636 mHa. Meeting the e₂ limit would require shrinking the jump by 269.06×. The 24/63/20 continuous source has only 0.132092 mHa headroom before quantization. No 24/63/20 mixed chemistry pass is assumed.
## Encoding and verification

The five-lane duplicate-sign constraint leaves six independent bits per 7-bit word. The 64 legal centered values are −32 through +31. The lowest 7−b bits are zero, so each word has 2^(b−1) permitted values. The physical step is 2^(7−b) π/64. At a positive endpoint we round on the full word circle, then use an exact reverse sign rewrite. Negating a word or toggling bit 6 preserves this lattice. Each decoded row is checked up to its irrelevant global sign.

Let d = b−1. For each lane, a transition can use max(d_previous,d_current) independent columns, including columns needed to erase old low bits. The initial register has d_previous = 0. For a non-increasing sequence, the charge sums to Σd + d_first − d_last per lane. No shared random residue is required, but the boundary cost remains. A width reduction on the final batch alone saves nothing. Uniform 7 costs 450 independent columns. A total of 375 corresponds to uniform 6. The supplied conservative and aggressive examples cost 385 and 335 including transitions. The legal tree does not change the state-preparation or Givens costs, since the physical brot stays 7.

Each address count uses a seeded synthetic draw shared across the three schedules, with independent uniform six-bit samples truncated to the stated widths. Identical transitions are compiled once and replayed in every applicable family. With zero passing mixed candidates, the two requested schedules and the low-budget optimum were selected as diagnostic cases. Circuit words and chemistry words are separate. The cost estimates below hold λ_eff at the raw source value for each shape. They are conditional estimates, never scored submissions.

## Verified compiler costs and projected scores

The #131 compile_best_loader path used sign mode, identity map, no extra GL shears and speed38 4. Each reduced-rank L=15 transition used the available hybrid backend when the staged backend had no L=15 menu. All six full families recovered every word in both directions across four salts × 16 shots/address. The independent symbolic trajectory checks passed with zero selection, scratch, phase and word errors, zero Z_POW and peak circuit width 128. Counts include conditional CCZ operations. Expected counts use weight ½ per CCZ_IF. Observations are exact sample means, with executed integer totals and seeds in the manifests.

| A | b₀…b₁₄ | Σm | Expected | Observed | Q circuit | 22 projection | 24 projection | 20 projection | 11 projection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1588 | 777776666655555 | 385 | 4325.5 | 4,325.505854 | 128 | 254.542M | 258.686M | 251.789M | — |
| 1588 | 777666555544444 | 335 | 4139.5 | 4,139.508688 | 128 | 247.728M | 251.868M | 244.937M | — |
| 1588 | 554444333333333 | 200 | 3344.5 | 3,344.504359 | 128 | 218.603M | 222.723M | 215.653M | — |
| 1473 | 777776666655555 | 385 | 4086.0 | 4,086.000944 | 128 | — | — | — | 277.709M |
| 1473 | 777666555544444 | 335 | 3871.0 | 3,870.998430 | 128 | — | — | — | 269.535M |
| 1473 | 554444333333333 | 200 | 3130.0 | 3,130.000000 | 128 | — | — | — | 241.367M |

Score = λ_eff × Q × (T_nl + 2 × observed one-way cost). Shape keys 22, 24 and 20 refer to C in 24/63/C. Key 11 refers to 11/127/37. The break-even value is a strict upper bound for a score below 200M at fixed λ_eff.

| Shape | Q | T_nl | λ_eff anchor | CCX break-even | λ_eff needed at 200 bits |
|---|---:|---:|---:|---:|---:|
| 24/63/22 | 390 | 5245 | 46.968357 | 2,836.712767 | 42.971354 |
| 24/63/24 | 390 | 5462 | 46.999019 | 2,724.651258 | 42.203946 |
| 24/63/20 | 389 | 5020 | 47.346297 | 2,919.556844 | 43.909679 |
| 11/127/37 | 405 | 6439 | 46.930391 | 2,041.772563 | 38.887090 |

Measured expected per-transition ranges across these draws follow. The compiler cost depends on the table and search configuration. Independent output rank is not a gate count.

| A | Rank | Occurrences | Min CCX | Max CCX |
|---|---:|---:|---:|---:|
| 1588 | 30 | 10 | 302.5 | 306.0 |
| 1588 | 25 | 8 | 284.5 | 286.0 |
| 1588 | 20 | 11 | 268.0 | 279.0 |
| 1588 | 15 | 8 | 245.5 | 245.5 |
| 1588 | 10 | 8 | 193.0 | 193.0 |
| 1473 | 30 | 10 | 281.0 | 284.0 |
| 1473 | 25 | 8 | 286.5 | 288.0 |
| 1473 | 20 | 11 | 238.0 | 238.0 |
| 1473 | 15 | 8 | 232.0 | 232.0 |
| 1473 | 10 | 8 | 186.0 | 186.0 |

## Raw reference and controls

All integer tables were evaluated with the unmodified official dm.evaluate_dfthc_angle_words on the checked FCIDUMP. For continuous seeds there are no integer words. We used the official dm.evaluate_dfthc_vectors on normalized supplied rows and the exact one-body eigensystem. The 24/63/20 normalization comes from the local #113 checkpoint. These continuous measurements have no circuit pass status. In particular, the supplied 24/63/24 and 24/63/22 seeds replay differently from the estimates in the task. Hashes identify the actual files.

The raw FCIDUMP SHA-256 is e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd. Both error limits are ≤20 mHa. E_gap must exceed 3.914898, Λ must exceed 49 and the radicand must be valid.

| Table | e₁ mHa | e₂ mHa | E_gap | Λ | λ_eff |
|---|---:|---:|---:|---:|---:|
| 11/127/37 words | 19.946549798 | 19.999769652 | 3.914912050 | 283.248785402 | 46.930391325 |
| 15/95/29 words | 19.079476080 | 19.270926252 | 3.914912000 | 283.385396205 | 46.941785655 |
| 24/63/24 continuous | 0.000000000 | 13.471874613 | 3.914912000 | 284.072069897 | 46.999018869 |
| 24/63/22 continuous | 0.000000000 | 14.911503386 | 3.915033025 | 283.695446141 | 46.968357411 |
| 24/63/20 continuous | 0.000000000 | 19.867907843 | 3.914912000 | 288.256586297 | 47.346296598 |
| 26/63/20 continuous | 0.000000000 | 14.429698948 | 3.915056129 | 283.836484035 | 46.980249769 |

## Rate–distortion and legality

For each two-body group the calculation uses schur_fast.derivatives and schur_numpy with zero ridge. These are exact local weight-eliminated Gauss–Newton diagonals in that group. They omit cross-group reoptimization. The 76 one-body rows have verifier-fixed eigenvalues. The squared derivative of λvvᵀ is 2λ²(‖dv‖² + (vᵀdv)²) for unit v. At the ideal eigenbasis it is orthogonal to the eigenprojectors, so eliminating their coefficients would give the same diagonal. We also retained the diagonal on the matched submitted one-body rows for the two passing tables. The planning objective gives equal weight to the two squared errors. It sums ideal one-body and two-body stiffness over addresses to obtain E_k.

The variance column uses Σ E_k (2^(7−b_k) π/64)² / 12 in Ha². This is the exact value of a local independent-uniform-noise model, not the physical residual. Aggregating by edge forces every address to share the same precision. A tail fraction for individual address-angle pairs cannot be transferred to the same fraction of entire edges.

The five initial new constructions are weighted Huffman, squared-mass Huffman, a 30/70 spectral recursion, six heavy peels with spectral balance, and a full comb. The hybrid additionally searches local subtree exchanges across existing and skewed starts with cached Schur costs. Its final spectrum is recomputed by direct differentiation. Search prices approximate singular splits during topology selection. The final spectra retain their exact zero-subtree conventions. All trees pass validate. The native 24/63/24 checkpoint has no edges, so T212_refined is its existing-tree reference. The downloaded 24/63/22 and 26/63/20 use their adjacent tree.npy. The source 11/127/37 includes nonzero carriers and is re-expressed in the zero frame.

The first split must touch the root. Later root splits may interleave with other branches. For example, 0→1, 1→2, 0→3 is a valid prefix. Preserving an existing split chart requires the order of rotations sharing a live parent as well as parent-before-child. We form an event tree with the previous split at the consumed vertex as predecessor. A tree knapsack maximizes total E over every predecessor-closed prefix of size 5j. All 50 sets of maximizing prefixes nested at these boundaries. Thus one legal order realizes every prefix bound simultaneously. By summation by parts this order minimizes any nondecreasing sequence of batch variance multipliers for that fixed split chart. A second dynamic program chooses the non-increasing batch widths 2…7, accounting for the previous width and the actual XOR budget. The certificate is conditional on a fixed chart and this objective. It does not prove a global tree optimum.

The per-lane and unrestricted edge programs use the recorded fixed order, optimize each lane with its previous width as state and combine their cost frontiers by knapsack. The separate free curve spends bits on the largest marginal variance reduction without transition cost. The free rate is Σ(b−1) and the true XOR total is recorded separately. All curves include 375 and 450.

On the 24/63/22 hybrid, the weakest 68% of individual two-body derivatives carry 0.0888% of their sum. The weakest 51 whole edges, also 68%, carry 13.5381%. The following table compares free allocation with the exact monotone batch result. The free allocation ignores transitions when fitting the listed nominal budget. Its actual XOR cost may exceed that budget.
| Budget | Free variance | Free actual XOR | Batch S1 | Batch S2 | Batch joint | Width schedule |
|---|---:|---:|---:|---:|---:|---:|
| 200 | 4.38316235 | 213 | 0.69534540 | 4.87218990 | 5.56753530 | 554444333333333 |
| 225 | 2.78474358 | 241 | 0.48385254 | 3.21007197 | 3.69392451 | 655444443333333 |
| 250 | 1.75097959 | 268 | 0.30984695 | 2.07366140 | 2.38350834 | 665444444444333 |
| 275 | 1.09579059 | 288 | 0.17383635 | 1.21804747 | 1.39188383 | 665555444444444 |
| 300 | 0.70113593 | 315 | 0.12096313 | 0.80251799 | 0.92348113 | 766555554444444 |
| 325 | 0.44846378 | 340 | 0.07746174 | 0.51841535 | 0.59587709 | 776555555555444 |
| 375 | 0.20804966 | 385 | 0.02748880 | 0.21086175 | 0.23835055 | 777666666655555 |
| 450 | 0.10990072 | 450 | 0.01051054 | 0.09939018 | 0.10990072 | 777777777777777 |

### Joint stiffness by seed and tree

Shares are percentages of exact E mass in the lightest edges. Full precision arrays S1, S2 and original column order are in waterfilling_trees/*_spectrum.npz. The separate S1 and S2 ratios and shares, including S1_submitted for passing sources, are in results.json. All quantities below use the joint stiffness.

| Key | Tree | Max/min | 30 | 40 | 50 | 55 | Precedence inversions |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | phys | 207.384577 | 6.7534 | 10.7582 | 16.1441 | 20.3487 | 2 |
| 11 | T167 | 205.825558 | 5.7183 | 9.2181 | 14.4880 | 18.1827 | 0 |
| 11 | T212 | 221.485731 | 5.6109 | 9.0534 | 13.7818 | 17.2421 | 2 |
| 11 | native | 212.553573 | 5.6519 | 9.3324 | 15.2199 | 19.2828 | 2 |
| 11 | huff | 114.479700 | 10.4823 | 18.2629 | 28.2486 | 33.7544 | 7 |
| 11 | power | 103.900922 | 9.8283 | 17.4692 | 27.1664 | 33.0699 | 4 |
| 11 | skew | 212.999265 | 5.8834 | 9.8876 | 15.3075 | 18.8953 | 5 |
| 11 | peel | 248.671239 | 2.7274 | 4.5027 | 7.2465 | 9.2476 | 2 |
| 11 | comb | 92.784083 | 10.3220 | 19.2350 | 33.1201 | 42.7284 | 11 |
| 11 | hybrid | 221.485731 | 5.5315 | 8.7120 | 13.3850 | 16.5636 | 0 |
| 15 | phys | 187.948892 | 7.2159 | 11.4329 | 17.2563 | 21.3031 | 2 |
| 15 | T167 | 187.475792 | 6.5604 | 10.2684 | 15.6411 | 19.0409 | 1 |
| 15 | T212 | 186.159449 | 6.1187 | 9.7353 | 15.0259 | 18.4937 | 0 |
| 15 | native | 178.347321 | 6.3030 | 10.1112 | 15.7504 | 19.0465 | 0 |
| 15 | huff | 87.880459 | 11.2802 | 19.7584 | 29.3981 | 34.7374 | 6 |
| 15 | power | 78.257781 | 11.4091 | 20.0787 | 30.2992 | 36.6125 | 0 |
| 15 | skew | 136.671329 | 6.5229 | 10.6174 | 15.7280 | 19.4644 | 5 |
| 15 | peel | 197.086912 | 3.1622 | 5.0113 | 7.6719 | 9.7980 | 2 |
| 15 | comb | 96.288140 | 10.5017 | 19.4949 | 33.6842 | 43.6486 | 11 |
| 15 | hybrid | 178.347321 | 6.2660 | 9.8502 | 14.9830 | 18.4723 | 1 |
| 24 | phys | 182.102428 | 6.2852 | 10.7133 | 16.6937 | 20.4457 | 5 |
| 24 | T167 | 192.778156 | 5.6754 | 9.2676 | 14.0590 | 17.1878 | 2 |
| 24 | T212 | 194.122323 | 5.9347 | 9.4745 | 14.7641 | 17.8709 | 7 |
| 24 | native | 194.122323 | 5.9347 | 9.4745 | 14.7641 | 17.8709 | 7 |
| 24 | huff | 61.475624 | 10.3343 | 18.8645 | 28.5051 | 33.7987 | 0 |
| 24 | power | 67.231382 | 8.3823 | 15.2429 | 24.4902 | 31.0454 | 4 |
| 24 | skew | 183.300395 | 5.4943 | 8.7224 | 13.6840 | 17.0938 | 6 |
| 24 | peel | 174.561922 | 3.1958 | 5.2489 | 8.0084 | 10.2517 | 5 |
| 24 | comb | 117.626766 | 9.7374 | 18.2483 | 32.1645 | 41.6783 | 7 |
| 24 | hybrid | 194.122323 | 5.8762 | 9.1399 | 13.8359 | 17.1177 | 2 |
| 22 | phys | 179.031658 | 6.2717 | 10.7165 | 16.6885 | 20.4004 | 6 |
| 22 | T167 | 198.635671 | 5.6736 | 9.2852 | 14.0748 | 17.2184 | 2 |
| 22 | T212 | 200.121512 | 5.9082 | 9.4410 | 14.7453 | 17.9038 | 7 |
| 22 | native | 56.233360 | 13.6303 | 21.6115 | 31.1584 | 37.2151 | 1 |
| 22 | huff | 71.918090 | 10.0414 | 18.4291 | 28.2570 | 33.8984 | 2 |
| 22 | power | 68.467582 | 9.5641 | 17.5442 | 27.0455 | 33.2010 | 2 |
| 22 | skew | 196.975310 | 6.3325 | 10.1805 | 15.2326 | 18.9611 | 8 |
| 22 | peel | 176.688466 | 2.9821 | 5.2020 | 8.4704 | 10.9424 | 5 |
| 22 | comb | 117.700506 | 9.7536 | 18.2803 | 32.2245 | 41.8387 | 8 |
| 22 | hybrid | 200.121512 | 5.8025 | 9.0560 | 13.6108 | 16.7621 | 3 |
| 26 | phys | 186.970615 | 6.1015 | 10.6385 | 16.6274 | 20.5064 | 7 |
| 26 | T167 | 186.067997 | 5.6173 | 9.1015 | 13.9383 | 17.1329 | 2 |
| 26 | T212 | 200.289571 | 5.9931 | 9.5187 | 14.8185 | 17.9955 | 7 |
| 26 | native | 136.476936 | 13.3010 | 21.1947 | 30.5942 | 36.6388 | 5 |
| 26 | huff | 100.761401 | 9.1426 | 16.7381 | 26.2998 | 31.8054 | 8 |
| 26 | power | 88.242225 | 9.2475 | 17.1525 | 26.7308 | 32.5951 | 4 |
| 26 | skew | 193.695399 | 5.9770 | 9.8095 | 14.9066 | 18.0870 | 9 |
| 26 | peel | 201.138047 | 2.8795 | 4.7872 | 7.8508 | 10.2196 | 6 |
| 26 | comb | 109.239700 | 10.0056 | 18.5777 | 32.1304 | 41.7852 | 10 |
| 26 | hybrid | 186.067997 | 5.5312 | 8.6986 | 12.9232 | 16.0504 | 4 |

### Optimal monotone batch variance in Ha² by true XOR budget

| Key | Tree | 200 | 225 | 250 | 275 | 300 | 325 | 375 | 450 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | phys | 3.02542988 | 2.01465571 | 1.28262258 | 0.75635747 | 0.50366393 | 0.32065564 | 0.12591598 | 0.05274560 |
| 11 | T167 | 2.75513652 | 1.80049545 | 1.17579946 | 0.68878413 | 0.45012386 | 0.29394987 | 0.11505581 | 0.05198738 |
| 11 | T212 | 2.69416018 | 1.77236570 | 1.14492334 | 0.67354005 | 0.44309143 | 0.28623083 | 0.11353975 | 0.05239496 |
| 11 | native | 2.73694808 | 1.79766113 | 1.18210164 | 0.68423702 | 0.44941528 | 0.29552541 | 0.11435582 | 0.05072038 |
| 11 | huff | 4.59207069 | 2.84228784 | 1.82014531 | 1.14801767 | 0.71057196 | 0.45503633 | 0.17764299 | 0.05652251 |
| 11 | power | 4.88453973 | 2.94817712 | 1.89008730 | 1.22113493 | 0.73704428 | 0.47252182 | 0.18426107 | 0.05929955 |
| 11 | skew | 3.40998861 | 2.18684372 | 1.41267289 | 0.85249715 | 0.54671093 | 0.35316822 | 0.13667773 | 0.06089058 |
| 11 | peel | 4.35386430 | 2.53932337 | 1.64599206 | 1.08846608 | 0.63483084 | 0.41149801 | 0.19530927 | 0.12170995 |
| 11 | comb | 31.61874693 | 21.08583355 | 12.56616446 | 7.90468673 | 5.27145839 | 3.14154111 | 1.31786460 | 0.37723021 |
| 11 | hybrid | 2.60494764 | 1.70801135 | 1.10782158 | 0.65123691 | 0.42700284 | 0.27695539 | 0.11088456 | 0.05175459 |
| 15 | phys | 3.96671842 | 2.62849648 | 1.69090843 | 0.99167960 | 0.65712412 | 0.42272711 | 0.16428103 | 0.06667248 |
| 15 | T167 | 3.67760410 | 2.44292387 | 1.57190383 | 0.91940102 | 0.61073097 | 0.39297596 | 0.15279823 | 0.06633240 |
| 15 | T212 | 3.54340833 | 2.36281752 | 1.53390950 | 0.88585208 | 0.59070438 | 0.38347737 | 0.14887544 | 0.06610390 |
| 15 | native | 3.68130791 | 2.40694582 | 1.57806832 | 0.92032698 | 0.60173645 | 0.39451708 | 0.15076495 | 0.06551466 |
| 15 | huff | 5.93126990 | 3.60332892 | 2.26372021 | 1.48281748 | 0.90083223 | 0.56593005 | 0.22520806 | 0.06928210 |
| 15 | power | 6.28410343 | 3.82992514 | 2.45598485 | 1.57102586 | 0.95748129 | 0.61399621 | 0.23937032 | 0.07315142 |
| 15 | skew | 4.33201199 | 2.86574004 | 1.85619245 | 1.08300300 | 0.71643501 | 0.46404811 | 0.17910875 | 0.07577656 |
| 15 | peel | 5.44042400 | 3.31469908 | 2.15409453 | 1.36010600 | 0.82867477 | 0.53852363 | 0.24531880 | 0.14659886 |
| 15 | comb | 37.01416624 | 24.82488218 | 14.70017138 | 9.25354156 | 6.20622055 | 3.67504284 | 1.55155514 | 0.43979054 |
| 15 | hybrid | 3.52535620 | 2.33789165 | 1.52215279 | 0.88133905 | 0.58447291 | 0.38053820 | 0.14674734 | 0.06455218 |
| 24 | phys | 6.55975129 | 4.24656297 | 2.77411950 | 1.63993782 | 1.06164074 | 0.69352987 | 0.26646021 | 0.11372493 |
| 24 | T167 | 5.90387159 | 3.88600821 | 2.49147631 | 1.47596790 | 0.97150205 | 0.62286908 | 0.24561409 | 0.11343472 |
| 24 | T212 | 5.93100008 | 3.89368807 | 2.48615256 | 1.48275002 | 0.97342202 | 0.62153814 | 0.24678656 | 0.11236857 |
| 24 | native | 5.93100008 | 3.89368807 | 2.48615256 | 1.48275002 | 0.97342202 | 0.62153814 | 0.24678656 | 0.11236857 |
| 24 | huff | 9.16722509 | 5.48228808 | 3.57285601 | 2.29180627 | 1.37057202 | 0.89321400 | 0.34264300 | 0.11087773 |
| 24 | power | 8.86858322 | 5.36232900 | 3.52401537 | 2.21714580 | 1.34058225 | 0.88100384 | 0.33514556 | 0.11403921 |
| 24 | skew | 6.46745567 | 4.28945889 | 2.74113949 | 1.61686392 | 1.07236472 | 0.68528487 | 0.27228865 | 0.12406701 |
| 24 | peel | 8.64876870 | 5.35508106 | 3.43609080 | 2.16219217 | 1.33877026 | 0.85902270 | 0.38577790 | 0.22757999 |
| 24 | comb | 51.55918167 | 34.03863970 | 20.16331261 | 12.88979542 | 8.50965992 | 5.04082815 | 2.12741498 | 0.62347930 |
| 24 | hybrid | 5.58464175 | 3.72577326 | 2.39502016 | 1.39616044 | 0.93144331 | 0.59875504 | 0.23968553 | 0.11010376 |
| 22 | phys | 6.54482601 | 4.23181093 | 2.76464792 | 1.63620650 | 1.05795273 | 0.69116198 | 0.26545282 | 0.11337296 |
| 22 | T167 | 5.88646833 | 3.87390666 | 2.48328292 | 1.47161708 | 0.96847667 | 0.62082073 | 0.24465176 | 0.11295331 |
| 22 | T212 | 5.90733849 | 3.87337196 | 2.48266021 | 1.47683462 | 0.96834299 | 0.62066505 | 0.24597400 | 0.11195673 |
| 22 | native | 11.36977752 | 6.97052189 | 4.28479090 | 2.84244438 | 1.74263047 | 1.07119773 | 0.43565762 | 0.12609256 |
| 22 | huff | 9.05757834 | 5.51831718 | 3.55564244 | 2.26439458 | 1.37957929 | 0.88891061 | 0.34489482 | 0.11017994 |
| 22 | power | 9.41173936 | 5.63476485 | 3.63532012 | 2.35293484 | 1.40869121 | 0.90883003 | 0.35217280 | 0.11382970 |
| 22 | skew | 6.92231682 | 4.55845033 | 2.91994423 | 1.73057920 | 1.13961258 | 0.72998606 | 0.28490315 | 0.12307239 |
| 22 | peel | 8.93796455 | 5.41995628 | 3.44186764 | 2.23449114 | 1.35498907 | 0.86046691 | 0.38357725 | 0.22693047 |
| 22 | comb | 51.44898466 | 33.97495377 | 20.13566605 | 12.86224616 | 8.49373844 | 5.03391651 | 2.12343461 | 0.62191393 |
| 22 | hybrid | 5.56753530 | 3.69392451 | 2.38350834 | 1.39188383 | 0.92348113 | 0.59587709 | 0.23835055 | 0.10990072 |
| 26 | phys | 6.24612941 | 4.02506218 | 2.64700446 | 1.56153235 | 1.00626554 | 0.66175112 | 0.25372945 | 0.10888374 |
| 26 | T167 | 5.58756805 | 3.67767423 | 2.35894008 | 1.39689201 | 0.91941856 | 0.58973502 | 0.23358592 | 0.10827247 |
| 26 | T212 | 5.67847779 | 3.73149354 | 2.37911078 | 1.41961945 | 0.93287339 | 0.59477770 | 0.23672143 | 0.10739819 |
| 26 | native | 11.64939755 | 7.02909773 | 4.40079990 | 2.91234939 | 1.75727443 | 1.10019997 | 0.43931861 | 0.13102833 |
| 26 | huff | 8.11655835 | 5.07009097 | 3.31158263 | 2.02913959 | 1.26752274 | 0.82789566 | 0.31688069 | 0.10565231 |
| 26 | power | 8.45176719 | 5.15018314 | 3.38735444 | 2.11294180 | 1.28754579 | 0.84683861 | 0.32188645 | 0.10704018 |
| 26 | skew | 6.91671251 | 4.45543892 | 2.82196486 | 1.72917813 | 1.11385973 | 0.70549122 | 0.27846493 | 0.12362236 |
| 26 | peel | 8.31949834 | 4.99493576 | 3.22094669 | 2.07987459 | 1.24873394 | 0.80523667 | 0.36292458 | 0.21948690 |
| 26 | comb | 49.94917178 | 32.89306994 | 19.50791519 | 12.48729294 | 8.22326748 | 4.87697880 | 2.05581687 | 0.60027363 |
| 26 | hybrid | 5.21128442 | 3.44865902 | 2.21274641 | 1.30282111 | 0.86216475 | 0.55318660 | 0.22269654 | 0.10483325 |

### Per-edge and per-batch comparison at true budget 335

| Input | Tree | Original batches | Optimal batches | Monotone lanes¹ | Unrestricted lanes¹ | Optimal batch widths |
|---|---:|---:|---:|---:|---:|---:|
| 11 | native | 0.2563464 | 0.2409965 | 0.2322109 | 0.2322109 | 766655555555555 |
| 11 | skew | 0.3693226 | 0.2939645 | 0.2850890 | 0.2850890 | 766655555555555 |
| 11 | hybrid | 0.2451761 | 0.2254983 | 0.2193181 | 0.2193181 | 766655555555555 |
| 15 | native | 0.3210515 | 0.3144012 | 0.3047833 | 0.3047833 | 766655555555555 |
| 15 | skew | 0.4332610 | 0.3753199 | 0.3637216 | 0.3637216 | 766655555555555 |
| 15 | hybrid | 0.3111824 | 0.3039039 | 0.2942860 | 0.2942860 | 766655555555555 |
| 24 | native | 0.5394227 | 0.4991474 | 0.4921271 | 0.4921271 | 776555555555555 |
| 24 | skew | 0.6798144 | 0.5660336 | 0.5444113 | 0.5444113 | 766655555555555 |
| 24 | hybrid | 0.5231801 | 0.4788943 | 0.4696914 | 0.4696914 | 776555555555555 |
| 22 | native | 0.9592643 | 0.8988530 | 0.8980767 | 0.8980767 | 666666555555555 |
| 22 | skew | 0.6789771 | 0.5909706 | 0.5792518 | 0.5792518 | 766655555555555 |
| 22 | hybrid | 0.5186683 | 0.4763466 | 0.4649574 | 0.4649574 | 776555555555555 |
| 26 | native | 0.9715729 | 0.9265405 | 0.9042673 | 0.9042673 | 666666555555555 |
| 26 | skew | 0.7684008 | 0.5803772 | 0.5689086 | 0.5689086 | 766655555555555 |
| 26 | hybrid | 0.4898273 | 0.4479755 | 0.4350523 | 0.4350523 | 776555555555555 |

¹ Lane curves use the legal reverse-peeling order in each spectrum file. The chemistry hybrid lane test uses the certified prefix order. The exact widths actually evaluated appear in each fits/*.json.

## Snapping, refits and relaxation requirements

The unrelaxed test fixes the two-body angles after nearest-grid rounding. We solve ten cyclic FP64 block sweeps for W. Each block exactly solves a conditional rank-C positive-semidefinite approximation on the occupied Gram span with relative cutoff 10⁻¹¹ and orthogonal copy alignment. We refit native offsets with the density iteration, adjust an undershooting gap by offset bisection, and rotate the copy gauge. The adapted solve_one rotates near-degenerate eigenpairs, performs single/pair descent and two annealing passes, then alternates up to four constrained offset bends with rematching. The native moves kernel has group residue changes disabled. The λ_eff cutoff on offset bends is lifted so that failed large-error cases still get a refit. The canonical export convention is H2_I = o + Σ_b W. These finite alternating steps are local fits. No global optimum of the full joint problem is claimed.

Define the raw jump J = e₂(snapped and refitted) − e₂(source). The mixed/uniform ratio compares J on the same tree. To pass, training must retain at most (20 − e₂(source))/J of this jump. This is a necessary improvement at the measured baseline. An achieved training ratio is unidentifiable without a trained mixed checkpoint. No GPU or actual training was used.

| Key | Tree | Grid | e₂ mHa | Jump mHa | J / uniform J | Allowed jump % |
|---|---:|---:|---:|---:|---:|---:|
| 22 | hybrid | aggr | 438.929928 | 424.018425 | 1.787134 | 1.2001 |
| 22 | hybrid | batch200 | 1384.005636 | 1369.094133 | 5.770397 | 0.3717 |
| 22 | hybrid | batch335 | 439.329870 | 424.418366 | 1.788820 | 1.1989 |
| 22 | hybrid | batch385 | 314.438983 | 299.527479 | 1.262435 | 1.6988 |
| 22 | hybrid | cons | 305.822477 | 290.910974 | 1.226119 | 1.7492 |
| 22 | hybrid | lane335 | 477.229223 | 462.317720 | 1.948556 | 1.1006 |
| 22 | hybrid | uniform | 252.173182 | 237.261679 | 1.000000 | 2.1447 |
| 22 | native | aggr | 498.282677 | 483.371174 | 1.866931 | 1.0527 |
| 22 | native | any335 | 592.570165 | 577.658661 | 2.231099 | 0.8809 |
| 22 | native | batch200 | 1281.523859 | 1266.612356 | 4.892054 | 0.4017 |
| 22 | native | batch335 | 600.539558 | 585.628054 | 2.261879 | 0.8689 |
| 22 | native | cons | 383.985156 | 369.073653 | 1.425478 | 1.3787 |
| 22 | native | lane335 | 592.570165 | 577.658661 | 2.231099 | 0.8809 |
| 22 | native | original_aggr | 483.355610 | 468.444106 | 1.809278 | 1.0863 |
| 22 | native | uniform | 273.823680 | 258.912177 | 1.000000 | 1.9653 |
| 22 | skew | aggr | 509.033993 | 494.122489 | 1.610994 | 1.0298 |
| 22 | skew | batch200 | 1310.313988 | 1295.402484 | 4.223419 | 0.3928 |
| 22 | skew | batch335 | 527.399226 | 512.487722 | 1.670871 | 0.9929 |
| 22 | skew | cons | 385.863697 | 370.952194 | 1.209421 | 1.3717 |
| 22 | skew | lane335 | 506.238981 | 491.327477 | 1.601882 | 1.0357 |
| 22 | skew | uniform | 321.630445 | 306.718942 | 1.000000 | 1.6590 |
| 22 | T212 | aggr | 441.712344 | 426.800840 | 1.816840 | 1.1922 |
| 22 | T212 | batch200 | 1391.675176 | 1376.763673 | 5.860717 | 0.3696 |
| 22 | T212 | batch335 | 443.780032 | 428.868529 | 1.825642 | 1.1865 |
| 22 | T212 | cons | 302.835664 | 287.924161 | 1.225659 | 1.7673 |
| 22 | T212 | lane335 | 484.815788 | 469.904285 | 2.000326 | 1.0829 |
| 22 | T212 | uniform | 249.825356 | 234.913853 | 1.000000 | 2.1661 |
| 24 | hybrid | aggr | 435.115205 | 421.643331 | 1.824960 | 1.5483 |
| 24 | hybrid | batch200 | 1395.078520 | 1381.606646 | 5.979881 | 0.4725 |
| 24 | hybrid | batch335 | 438.468029 | 424.996155 | 1.839472 | 1.5360 |
| 24 | hybrid | batch385 | 304.525658 | 291.053783 | 1.259741 | 2.2429 |
| 24 | hybrid | cons | 294.841749 | 281.369874 | 1.217827 | 2.3201 |
| 24 | hybrid | lane335 | 484.719980 | 471.248106 | 2.039660 | 1.3853 |
| 24 | hybrid | uniform | 244.514365 | 231.042491 | 1.000000 | 2.8255 |
| 24 | native | aggr | 440.614476 | 427.142601 | 1.863931 | 1.5283 |
| 24 | native | any335 | 456.831688 | 443.359813 | 1.934698 | 1.4724 |
| 24 | native | batch200 | 1388.920725 | 1375.448851 | 6.002075 | 0.4746 |
| 24 | native | batch335 | 436.598018 | 423.126143 | 1.846404 | 1.5428 |
| 24 | native | cons | 305.843392 | 292.371517 | 1.275828 | 2.2328 |
| 24 | native | lane335 | 456.831688 | 443.359813 | 1.934698 | 1.4724 |
| 24 | native | original_aggr | 449.408437 | 435.936562 | 1.902305 | 1.4975 |
| 24 | native | uniform | 242.634104 | 229.162230 | 1.000000 | 2.8487 |
| 24 | skew | aggr | 496.182453 | 482.710579 | 1.630731 | 1.3524 |
| 24 | skew | batch200 | 1335.286180 | 1321.814305 | 4.465459 | 0.4939 |
| 24 | skew | batch335 | 554.349931 | 540.878056 | 1.827237 | 1.2069 |
| 24 | skew | cons | 356.740441 | 343.268566 | 1.159657 | 1.9018 |
| 24 | skew | lane335 | 519.995924 | 506.524049 | 1.711180 | 1.2888 |
| 24 | skew | uniform | 309.480500 | 296.008625 | 1.000000 | 2.2054 |

## All raw integer refits

Key 11 denotes 11/127/37 and 15 denotes 15/95/29. The cons schedule is 777776666655555 and aggr is 777666555544444. The original_aggr rows preserve the file order. Other native and skew rows use legal reverse-peeling order. Hybrid rows use the certified order. Labels batch, lane and any give the exact transition budget. The full JSON retains the 75 widths, observed ranks, timing, hashes and raw metrics for each candidate.

| Table | e₁ mHa | e₂ mHa | E_gap | Λ | λ_eff |
|---|---:|---:|---:|---:|---:|
| 11_hybrid_aggr | 118.749393406 | 268.771300757 | 6.995155769 | 418.996016738 | 76.242721643 |
| 11_hybrid_batch200 | 1005.321642963 | 921.273151493 | 21.051817204 | 806.789683821 | 183.099969645 |
| 11_hybrid_batch335 | 101.753309668 | 295.359645226 | 7.207629908 | 430.841536259 | 78.477657685 |
| 11_hybrid_batch385 | 47.878769093 | 192.435074986 | 5.469929809 | 369.332675608 | 63.328725641 |
| 11_hybrid_cons | 48.646059783 | 190.623563668 | 5.455698736 | 369.233830255 | 63.238377850 |
| 11_hybrid_lane335 | 101.560217370 | 286.858284174 | 6.884184304 | 420.675143849 | 75.793261254 |
| 11_hybrid_uniform | 20.817675130 | 156.873593010 | 4.965208316 | 339.739086565 | 57.871386556 |
| 11_native_aggr | 114.038199018 | 256.227979750 | 6.634377336 | 428.274990699 | 75.091016915 |
| 11_native_any335 | 117.252459144 | 343.654437830 | 7.954502750 | 471.002784196 | 86.196935967 |
| 11_native_batch200 | 1000.784575274 | 916.772824240 | 19.263160857 | 2941.408217449 | 336.081195412 |
| 11_native_batch335 | 115.084551833 | 362.898561925 | 8.272209715 | 473.416848879 | 88.113435180 |
| 11_native_cons | 45.688156573 | 146.541493011 | 4.988816439 | 357.829319058 | 59.543272409 |
| 11_native_lane335 | 117.252459144 | 343.654437830 | 7.954502750 | 471.002784196 | 86.196935967 |
| 11_native_original_aggr | 145.370586151 | 291.377405215 | 7.231379024 | 438.734054886 | 79.328504591 |
| 11_native_uniform | 18.839518341 | 19.726378549 | 4.066342204 | 285.382729718 | 48.004088759 |
| 11_skew_aggr | 131.314203958 | 344.454777627 | 8.182786960 | 450.453576274 | 85.469136518 |
| 11_skew_batch200 | 1002.392751371 | 869.992984248 | 19.202878649 | 1274.297190416 | 220.389650557 |
| 11_skew_batch335 | 127.923371595 | 374.073011305 | 8.919300909 | 454.082475551 | 89.558040091 |
| 11_skew_cons | 60.888792766 | 257.108263742 | 6.840216627 | 389.116066256 | 72.639437010 |
| 11_skew_lane335 | 126.312769429 | 389.162640665 | 9.101315635 | 460.502535587 | 91.101722857 |
| 11_skew_uniform | 22.436247360 | 212.057171649 | 5.816247642 | 352.364514973 | 63.757743231 |
| 15_hybrid_aggr | 115.474898480 | 280.972592098 | 7.155082344 | 376.069023670 | 73.009687435 |
| 15_hybrid_batch200 | 1068.409260471 | 1090.234360300 | 24.143986249 | 817.933593786 | 197.264854474 |
| 15_hybrid_batch335 | 124.479554774 | 431.443906138 | 8.810940077 | 408.078440975 | 84.341429413 |
| 15_hybrid_batch385 | 44.097537344 | 152.160155048 | 5.166306504 | 325.995459288 | 57.807388802 |
| 15_hybrid_cons | 44.717046573 | 150.365526345 | 5.121038987 | 329.003783542 | 57.822637128 |
| 15_hybrid_lane335 | 123.567493096 | 424.848262192 | 8.893564481 | 404.873638200 | 84.394574036 |
| 15_hybrid_uniform | 19.223921300 | 55.003698917 | 4.142672498 | 294.246684553 | 49.201357297 |
| 15_native_aggr | 114.426102278 | 299.642843589 | 7.534998896 | 381.775122782 | 75.475652029 |
| 15_native_any335 | 120.757674427 | 443.343230240 | 8.986911264 | 410.167564990 | 85.390365063 |
| 15_native_batch200 | 1043.295734029 | 1080.053829580 | 23.415535302 | 1682.971389635 | 279.762514785 |
| 15_native_batch335 | 123.282507336 | 457.409223863 | 9.145800545 | 415.193903177 | 86.665538621 |
| 15_native_cons | 46.875697806 | 171.652823629 | 5.256369114 | 336.369412782 | 59.232880804 |
| 15_native_lane335 | 120.757674427 | 443.343230240 | 8.986911264 | 410.167564990 | 85.390365063 |
| 15_native_original_aggr | 140.510084936 | 305.792117408 | 7.242083341 | 376.468228142 | 73.487283226 |
| 15_native_uniform | 19.577709654 | 19.181006847 | 4.055567417 | 284.661559574 | 47.879856564 |
| 15_skew_aggr | 140.811193647 | 395.265921682 | 9.536382530 | 389.708973636 | 85.684800893 |
| 15_skew_batch200 | 1171.845439434 | 1014.591406719 | 25.168955358 | 656.324494987 | 180.012575993 |
| 15_skew_batch335 | 146.097796807 | 424.446111718 | 10.127830666 | 393.600750225 | 88.713418052 |
| 15_skew_cons | 57.772917738 | 286.357527921 | 7.294582724 | 348.928217161 | 70.974365460 |
| 15_skew_lane335 | 134.772713199 | 410.965816430 | 9.991709952 | 390.154829063 | 87.731371295 |
| 15_skew_uniform | 23.719081262 | 235.114411274 | 6.210816152 | 323.966987903 | 63.131803121 |
| 22_hybrid_aggr | 145.299493459 | 438.929928077 | 9.313227154 | 355.434890434 | 80.831649410 |
| 22_hybrid_batch200 | 1370.274483336 | 1384.005636029 | 32.677824364 | 536.191803393 | 184.323961948 |
| 22_hybrid_batch335 | 130.635986779 | 439.329869742 | 9.387289627 | 350.423233604 | 80.566292986 |
| 22_hybrid_batch385 | 56.900035018 | 314.438982633 | 6.877501397 | 324.979167487 | 66.504054997 |
| 22_hybrid_cons | 56.864393503 | 305.822476966 | 6.675142501 | 322.695650601 | 65.295645928 |
| 22_hybrid_lane335 | 128.830966424 | 477.229223285 | 9.910118443 | 348.448812477 | 82.511378358 |
| 22_hybrid_uniform | 21.646292304 | 252.173182243 | 5.852185509 | 310.409934563 | 59.990874028 |
| 22_native_aggr | 173.070320891 | 498.282677011 | 11.142585908 | 335.248004179 | 85.714072087 |
| 22_native_any335 | 163.465747014 | 592.570164540 | 12.641028622 | 346.059918298 | 92.678536134 |
| 22_native_batch200 | 1387.940529295 | 1281.523859132 | 28.800821585 | 619.513462415 | 186.696293688 |
| 22_native_batch335 | 166.233354193 | 600.539557868 | 12.976920370 | 345.405434962 | 93.788043949 |
| 22_native_cons | 70.701898671 | 383.985156291 | 8.322268979 | 321.615532950 | 72.690314246 |
| 22_native_lane335 | 163.465747014 | 592.570164540 | 12.641028622 | 346.059918298 | 92.678536134 |
| 22_native_original_aggr | 160.169109761 | 483.355609739 | 10.711495213 | 331.747057248 | 83.619841555 |
| 22_native_uniform | 25.963668543 | 273.823680281 | 6.697164686 | 307.735507484 | 63.851849871 |
| 22_skew_aggr | 173.162305736 | 509.033992502 | 11.041636466 | 350.395954257 | 87.269535097 |
| 22_skew_batch200 | 1382.503067431 | 1310.313987770 | 30.374329731 | 562.516879123 | 182.344581562 |
| 22_skew_batch335 | 160.573649745 | 527.399225635 | 11.607212827 | 350.751260210 | 89.486097598 |
| 22_skew_cons | 71.596846668 | 385.863697485 | 8.553789011 | 327.592692681 | 74.371703244 |
| 22_skew_lane335 | 149.622111439 | 506.238980793 | 11.090112503 | 346.137820408 | 86.916190347 |
| 22_skew_uniform | 27.703724706 | 321.630445273 | 7.537972380 | 312.838314499 | 68.260619104 |
| 22_T212_aggr | 147.371259203 | 441.712343711 | 9.258363370 | 354.304890720 | 80.466449854 |
| 22_T212_batch200 | 1375.220174300 | 1391.675175991 | 33.473014078 | 557.001319612 | 190.180396871 |
| 22_T212_batch335 | 126.391359370 | 443.780032186 | 9.564803525 | 345.403641492 | 80.721437482 |
| 22_T212_cons | 53.374409494 | 302.835664223 | 6.750344444 | 321.209959147 | 65.505637744 |
| 22_T212_lane335 | 129.960587115 | 484.815788403 | 10.085998506 | 350.690316456 | 83.500878137 |
| 22_T212_uniform | 24.377331288 | 249.825356361 | 5.881994421 | 309.529863144 | 60.055873966 |
| 24_hybrid_aggr | 140.782848253 | 435.115205251 | 9.434363348 | 360.694884471 | 81.956366343 |
| 24_hybrid_batch200 | 1336.579604008 | 1395.078520237 | 32.346655554 | 525.825036749 | 181.579339589 |
| 24_hybrid_batch335 | 134.956737124 | 438.468029332 | 9.389107897 | 352.265790408 | 80.788413043 |
| 24_hybrid_batch385 | 56.866918410 | 304.525657599 | 6.675534624 | 327.030776922 | 65.739240840 |
| 24_hybrid_cons | 55.372927726 | 294.841748571 | 6.726255442 | 326.590706383 | 65.941053374 |
| 24_hybrid_lane335 | 128.253975454 | 484.719980380 | 10.057694124 | 353.901786378 | 83.771800885 |
| 24_hybrid_uniform | 22.171914314 | 244.514365447 | 5.818722950 | 312.826638376 | 60.055353994 |
| 24_native_aggr | 135.983089412 | 440.614475858 | 9.438687006 | 358.949094728 | 81.773635729 |
| 24_native_any335 | 126.045195704 | 456.831687741 | 9.536118212 | 350.903536341 | 81.250093272 |
| 24_native_batch200 | 1447.601159881 | 1388.920725421 | 32.461554020 | 544.477199267 | 185.190171293 |
| 24_native_batch335 | 124.359262914 | 436.598017810 | 9.364332401 | 351.694567080 | 80.616865099 |
| 24_native_cons | 57.560186066 | 305.843391682 | 6.886429363 | 326.187104150 | 66.671628108 |
| 24_native_lane335 | 126.045195704 | 456.831687741 | 9.536118212 | 350.903536341 | 81.250093272 |
| 24_native_original_aggr | 166.130141888 | 449.408436802 | 9.195510073 | 352.849949246 | 80.029451578 |
| 24_native_uniform | 23.543942763 | 242.634104190 | 5.829519403 | 312.749334964 | 60.103022688 |
| 24_skew_aggr | 160.072041711 | 496.182453404 | 10.540148769 | 357.658009929 | 86.188412970 |
| 24_skew_batch200 | 1343.412223322 | 1335.286179752 | 31.206857356 | 523.514626159 | 178.046692132 |
| 24_skew_batch335 | 162.157229963 | 554.349930774 | 11.381166960 | 358.284245112 | 89.587134479 |
| 24_skew_cons | 63.541678099 | 356.740440658 | 7.836184887 | 329.401784422 | 71.421990843 |
| 24_skew_lane335 | 152.926472385 | 519.995923879 | 11.014211605 | 356.215732433 | 87.895153738 |
| 24_skew_uniform | 23.657670255 | 309.480500029 | 7.128914130 | 314.653446685 | 66.599199602 |

## Reproduction and limits

24/63/24, 24/63/22, 11/127/37 and 15/95/29 received full refits. 26/63/20 is an auxiliary spectrum and raw continuous control. The synthetic rows test the compiler cost model only. The results are empirical and include no uploader, cloud execution or GPU imports.

The Windows numerical worker peak was 151,011,328 bytes and the compiler peak was 80,007,168 bytes. Their summed individual peaks bound overlapping heavy workers at 231,018,496 bytes. The workers used hard Windows working-set caps and single-threaded BLAS. The unmodified raw evaluator allocates larger virtual tensors and relies on OS paging. The cap applies to resident memory.

To reproduce from this lab with the named read-only dependencies, use Python 3.13 and the local MinGW toolchain. Put temporary files in this directory and disable bytecode. The scripts use only local Apache-2.0 sources and official read-only verification assets. Retain the accompanying notices.

~~~powershell
$env:TEMP = (Get-Location).Path
$env:TMP = $env:TEMP
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
g++ -O3 -std=c++17 -shared -static-libgcc -static-libstdc++ -o moves137.dll moves137.cpp
python -B spectrum.py
python -B hybrid.py
python -B prefix.py
python -B mixed.py
python -B more.py
python -B replay.py all
python -B compile137.py cons aggr water200
python -B summarize.py
python -B report.py
python -B chart.py
python -B hashes.py
~~~

Existing fits and verified circuit families are resumable. Use a fresh lab copy without generated folders to repeat every solve. results.json includes file-level provenance, complete curves, official pins and family replay records. SHA256SUMS.txt covers all files except itself.

