<!-- SPDX-License-Identifier: Apache-2.0 -->
# Seat 127 · Shared Boolean features, narrow words and sparse supports

**No new chemistry-qualified score.** 146 real KMBs passed the unmodified Windows simulator, totaling 28,922,752 shots across both directions. The largest loader used 128 qubits. Model projections hold λ fixed at the original normalization. None of the synthetic projections qualify as a challenge result.

1. **REVISE shared features.** GO for the zero-write polynomial implementation. KILL the tested RM3 chemistry replacements. No effective plane on any primary table admits exact degree three. The best isolated replacement still has 632.123 mHa two-body error.
2. **REVISE sparse and narrow loading.** At A=1588, rank 6 costs 151 CCX for J=5. At 80% per-edge sparsity the clustered support costs 144, a shared scattered support 387, and independent masks 549. Ask for actual transition supports and ranks before promising savings.
3. **KILL completion and J=2 as standalone routes.** Optimal ANF completion removes degree eleven. Degree ten is forced. The J=2 dense cache fits, but 38 calls cost too much. The official preparation model gives Q=369 at 24/63/24 and J=2.

[Measurements and seeds](results.json) · [KMBs and targets](kmb/) · [Saved refits](chem/) · [Interpolation witnesses](exact/)

### Evidence standard

**VERIFIED** means an actual emitted KMB was reloaded with the unmodified dfthcsos.scoreinfra.circuits module and passed recover_words_from_circuits in both directions. Each legal address received 64 independent shots per direction in eight groups of eight or four of sixteen. Each invocation used a distinct seed from the KMB hash. The official method checks registers, repeatability, phase, scratch, selection and reverse clearance. Target equality and the measured two-way count were checked on every invocation. All CCX are unconditional. Z_POW, phase, scratch and word errors were zero. There were 1,031 rejected mutations, including 9 native faults. Remaining tests were symbolic, including deletion of a CCX and a phase repair from each decoded program.

The formal check represents each output as a distinct input variable XOR an address truth table. Nonlinear controls and HMR never depend on public words. Before each new measurement the previous random phase coefficient must vanish identically across all 2,048 addresses. Scratch is clean, selection is restored and output deltas agree on legal addresses. Thus the logical XOR operation is unitary and self-inverse for arbitrary input words, with measurement-assisted cleanup. The implementation uses HMR and feed-forward as requested. It is not a measurement-free gate list.

All circuits are tested as isolated zero-to-delta loaders. For both complete D=180 families, all 15 deltas were also XOR accumulated and compared against the fitted words. No claim of a full official submission run is made. **PROJECTED** means a model price for a repeated cost at a frozen baseline λ. Some fixtures cannot occur as the final padded transition. No 75-angle family is inferred from a single synthetic loader.

## 1 · Shared features

Cache the 55 pair products of the selection bits. Each cubic costs one additional product using a cached pair and one address bit. A triple of arbitrary linear forms also works. The first two multiply to an XOR of retained quadratics and affine terms. Compute that combination into a quadratic pivot, dress a linear pivot with the third form, and undo both after the cubic is released. Each output contribution uses only X or CX. For an AND ancilla, HMR outcome m contributes a phase (-1)^(mxy), canceled by CZ conditioned on m. Retaining the pairs and streaming one cubic at a time takes at most 56 scratch qubits. D counts nonlinear products, including the 55 quadratic parents. Full RM3 needs 220. Smaller D values name subspaces.

| D | A=1588 CCX | A=1219 CCX | write CCX | loader Q | 24/63/24 M projected | 24/63/20 M projected |
|---|---:|---:|---:|---:|---:|---:|
| 55 | 55 | 55 | 0 | 101 | 130.247 | 121.839 |
| 120 | 120 | 120 | 0 | 102 | 165.959 | 157.459 |
| 150 | 150 | 150 | 0 | 102 | 182.441 | 173.900 |
| 165 | 165 | 165 | 0 | 102 | 190.682 | 182.120 |
| 175 | 175 | 175 | 0 | 102 | 196.177 | 187.600 |
| 180 | 180 | 180 | 0 | 102 | 198.924 | 190.340 |
| 220 | 220 | 220 | 0 | 102 | 220.900 | 212.260 |

The first two columns of CCX counts are VERIFIED on seeded unrestricted 35-bit fanouts. The retained D=180 fits of A=1588 and A=1501 also produced 15 VERIFIED transitions each, with 180 CCX and Q=102 throughout. All 30 use zero output CCX. The full-pass gate sum is 2,700 per family. The 24/63/20 projection borrows λ from 24/63/24 and lacks a corresponding refit.

### Expressivity and chemistry

A=1501 is the 15/95/29 margin table because 76 + 15×95 = 1501. The #106 diagnostic has 1588 addresses. All rotations use the original order, seven-bit words and angle πw/64. Planes below run from bit 5 to bit 0. Bit 6 XOR bit 5 is preserved. It is zero on both #106 controls. It varies on the inherited 1219 control, so that table would require a separate carrier circuit. The price of a pure polynomial loader does not include that additional carrier. The top-b tests retain all lower bits exactly, simulating a perfect residual loader. No hybrid gate price is claimed.

The exact test solves the punctured interpolation problem. For approximation, greedy local search flips ordinary or translated monomials with a Hamming objective over legal rows. The adaptive spaces retain all quadratic parents, rank ordinary and 260 candidate random linear-form triples by residual gains, then greedily retain independent directions. Each triple is a GL(11,2) image of an ordinary cubic. No unused row contributes to the objective. Exact minima of the nonlinear nearest-codeword problem are unknown. All interpolated degrees and all reported errors of the selected words were computed directly.

| A | fit | legal dimension | sheared triples | bit 5 % wrong | 4 | 3 | 2 | 1 | 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1588 | rm2 | 67 | 0 | 43.71 | 44.41 | 44.54 | 44.65 | 44.51 | 44.59 |
| 1588 | rm3 | 229 | 0 | 40.59 | 40.85 | 41.03 | 41.03 | 40.79 | 40.83 |
| 1588 | 150 | 162 | 88 | 42.18 | 42.50 | 42.43 | 42.35 | 42.46 | 42.46 |
| 1588 | 165 | 177 | 102 | 42.05 | 42.31 | 42.19 | 42.14 | 42.36 | 42.33 |
| 1588 | 180 | 192 | 112 | 41.76 | 42.05 | 42.02 | 41.94 | 42.04 | 42.08 |
| 1501 | rm2 | 66 | 0 | 43.44 | 44.33 | 44.42 | 44.45 | 44.48 | 44.28 |
| 1501 | rm3 | 222 | 0 | 40.31 | 40.50 | 40.69 | 40.63 | 40.53 | 40.63 |
| 1501 | 150 | 161 | 87 | 41.62 | 42.23 | 42.25 | 42.25 | 42.22 | 42.29 |
| 1501 | 165 | 176 | 98 | 41.48 | 41.83 | 42.00 | 41.92 | 41.86 | 41.94 |
| 1501 | 180 | 191 | 110 | 41.27 | 41.67 | 41.77 | 41.75 | 41.73 | 41.82 |
| 1219 | rm2 | 65 | 0 | 43.25 | 43.12 | 43.22 | 43.36 | 43.43 | 43.84 |
| 1219 | rm3 | 213 | 0 | 39.47 | 39.57 | 39.37 | 39.63 | 39.60 | 39.50 |
| 1219 | 150 | 160 | 84 | 40.91 | 40.93 | 40.84 | 40.97 | 41.14 | 41.16 |
| 1219 | 165 | 175 | 96 | 40.61 | 40.74 | 40.77 | 40.82 | 40.82 | 40.97 |
| 1219 | 180 | 190 | 108 | 40.46 | 40.53 | 40.50 | 40.60 | 40.64 | 40.78 |

For e₂, pack the lower triangle of each normalized ray projector with √2 on off-diagonal entries, form X as Wᵀ times the stacked projectors within each group, then accumulate 1000‖XᵀX−M‖F in FP64 panels. M is #106’s pinned, read-only memory map of the shifted target. For e₁, subtract the offset contraction from the pinned one-body base, diagonalize, assign eigenvalues to the 76 submitted rows by maximum absolute overlap and evaluate the Frobenius residual in mHa. The control offset equals H2_I minus the sum of W over bases. The three original error pairs agree with the prior raw receipts. There was no new FCIDUMP parse.

Each W refit whitens the within-group projector span and solves the exact conditional rank-C positive-semidefinite approximation by retaining the largest C positive eigenmodes of the projected residual. Six alternating sweeps were allowed for single batches and eight for whole tables. This is a finite block-coordinate refit. Global optimality is unknown. A least squares offset preserves the original one-body target as closely as possible in the new span. Energy and λ were not optimized. An error pair alone cannot certify feasibility. Both errors must be under 20 mHa for the requested test.

| A | all 75 angles | original W, e₁ / e₂ mHa | refit e₁ / e₂ mHa |
|---|---:|---:|---:|
| 1588 | baseline | 19.908 / 22.663 | — |
| 1588 | rm3_top2 | 71722.645 / 12348.720 | 34070.412 / 8147.731 |
| 1588 | rm3_top3 | 71815.655 / 12322.149 | 34485.424 / 8367.804 |
| 1588 | rm3_top4 | 73129.886 / 12354.185 | 34373.662 / 8333.173 |
| 1588 | rm3_top6 | 71937.602 / 12360.097 | 35145.454 / 8347.412 |
| 1588 | rm2_top6 | 97343.540 / 14789.498 | 54810.187 / 9085.205 |
| 1588 | 150_top6 | 84295.457 / 13362.295 | 41969.719 / 8669.786 |
| 1588 | 165_top6 | 74697.771 / 13015.818 | 40160.929 / 8648.597 |
| 1588 | 180_top6 | 81559.156 / 12965.170 | 40041.297 / 8683.681 |
| 1501 | baseline | 19.879 / 19.256 | — |
| 1501 | rm3_top2 | 57169.203 / 11222.209 | 32919.811 / 7382.054 |
| 1501 | rm3_top3 | 58006.748 / 11267.986 | 33704.975 / 7601.231 |
| 1501 | rm3_top4 | 59190.459 / 11310.565 | 33391.647 / 7665.909 |
| 1501 | rm3_top6 | 57148.475 / 11306.681 | 33649.985 / 7700.706 |
| 1501 | rm2_top6 | 87535.175 / 13186.094 | 52879.422 / 8813.596 |
| 1501 | 150_top6 | 63101.383 / 11555.619 | 35960.828 / 7797.151 |
| 1501 | 165_top6 | 61650.248 / 11441.481 | 35871.465 / 7654.200 |
| 1501 | 180_top6 | 60267.894 / 11378.885 | 34231.400 / 7589.396 |
| 1219 | baseline | 20.000 / 20.000 | — |
| 1219 | rm3_top2 | 49358.114 / 10892.074 | 29925.778 / 7878.205 |
| 1219 | rm3_top3 | 49344.054 / 10872.331 | 29417.734 / 7982.192 |
| 1219 | rm3_top4 | 48544.035 / 10902.874 | 30121.185 / 8108.082 |
| 1219 | rm3_top6 | 49707.824 / 10884.490 | 30378.562 / 8077.301 |
| 1219 | rm2_top6 | 61072.002 / 11500.034 | 42392.585 / 8284.808 |
| 1219 | 150_top6 | 50137.254 / 11024.098 | 32657.319 / 8166.750 |
| 1219 | 165_top6 | 47592.902 / 10879.327 | 30670.136 / 7910.415 |
| 1219 | 180_top6 | 47437.301 / 10934.969 | 30927.473 / 8186.056 |

### One batch at a time

Replace five absolute angles in exactly one batch. The neighboring XOR transition changes as well. The one-batch result does not imply a free neighboring transition. Every column below gives e₁ / e₂ in mHa after the refit. Batch indices start at zero.

| A=1588 batch | RM3 | D=180 |
|---|---:|---:|
| 0 | 31237.172 / 7555.572 | 31006.632 / 7431.742 |
| 1 | 15070.938 / 3716.595 | 17046.651 / 4059.370 |
| 2 | 10067.645 / 2467.527 | 9243.903 / 2612.143 |
| 3 | 7520.132 / 2190.105 | 8402.378 / 2292.939 |
| 4 | 4742.391 / 1407.353 | 5939.949 / 1635.716 |
| 5 | 5760.747 / 1679.836 | 5514.723 / 1620.507 |
| 6 | 4668.170 / 1625.774 | 3975.498 / 1308.901 |
| 7 | 3065.844 / 1002.267 | 4151.493 / 1318.510 |
| 8 | 3969.395 / 1284.169 | 3786.812 / 1251.332 |
| 9 | 3337.925 / 1256.146 | 2959.510 / 1113.813 |
| 10 | 2775.502 / 890.658 | 4801.158 / 1088.543 |
| 11 | 5227.243 / 1199.297 | 4120.535 / 1061.734 |
| 12 | 2690.591 / 894.244 | 2719.925 / 917.452 |
| 13 | 2323.918 / 773.204 | 2488.042 / 885.856 |
| 14 | 2941.232 / 1017.803 | 2158.627 / 776.968 |

| A=1501 batch | RM3 | D=180 |
|---|---:|---:|
| 0 | 30213.165 / 6964.853 | 30445.761 / 7054.753 |
| 1 | 12498.316 / 3029.653 | 12806.764 / 2922.320 |
| 2 | 11377.765 / 2554.619 | 12028.984 / 2502.661 |
| 3 | 4657.213 / 1233.279 | 4851.838 / 1262.570 |
| 4 | 4487.316 / 1204.892 | 4266.783 / 1213.230 |
| 5 | 4996.706 / 1230.317 | 5261.459 / 1257.948 |
| 6 | 2718.431 / 833.956 | 3454.711 / 873.444 |
| 7 | 3551.298 / 869.203 | 4077.157 / 1053.569 |
| 8 | 2382.987 / 755.778 | 3077.445 / 929.708 |
| 9 | 3044.156 / 767.643 | 2923.148 / 780.839 |
| 10 | 3522.166 / 1003.758 | 3216.411 / 828.842 |
| 11 | 3649.540 / 869.138 | 3490.330 / 913.861 |
| 12 | 3467.846 / 916.901 | 4149.380 / 1066.846 |
| 13 | 2683.367 / 741.109 | 2815.308 / 774.632 |
| 14 | 2616.926 / 670.727 | 2497.629 / 632.123 |

| A=1219 batch | RM3 | D=180 |
|---|---:|---:|
| 0 | 29419.602 / 6244.934 | 30517.974 / 6326.992 |
| 1 | 12505.984 / 2684.702 | 13620.935 / 2842.051 |
| 2 | 4937.965 / 1077.198 | 4610.925 / 1146.190 |
| 3 | 6986.404 / 2015.168 | 6515.640 / 1851.234 |
| 4 | 8657.943 / 1695.540 | 7918.905 / 1650.981 |
| 5 | 10530.009 / 2492.761 | 9632.633 / 2420.270 |
| 6 | 5324.209 / 1304.633 | 5440.480 / 1243.005 |
| 7 | 6401.580 / 1734.524 | 7887.542 / 2021.697 |
| 8 | 4273.406 / 1125.439 | 3648.340 / 1097.860 |
| 9 | 3787.592 / 913.704 | 4150.146 / 994.842 |
| 10 | 5649.396 / 1221.960 | 5938.548 / 1391.130 |
| 11 | 4602.272 / 1246.592 | 11310.019 / 1623.819 |
| 12 | 3866.495 / 1259.932 | 4581.318 / 1451.457 |
| 13 | 3476.247 / 893.052 | 3436.928 / 968.200 |
| 14 | 3496.127 / 931.502 | 3804.817 / 973.099 |

### Independent W-free test on the selected words

For any W, each column of XᵀX must lie in the span of the two-body ray projectors. Restrict M to its 76 diagonal-pair columns and project them onto that full span without enforcing rank C or the group restrictions. The orthogonal residual is a lower bound on e₂. Cholesky solves use Gᵢⱼ=(uᵢ·uⱼ)². These FP64 estimates are independently replayed from the saved words. They are numerical bounds on the displayed fixed fits, with no bound on other RM3 approximations. The ledger records normal-equation residuals and minimum pivots.

| A and fit | e₂ bound mHa | replayed e₂ mHa |
|---|---:|---:|
| 1588_rm3_batch13 | 119.287 | 773.204 |
| 1588_rm3_top6 | 3,317.596 | 8,347.412 |
| 1588_rm3_top2 | 2,993.161 | 8,147.731 |
| 1588_180_batch14 | 110.940 | 776.968 |
| 1588_180_top6 | 3,513.669 | 8,683.681 |
| 1501_rm3_batch14 | 102.476 | 670.727 |
| 1501_rm3_top6 | 3,320.977 | 7,700.706 |
| 1501_rm3_top2 | 3,041.269 | 7,382.054 |
| 1501_180_batch14 | 104.604 | 632.123 |
| 1501_180_top6 | 3,308.851 | 7,589.396 |
| 1219_rm3_batch13 | 212.238 | 893.052 |
| 1219_rm3_top6 | 4,045.167 | 8,077.301 |
| 1219_rm3_top2 | 3,858.231 | 7,878.205 |
| 1219_180_batch13 | 235.076 | 968.200 |
| 1219_180_top6 | 4,214.838 | 8,186.056 |

## 2 · Narrow and sparse loaders

### VERIFIED narrow CCX per loader

Each test projects the first real transition to r active physical bits, taking bit 5 across the J lanes, then bit 4, and so on. Every other bit is zero. The measured mixed output rank at split 16 equals r. These are actual projected deltas, with no assertion that the changed chemistry passes. A dash means unmeasured or beyond the available six effective bits per lane. Each cell reports CCX followed by loader Q.

| A=1588 rank | J=5 | J=4 | J=3 | J=2 |
|---|---:|---:|---:|---:|
| 1 | 65 / 89 | 65 / 82 | 65 / 75 | — |
| 2 | 89 / 89 | 89 / 82 | 89 / 75 | — |
| 3 | 113 / 89 | 113 / 82 | 113 / 75 | — |
| 4 | 133 / 115 | 133 / 108 | 133 / 101 | — |
| 5 | 143 / 107 | 143 / 100 | 143 / 93 | — |
| 6 | 151 / 123 | 151 / 116 | 151 / 109 | 151 / 102 |
| 7 | 171 / 127 | 163 / 128 | 159 / 125 | 159 / 118 |
| 8 | 195 / 127 | 187 / 128 | 181 / 127 | 167 / 128 |
| 9 | 213 / 115 | 211 / 128 | 205 / 127 | — |
| 10 | 229 / 115 | 229 / 108 | 229 / 127 | — |
| 12 | 261 / 127 | 261 / 128 | 261 / 127 | 199 / 128 |
| 15 | 309 / 115 | 309 / 128 | 297 / 127 | — |
| 16 | — | 325 / 108 | — | — |
| 18 | 357 / 115 | 357 / 108 | 357 / 101 | — |
| 20 | 389 / 115 | — | — | — |
| 24 | — | 453 / 108 | — | — |
| 30 | 549 / 115 | — | — | — |

| A=1501 rank | J=5 | J=4 | J=3 |
|---|---:|---:|---:|
| 6 | 145 / 121 | 145 / 114 | 145 / 107 |
| 8 | 187 / 127 | 179 / 128 | 169 / 128 |
| 9 | — | — | 193 / 128 |
| 10 | 226 / 112 | 226 / 105 | 217 / 128 |
| 12 | 253 / 127 | 253 / 128 | 253 / 128 |
| 15 | 306 / 112 | 297 / 128 | 278 / 128 |
| 16 | — | 321 / 128 | — |
| 18 | 354 / 112 | 354 / 105 | 350 / 128 |
| 20 | 386 / 112 | — | — |
| 24 | — | 450 / 105 | — |
| 30 | 546 / 112 | — | — |

Two fresh compilers compete per fixture. A 5+6 split stores the legal high ANF basis. In a 4+7 split, the high address has five label bits and two class bits y,z. Up to four labels need a joint yz term. Given two label functions B,C, one product (y⊕C)(z⊕B) plus the cached yz and BC corrections generates yB⊕zC. XOR gates build the label combinations. The binary sequence of required high controls is reduced to distinct first and last uses by paired basis changes. The compiler segments a sequence that overflows available scratch. This is a feasible streaming schedule. No optimality claim applies. For either split, paired low terms LᵢHᵢ and LⱼHⱼ use (Lᵢ⊕Hⱼ)(Lⱼ⊕Hᵢ) with pure low and high corrections.

### PROJECTED thresholds and uniform widths

The official SpinFreeData_V1 model uses N=76, χ=10, β=7. T₀ is outer plus inner state preparation and Givens. Q is the sum of persistent state-preparation qubits and 7J, plus the maximum of the two preparation temporary counts and actual loader scratch. Preparation dominates even with all 128 loader qubits used. A full pass P is priced at λQ(T₀+2P). For target S the largest integer P strictly below target is ceil((S/(λQ)−T₀)/2)−1. Uniform bounds divide by ceil(75/J) and round down.

| A | J | scratch | loaders | total Q | T₀ | λ | pass <185M | uniform <185M | <190M | <195M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1588 | 5 | 82 | 15 | 390 | 5462 | 46.958252797 | 2319 | 154 | 163 | 172 |
| 1588 | 4 | 89 | 19 | 383 | 5462 | 46.958252797 | 2412 | 126 | 134 | 141 |
| 1588 | 3 | 96 | 25 | 376 | 5462 | 46.958252797 | 2507 | 100 | 105 | 111 |
| 1588 | 2 | 103 | 38 | 369 | 5462 | 46.958252797 | 2607 | 68 | 72 | 76 |
| 1501 | 5 | 82 | 15 | 405 | 5751 | 46.957474303 | 1988 | 132 | 141 | 150 |
| 1501 | 4 | 89 | 19 | 398 | 5751 | 46.957474303 | 2073 | 109 | 116 | 123 |
| 1501 | 3 | 96 | 25 | 391 | 5751 | 46.957474303 | 2162 | 86 | 91 | 97 |
| 1501 | 2 | 103 | 38 | 384 | 5751 | 46.957474303 | 2254 | 59 | 62 | 66 |
| 1219 | 5 | 82 | 15 | 405 | 6422 | 46.862097009 | 1662 | 110 | 119 | 128 |
| 1588c20 | 5 | 82 | 15 | 389 | 5020 | 46.958252797 | 2553 | 170 | 179 | 188 |

Per-lane uniform effective width b uses r=Jb. Entries are measured loader CCX and projected millions if that cost repeats on every call. The actual last transition must clear any previous padding lanes. These repeated prices serve as a comparison at matched density.

| A | J | 1 bit | 2 bits | 3 bits | 4 bits | 6 bits |
|---|---:|---:|---:|---:|---:|---:|
| 1588 | 5 | 143 / 178.595 | 229 / 225.845 | 309 / 269.798 | 389 / 313.751 | 549 / 401.656 |
| 1588 | 4 | 133 / 189.130 | 187 / 226.036 | 261 / 276.609 | 325 / 320.349 | 453 / 407.828 |
| 1588 | 3 | 113 / 196.197 | 151 / 229.744 | 205 / 277.416 | 261 / 326.853 | 357 / 411.604 |
| 1588 | 2 | — | — | 151 / 293.495 | 167 / 314.565 | 199 / 356.706 |
| 1501 | 5 | — | 226 / 238.312 | 306 / 283.954 | 386 / 329.597 | 546 / 420.882 |
| 1501 | 4 | — | 179 / 234.604 | 253 / 287.158 | 321 / 335.450 | 450 / 427.064 |
| 1501 | 3 | — | 145 / 238.703 | 193 / 282.768 | 253 / 337.849 | 350 / 426.897 |

Rank thresholds below use the largest measured r passing each cut on A=1588. These apply to the particular projections and the compiler search in this directory.

| J | largest r under 120 CCX | under 160 | under 185M | under 195M |
|---|---:|---:|---:|---:|
| 5 | 3 | 6 | 6 | 7 |
| 4 | 3 | 6 | 3 | 4 |
| 3 | 3 | 7 | 2 | 2 |
| 2 | — | 7 | — | — |

### VERIFIED sparse CCX per loader at J=5

The support is the **XOR delta**. Two equal-size disjoint nonzero supports on consecutive absolute words can double it. Each active word is a reproducible uniform draw in 1…63, with bit 6 zero. Prefix means all five lanes share contiguous active rows from address zero. Scattered means shared randomly permuted support. Independent means separate permutations for the five lanes. Edge means a single active lane with scattered support and four zero lanes. No physical locality is inferred. Each cell gives CCX / projected millions.

| target zeros | active per edge | prefix | scattered | independent | one edge | independent union rows |
|---|---:|---:|---:|---:|---:|---:|
| 50% | 794 | 303 / 266.501 | 549 / 401.656 | 549 / 401.656 | 151 / 182.991 | 1529 |
| 75% | 397 | 177 / 197.275 | 466 / 356.055 | 549 / 401.656 | 151 / 182.991 | 1219 |
| 80% | 318 | 144 / 179.145 | 387 / 312.652 | 549 / 401.656 | 151 / 182.991 | 1072 |
| 85% | 238 | 123 / 167.607 | 307 / 268.699 | 549 / 401.656 | 151 / 182.991 | 879 |
| 90% | 159 | 104 / 157.168 | 228 / 225.295 | 549 / 401.656 | 151 / 182.991 | 637 |

The prefix implementation decodes only occupied banks using a pruned binary tree. A split produces one child by AND and the other by XOR with the parent. Dependent scratch columns can be folded into later tree columns, measured and regenerated before cleanup. This frees the final low-monomial slot at 80 active banks. Paired low writes then close the entire loader. For scattered rows the minterm path keeps the 32×50 low and high bases and charges one AND per occupied address, fanning it out with CX. A dense fallback competes when supports are broad. These are method-specific thresholds. Other layouts or compilers may do better.

| support | strict cut | largest active k | minimum zero fraction | k CCX / M | k+1 CCX / M |
|---|---:|---:|---:|---:|---:|
| prefix | 120 CCX | 224 | 85.894% | 119 / 165.410 | 122 / 167.058 |
| prefix | 185M | 320 | 79.849% | 144 / 179.145 | 169 / 192.880 |
| prefix | 160 CCX | 320 | 79.849% | 144 / 179.145 | 169 / 192.880 |
| scattered | 120 CCX | 50 | 96.851% | 119 / 165.410 | 120 / 165.959 |
| scattered | 185M | 85 | 94.647% | 154 / 184.639 | 155 / 185.188 |
| scattered | 160 CCX | 90 | 94.332% | 159 / 187.386 | 160 / 187.935 |
| independent | 185M | 17 | 98.929% | 151 / 182.991 | 156 / 185.738 |

Boundary pairs were simulated independently. The prefix transition near 80% is a scratch-capacity step from a four-row to an eight-row bank. For the shared scattered minterm method each new address adds a product. For independent masks the union size is monotone in k because seeds and permutations are fixed. The 185M threshold uses the primary frozen λ and J=5. The percentages round the exact ratio (1588−k)/1588.

## 3 · Exact completion and the two-lane test

Legal addresses form a down-set under bit inclusion. For every legal mask u the unique binary ANF coefficient is the XOR of values on submasks of u, all legal. No unused value can change it. Ordering numerically makes the evaluation matrix unit lower triangular, including the square tail block. Set every illegal coefficient to zero and solve the free values by the inverse subset transform. This simultaneously minimizes the ANF degree and the number of nonzero masks for this address basis. The saved completions were inverted and every legal word checked. A linear address shear applied to the full Boolean cube preserves degree, so it cannot make an exact degree-three extension possible.

In a split with m low values, transform both dimensions. H is the rank of the high coefficient rows after dropping constant and linear high terms. H mixed also excludes the pure-high low column. This measures a linear cache dimension, not a universal nonlinear lower bound. Only the final legal bank can be partial. Project the complete rows onto its fixed coordinates and solve the GF(2) membership system. If consistent, copy the witnessed whole linear combination. Otherwise pay one extra rank. All further high coefficient rows may be zero. The results are exact minima for each stated flattening separately. M is mixed output rank. These rank objectives need not share one completion.

| source A | free rows | RM3 dimension | exact planes / 450 | degree zero pad → min | 4-flat bit lower bound | greedy RM3 errors |
|---|---:|---:|---:|---:|---:|---:|
| 1588 | 460 | 229 | 0 | 11 → 10 | 27403 | 291940 |
| 1501 | 547 | 222 | 0 | 11 → 10 | 25458 | 273895 |
| 1501_compressed | 547 | 222 | 0 | 11 → 10 | 25431 | — |
| 1219 | 829 | 213 | 0 | 11 → 10 | 20971 | 216808 |
| 1473 | 575 | 222 | 0 | 11 → 10 | 25146 | — |

The error lower bound sums, separately for each plane, the best disjoint coordinate 4-flat parity count. Every odd flat needs at least one flip because a restricted cubic has even XOR. This certifies a floor without assuming the greedy Hamming fit is optimal. The #100 numerical input has 1473 rows, giving 575 unused addresses. Both #106 margin and compressed controls have 1501 rows.

| A | m | H with zero values | min H | min H mixed | Σ extra rank saved vs zero tail ANF | Σ M |
|---|---:|---:|---:|---:|---:|---:|
| 1588 | 16 | 98 | 92 | 91–92 | 0 | 450 |
| 1588 | 8 | 197 | 189 | 189 | 15 | 450 |
| 1501 | 16 | 93 | 86 | 86 | 0 | 450 |
| 1501 | 8 | 187 | 178 | 178 | 15 | 450 |
| 1501_compressed | 16 | 93 | 86 | 86 | 0 | 418 |
| 1501_compressed | 8 | 173–187 | 170–178 | 140–178 | 14 | 442 |
| 1219 | 16 | 76 | 69 | 68 | 0 | 385 |
| 1219 | 8 | 152 | 143 | 140–143 | 15 | 447 |
| 1473 | 16 | 92 | 84 | 84 | 15 | 368 |
| 1473 | 8 | 143–184 | 142–175 | 112–175 | 8 | 395 |

The min-H column is the range across the 15 transitions. The sum of extra rank saved compares the optimal completion against setting unused ANF coefficients to zero. A difference from padding **values** with zeros can be artificial. Per-transition ranks, witnesses and extension digests are recorded in results.json.

At A=1588 every H16 remains 92. Every H8 admits a one-axis reduction to 189. At A=1219 the corresponding minima are 69 and 143. The #100 single-row tail does allow H16 to drop by one per transition relative to zero ANF padding. The final bank always adds at most one row, so this completion step alone can save at most one dimension per split per transition. These are linear dimension gains. No CCX saving follows without a new physical circuit.

### J=2 VERIFIED on A=1588

At J=2, all 103 scratch slots are available. The dense projection keeps the equivalent of 100 bank values in a basis with free affine coordinates. No high refill is needed. The rank-6/7/8 probes use projected first-batch values with follower-like rank. They are not actual trained followers.

| rank | J=2 CCX / Q | projected pass | projected M | J=4 CCX / M | J=5 CCX / M |
|---|---:|---:|---:|---:|---:|
| 6 | 151 / 102 | 5738 | 293.495 | 151 / 201.432 | 151 / 182.991 |
| 7 | 159 / 118 | 6042 | 304.030 | 163 / 209.633 | 171 / 193.979 |
| 8 | 167 / 128 | 6346 | 314.565 | 187 / 226.036 | 195 / 207.165 |
| 12 | 199 / 128 | 7562 | 356.706 | 261 / 276.609 | 261 / 243.426 |

The extra calls overwhelm the per-loader advantage. This comparison settles the tested width schedules, without asserting a universal lower bound on two-lane synthesis.

## Provenance and reproduction

Windows x64 CPU only. Python 3.13.7, NumPy 2.4.4, native Kickmix 1.0.0. The enforced maximum working set was 247,996,416 bytes. The largest observed worker peak was **195,604,480 bytes**, with 149,188,608 in retained native checks and 195,604,480 in refits. Counts come from the Windows peak working set counter. No WSL, GPU, external upload or process manipulation was used.

Original code is Apache-2.0. Numerical sources are local #106, #100 and the 1219 hybrid input listed by #115. The latter is inherited, including the Apache numerical ancestry described in NOTICE. Its angle-word byte hash is 0341adafda4135bf3da7fa7e190d36e30ba7b4d74e874524c72945ab2ddce391. This is a clean-room compiler test using those fixtures. The inherited chemistry is not a new independent training run. See [NOTICE](NOTICE), [LICENSE](LICENSE), [input pins](results.json) and [the runner](run127.ps1).

Run from this directory with the original sibling input paths, official verifier, and Windows native extension available. The runner sets the single-thread environment before imports and keeps temporary files here. A rerun refreshes only this seat's outputs.

~~~powershell
Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_127_rm3_shared_feature_and_sparse_compiler'
.\run127.ps1
~~~

Detailed per-circuit receipts, isolated expected deltas, exact GF(2) witnesses and FP64 inputs are retained with the programs. The most useful next measurement is the union support and mixed rank of each **consecutive transition** after physically motivated ordering. Nothing here establishes a chemistry-qualified route under 185M.

