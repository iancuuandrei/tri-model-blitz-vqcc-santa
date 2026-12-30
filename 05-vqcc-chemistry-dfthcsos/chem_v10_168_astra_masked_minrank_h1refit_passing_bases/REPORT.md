<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN 168 · FeMoCo76o113e · CPU

**GO · VERIFIED 255,124,633.97766531**, improving the freshly replayed #167 score of 255,221,641.27224669 by **97,007.29458138**. The gain comes from the fixed-word chemistry fit. The best feasible table remains at 3,590 CCX per pass. The 3,450 CCX target was missed.

Winner 167M · 11/127/35 · 7-bit · e1 19.999802758085 mHa · e2 19.999817858597 mHa · Lambda 283.157541564109 · gap 3.91490025000166 in domain · lambda_eff 46.92270896432679 · T 13425.0 · total Q 405 · largest angle loader 128 qubits.

The unmodified Windows verifier checked the extracted archive with 64 shots per address, 94,272 shots. Each loader also passed the symbolic and bidirectional checks with 11 or more rejected mutations, zero word, phase, scratch and selection errors, and zero Z_POW. The 128-qubit limit applies to ANGLE circuits. Total Q is the separate walk resource.

The 15 loaders are byte-identical to #167. They were extracted, individually proved, checked against the unchanged words and packaged again. No recompilation was needed for the fixed-word fit.

CCX by loader B0 through B14 = [278.0, 270.0, 270.0, 270.0, 225.0, 225.0, 270.0, 225.0, 225.0, 270.0, 174.0, 270.0, 174.0, 270.0, 174.0]

best.zip SHA-256 = da4dc52333c9f939ed03c92584fc91e3012d627b85330c745e154bb3d9293b09

submission.npz SHA-256 = a4ec1c11f43e63dc2ff344bfa596d875955ad2f5efe73eace195e14279f68cb1

## Verification scope

VERIFIED means a fresh 64-shot unmodified dfthcsos.verify.verify family pass and matching raw replay. The raw replay uses SHA-checked packed FCIDUMP integrals and the official H1 routine. RAW_PASS and RAW_FAIL rows are chemistry screens. A standalone loader receipt measures only that transition. No score is assigned to an unverified family. Extrapolated walk scores are omitted.

The official verifier restores the fixed symmetry shifts. An exploratory beta adjustment in 167p therefore caused a discrepancy in the local replay. The exploratory change was discarded. replay_p.py recomputed the matching raw receipt using the official shifts. All retained official receipts agree with the separate replay to within 1e-10 Ha in both errors. The verifier file SHA-256 is 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d.

## Verified families

The c suffix denotes fixed-word polish. The bank prefix denotes masked low-address factorization. BU denotes masked output parity with H1 free during refit. WBU also weights H1 by the local tangent norm. Counts are observed per pass and may differ from expected CCX for conditional gates. The JSON includes every expected and observed loader price, compiler name, SHA-256, error counts, and expected savings against the same starting base.

| Family | Verdict | Score | CCX | e1 mHa | e2 mHa | Gap | Effective lambda |
|---|---|---|---|---|---|---|---|
| 167M | GO | 255,124,633.977665 | 3590.000000 | 19.99980276 | 19.99981786 | 3.914900250 | 46.922708964 |
| 167K | REVISE | 255,125,320.734103 | 3590.000000 | 19.99979551 | 19.99980660 | 3.914900250 | 46.922835273 |
| 167J | REVISE | 255,131,286.322888 | 3590.000000 | 19.99973015 | 19.99977753 | 3.914900250 | 46.923932469 |
| 167L | REVISE | 255,151,066.867131 | 3590.000000 | 19.99257145 | 19.99955437 | 3.914904000 | 46.927570521 |
| 167p | REVISE | 255,154,353.891106 | 3590.000000 | 19.99257145 | 19.99945798 | 3.914904000 | 46.928175073 |
| 167 | REVISE | 255,221,641.272247 | 3590.000000 | 19.99257145 | 19.97320831 | 3.914904000 | 46.940550617 |
| 12_111_35c | REVISE | 267,101,307.420637 | 3972.000000 | 19.52419151 | 19.99953447 | 3.914912000 | 46.960225081 |
| 12_111_35 | REVISE | 267,905,957.615742 | 3972.000000 | 19.52419151 | 18.51265307 | 3.914912000 | 47.101694079 |
| 15_95_29c | REVISE | 269,197,520.973872 | 4201.000000 | 19.79735278 | 19.99978923 | 3.914912000 | 46.964264606 |
| 15_95_29 | REVISE | 269,643,659.276289 | 4201.000000 | 19.79735278 | 19.24916475 | 3.914912000 | 47.042098002 |
| 12_111_33c | REVISE | 271,652,479.014548 | 4042.000000 | 19.23103464 | 19.99724559 | 4.058534442 | 47.920758860 |
| 15_95_27c | REVISE | 271,999,393.191370 | 4220.000000 | 19.38536934 | 19.99911320 | 4.059779136 | 48.012828137 |
| 15_95_27 | REVISE | 272,181,682.096511 | 4220.000000 | 19.38536934 | 19.99357738 | 4.059779136 | 48.045005436 |
| 12_111_33 | REVISE | 272,718,451.627780 | 4042.000000 | 19.23103464 | 19.66240067 | 4.058534442 | 48.108801379 |
| bank_12_111_33_25_16r | KILL | 273,097,376.288501 | 4040.000000 | 18.68562382 | 19.71754419 | 4.072368514 | 48.189416805 |
| 11_127_33c | REVISE | 273,135,394.465981 | 4156.000000 | 19.02170913 | 19.99977707 | 3.914912000 | 46.954562515 |
| 11_127_33 | REVISE | 274,229,194.524345 | 4156.000000 | 19.02170913 | 18.06526032 | 3.914912000 | 47.142597109 |
| bank_15_95_29_25_16r | KILL | 276,455,857.368182 | 4215.000000 | 19.27666150 | 19.21051546 | 4.077850648 | 48.135325804 |
| bank_12_111_35_25_16r | KILL | 276,668,836.616561 | 4041.000000 | 19.23553695 | 18.50060997 | 4.077213703 | 48.169012122 |
| 11_127_35c | REVISE | 279,598,552.561500 | 4224.997035 | 17.82834536 | 17.32528462 | 3.924854093 | 46.979726099 |
| 11_127_35 | REVISE | 279,620,045.555265 | 4225.002960 | 17.82834536 | 17.20134330 | 3.924854093 | 46.983299590 |
| bank_11_127_33_25_16r | KILL | 280,915,896.347517 | 4163.000000 | 18.75989826 | 18.06618427 | 4.076654367 | 48.245078748 |
| 11_127_37c | REVISE | 282,217,271.615147 | 4201.502551 | 16.91499542 | 16.03950386 | 3.920083314 | 46.950042438 |
| 11_127_37 | REVISE | 282,230,237.457396 | 4201.504068 | 16.91499542 | 15.96199426 | 3.920083314 | 46.952189856 |
| WBU_11_127_35_25_16 | KILL | 285,789,923.254277 | 4225.000037 | 17.32093884 | 17.09477718 | 4.067975950 | 48.020015510 |
| BU_11_127_35_25_16r | KILL | 286,191,523.747638 | 4233.000297 | 18.58051286 | 17.09497862 | 4.069887152 | 48.035191973 |
| bank_11_127_35_25_16r | KILL | 286,926,418.468929 | 4240.004084 | 18.97063834 | 17.13905545 | 4.083611812 | 48.112726624 |
| bank_11_127_37_25_16r | KILL | 290,375,486.965955 | 4231.501978 | 17.93159558 | 15.89385994 | 4.080098903 | 48.112758064 |

The compiler search used the #166 hybrid and its cache89 backend with different bounded search budgets. These are measurements of the emitted families. Differences include compiler seed and search effects. No global optimum or causal gate saving is inferred from those differences.

### Observed Pareto frontier

A row is dominated when another verified family has no larger expected CCX, e1, e2 and effective lambda, with strict improvement in at least one. Expected CCX removes conditional-gate sampling noise. The official scores above use the measured counts. This frontier describes the tested families only.

Nondominated families = 167M, 167K, 167J, 167L, 167p, 167, 12_111_35c, 12_111_35, 15_95_29, 12_111_33c, 12_111_33, bank_12_111_33_25_16r, 11_127_33c, 11_127_33, bank_12_111_35_25_16r, bank_11_127_33_25_16r, 11_127_37c, 11_127_37, bank_11_127_37_25_16r.

### Changes in expected CCX by loader

Positive values are savings against the original base for the same shape. Fixed-word fits use identical circuits. Where search budgets differ, these changes describe the two emitted files only.

| Route | Total saved | B0 | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 | B9 | B10 | B11 | B12 | B13 | B14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bank_11_127_33_25_16r | -7.0 | 0.0 | 0.0 | -1.0 | 0.0 | -1.0 | 0.0 | 0.0 | -1.0 | -1.0 | 0.0 | -2.0 | 0.0 | 0.0 | -1.0 | 0.0 |
| bank_11_127_35_25_16r | -15.0 | -1.0 | -0.5 | 0.5 | -2.5 | 1.5 | -0.5 | -0.5 | -0.5 | -1.5 | -1.5 | -2.0 | -1.0 | -2.5 | -1.5 | -1.5 |
| bank_11_127_37_25_16r | -30.0 | -4.0 | -5.0 | -5.5 | -4.5 | -3.0 | -4.5 | -2.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | 0.5 | 0.0 | 1.0 |
| bank_12_111_33_25_16r | 2.0 | -1.0 | 0.0 | -1.0 | 0.0 | 0.0 | 1.0 | 0.0 | -3.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 2.0 | 0.0 |
| bank_12_111_35_25_16r | -69.0 | -5.0 | -3.0 | -3.0 | -5.0 | -5.0 | -4.0 | -5.0 | -6.0 | -5.0 | -5.0 | -4.0 | -4.0 | -5.0 | -4.0 | -6.0 |
| bank_15_95_29_25_16r | -14.0 | -2.0 | -2.0 | -2.0 | -1.0 | -1.0 | -1.0 | -2.0 | -3.0 | -1.0 | 1.0 | 0.0 | 1.0 | -1.0 | 0.0 | 0.0 |
| BU_11_127_35_25_16r | -8.0 | -1.0 | 0.0 | -0.5 | -0.5 | 2.0 | -1.0 | -2.5 | 0.0 | 0.5 | -0.5 | -0.5 | -0.5 | -1.5 | -0.5 | -1.5 |
| WBU_11_127_35_25_16 | 0.0 | -0.5 | 0.0 | 0.0 | -0.5 | 2.0 | 0.5 | -0.5 | 1.0 | 1.0 | 0.5 | 0.0 | -0.5 | -1.0 | -1.0 | -1.0 |

The B0 search on the 15/95/29 bank refit required a second seed and a larger steering budget. Its successful receipt replaces the failed compilation attempt.
## C · Fixed-word fitting and dead cells

For each group, w maps the copy vector C into H1 coefficients wC. The first fit projects updates perpendicular to C, preserving wC and the gap. It minimizes the exact H2 one-norm with a smoothed absolute value and an error penalty, then rotates copy space. 167L uses this projection. 167J, 167K and 167M use successive joint fits. The joint fit also varies wC. With trial y and unit vector c along C, set x = y + (1/s - 1) yccᵀ and C_new = sC. This preserves yC exactly. Choose s from the remaining gap after the H1 eigensolve. The gradient includes the gap retraction, the matched eigenvalue derivative and the packed two-body Gram objective. All final checks use the original fixed shift.

A row starts live at orbital zero. A zero sine kills the child and a zero cosine kills the parent branch. All unreachable angles were perturbed simultaneously in the invariance check. The residual below is floating-point roundoff.

| Base | Dead | H1 | H2 | Max ΔU | Polished lambda_eff |
|---|---|---|---|---|---|
| 167 | 6658 | 91 | 6567 | 3.47e-16 | 46.922708964326795 |
| 11_127_37 | 5906 | 35 | 5871 | 3.64e-16 | 46.950042 |
| 11_127_35 | 6563 | 126 | 6437 | 3.22e-16 | 46.979726 |
| 11_127_33 | 6834 | 105 | 6729 | 3.51e-16 | 46.954563 |
| 12_111_35 | 5601 | 50 | 5551 | 2.66e-16 | 46.960225 |
| 15_95_29 | 6523 | 130 | 6393 | 3.34e-16 | 46.964265 |
| 12_111_33 | 5258 | 100 | 5158 | 3.3e-16 | 47.920759 |
| 15_95_27 | 6339 | 124 | 6215 | 3.36e-16 | 48.012828 |

## A · Paired shifts and surgical prefix

KILL for the tested post-hoc multi-leader edits. A common XOR mask preserves every internal delta of the shifted island. The next leader sees the changed predecessor. The search processes leaders in order, alternates the high and low syndrome offsets, and solves each 30-bit weighted syndrome by min-plus dynamic programming. It preserves the carrier and assigns zero stiffness to dead cells. A k suffix counts checks, f2 exempts addresses 0 through 31. The 167 runs preserve the compressed H1 tail and refit the free prefix and offsets. The other bases use W fitting, softening, one_grid, constrained coordinate and pair moves, offset fitting and copy rotation. The mix rows retain a pure-low term. L12 rows also remove that term on the three omitted masks.

Measured surgical costs include the prefix. The m28 trial cost 301 CCX, 31 above the original. The m24 B13 test cost 272 CCX, two more than the original. The m22 version saved nine CCX at 261. Both failed chemistry. The zero-carrier m24 trial raced the hybrid backends. On 12/111/35 B14 at m24 with no prefix, global3slice with peel 0 returned no circuit at seeds 182, 166, 168 and 321. The priority66 fallback passed the loader check at 248 CCX. The table failed e1. Only successfully emitted candidates are listed in the JSON.

| Route | B | fb | CCX | Q | Rejected mutations |
|---|---|---|---|---|---|
| A_11_127_33_10k612k614k6f2 | 14 | 2 | 272.0 | 128 | 11 |
| A_11_127_37_14k6f0 | 14 | 0 | 259.0 | 128 | 11 |
| A_12_111_35_10k612k614k6f2 | 14 | 2 | 264.0 | 128 | 11 |
| A_12_111_35_14k6f0 | 14 | 0 | 248.0 | 126 | 11 |
| A_167_13k2f2 | 13 | 2 | 301.0 | 128 | 11 |
| A_167_6k89k811k813k8f2 | 13 | 2 | 261.0 | 128 | 11 |
| A_167_9k611k613k6f2 | 13 | 2 | 272.0 | 128 | 11 |
| L12_11_127_37 | 12 | 2 | 247.0 | 128 | 11 |
| L12_11_127_37 | 14 | 2 | 205.0 | 128 | 11 |
| L12_12_111_35 | 14 | 2 | 197.0 | 128 | 11 |

## B · What the masks actually permit

For a rigid cell (h,l), write the 30-bit delta as u(h) XOR v(l) XOR U(h,l)V. XOR around a rigid bipartite cycle cancels both additive terms. Every resulting parity belongs to the row span of V. Gaussian elimination on the incidence equations produces a lower bound from the rank of the resulting cycle vectors. For simultaneous edits the test treats a cell as flexible whenever either endpoint can change. This only weakens the bound. The certificate concerns the specified splits, masks and output rank, without restricting other possible circuit designs.

With H1 live bits fixed, all 126 dense B6–B14 cases on the seven unstructured bases and all eight dense leader cases on #167 have rank lower bound 30 even at 38% free H2 bits. The two splits are counted separately. The same holds for all smaller tested masks. This explains why reducing individual bit-plane ranks frequently leaves the full mixed output rank unchanged. The proof does not cover regenerated H1 rows.

The bank solver alternates hard GF(2) systems for U and V, extending each with consistent soft equations in decreasing stiffness order. It works on full 16 or 8 address banks and leaves the partial bank untouched. Each accepted update checks every hard entry, propagates B6 through B14 and remeasures the compiler contraction. The second solver fits systematic rank-29 output factors and separable syndrome offsets. It tests 12 checks per batch and additionally relaxes H1 for BU. Schur weights rank proposals only. Neither search is exhaustive.

| Free H2 % | 4+7 planes reduced | 3+8 planes reduced | 4+7 BU feasible batches | 3+8 BU feasible batches |
|---|---|---|---|---|
| 15 | 132 | 0 | 0 | 0 |
| 20 | 316 | 0 | 0 | 0 |
| 25 | 488 | 0 | 15 | 17 |
| 30 | 661 | 12 | 47 | 46 |
| 35 | 807 | 23 | 66 | 66 |
| 38 | 904 | 32 | 70 | 68 |

REVISE for masked rank reduction with fresh H1. On 12/111/33 the 25% bank fit saved two expected CCX, but the effective lambda increased enough to worsen the walk score. The passing BU 11/127/35 example reduced B13 to m29 but cost 281.5 versus 281 expected CCX on the base. The tested mixed tables did not improve the record.

## Coupled chemistry replay

Each row is a materialized refit. Mask enumeration, random syndrome starts and individual plane solves are search diagnostics. Only selected completions were refitted and only passing finalists were sent to family verification. Failed chemistry has no finite official score. A positive chemistry screen alone does not establish a beat.

| Route | Replay | e1 mHa | e2 mHa | Gap | Effective lambda |
|---|---|---|---|---|---|
| A_11_127_33_10k612k614k6f2 | RAW_FAIL | 23.962362 | 19.602554 | 4.078332937 | 48.25902 |
| A_11_127_35_10k612k614k6f2 | RAW_FAIL | 25.266341 | 20.290216 | 4.166171443 | 48.636113 |
| A_11_127_37_10k612k614k6f2 | RAW_FAIL | 32.768104 | 21.323418 | 4.313587023 | 49.546226 |
| A_11_127_37_14k6f0 | RAW_FAIL | 43.675941 | 18.22074 | 5.219120856 | 54.465872 |
| A_12_111_35_10k612k614k6f2 | RAW_FAIL | 27.521894 | 20.70804 | 4.171799278 | 48.743205 |
| A_12_111_35_14k6f0 | RAW_FAIL | 26.340977 | 19.062474 | 4.127796221 | 48.47259 |
| A_167_13k2f2 | RAW_FAIL | 52.721085 | 19.945241 | 4.41199257 | 50.034374 |
| A_167_6k89k811k813k8f2 | RAW_FAIL | 309.850586 | 62.964381 | 55.781451581 | 183.312232 |
| A_167_9k611k613k6f2 | RAW_FAIL | 181.691277 | 30.834597 | 30.38740102 | 132.009938 |
| bank_11_127_33_25_16 | VERIFIED | 18.759898 | 18.066184 | 4.076654367 | 48.245079 |
| bank_11_127_35_25_16 | VERIFIED | 18.970638 | 17.139055 | 4.083611812 | 48.112727 |
| bank_11_127_37_25_16 | VERIFIED | 17.931596 | 15.89386 | 4.080098903 | 48.112758 |
| bank_12_111_33_25_16 | VERIFIED | 18.685624 | 19.717544 | 4.072368514 | 48.189417 |
| bank_12_111_35_25_16 | VERIFIED | 19.235537 | 18.50061 | 4.077213703 | 48.169012 |
| bank_15_95_27_25_16 | RAW_FAIL | 19.569936 | 20.0539 | 4.080586846 | 48.168472 |
| bank_15_95_29_25_16 | VERIFIED | 19.276661 | 19.210515 | 4.077850648 | 48.135326 |
| bank_167_25_16 | RAW_FAIL | 24.78739 | 19.564977 | 4.184064246 | 48.722755 |
| BU_11_127_33_25_16 | RAW_FAIL | 30.017715 | 18.083503 | 4.137034651 | 48.60342 |
| BU_11_127_35_25_16 | VERIFIED | 18.580513 | 17.094979 | 4.069887152 | 48.035192 |
| BU_11_127_37_25_16 | RAW_FAIL | 30.160361 | 15.867614 | 4.122389856 | 48.362724 |
| BU_12_111_33_30_16 | RAW_FAIL | 29.536119 | 19.756417 | 4.097237744 | 48.340709 |
| BU_12_111_35_25_16 | RAW_FAIL | 22.341187 | 18.4651 | 4.091680901 | 48.256291 |
| BU_15_95_27_25_16 | RAW_FAIL | 17.669615 | 20.003845 | 4.078067656 | 48.155 |
| BU_15_95_29_30_16 | RAW_FAIL | 29.342494 | 19.31884 | 4.140531534 | 48.50773 |
| BU_167_25_16 | RAW_FAIL | 31.64625 | 19.596316 | 4.141978669 | 48.467296 |
| L12_11_127_33 | RAW_FAIL | 111.150566 | 65.247786 | 7.627429462 | 68.33122 |
| L12_11_127_35 | RAW_FAIL | 177.955699 | 80.228827 | 17.93216816 | 105.580807 |
| L12_11_127_37 | RAW_FAIL | 203.299836 | 80.645726 | 40.846200328 | 160.790115 |
| L12_12_111_35 | RAW_FAIL | 118.480687 | 75.922833 | 8.997459804 | 74.013057 |
| mix_11_127_33 | RAW_FAIL | 108.044459 | 63.805887 | 7.152336191 | 65.870459 |
| mix_11_127_35 | RAW_FAIL | 185.323573 | 76.135393 | 16.818515439 | 101.972547 |
| mix_11_127_37 | RAW_FAIL | 216.289925 | 72.965178 | 33.867138397 | 145.253139 |
| mix_12_111_35 | RAW_FAIL | 129.09663 | 70.52457 | 11.790146688 | 84.191527 |
| WA_11_127_37_10k612k614k6f2 | RAW_FAIL | 25.64508 | 21.307298 | 4.102281507 | 48.308864 |
| WA_11_127_37_14k6f0 | RAW_FAIL | 21.262401 | 18.209822 | 4.083469983 | 48.163575 |
| WBU_11_127_35_25_16 | VERIFIED | 17.320939 | 17.094777 | 4.06797595 | 48.020016 |
| WBU_11_127_37_25_16 | RAW_FAIL | 22.203077 | 15.867399 | 4.090171899 | 48.170123 |

## Reproduction and limits

Run Python with -B in this directory on Windows. guard166.py applies the working-set cap and single-thread environment before scientific imports and uses read-only Apache-2.0 libraries from the sibling research folders. common.py runs the census. cert.py 167 extracts and validates the original loaders. long.py, joint.py, joint2.py and joint3.py generate successive fixed-word candidates. Use release.py with the winning family name above for deterministic packaging and official replay. SHA256SUMS.txt includes the archive and all extracted files.

stiff.py generates weights. islands.py, mixed.py, l12.py and weighted.py handle the chemistry schedules. masked.py, freeh.py and banks.py run the factor searches. jointbounds.py reproduces the simultaneous cycle bounds. refine.py and bankfit.py refit selected tables. probe.py and lprobe.py emit individual loaders. The .cert.json files contain full receipts. results.json includes the mask sweeps, vector bases and refit records. No GPU, WSL or upload was used.

Windows hard working set = 220,000,000 bytes per worker. Maximum logged peak RSS = 220,008,448 bytes. See logs/peak.jsonl for process-level records.
