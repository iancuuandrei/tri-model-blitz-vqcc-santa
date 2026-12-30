<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo76o113e · V9 #109 · Cost and continuous shape study

**No sub-200M submission was demonstrated.** The lowest-cost compact continuous fit in this screen at J = 5 and 3,217 CCX was 24/63/20. Its 19.867908 mHa error leaves only 0.132092 mHa for locking. The 26/63/20 residual-clustered start gives 18.421386 mHa and 1.578614 mHa of headroom. The latter is the first GPU priority for recovery. Neither makes a comfortable seven-bit start. For comparison, #105's 24/63/24 is already at 13.471875 mHa. All scores here assume a loader price. None comes from running circuits.

**B = 47 remains the open problem.** The nominal cost winner over the requested rectangle is 24/47/16 with 3,432 / 3,845 CCX at λ_eff = 47. At 3,205 CCX, 27/47/18 carries the most copies under 200M. At 3,217, 24/47/20 and 30/47/16 tie at 480. The 30/47/16 joint fit gave 46.694720 mHa, and even the strongest of the four requested B = 47 fits missed 20 mHa. Their observed errors are upper bounds on what optimization can attain. The lower bounds are too small to exclude better fits.

**C = 26 is continuously feasible at B = 95.** Both R = 15 and R = 16 passed 20 mHa under the fixed shifts. Both exceeded λ_eff = 47, which is an internal screen. Google applies strict floors to Λ and the gap and sets no λ_eff ceiling. The 20 mHa limit applies to each of the two reconstructed errors after the circuits load their words.

**The strongest evidence for a shared-frame bottleneck comes from almost equal ranks.** The 528- and 520-copy controls differ by just 0.07954 mHa at the PSD limit. Restricting the relaxed fit to their 1,512 and 1,260 trained projectors widens that difference to 2.89997 mHa. Fixing their copy spans widens it to 3.55245 mHa. Their actual difference is 4.94419 mHa. The 784-copy B = 47 control has a 0.30645 mHa unrestricted tail yet loses at least 9.29205 mHa in its fixed projector span. These controls have different training histories, so the numbers diagnose the trained dictionaries without proving an intrinsic gap between shapes.

**Cold spectral clustering alone won one of ten matched tests.** The exception was 15/95/26. On 28/47/22, clustering lowered the two-sided factor loss from 5.85472 to 3.18018, but the moved spectral fit still gave 1,016.45 mHa versus 602.10 from pivots. All four exported seeds therefore cluster the unresolved spectrum of trained models. They are the four lowest-error runs with residual Ritz enrichment. For direct compression without new groups, [24/63/20](tuned/24_63_20.npz) is separately available with U, W, H2_I and raw pre-correction weights. Its measured λ_eff = 47.346296598 gives strict 2,919 / 3,326 CCX ceilings at J = 5, or 210.956443M at 3,217.

## How to read the atlas

[atlas.zip](atlas.zip) is a lossless, factorized grid. Each member is a NumPy uint16 matrix with columns B, R, C, T_nl, state-preparation persistent Q and temporary Q. For every member use `sub200_atlas.expand(z,j,goal)` to return Q and the largest integer p for each row. It covers J in 1…6, β = 7, χ = 10, N = 76 and goals 200, 205 and 215 million. Filter by p ≥ the proposed per-pass cost. [B47.csv](B47.csv) contains all 165 requested shapes for every J at both normalizations. [shortlist.csv](shortlist.csv) includes the padding comparison. [results.json](results.json) contains the detailed numerical history. Values with C > B are deliberately retained. Their maximum attainable rank is R min(B,C).

Write A = 76 + RB, s = ceil(log₂ A), T = T_nl, K = ceil(75/J), w ≤ 128 for the widest loader and p for the cost of the entire family on one traversal. With P and H denoting persistent and maximum temporary state-preparation qubits,

    Qⱼ = P + 7J + max(H, w − s − 7J)
    score = λ_eff Qⱼ (T + 2p)
    p_max = ceil((goal / (λ_eff Qⱼ) − T)/2) − 1.

The main scenario takes w = 128. For an integer λ_eff the code uses exact integer division with one subtracted from the target. Neighboring CCX values were checked for each scenario at 47. Fractional mean Toffoli counts from measurement-based circuits should be compared directly to the real strict bound. A negative ceiling means the state preparation alone is too expensive. Having nonnegative p is a cost test only.

**Exhaustion argument.** The outer envelope uses 46.78617, rounded down from the fixed-shift lower bound. Let L be each column's absolute weight sum, s′ its signed sum and o its offset. The verifier gives 2Λ − g = −g₀ + 2 tr(h₊) + ½Σ[(L + |s′ + o|)² − o²] ≥ −g₀ by triangle inequality. Here g₀ = −559.1324731485038 and g > 3.914898. Thus λ_eff > 46.786179592526. This bound is optimistic and need not be attainable.

Since B,R ≥ 1 and RB ≤ 1,972, each is bounded. For n = RC ≥ 8,192, outer address width is at least 14, outer word width at least 24 and the optimal outer QROAM exponent at least 4 (length > 128 times word width). Thus Q ≥ 50 + 26 + 7 + 384 = 467. Also T ≥ 1,950 + n. Already 46.78617 × 467 × 10,142 > 215M. For smaller n, B ≥ 33 forces k₂ = 4 since 31 × 17 exceeds 525, the k = 4 workspace fits and QR never starts lower in this box. The prefilter uses the exact outer costs and lower bounds on the positive inner contributions, retaining every potential hit. Every retained (B,n) uses unmodified SpinFreeData_V1. Holding (B,n) fixed, only ceil(log₂ R) changes the preparation costs. Enumerating all divisors R and all J therefore suffices. For the few small shapes with H below loader workspace a narrower loader can lower Q. They are far inside the zero-CCX envelope since outer temporary Q alone reaches 175 once n + 76 > 640. For a known narrower device substitute its w in the formula.

### J = 4 versus J = 5

For A = 1,501…1,840 the selection is 11 bits. H ≥ 90 covers both workspaces even at width 128. For identical words and normalization, J = 4 strictly wins exactly when

    p₄ − p₅ < 7 (T + 2p₅) / [2 (Q₅ − 7)].

For 24/63/20, p₅ = 3,217 permits p₄ ≤ 3,321. Its 19 loaders must average at most 174.79 CCX versus 214.47 for the 15 J = 5 loaders. At p₄ = 3,322 it loses. J = 3 at Q₅ − 14 uses the same formula with 14 and 25 batches. On these shapes J = 1 saves 28 qubits but needs 75 batches.

An unconditional impossibility claim is false. Use a word table whose first angle's low bit is the AND of two address bits and all other bits vanish. For either J, batch zero computes that bit with one CCX and batch one clears it with one CCX. Remaining XOR deltas are zero. Constant-width, clean full-XOR families exist for every A in the interval with p₄ = p₅ = 2, so the smaller Q wins. This counterexample is about the circuit contract only. Whether real FeMoCo words meet the crossover remains unmeasured. Equal average cost per circuit would give a 19/15 cost ratio and lose badly at the quoted loader prices.

### Dummy rows

Append unit vectors and exactly zero all their copy weights. They contribute nothing to X, the offsets, h′ or Λ. Retain the original active words at their remapped addresses. Loader cost is unchanged only if the compiler can exploit the free entries. For n = 408 the B = 32 to 33 change moves k₂ from 5 to 4, Q from 626 to 387 and T from 3,987 to 4,160 at R = 24. Up to B = 47, k₂ and ceil((B+1)/16) stay fixed, and the inverse QR cost plus B+1 is nondecreasing. Hence B = 33 is the cheapest padding for ≤33 active atoms when R and C are fixed in this interval. If 47 active atoms are needed, padding cannot emulate them. Going from 47 to 48 increases the forward inner term by RC. Adding zero copies also leaves declared C and its full resource cost intact.

## Numerical design and provenance

All fresh runs start from the #105 read-only packed M and context. Each off-diagonal symmetric orbital pair is multiplied by √2, so the packed norm equals the four-index Frobenius norm. The CPU eigensolve checks the top 800 eigenpairs. It includes a negative eigenvalue of −0.000297649784 Ha in every PSD tail. Global rank-k errors are sqrt(Σ omitted positive eigenvalues² + Σ negative eigenvalues²). Rank 414 gives 3.505856600 mHa and rank 432 gives 2.827787519. Neither tail imposes the group dictionary.

For a fixed span with orthonormal rows Q, the optimistic globally mixed rank-k squared residual is ‖M‖² − Σᵢ₌₁ᵏ max(λᵢ(Q M Qᵀ),0)². We apply this separately to the full projector dictionary and to the actual copy span. These numerical relaxations quantify where energy is lost. No finite sweep budget proves a global continuous minimum. Each group can only generate linear combinations of B rank-one orbital projectors. Even a B-dimensional orbital subspace allows B(B+1)/2 symmetric coordinates, while a shared dictionary spans at most B of them. Splitting a dense spectral mode among multiple groups can be essential.

1. For eigenmatrix Vᵢ, Dᵢ = Vᵢ² encodes the entire principal orbital profile. Maximize Σᵢ λᵢ tr(Π_group Dᵢ) by alternating leading-eigenspace extraction and balanced pair exchanges. This minimizes a one-sided surrogate. Two-sided losses are measured separately. We keep a cyclic fallback and use a 60-dimensional core to cluster when B > 60. The physical truncation uses min(B,76). Three alternating least-squares updates extract unit rank-one atoms. Two orbital tangent steps alternate with exact conditional covariance fits. A pivoted-Cholesky factor of M receives the same treatment. The pivot control shares this study's group law and is independent of the historical GPU implementation.
2. With group projectors P, Cholesky factor L of PPᵀ and Q = L⁻¹P, set X = LᵀW. In each sweep remove the other groups' Gram terms, project onto Q, then keep the C largest positive eigenpairs. This is the exact minimizer for one group with fixed directions and all other blocks fixed. The orbital updates themselves are local. Joint optimization uses a block-preconditioned L-BFGS objective ‖M − YᵀY‖²/4, with rows of Y stacked from WᵀP.
3. For equal total effective budget R(C−2), compare uniform C−2, adding two columns to the five heaviest groups while removing one from the lightest ten, and globally keeping the largest local singular values subject to C_max. The heavy heuristic helped all eight B = 47/63 transfers and hurt both B = 95 transfers. Singular-value allocation won every equal-budget comparison. A model with every group allowed C already contains these assignments by zero padding.
4. The stronger starts explicitly transfer internal independent continuous fits. B = 47 uses #91 28/47/28. R = 22 uses #91 22/63/26. B = 95 uses #105 15/95/29. R = 18 drops the two smallest self-Gram groups of #105 20/63/26, a destructive compression that makes this the weakest test. Other B = 63 transfers initially use #105 24/63/24. For the joint fits we start those two shapes from its trained 24/63/22 derivative. All source hashes and original metric replays are logged. Extra groups in the initial transfer use diagonal spectral deficits. In the stronger transfer, after 20 sweeps we diagonalize the residual inside the leading 800-dimensional spectral span, cluster its positive Ritz eigenmatrices, append new groups and refit. R = 18 continues its 14-sweep compression. Joint runs use 36 or 60 iterations. These transfers benefit from historical training, so gains over a cold start cannot be attributed solely to clustering.
5. The occupation matrix solve constrains eigenvalues to [0,2]. Offset-parallel rescaling targets gap 3.914912 while preserving h′. Orthogonal copy rotations reduce the absolute weight cost. For exported seeds a final pairwise rotation searches all row-zeroing angles. It preserves YᵀY, Yᵀo and ‖o‖². Readback uses the unmodified official reconstruct_x and lambda_h2, an independent tiled packed residual, and the implied exact one-body eigenvectors. This does not constitute a fresh raw-integral verifier run.

## Reproduction

Use native Windows Python with NumPy and SciPy. Run sequentially in this directory with bytecode generation disabled. The helper sets the hard working-set maximum before loading NumPy, clears CUDA_VISIBLE_DEVICES and restricts BLAS, OpenMP and MKL to one thread. The only molecular arrays read are #105 M.npy via mmap_mode='r', context.npz and the fixed shifts. Historical comparison and transfer fits are independently hashed. No FCIDUMP text, guarded archive, GPU, WSL or upload is used.

Run `python -B runtime109.py`, then `sub200_atlas.py`, `catalogue.py`, `spectral_group_lab.py`, `transfer.py`, `polish.py`, `diagnose.py`, `gauge.py 26_63_20 16_95_26 30_47_20 32_47_19`, and `summarize.py` with the same interpreter flags. Fresh, transfer and polish stages resume from per-shape JSON. To force a full recomputation, preserve the per-stage folders and cached chol.npy under separate names before running. BLAS and hardware can affect last digits and ordering. The archived results and seed hashes identify this run.



## Seed readback

Every row uses its measured normalization and J = 5. The final two integers are CCX per pass. The score columns are conditional on retaining the continuous normalization through angle locking.

| R/B/C | e₂ mHa | λ_eff | Λ | gap Ha | M @3217 | <200M | <215M |
|---|---|---|---|---|---|---|---|
| [26/63/20](seeds_sub200/26_63_20.npz) | 18.421386158 | 47.269999598 | 287.33460649 | 3.914912000 | 214.6422 | 2819 | 3226 |
| [16/95/26](seeds_sub200/16_95_26.npz) | 16.783461841 | 47.664505845 | 292.11788840 | 3.914912000 | 232.7112 | 2369 | 2758 |
| [30/47/20](seeds_sub200/30_47_20.npz) | 33.251146552 | 47.372375276 | 288.57206436 | 3.914912000 | 208.9350 | 2974 | 3381 |
| [32/47/19](seeds_sub200/32_47_19.npz) | 34.611836155 | 47.393925713 | 288.83289464 | 3.914912000 | 209.5278 | 2958 | 3365 |

The scripts save U[R,B,76], W[R,B,C], H2_I[R,C], H1_I and Hsym_lower in float64. No loaded angle words or quantized one-body rows are implicit. Use U and W for joint training, retain H2_I for reproduction and recompute offsets after training. The seed ledger includes hashes, the mixed-sign cost trace, reconstruction checks and ceilings for all six J values.

### Which measured fits could reach 200M or 215M?

At 3,217 CCX per traversal, 24/63/20 at J = 2 projects to 199.568049M and 26/63/20 at J = 1 to 199.231987M. Their respective budgets are only 3,229 across 38 batches and 3,239 across 75 batches. No implementation was timed at these J values. At J = 5, 24/63/20 has the more forgiving cost target for 215M, while 26/63/20 has more error margin. This table uses the measured post-rotation λ_eff for the exported seed.

| R/B/C | J | K | Q | <200M | <215M | M @3217 |
|---|---|---|---|---|---|---|
| 24/63/20 | 1 | 75 | 361 | 3340 | 3779 | 195.771918 |
| 24/63/20 | 2 | 38 | 368 | 3229 | 3659 | 199.568049 |
| 24/63/20 | 3 | 25 | 375 | 3122 | 3544 | 203.364180 |
| 24/63/20 | 4 | 19 | 382 | 3019 | 3433 | 207.160312 |
| 24/63/20 | 5 | 15 | 389 | 2919 | 3326 | 210.956443 |
| 24/63/20 | 6 | 13 | 396 | 2823 | 3223 | 214.752575 |
| 26/63/20 | 1 | 75 | 362 | 3239 | 3677 | 199.231987 |
| 26/63/20 | 2 | 38 | 369 | 3128 | 3558 | 203.084539 |
| 26/63/20 | 3 | 25 | 376 | 3021 | 3443 | 206.937092 |
| 26/63/20 | 4 | 19 | 383 | 2919 | 3333 | 210.789644 |
| 26/63/20 | 5 | 15 | 390 | 2819 | 3226 | 214.642196 |
| 26/63/20 | 6 | 13 | 397 | 2724 | 3123 | 218.494748 |

## Cost scenarios

The first limits use λ_eff = 47 and J = 5. Paired columns are strict <200M / <215M CCX ceilings. The λ_eff = 46.86 scenario explains the approximate scores in the brief. The last column is the largest integer overhead J = 4 can carry while strictly beating J = 5 at 3,217 CCX.

| R/B/C | A | T_nl | Q | J5 @47 | J5 @46.86 | J4 @47 | J3 @47 | Δ4 |
|---|---|---|---|---|---|---|---|---|
| 24/32/17 | 844 | 3987 | 626 | 1405 / 1660 | 1415 / 1671 | 1443 / 1701 | 1483 / 1743 | 58 |
| 24/33/17 | 868 | 4160 | 387 | 3417 / 3830 | 3434 / 3847 | 3519 / 3939 | 3624 / 4051 | 97 |
| 24/47/16 | 1204 | 4130 | 387 | 3432 / 3845 | 3449 / 3862 | 3534 / 3954 | 3639 / 4066 | 97 |
| 24/47/17 | 1204 | 4216 | 387 | 3389 / 3802 | 3406 / 3819 | 3491 / 3911 | 3596 / 4023 | 98 |
| 27/47/18 | 1345 | 4506 | 389 | 3216 / 3626 | 3232 / 3644 | 3316 / 3734 | 3420 / 3846 | 100 |
| 28/47/19 | 1392 | 4667 | 389 | 3136 / 3546 | 3152 / 3563 | 3236 / 3654 | 3340 / 3765 | 101 |
| 30/47/16 | 1486 | 4484 | 389 | 3227 / 3637 | 3243 / 3655 | 3327 / 3745 | 3431 / 3857 | 100 |
| 30/47/19 | 1486 | 4802 | 389 | 3068 / 3478 | 3084 / 3496 | 3168 / 3586 | 3272 / 3698 | 102 |
| 32/47/18 | 1580 | 4822 | 389 | 3058 / 3468 | 3074 / 3486 | 3158 / 3576 | 3262 / 3688 | 103 |
| 28/47/22 | 1392 | 4958 | 389 | 2990 / 3400 | 3006 / 3418 | 3090 / 3508 | 3194 / 3620 | 104 |
| 30/47/20 | 1486 | 4904 | 389 | 3017 / 3427 | 3033 / 3445 | 3117 / 3535 | 3221 / 3647 | 103 |
| 32/47/19 | 1580 | 4931 | 389 | 3004 / 3414 | 3020 / 3431 | 3104 / 3522 | 3208 / 3633 | 104 |
| 34/47/18 | 1674 | 4944 | 390 | 2983 / 3392 | 2999 / 3410 | 3083 / 3499 | 3186 / 3611 | 103 |
| 18/63/23 | 1210 | 4691 | 387 | 3152 / 3564 | 3168 / 3582 | 3253 / 3673 | 3358 / 3786 | 102 |
| 21/63/22 | 1399 | 4934 | 389 | 3002 / 3412 | 3018 / 3430 | 3102 / 3520 | 3206 / 3632 | 104 |
| 24/63/20 | 1588 | 5020 | 389 | 2959 / 3369 | 2975 / 3387 | 3059 / 3477 | 3163 / 3589 | 104 |
| 22/63/24 | 1462 | 5245 | 390 | 2833 / 3242 | 2849 / 3259 | 2932 / 3349 | 3036 / 3460 | 106 |
| 26/63/20 | 1714 | 5209 | 390 | 2851 / 3260 | 2867 / 3277 | 2950 / 3367 | 3054 / 3478 | 106 |
| 18/63/26 | 1210 | 4962 | 389 | 2988 / 3398 | 3004 / 3416 | 3088 / 3506 | 3192 / 3618 | 104 |
| 15/95/26 | 1501 | 5445 | 405 | 2530 / 2924 | 2546 / 2941 | 2623 / 3024 | 2719 / 3127 | 104 |
| 16/95/26 | 1596 | 5621 | 405 | 2442 / 2836 | 2458 / 2853 | 2535 / 2936 | 2631 / 3039 | 106 |
| 15/95/29 | 1501 | 5751 | 405 | 2377 / 2771 | 2393 / 2788 | 2470 / 2871 | 2566 / 2974 | 107 |
| 24/63/24 | 1588 | 5462 | 390 | 2724 / 3133 | 2740 / 3151 | 2824 / 3240 | 2927 / 3352 | 108 |

### Maximum RC inside the specified B = 47 rectangle

All ties are retained. The same p is held across J only for this sensitivity calculation. A larger RC does not imply a smaller realized error.

| J | p | goal M | count of 165 | max RC | R/B/C at max RC |
|---|---|---|---|---|---|
| 1 | 3205 | 200 | 118 | 728 | 28/47/26 |
| 1 | 3205 | 215 | 163 | 950 | 38/47/25 |
| 1 | 3217 | 200 | 114 | 720 | 30/47/24 |
| 1 | 3217 | 215 | 162 | 936 | 36/47/26 |
| 2 | 3205 | 200 | 96 | 672 | 28/47/24, 32/47/21 |
| 2 | 3205 | 215 | 158 | 900 | 36/47/25 |
| 2 | 3217 | 200 | 92 | 660 | 30/47/22 |
| 2 | 3217 | 215 | 158 | 900 | 36/47/25 |
| 3 | 3205 | 200 | 68 | 609 | 29/47/21 |
| 3 | 3205 | 215 | 149 | 840 | 35/47/24 |
| 3 | 3217 | 200 | 65 | 600 | 24/47/25, 25/47/24, 30/47/20 |
| 3 | 3217 | 215 | 147 | 832 | 32/47/26 |
| 4 | 3205 | 200 | 39 | 546 | 26/47/21 |
| 4 | 3205 | 215 | 134 | 780 | 30/47/26 |
| 4 | 3217 | 200 | 37 | 540 | 27/47/20, 30/47/18 |
| 4 | 3217 | 215 | 132 | 775 | 31/47/25 |
| 5 | 3205 | 200 | 19 | 486 | 27/47/18 |
| 5 | 3205 | 215 | 114 | 720 | 30/47/24 |
| 5 | 3217 | 200 | 18 | 480 | 24/47/20, 30/47/16 |
| 5 | 3217 | 215 | 113 | 713 | 31/47/23 |
| 6 | 3205 | 200 | 7 | 432 | 24/47/18, 27/47/16 |
| 6 | 3205 | 215 | 94 | 667 | 29/47/23 |
| 6 | 3217 | 200 | 7 | 432 | 24/47/18, 27/47/16 |
| 6 | 3217 | 215 | 92 | 660 | 30/47/22 |

### Full grid counts at p = 3,217 and λ_eff = 47

These counts apply the necessary rank cutoff R min(B,C) ≥ 290. They omit all accuracy, angle and circuit feasibility checks.

| J | K | <200M | <205M | <215M |
|---|---|---|---|---|
| 1 | 75 | 51940 | 59055 | 75678 |
| 2 | 38 | 46862 | 53561 | 68842 |
| 3 | 25 | 41967 | 47965 | 62581 |
| 4 | 19 | 38323 | 43448 | 56701 |
| 5 | 15 | 34731 | 39158 | 51082 |
| 6 | 13 | 31210 | 35955 | 46263 |

The archive holds 1,086,539 distinct R,B,C triples. Among them 55,255 satisfy A in 1,501…1,840 and the necessary rank cutoff. Every one saves exactly seven Q at J = 4. The allowed added CCX ranges from 55 to 170 for this full envelope at p5 = 3,217.

## What the spectral floor misses

Errors in mHa. Each successive column restricts the allowed span further. The global and dictionary columns permit arbitrary cross-group mixing. The third column after the shape fixes the current copy span but still allows arbitrary PSD mixing. The last column is a direct replay of the archived fit using the packed metric.

| R/B/C | global PSD | all projectors | copy span | actual | parameters¹ |
|---|---|---|---|---|---|
| 24/63/24 | 0.640356 | 5.122027 | 10.182568 | 13.471875 | 143064 |
| 24/63/22 | 0.967746 | 5.735822 | 11.828150 | 15.136780 | 141120 |
| 20/63/26 | 1.047283 | 8.635789 | 15.380605 | 20.080968 | 120760 |
| 28/47/28 | 0.306449 | 9.292048 | 13.920960 | 22.671077 | 124964 |
| 15/95/29 | 2.730975 | 5.506988 | 10.846770 | 12.475785 | 142110 |

¹ Generic local dimension count R[75B + BC − C(C−1)/2] after copy rotations. Symmetries, degeneracy and the chemical constraints can reduce the effective dimension.

## Fresh starts

The first two columns are the two-sided factor loss Σ λₖ ‖Vₖ − Π_g Vₖ Π_g‖² before diagonal dictionary extraction. The remaining columns are full residuals in mHa. Both spectral and pivot runs receive identical clustering, dictionary extraction, block sweeps and two orbital updates. B = 95 can span all 76 orbitals, but its rank-one dictionary remains restricted.

| R/B/C | cyclic | clustered | first PSD fit | spectral moved | pivot moved |
|---|---|---|---|---|---|
| 15/95/26 | 0.00000 | 0.00000 | 573.610 | 407.093 | 418.716 |
| 16/95/26 | 0.00000 | 0.00000 | 573.334 | 402.946 | 390.222 |
| 18/63/26 | 2.00450 | 0.86932 | 1242.216 | 764.604 | 620.570 |
| 22/63/24 | 2.00119 | 0.85544 | 1187.840 | 707.202 | 555.290 |
| 24/63/20 | 1.80586 | 0.84629 | 1215.377 | 727.353 | 527.782 |
| 26/63/20 | 1.76222 | 0.82895 | 1187.830 | 691.729 | 500.965 |
| 28/47/22 | 5.85472 | 3.18018 | 1852.660 | 1016.450 | 602.105 |
| 30/47/20 | 5.52342 | 3.13874 | 1808.223 | 989.231 | 591.385 |
| 32/47/19 | 5.28636 | 3.12345 | 1768.700 | 939.526 | 570.619 |
| 34/47/18 | 5.13341 | 3.09594 | 1748.230 | 912.219 | 547.152 |

## Transferred starts and joint fits

Values in mHa. The first three numeric columns show the rank-only lower bound, direct copy truncation and 14 fixed-frame sweeps. The joint runs use the initialization described in the methods. Raw residuals precede gap rescaling. The last two columns reflect the corrected joint fit before final seed gauge optimization.

| R/B/C | lower | truncated | fixed | raw | corrected | λ_eff |
|---|---|---|---|---|---|---|
| 15/95/26 | 4.6406 | 25.223 | 20.465 | 18.5184 | 18.792950 | 47.760914 |
| 16/95/26 | 3.4234 | 25.199 | 20.383 | 16.4861 | 16.783462 | 47.742828 |
| 18/63/26 | 1.8687 | 955.069 | 159.557 | 53.4431 | 53.566283 | 48.457051 |
| 22/63/24 | 0.9677 | 24.151 | 21.338 | 20.2868 | 20.566569 | 47.292177 |
| 24/63/20 | 1.6295 | 45.044 | 25.979 | 19.5756 | 19.867908 | 47.346297 |
| 26/63/20 | 1.0473 | 45.033 | 25.912 | 18.1007 | 18.421386 | 47.329778 |
| 28/47/22 | 0.4884 | 49.942 | 34.773 | 30.2440 | 30.449579 | 47.385704 |
| 30/47/20 | 0.5408 | 71.062 | 42.627 | 33.0721 | 33.251147 | 47.445404 |
| 32/47/19 | 0.5135 | 86.648 | 47.982 | 34.4132 | 34.611836 | 47.502117 |
| 34/47/18 | 0.5006 | 105.014 | 54.053 | 35.9196 | 36.118494 | 47.524733 |

### Fixed effective copy budget

Six conditional PSD sweeps per allocation, same input frame and R(C−2) columns in total. The full column uses all RC columns and 14 sweeps, so only the first three columns isolate allocation. Zero-copy blocks are allowed in the adaptive test.

| R/B/C | uniform C−2 | heavy five | singular values | full |
|---|---|---|---|---|
| 15/95/26 | 30.3308 | 31.2875 | 28.9556 | 20.4647 |
| 16/95/26 | 30.2414 | 30.9211 | 22.2434 | 20.3825 |
| 18/63/26 | 187.1618 | 186.5440 | 186.1018 | 159.5574 |
| 22/63/24 | 28.2922 | 26.8535 | 23.4161 | 21.3383 |
| 24/63/20 | 39.4748 | 37.5983 | 35.6611 | 25.9793 |
| 26/63/20 | 39.3895 | 37.2201 | 28.5769 | 25.9119 |
| 28/47/22 | 44.2463 | 42.9509 | 35.9086 | 34.7725 |
| 30/47/20 | 57.2361 | 54.3456 | 44.2883 | 42.6266 |
| 32/47/19 | 65.7172 | 60.8750 | 50.2543 | 47.9821 |
| 34/47/18 | 75.5808 | 68.4758 | 56.9248 | 54.0533 |

### Residual eigenblocks

The second column measures the compressed source before adding extra groups. The third includes residual Ritz clustering and 14 additional conditional sweeps. Improvements include added rank and solver iterations. They are not a controlled estimate of the benefit of clustering alone.

| R/B/C | before | after | joint raw | corrected |
|---|---|---|---|---|
| 16/95/26 | 20.3263 | 18.6328 | 16.4861 | 16.7835 |
| 26/63/20 | 23.0538 | 21.2939 | 18.1007 | 18.4214 |
| 30/47/16 | 70.4271 | 64.5856 | 46.5333 | 46.6947 |
| 30/47/20 | 42.2401 | 40.0370 | 33.0721 | 33.2511 |
| 32/47/19 | 47.7077 | 43.8355 | 34.4132 | 34.6118 |
| 34/47/18 | 53.6977 | 47.4747 | 35.9196 | 36.1185 |

Peak observed Windows working set across numerical stages was 223,928,320 bytes (223.928 MB). The hard maximum was set to 243,269,632 bytes per numerical process. Jobs ran serially.

## Seed SHA-256

- 26/63/20  3790563e8dacae3af1ada0c54db32f0549a4baa27485aef5549f12ee088d0197
- 16/95/26  719e4ace68d6aac61707d1ab57b4fe5d51faa2a14471ceb545f15e7d8526dabc
- 30/47/20  374f373de822548c5d4ac6280b6ff8f9be83a68a22eea69d3c9a6ae7cb93376f
- 32/47/19  dd6f0c9d7b4989edd63627a84867dab4427dbcd8abd690fe090946ddac8638fc
