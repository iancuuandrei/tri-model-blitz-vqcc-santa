# FeMoCo76o113e · V9-TITAN #105

**Continuous gate at 3,217 assumed CCX per pass**  15/95/29, 24/63/24.

Each row is a float64 checkpoint evaluated on the freshly parsed FCIDUMP with the fixed shifts and unmodified Google vector evaluator. The one-body rows are the exact eigenvectors implied by that factorization. Seven-bit locking, a physical loader and certification remain unmeasured. No uploads were made.

## Wave 2 priorities

1. **24/63/24 for loader cost.** The 3,603 CCX scenario projects to 232.200M. With its replayed λ_eff, 3,761 CCX per pass still clears 238M, and 3,762 does not. Its continuous margins are only 0.028125 mHa and 0.000981 in λ_eff. Recheck both during locking.
2. **15/95/29 for chemistry margin.** The warm-start error fell from 14.739914 to 12.475785 mHa. This leaves 1.024215 mHa below the screening cutoff. At 3,217 CCX it projects to 231.792M, but 3,603 projects to 246.478M. Target at most 3,380 CCX for a sub-238M result at the continuous λ_eff.

The polished 9/127/48 control missed its 12.2 mHa target. Shrinking it to 46 copies still passed the chemistry gate. The 45-copy and 44-copy controls missed that gate. The 20/63/26 fit also missed the 20 mHa continuous limit. No claim is made about the best achievable error of any shape.

## Lowest replayed error with λ_eff below 47

| R/B/C | e_c (mHa) | λ_eff | Λ | E_gap (Ha) | A | T_nl | Q | 3,217 (M) | 3,603 (M) | CCX <238M | CCX <244M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [15/95/29](checkpoints/15_95_29.npz) | [12.4757847222](checkpoints/15_95_29.replay.json) | 46.9697575823 | 283.720893765 | 3.9149120000 | 1501 | 5751 | 405 | 231.7922 | 246.4778 | 3380 | 3537 |
| [9/127/48](checkpoints/9_127_48.npz) | [12.5743943603](checkpoints/9_127_48.replay.json) | 46.9595562060 | 283.598514479 | 3.9149120000 | 1219 | 6658 | 405 | 248.9918 | 263.6742 | 2928 | 3085 |
| [9/127/46](checkpoints/9_127_46.npz) | [13.4386028794](checkpoints/9_127_46.replay.json) | 46.9481940438 | 283.462241290 | 3.9149120000 | 1219 | 6500 | 405 | 245.9273 | 260.6061 | 3008 | 3166 |
| [24/63/24](checkpoints/24_63_24.npz) | [13.4718746135](checkpoints/24_63_24.replay.json) | 46.9990188689 | 284.072069897 | 3.9149120000 | 1588 | 5462 | 390 | 218.0491 | 232.1996 | 3761 | 3924 |
| [9/127/45](checkpoints/9_127_45.npz) | [13.8213220730](checkpoints/9_127_45.replay.json) | 46.9916778844 | 283.983947322 | 3.9149120000 | 1219 | 6422 | 405 | 244.6706 | 259.3630 | 3041 | 3199 |
| [9/127/44](checkpoints/9_127_44.npz) | [14.4463962995](checkpoints/9_127_44.replay.json) | 46.9474455782 | 283.453265652 | 3.9149120000 | 1219 | 6341 | 405 | 242.9002 | 257.5788 | 3088 | 3245 |
| [24/63/22](checkpoints/24_63_22.npz) | [15.1367803404](checkpoints/24_63_22.replay.json) | 46.9550574739 | 283.544554558 | 3.9149120000 | 1588 | 5245 | 390 | 213.8714 | 228.0086 | 3875 | 4039 |
| [13/95/33](checkpoints/13_95_33.npz) | [15.8296082737](checkpoints/13_95_33.replay.json) | 46.9615226904 | 283.622103048 | 3.9149120000 | 1311 | 5711 | 405 | 230.9908 | 245.6738 | 3401 | 3558 |
| [16/79/27](checkpoints/16_79_27.npz) | [19.0603017237](checkpoints/16_79_27.replay.json) | 46.9717656484 | 283.744986361 | 3.9149120000 | 1340 | 5266 | 405 | 222.5757 | 237.2619 | 3622 | 3780 |
| [20/63/26](checkpoints/20_63_26.npz) | [20.0809676658](checkpoints/20_63_26.replay.json) | 46.9755526746 | 283.790425564 | 3.9149120000 | 1336 | 5209 | 390 | 213.3052 | 227.4486 | 3890 | 4054 |

The score projection is λ_eff × Q × (T_nl + 2p), with p the assumed CCX per pass. The cost model uses SpinFreeData_V1 with N = 76, χ = 10, β = 7, J = 5 and maximum loader width 128. Each integer ceiling in the last two columns is the largest p strictly under its target. The adjacent failing count is checked in [results.json](results.json). These projections hold continuous λ_eff fixed. Actual table cost and quantized error can change the ranking.

## Above the normalization limit

| R/B/C | e_c (mHa) | λ_eff | Stage |
|---|---:|---:|---|
| [13/95/33](checkpoints/13_95_33_high.npz) | [21.3701299054](checkpoints/13_95_33_high.replay.json) | 47.6822234670 | 13_95_33_truncate |
| [16/79/27](checkpoints/16_79_27_high.npz) | [18.5853591568](checkpoints/16_79_27_high.replay.json) | 47.0013711777 | 16_79_27_polish |
| [20/63/26](checkpoints/20_63_26_high.npz) | [25.8120318925](checkpoints/20_63_26_high.replay.json) | 47.4606564285 | 20_63_26_truncate |
| [24/63/22](checkpoints/24_63_22_high.npz) | [18.8989468463](checkpoints/24_63_22_high.replay.json) | 47.2934376002 | drop22 |
| [24/63/24](checkpoints/24_63_24_high.npz) | [20.3877974668](checkpoints/24_63_24_high.replay.json) | 47.3680339249 | 24_63_24_truncate |
| [9/127/44](checkpoints/9_127_44_high.npz) | [14.2398343989](checkpoints/9_127_44_high.replay.json) | 47.0552628227 | control44 |
| [9/127/45](checkpoints/9_127_45_high.npz) | [13.8148936627](checkpoints/9_127_45_high.replay.json) | 47.0162488745 | control45 |
| [9/127/46](checkpoints/9_127_46_high.npz) | [14.4365533186](checkpoints/9_127_46_high.replay.json) | 47.5006743557 | shrink46 |

## Verification and resource record

The [independent replay](raw_replay.json) checked all 18 final files, including exploratory checkpoints. The largest discrepancy from packed e_c was 9.06e-14 mHa. Maximum one-body error was 9.03e-15 Ha.

The largest recorded Python working set was 817,897,472 bytes. CPU replay reached 717,234,176 bytes. Peak allocated and reserved PyTorch GPU memory were 687.3 and 1536.0 MiB. The highest 10-second board sample was 1963 MiB including the external allocation. The initial board reading was 246 MiB and the final one was 246 MiB. Sampled board use includes any other GPU clients. See [GPU samples](gpu.csv), [exit check](release.json) and [training events](events.jsonl).

## Method and limitations

### Search design

The molecule has 76 spatial orbitals. Symmetric orbital pairs form 2,926 coordinates with off-diagonal entries scaled by √2. The cached #101 integral arrays were checked against their receipt before packing. Only the final CPU verification reparsed the FCIDUMP. [Input fingerprints](inputs.json) include the control arrays read from #101 and #91. The 9/127/48 and 15/95/29 trajectories are continuations of those fits. The four scouts started from the packed molecule. The extra 24/63/22 test descends from the new 24/63/24 fit.

* [seeds.py](seeds.py) puts delocalized, high-norm pivoted-Cholesky modes in different groups. Orbital-profile overlap assigns local modes to the remaining slots. A trace rotation, alternating PSD projection and Procrustes alignment supply initial projectors. Positive square-root weights warm up C+4 copies per group.
* [chemistry.py](chemistry.py) whitens each projector Gram matrix. With every other group fixed, projection of the residual onto that group's orthonormal span reduces the unconstrained covariance problem to the leading positive eigenpairs. The factor is aligned to the retained columns before unwhitening. This block solve is exact for the fixed-projector squared residual. It does not impose the normalization threshold. The 15/95/29 sweeps mix the conditional solution into the current weights at 30% and 25%.
* [lm_engine.py](lm_engine.py) uses a common residual for all groups. Write P for the packed rank-one projectors and stack the blocks WᵀP into Y. For factor increment Z, the two-body normal action in factor space is (YYᵀ)Z + (YZᵀ)Y. The two CUDA kernels apply the projector differential and adjoint. The preconditioner solves a full copy-weight block per row and a damped orbital Gram system. A trust ratio compares actual and predicted decrease. FP32 PCG supplies the direction. FP64 evaluations control acceptance.
* The training objective uses a rank-one tilt and a quadratic gap residual from a fixed density witness. The normalization terms are a smoothed mixed-sign penalty and an explicit first-order Λ surrogate with frozen occupation matrix. At checkpoint time a fresh box-constrained density solve sets the offsets, offset-parallel rescaling enforces the target gap, and orthogonal copy rotations reduce Λ. The official replay evaluates the resulting factors without the training surrogates.
* [continuation.py](continuation.py) alternates signed L-BFGS and LM, recomputing the two-body residual in FP64 at anchors. The main penalty schedule spans 10⁻⁵ in the imported fits through 10⁻⁶ in the new fits. Additional margin tests below 10⁻⁶ use a separate over-limit checkpoint bank. The training loss and the uncorrected residual are excluded from admission.
* [showdown.py](showdown.py) screens each cold shape for about 810 seconds and gives the 22-copy derivative a shorter recovery. The two strongest candidates projected under 238M with 3,217 assumed CCX per pass were 15/95/29 and 24/63/24. [finalists.py](finalists.py) allocates 1,140 and 1,230 seconds respectively. The 9/127 controls are useful chemistry comparisons. Their projected costs at that loader size exceed 238M.

### Recovery and reproducibility

Two Windows access violations interrupted training. The first occurred during 9/127/46 under heavy system memory pressure. The second traceback identified CUDA graph replay during 13/95/33. Both fits resumed from their last saved states. The LM inner loop now defaults to direct kernel launches. CUDA graph capture remains in the continuation step. An early CUDA context initialization error and a graph scalar-assignment error were corrected before the corresponding runs. No other GPU process was stopped or modified.

The experiment used one native Python job at a time, the Windows hard working-set API at 780 MiB initially and 684 MiB after the first interruption, one BLAS/OpenMP thread, a preflight minimum of 5,120 MiB free, and a 42% PyTorch memory ceiling. No WSL, binary circuit generation, external solver implementation or submission upload was used. Timing budgets, floating-point reductions and host load can change iteration counts. The saved files and raw replay are the reproducibility boundary.

For independent verification in PowerShell, run the following in this directory.

~~~powershell
. .\env.ps1
$env:CUDA_VISIBLE_DEVICES='-1'
& $py -B -u replay.py
~~~

For a fresh experiment, use a separate clean copy of the source files in the same relative directory layout. Run common.py once to pack the checked cache, then lm_engine.py for the derivative check, campaign.py control warm for the controls, showdown.py probe 16 13 24 22 20 for the screens and finalists.py 24_63_24_1230 15_95_29_1140 for the extensions. The archived runs used resume.py and the tail13 recovery branch after interruptions. Uncorrected optimizer states reside in restart/. Only the five-array files in checkpoints/ are final continuous factors.

To reproduce the last 24/63/24 push, run threshold.py after the two extensions. A 315-second signed L-BFGS continuation at β = 5.25 × 10⁻⁷ closed the remaining gap from 13.5768 mHa. This was an additional test below the main penalty range. Keeping the separate normalization gate was material for this shape.
