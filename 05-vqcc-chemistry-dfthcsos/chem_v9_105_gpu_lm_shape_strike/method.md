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
