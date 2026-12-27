# Cold seven-bit FeMoCo search

**The requested 127-direction model missed chemical accuracy.** The lowest two-body error with passing one-body error and SOS gap was **24.334749702 mHa** at (9,127,48). The excess over the strict limit was **4.334749702 mHa**. The fit also had λ_eff = 49.531376697. At λ_eff = 46.975179073, the error was 26.609485895 mHa. Neither fit qualifies for submission.

The lowest e₂ improved on the supplied 24.709323 mHa seven-bit diagnostic by 0.374573 mHa. The two fits differ in copy count, normalization and SOS gap. The eight-bit #37 score remains unbeaten here. No score, leaderboard result or global impossibility claim follows from these experiments.

## Exact readback

The following values come from Google's original evaluate_dfthc_angle_words in the project WSL environment. The full-precision values, hashes and gate results are in evidence.zip under results.csv and measurements/wsl-*.json. Each row uses integer one-body and two-body words. The first four rows share the two-body directions and use the exact gap projection. The last three use the same directions with different coefficient and offset choices.

| Model | C | e₁ (mHa) | e₂ (mHa) | E_gap (Ha) | Λ | λ_eff |
|---|---:|---:|---:|---:|---:|---:|
| fin45-joint | 45 | 19.984640 | 26.073622 | 3.914901 | 298.576991 | 48.192035 |
| fin46-joint | 46 | 18.879547 | 25.426403 | 3.914901 | 297.858637 | 48.133644 |
| fin47-joint | 47 | 19.287743 | 24.891358 | 3.914901 | 297.151819 | 48.076122 |
| fin48-joint | 48 | 19.622904 | 24.486905 | 3.914901 | 295.915150 | 47.975312 |
| clean160-best | 48 | 19.404948 | **24.334750** | 4.151771 | 297.535010 | 49.531377 |
| norm1-joint | 48 | 18.944985 | 25.198674 | 3.914901 | 286.824251 | 47.227647 |
| norm2-joint | 48 | 18.814003 | 26.609486 | 3.914901 | 283.786729 | **46.975179** |

The best e₂ used 160 rounds of conditional positive rank-48 fits with no normalization charge. The allowed SOS gap was treated as an inequality. Orthogonal copy rotations lowered Λ while preserving both the absorbed one-body shift and the two-body tensor. Its diagnostic NPZ has SHA-256 `6b8e49926226e33da7ef85c340314c0711b5e1c2e631a39ab516b73cc31f9f6d`.

The official cost model at a 128-qubit loader width returned Q = 405 for J = 5 and 412 for J = 6. The four respective heuristic Toffoli counts were 6,422, 6,500, 6,580 and 6,658. No loader cost was measured for these shapes. The requested compilation gate requires a qualifying (9,127,45–48) table. I inspected the prior J = 5 and J = 6 synthesis paths and stopped before synthesis. No parity constraints, dead-cell completion, symbolic loader proofs, mutation tests, CLI verifier salts or competition upload were performed. There is no best.zip.

## Numerical inputs and objective

The only external chemical data were the two official files. Google’s hash-checking loaders read them into a new workspace. The Windows build also checks the complete official.sha256 file. Each WSL readback independently checked the Google code and data before and after evaluating the words.

| File | SHA-256 |
|---|---|
| FeMoCo76o113e.fcidump | `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` |
| FeMoCo76o113e.fixed_shifts.npz | `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87` |
| verify.py | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |

No outside numerical checkpoint, lookup table or public factorization was read by the training or rebuild programs. Source code from the prior Apache-2.0 implementation was adapted with its notices. The build starts from the pivoted Cholesky decomposition of the shifted matrix M. Orbital-profile clustering, within-group rotations and a nonnegative initialization seed the fit. In the 2,926-dimensional symmetric-pair basis, off-diagonal entries are multiplied by √2. Let P contain the packed unit-vector projectors and stack the groups of WᵀP into Y. The exact two-body residual is ‖YᵀY − M‖F.

The CUDA inner solve uses a density correction M + αddᵀ, normalized d from a cold dual solve, and a smoothed mixed-sign charge. The exact, unshifted residual is read back separately. All 85,725 two-body angles move in the simultaneous 127-row schedules. The offset and one-body blocks are alternated with the chart solve. At continuous checkpoints the assigned eigenvectors are exactly encodable, so those rows can be eliminated analytically. The adaptive paths periodically solve for offsets, project the gap and reconstruct the continuous one-body Givens chart. After snapping, C++ angle sweeps and Gauss–Newton offset steps fit the 76 integer one-body rows. The simpler ADMM runs use the density correction during training and defer the exact offset and one-body fit until the end. No result uses continuous eigenvectors for the integer gate.

## A. Simultaneous consensus and periodic attraction

With Δ = π/64, the split updates use z = Δ round((θ + u)/Δ), dual rescaling when the relative penalty changes, and u ← u + θ − z in ordinary ADMM. The warm variant attenuates this update while the local penalty is small. The common diagonal factor is twice the squared incoming amplitude times ‖W_b Y‖². The periodic alternative prices sin²(64θ) with matching curvature near a grid point. A graph-captured preconditioned L-BFGS solve updates signed weights and all angles. The three experiments used different schedules and iteration budgets. These are achieved errors, not equal-runtime speed comparisons.

| Experiment at (9,127,48) | Grid e₂ before final offset fit | Official e₁ | Official e₂ | λ_eff |
|---|---:|---:|---:|---:|
| Ordinary ADMM, a1 | 45.107133 | 20.209133 | 45.151363 | 47.192733 |
| Sensitivity-dependent warm dual, a2 | 27.666237 | 19.151329 | 27.668190 | 47.129511 |
| Periodic, s1 | 26.797013 | 19.540985 | 26.823152 | 47.147421 |
| Periodic and row search, sc | 26.763080 | 19.907979 | 26.806413 | 47.256048 |
| Conditional variance and periodic, d1 | 25.592989 | 18.964419 | 25.596264 | 47.629519 |
| Conditional variance and warm dual, d2 | 25.621702 | 19.381214 | 25.664531 | 47.698893 |
| Longer localized periodic path, long1 | 24.728535 | 19.657272 | 24.806562 | 47.420155 |
| Differentiated amplitude and row energy, i1 | 24.543043 | 19.583265 | 24.632880 | 47.964571 |

All errors in this table are mHa. The short s1 trial still had a maximum pre-snap distance of 0.49969 step after three corrective passes. The longer periodic run reached 0.01417 step and the 200-wide run reached 0.00505. The integrated and fully differentiated variants measured the actual snap directly. The strongest grid therefore does not carry a claimed 0.05-step pre-snap bound. Recooling the localized grid at three different temperatures did not improve it.

## B. Quantize first, then prune

At (9,200,52), continuous e₂ reached 7.639439 mHa. After rounding and weight refitting it was 13.092888 mHa. With discrete one-body rows and corrected offsets the original evaluator returned **e₁ = 19.148195, e₂ = 13.231955 mHa, E_gap = 3.914901, λ_eff = 47.103722**. The wide starting point works. The compression hypothesis failed.

For strict integer pruning, each deleted projector was selected by its leave-one-out damage after projecting onto the remaining span. The Gram inverse was updated after each deletion. Copy reduction used a positive spectral truncation and polar alignment. The post-prune search used eight rounds of integer codeword substitutions per width, interleaved with compressed weight fits. All reported errors below use the original packed M and precede the final one-body and gap adjustment.

| B × C | After deletion | After weight refit | After discrete search | Separate continuous relaxation and re-snap |
|---|---:|---:|---:|---:|
| 170 × 52 | 272.238449 | 184.086282 | 76.057059 | 18.474168 |
| 150 × 51 | 335.451804 | 235.803897 | 109.460974 | 22.741837 |
| 135 × 49 | 386.965795 | 285.781106 | 137.016150 | 27.382409 |
| 127 × 48 | 335.522908 | 257.899930 | 144.847558 | 29.964643 |

The last column branches from the integer 170 result and repeats relaxation and rounding after each subsequent shrink. It leaves the grid during optimization. The 170-direction joint readback gave 19.484243 and 18.607619 mHa. The final relaxed 127-direction pair was 19.285674 and 29.996361 mHa. The strict integer path ended at 20.009068 and 145.024478 mHa. The early simple batch search was weaker still, ending at 366.639583 mHa before offset correction.

The perturbation test used the new cold 200-direction fit exclusively. With seed 5507, 1,674 of 33,477 entries with incoming amplitude times row norm above 0.01 were shifted by one signed step. The two-body error rose from 13.092888 to 245.520123 mHa. Weight fitting gave 132.270540 mHa. Ten rounds of interaction-aware beam search gave 41.144879. A separate simultaneous continuous restart from the perturbed and refitted table recovered 13.503195 mHa. Its official integer pair was 19.921560 and 13.588842 mHa. This tests recovery on the wider cold model only.

## C. Whole-row moves and compensating word pairs

For each row, the first-order projector displacement is projected away from the within-group dictionary. The damped tangent normal equations give a proposed continuous direction. A bottom-up two-candidate beam compares adjacent grid phases for each child combination at four trust radii. Separate proposals combine high-priority single-word changes with both relative signs. The fixed-weight response to an effective projector change d is the symmetric rank-two update a dᵀ + d aᵀ + ‖w_b‖² d dᵀ, where a = W_b Y. The inner-group change of basis is included in d. A quadratic interaction screen rejects competing simultaneous moves. A full double-precision residual check precedes each accepted batch.

On the strongest grid, nine rounds took the exact unadjusted error from 24.539679 to 24.404563 mHa. They accepted 3,198 row proposals, including 2,821 beam proposals and 231 explicit pair proposals. The 14,179 word edits count repeated edits and equivalent encodings. After refitting, the grid error was 24.404218. The unpriced coefficient solve reduced it to 24.334750. Whole-row exploration was useful, but far less effective near a fitted grid than on a damaged one.

## D. Localization, tree geometry and remaining gap

The continuous shrink path was 200 × 52, 163 × 51, 141 × 49 and 127 × 48. The base error was 15.673944 mHa and the mean inverse participation ratio was 3.503. A penalty on inverse participation, the smoothed L1 orbital norm and row energy brought the mean to 2.699. Reducing the pressure gave 14.032363 mHa at mean 2.965. A further fit reduced the contribution of the directions orthogonal to the leading 16 eigenvectors of M and reached 13.200594 mHa. The stronger periodic path differentiates both the subtree mass and ‖W_b Y‖². The final grid has mean IPR 3.053. Its ordered tree has 46 leaves, maximum depth 5 and mean depth 2.842105. Reorienting equivalent children changed decoded entries by at most 4.31 × 10⁻¹⁶.

For the best fixed words I removed the copy-rank and positivity restrictions and allowed arbitrary real symmetric projector coefficients in each group. The resulting linear least-squares problem uses orthonormal block bases. The estimated lower and upper residuals after 580 conjugate-gradient iterations were **22.5213543 and 22.5213651 mHa**. The lower estimate subtracts the squared normal-equation defect divided by half the numerically estimated minimum Gram eigenvalue from the squared residual. This is floating-point diagnostic evidence for these words and this grouping only. It indicates that different directions or assignments are required to clear 20 mHa.

## Checks and reproducibility

WSL evaluated 30 complete word tables, of which 27 had the requested shape. The three passing rows were the wide model, the perturbed-then-recovered wide model and the 170-direction control. The readback launcher consumed `--threads 2`, restricted affinity to CPUs 0 and 1, and imposed a 3 GiB virtual-memory limit. Peak recorded RSS was 953,576 KiB. No verifier CLI score was requested. Four hand-coded gradient paths agreed with autograd to relative error at most 1.05 × 10⁻⁷ on 32 cold-derived test rows. The tree beam matched or improved the nearest-word vector dot product on all 32 rows.

The numerical runs used the Windows PyTorch CUDA environment on the RTX 5050 Laptop GPU. The largest logged per-process allocator reservation was 1,604,321,280 bytes. This number excludes other processes and the driver. Device samples are in logs/gpu.csv. Sampled memory is not a continuous peak measurement.

The Apache-2.0 source archive includes the build, controls, test code, input pin list, digests and inherited notices. Run `src/reproduce.py` from a new extraction as described in src/README.md. The evidence archive contains a full-precision CSV, per-experiment JSON, logs and the independently read diagnostic tables. The build never consumes that archive. The reproduction checks cover the main diagnostic fits. Other exploratory experiments were not independently replayed.

A fresh directory regenerated both principal numerical fits from the official files. The replay was staged. The first extraction reproduced the reference, density, base, localized fit and first copy-count sweep. Additional source files supplied the integrated fit, its sweep, and the normalization controls. No numerical files were copied from the original run. All 66 final source archive members matched the staged source directory. The first 22 comparisons and the expanded **47 of 47** numerical comparisons were byte identical, including the lowest-error NPZ and all three normalization controls. This check is specific to the measured host and software stack. It establishes reproducibility of the diagnostic payloads only.

The files under rebuild/ in the evidence archive include the per-file SHA-256 values, source comparisons and replay logs. Across the 30 diagnostic tables the largest absolute difference between the WSL chemical readback and the Windows packed calculation was 1.75 × 10⁻¹¹ over e₁, e₂, E_gap, Λ and λ_eff. After the runs, nvidia-smi recorded zero MiB of GPU memory in use.
