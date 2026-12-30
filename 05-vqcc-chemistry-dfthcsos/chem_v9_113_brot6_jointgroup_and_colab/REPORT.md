<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9 TITAN #113 · Native six-bit grouped FeMoCo search

**KILL these three dictionaries for GPU escalation.** The best measured e₂ is 124.737842 mHa, 99.737842 above the 25 mHa screen. Allowing arbitrary signed symmetric weights in every group still gives 116.964376 mHa for that dictionary. These are fixed-direction conclusions. They do not prove a global six-bit limit or an attainable submission score.

| R/B/C | Rounded | After weight baseline | Final PSD e₂ | Grouped signed | Two supergroups | Normal residual (Ha) |
|---|---:|---:|---:|---:|---:|---:|
| 36/31/18 | 2383.894236 | 1513.717767 | 527.353887519 | 508.748185961 | 193.247556046 | 3.96e-12 |
| 28/47/20 | 663.712556 | 465.929098 | 154.466066215 | 146.588097500 | 84.509851134 | 3.72e-12 |
| 24/63/24 | 738.505467 | 448.042157 | 124.737841814 | 116.964375880 | 59.371114079 | 3.81e-12 |

All errors except the last column are mHa. The #107 result of 149.235904 mHa was a two-supergroup relaxation for 128/15/6. Its actual fitted e₂ was 4106.0844 mHa. Our 24/63/24 PSD fit is below that older bound on a different dictionary, still far from 25 mHa. The 19.434061 mHa #107 construction used one 1,920-vector group and cannot be carried over to a small grouped shape.

## Inputs and search

The read-only #105 M.npy has SHA-256 `2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e`. The 2,926-dimensional symmetric packing scales off-diagonals by √2. Re-parsing all 4,282,201 raw two-electron records from the kit with float32 rounding and fixed shifts reproduced M with maximum absolute difference zero. The unmodified official decoder followed by normalized, grouped, tiled FP64 reconstruction agreed on each e₂. This is a raw two-body replay. No six-bit one-body, gap, normalization, circuit or salt test was performed.

24/63/24 starts from #105. 28/47/20 uses #109’s 28/47/22, with conditional truncation to 20. For 36/31/18, the 34/47/18 start lost 16 low-projected-mass atoms per block before two extra groups were seeded with 15 shared high-energy axes and 16 private discarded rows each. That destructive compression makes this the weakest initialization. The tree search compares weighted roundoff over #107’s trees and #106’s margin tree, then tries 100 label swaps.

Each conditional weight step whitens rows Pᵣ to Qᵣ, removes the other groups and keeps the C largest positive eigenpairs of the projected residual. The initial 22 aggressive proposal batches were rejected. Repeated weight fits form the baseline. The saved initial tables after 12 conditional sweeps were also scored by the signed two-block screen, giving 401.691827, 258.340031, 235.982541 mHa in table order. These retrospective diagnostics were not used to stop training.

The next 16 sweeps use all 64 words per edge in the #107 C++ quadratic proposal kernel. For projector change d, copy combination a = wᵢY and μ = ‖wᵢ‖², the exact change in the represented matrix is daᵀ + adᵀ + μddᵀ. Each proposed row is scored with this full change. A greedy batch accounts for pair interactions and is accepted only after exact grouped covariance fitting improves the true FP64 residual. Simultaneous within-group terms omitted by the proposal model are present at acceptance.

As an independent check, two highest-mass rows per group were tested against every 75 × 64 single-word alternative using the four nonconstant Fourier components of a projector. This pass used 345,600 / 268,800 / 230,400 exact scores in table order. It is not exhaustive over the whole dictionary. The best edit in each case agreed with direct replay to within 2e−15 Ha². Eight more screened sweeps followed. Two assignment rounds each considered the four cheapest deletions per group and six shortlisted replacements per deletion from any other group. Reuse was allowed. The 36-group run accepted eight and then four transfers. No shortlisted transfer improved the other two dictionaries. Each round included four more discrete sweeps, followed by final covariance polishing.

## Numerical floors

The signed relaxation removes the PSD and copy-rank restrictions. Conjugate gradients solve Σₛ Gᵣₛ Kₛ Gₛᵣ = Qᵣ M Qᵣᵀ with Gᵣₛ = Qᵣ Qₛᵀ. Explicit packed reconstruction and Gram evaluation agree within 3e−8 mHa. The two-supergroup diagnostic merges the first and last halves, removes duplicate projectors within each half and solves the paired principal-angle coefficients. Shared directions are counted once. Reversing the projection order changes the answer by less than 5e−9 mHa.

For 36 and 28 groups, coalescing repeated raw projectors gives a positive minimum Gram eigenvalue λ. The norm of the raw normal residual is bounded by the maximum block Gram eigenvalue times the whitened normal residual. Dividing by λ bounds the unremoved projected error in norm. For 24 groups there is one null vector n of the whitened Gram. On block-symmetric K, compression by I−nnᵀ retains at least a factor 0.062496743 in squared norm. Decomposing each block along its component of n gives the minimum of 1−max pᵢ and the smallest eigenvalue of diag(1−2p)+ppᵀ, pᵢ=‖nᵢ‖². The next Gram eigenvalue is 7.056616e−5. Together these numerical checks put the possible correction to each reported signed norm below 1e−8 mHa in exact arithmetic using the estimated spectra. They are floating-point diagnostics, not interval certificates.

## Cost screen and decision

The unmodified #107 atlas uses J=5 and assumed λ_eff=47. For 36/31/18, 28/47/20 and 24/63/24 the strict per-pass ceilings for 200M are 3,782 / 3,307 / 2,945 CCX. The 3,406 figure applies to 28/47/18. The generic r=25 scenarios are 191.119M / 221.377M / 248.119M. No physical score is implied.

## Colab and checks

[Open the notebook](https://colab.research.google.com/drive/1Hsqtag6YLH745Kr9dxFLvtXHYi5z65rK). The four private Drive files in `gdrive:vqcc_chem_colab_v9_sub200m/` were downloaded and SHA-256 compared with zero differences. Temporary downloads were removed. The 69-member archive has SHA-256 `7bbe6381f300086e81a9575a529f30517578b211002796c76cdaa61529ecb5ca`. See [README_COLAB.md](README_COLAB.md), [results.json](results.json) and [drive_receipt.json](drive_receipt.json).

The kit includes both #106 controls, five requested continuous starts, official raw data and scoring modules, Linux builds and a ten-minute checkpoint mirror. The 24/63/20 input is the separately tuned #109 compression. The deep numerical follower projection implements 20/16 rank ceilings and zero low ANF masks 9, 11 and 13. It has no compiled circuit guarantee. Preset C omits a six-bit GPU run because the gate failed.

Tested locally on CPU with one BLAS thread, CUDA hidden and a Windows hard working-set limit. Measured peak of the numerical search was 236,867,584 bytes. Peak across guarded Python workers including CPU PyTorch tests was 287,010,816 bytes. The kit passed packed replay of seven inputs, both native libraries built with MinGW, CPU adjoints, Schur, mini-LBFGS/StageLM, resume, masks, ranks and local snapshot checks. A stubbed Colab dispatch verified extraction, hashes and selection of one campaign. Linux CUDA execution, the full-memory official evaluation on Colab, actual Drive mount and long training remain untested. No Kaggle upload.

## Reproduce the CPU experiment

Run in this directory with the original sibling research inputs available. guard.py sets the working-set ceiling, caches and thread limits. Commands are sequential. The final script hashes each saved result.

```powershell
$env:TMP=$env:TEMP=$PWD.Path
g++ -O3 -march=native -shared -static-libgcc -static-libstdc++ givens.cpp -o givens.dll
python -B guard.py brot6_joint_group.py 24 28 36
python -B guard.py refine.py 16 24 28 36
python -B guard.py finish.py 24 28 36
python -B guard.py exchange.py 36 28 24
python -B guard.py gram_check.py
python -B guard.py early.py
python -B guard.py raw_packed.py
```

The original intermediate two-supergroup Cholesky diagnostic hit repeated axes on the 36-group table after writing the checkpoint. The updated diagnostic de-duplicates those axes. The final assignment and replay read the saved checkpoint. Numerical histories, hashes and residual checks are retained beside the tables.
