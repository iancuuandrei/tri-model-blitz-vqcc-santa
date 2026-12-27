# V4-APEX · FeMoCo76o113e

**[submission.npz](submission.npz)** is a byte-for-byte copy of [submission_28_63_24_j5_rank426.npz](submission_28_63_24_j5_rank426.npz). The CPU evaluator measured e₁ = 18.117687 mHa, e₂ = 19.797210 mHa, λ_eff = 46.927631401, Λ = 283.215705089 and gap = 3.914912000 Ha. SHA-256 `bc57719abb7cb07dc89d3ce0a9bc58c270ae8bffa405cc676c5100aadafc848b`.

For J = 5, this table needs **426 active outputs out of 525** under the tested XOR representation. [Reconstruction map](submission.loaders.json) covers all 1,840 valid addresses. The exact model gives 390 qubits and 5,885 non-loader Toffolis. The two loader assumptions project **256.638M** at 1.20× and **292.630M** at 1.49×.

Both J = 5 projections exceed 240M. No verified 225M–240M score was obtained. Only the chemistry and table identities were checked. No circuit was built, sampled, submitted or uploaded. The score model uses physical width and gives no discount for dependent columns. An actual compiler could exploit those identities. The 284.67M comparator comes from the supplied compiler feedback and was not independently reproduced here.

## Measured chemistry

Each row uses the best grid after all locking runs, followed by the one-body fit and gap correction. Errors are in mHa. The extra-error column is √(e₂² − e_c²), with raw e_c. It includes all subsequent changes to the factors and offsets.

| R/B/C | Raw e_c | Corrected e_c | Corrected λ_eff | e₁ | e₂ | λ_eff | Gap, Ha | Extra error | Chemistry |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 28/63/24 | 11.835359 | 11.845399 | 46.920078123 | 12.805340 | 19.009134 | 46.929799768 | 3.914912000 | 14.875196 | Pass |
| 10/127/41 | 12.586044 | 12.593717 | 46.920042414 | 16.762604 | 21.043731 | 46.942548736 | 3.914912000 | 16.865056 | Miss |
| 26/63/25 | 11.938226 | 11.946444 | 46.920056601 | 16.256404 | 20.780157 | 46.927715254 | 3.914912000 | 17.008636 | Miss |

The checker requires both errors ≤ 20 mHa, a gap in its domain above 3.914898 Ha, Λ > 49 and finite λ_eff. Releases use both errors below 19.95 mHa and λ_eff ≤ 46.93 for B = 63 or ≤ 46.95 for R10. The extra B28 pruning runs additionally require e₂ ≤ 19.92 mHa.

## Hard locking and focused runs

All values are CPU measurements of e₂ on decoded integer words, with provisional one-body rows. The paired column shows the best of the full passes after paired moves. Focused columns include any accepted paired moves from their respective run.

| Shape | Signed steps in V4 | SHL320 | Pass 2 | Pass 3 | Paired | Focus at pass 2 / 160 | Focus at pass 3 / 120 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 28/63/24 | 55,500 | 19.166218 | 19.042104 | 19.183640 | 19.041533 | 18.994976 | — |
| 10/127/41 | 108,000 | 21.387051 | 21.276245 | 21.398775 | 21.275541 | 21.203563 | 21.122180 |
| 26/63/25 | 151,500 | 20.995172 | 20.894299 | 20.928370 | 20.893706 | 20.808033 | — |

- **28/63/24** The standard continuation retained 5,616 angles, refit 126,684 for 3,200 steps and reached 14.713264 mHa before re-locking.
- **10/127/41** The standard continuation retained 4,044 angles, refit 91,206 for 3,200 steps and reached 17.372945 mHa before re-locking. The earlier continuation retained 1,866 angles, refit 93,384 for 3,200 steps and reached 15.691598 mHa before re-locking.
- **26/63/25** The standard continuation retained 5,215 angles, refit 117,635 for 3,200 steps and reached 16.012330 mHa before re-locking.

B28 and B26 both started directly from the official FCIDUMP and fixed shifts. The only imported numerical state was the authorized V3 R10 continuous fit. It was independently recomputed at 13.379085735 mHa before extension. The [R10 lineage](runs/R10/continuous/lineage.json) records the V2 and V3 history and hashes. The V3 and compiler workspaces received no writes. No public checkpoint was used. The optional 11/127/37 restart was skipped. Compiler-oriented pruning used the new raw-derived B28 grid.

## Released tables

The global rank removes constants and address functions. The J = 5 count sums the per-loader ranks after identical removals within each five-word batch. A relation spanning two batches cannot reduce that sum. All releases retain the exact integer sign gauge with 75 identical top-bit pairs.

| Archive | e₁ | e₂ | λ_eff | Gap, Ha | Global rank | J = 5 active |
|---|---:|---:|---:|---:|---:|---:|
| [submission_28_63_24_j5_rank426.npz](submission_28_63_24_j5_rank426.npz) | 18.117687 | 19.797210 | 46.927631401 | 3.914912000 | 426 | [426](submission_28_63_24_j5_rank426.loaders.json) |
| [submission_28_63_24_j5_rank428.npz](submission_28_63_24_j5_rank428.npz) | 17.279307 | 19.764582 | 46.926102620 | 3.914912000 | 428 | [428](submission_28_63_24_j5_rank428.loaders.json) |
| [submission_28_63_24_j5_columns.npz](submission_28_63_24_j5_columns.npz) | 19.600118 | 19.779215 | 46.927585215 | 3.914912000 | 437 | [437](submission_28_63_24_j5_columns.loaders.json) |
| [submission_28_63_24_columns.npz](submission_28_63_24_columns.npz) | 19.740022 | 19.181576 | 46.929163043 | 3.914912000 | 441 | [449](submission_28_63_24_columns.loaders.json) |
| [submission_28_63_24_aggressive_prune.npz](submission_28_63_24_aggressive_prune.npz) | 19.848624 | 19.867714 | 46.926675465 | 3.914912000 | 450 | [450](submission_28_63_24_aggressive_prune.loaders.json) |
| [submission_28_63_24_pruned.npz](submission_28_63_24_pruned.npz) | 19.890813 | 19.020459 | 46.929989979 | 3.914912000 | 450 | [450](submission_28_63_24_pruned.loaders.json) |
| [submission_28_63_24_tight.npz](submission_28_63_24_tight.npz) | 12.805340 | 19.009134 | 46.929799768 | 3.914912000 | 450 | [450](submission_28_63_24_tight.loaders.json) |

The protected B63 alias is byte-identical to the ordinary B28 pruned table. All four hashes in [protected_B28.sha256](protected_B28.sha256) were rechecked. The first columns experiment targeted ten-word batches. Its global rank of 441 gives 449 active outputs at J = 5. All subsequent column searches were priced inside the five-word batches.

Ordinary pruning changed 4,157 words and cleared a net 3,065 low bits. The aggressive version refitted offsets and one-body words after changing the two-body grid. Relative to the tight file it changed 22,493 words and added 14,358 even words. This sparsity alone left the J = 5 rank at 450.

The column runs impose linear parity relations between the output words and the address. A minimum-cost assignment permutes each 63-row group together with its W coefficients. The 76 one-body addresses are assigned separately. For the GPU experiment, whole batches of candidate moves failed the full numerical improvement test. The weight solve still improved the initial constrained grids. A subsequent CPU search used exact projector interactions and accepted a subset of simultaneous edits only after recomputation in FP64.

The smallest B28 map found uses 426 active outputs across the fifteen loaders. The individual counts are 30, 30, 30, 29, 30, 30, 26, 28, 28, 28, 28, 28, 26, 27 and 28. Its 24 additional relations were checked on every address. The final fixed-offset solve moved e₂ from 19.929367 to 19.797210 mHa while keeping the words fixed. [Parity masks and row provenance](runs/B28/endgame_rank24/columns.json) and the [loader reconstruction map](submission_28_63_24_j5_rank426.loaders.json) are provided. The 25- and 26-relation screens ended above 20 mHa before a one-body refit. This search did not reach fewer than 390 active outputs or establish any lower bound.

## Costs and the loader limit

The initial [936-row sweep](costs.csv) calls the official SpinFreeData_V1 model for 156 shapes at J = 5 through 10 with λ_eff = 46.925, N = 76, χ = 10 and seven-bit words. Its in-process runtime was 1.793 seconds. The generic width model favored J = 10 in all rows. It cannot predict the cost of fitting temporary qubits inside the 128-qubit loader limit. The subsequent compiler feedback requested J = 5, which leaves 82 scratch qubits for the trained shapes, versus 47 at J = 10. The [J = 5 comparison](j5_costs.csv) governs the final selection. The cap alone does not prove a global optimum over all compilers.

The original shortlist took 28/63/24 for its 1,764 two-body rows, 672 copies across all groups and 425 qubits at J = 10. R10 had the fewest addresses. The 16/95/27 reserve was left untrained. The requested 26/63/25 follow-up beats the 11/127/37 baseline under both J = 5 assumptions. At J = 5, 28/63/24 beats the baseline at 1.20× only.

| Shape | Addresses | Q at J = 5 | Non-loader T | J = 5 at 1.20× | J = 5 at 1.49× | Initial J = 10 at 1.20× | Initial J = 10 at 1.49× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11/127/37 | 1473 | 405 | 6439 | 258.807M | 291.779M | 242.790M | 269.336M |
| 10/127/41 | 1346 | 405 | 6465 | 252.480M | 283.804M | 237.752M | 262.950M |
| 10/127/43 | 1346 | 405 | 6641 | 255.825M | 287.149M | 241.385M | 266.584M |
| 10/127/44 | 1346 | 407 | 6742 | 259.017M | 290.496M | 244.577M | 269.890M |
| 26/63/25 | 1714 | 390 | 5788 | 249.040M | 283.627M | 231.153M | 259.119M |
| 26/63/26 | 1714 | 390 | 5902 | 251.127M | 285.713M | 233.426M | 261.392M |
| 28/63/24 | 1840 | 390 | 5885 | 256.623M | 292.613M | 237.851M | 266.969M |
| 28/63/25 | 1840 | 390 | 6008 | 258.874M | 294.864M | 240.304M | 269.422M |
| 30/63/22 | 1966 | 390 | 5831 | 261.248M | 298.595M | 241.380M | 271.610M |
| 30/63/23 | 1966 | 390 | 5964 | 263.682M | 301.029M | 244.032M | 274.262M |
| 32/63/20 | 2092 | 390 | 5744 | 264.462M | 302.970M | 243.734M | 274.953M |
| 15/95/29 | 1501 | 405 | 5751 | 247.196M | 280.522M | 229.782M | 256.617M |
| 16/95/27 | 1596 | 405 | 5730 | 251.665M | 286.168M | 233.329M | 261.126M |
| 17/95/26 | 1691 | 408 | 5812 | 259.861M | 295.770M | 240.516M | 269.443M |
| 13/111/31 | 1519 | 405 | 5968 | 252.254M | 285.805M | 235.026M | 262.045M |

For A addresses, s = ⌈log₂ A⌉, and width m = 7J, the generic per-loader estimate is the positive root of x(x + 2s + m) = (A − s − 1)m. Multiply by ⌈75/J⌉ and the chosen factor to project CCX per pass. The projected score is λ_eff Q (T_without_loaders + 2 CCX_per_pass). The exact non-loader count includes the two state preparations and the Givens rotations.

| Strict target | Largest whole-number CCX per pass for the recommended file |
|---|---:|
| 225M | 3,204 |
| 240M | 3,614 |
| 243.73M | 3,716 |
| 284.67M | 4,834 |

## Audit

The final [independent CPU audit](readback.json) covered all 54 NPZ files, including 9 releases and aliases. The maximum difference from the original numerical receipts was 0. The reader imported no PyTorch. The continuous results were rechecked separately using the official vector evaluator.

The [device log](devices.csv) recorded a maximum of 1,028 MiB across samples. Peak PyTorch reserved memory was 1,032 MiB. The GPU workers ran serially and emptied their caches. CPU checks and later CPU-only table work overlapped some GPU stages. The [final device reading](gpu_final.csv) showed 0 MiB after exit. Device sampling is periodic.

See [replay instructions](REPRODUCE.md), [candidate receipts](candidates.csv), [continuous phases](continuous.csv), [locking waves](waves.csv), [J = 5 release projections](release_costs.csv) and [file digests](SHA256SUMS.txt).
