# FeMoCo76o113e · cold signed 7-bit experiment

**Rejected on the two-body error in all three official runs.** The final error of 26.645233 mHa is 6.645233 mHa over the limit. There is no qualifying score. The archive under FAILED_CHEMISTRY is supplied for diagnosis and byte comparisons only. No competition upload was made.

## What changed

The earlier #27 report gives 28.709303 mHa on the late 45-copy chart. Its continuous solver used squared weights. Its later angle-space optimization and compressed weight refits already allowed real signed coefficients. This experiment used real coefficients from the initial spectral regression onward. It also changed the initialization, preconditioner, tree, perturbation loss, freezing policy and offset fit. The measured improvement of 2.064070 mHa cannot be assigned to any one change.

The two numerical inputs were the official FCIDUMP and fixed shift archive. All chemical factors, density data, angles, search plans and circuit bytes were generated locally. The source manifest identifies the exact training math from #27 and compiler source from #28. Historical numerical controls were excluded when extracting the two source archives. No externally trained data entered a solve.

The direct signed initialization at 9 × 127 × 45 reached 18.151432 mHa in a continuous control. The selected run started with 9 × 180 × 56 from a separate raw pivoted Cholesky decomposition, then reduced to 151 × 52, 136 × 48 and 127 × 45 per group. These are training stages. The final dimensions remained 9 × 127 × 45. The 7-bit result was well above the near-threshold fallback range, so no alternate submission dimensions were tried.

## Independent Google measurements

| Stage | e1 in mHa | e2 in mHa | λ_eff |
|---|---:|---:|---:|
| Continuous with exact one-body eigenvectors | < 0.000001 | 16.158055 | 46.890128 |
| Selected tree, direct 7-bit rounding and gap correction | 122.763167 | 300.999219 | 47.089641 |
| 120-stage quantizer, before one-body word descent | 95.583689 | 26.650073 | 46.907650 |
| Eight discrete sweeps, before one-body word descent | 97.764440 | 26.629363 | 46.906826 |
| Final assigned one-body words and offset correction | 19.510468 | 26.645233 | 46.898807 |

The gap is 3.914901 Ha. The final Λ is 282.871080909759. The unmodified evaluate_dfthc_vectors and evaluate_dfthc_angle_words functions produced the table. The packed and full-array evaluations of the final result differ by at most 1.36 × 10⁻¹² across the checked metrics. The continuous objective missed the proposed 12.5–14.0 mHa and 46.88 targets. A continuous one-body error near zero is expected when using exact eigenvectors.

The selected tree has depth 7, maximum degree 7 and 43 leaves. Of the 18 generated trees, seven short quantizer tests covered data-adapted, correlation-aware and reference choices with different freeze schedules. The longer runs included a second independent chart that gave 28.135037 mHa. The winning schedule used a greedy merge cost weighted by the contracted projector sensitivity raised to 1.8, a 0.55 confidence exponent and a 0.00005 initial grid penalty. It used seven pairs of uniform ±π/128 noise draws before locking. The straight-through phase was followed by exact integer rounding. The eight screened ±1 and ±2 discrete sweeps accepted 847 row changes including 242 pairs of angle edits. They alternated with nine weight refits. The integer search was screened, and the continuous fits were iterative.

For the final factors, ‖W‖₂ is 4.541249285036, entrywise ‖W‖₁ is 437.038388712547 and the range is [−0.299372817055, 0.282718394536]. There are 48.330903% negative entries. Of the two-body orbital coordinates, 13.4411% are below 10⁻⁶ in magnitude and 17.4851% below 10⁻³.

## Why the percentage of negative weights is inconclusive

For each copy, simultaneously flipping the sign of its W column and its absorbed offset o changes X to −X. Both X ⊗ X and o X stay fixed. All absolute-value terms and the squared offset term also stay fixed. In the actual official evaluator, changing the sign convention gave 0.503548%, 48.330903% and 99.496452% negative entries with identical errors, gap, Λ and λ_eff. Only 33 of the 405 X matrices had both positive and negative eigenvalues past ±10⁻⁹. The summed minority-sign magnitude within columns was 0.0476234 out of 437.0384.

Let Y stack the packed X matrices in one group. For a changing orbital projector P with copy weights w and a = wᵀY, the derivative of the two-body approximation is a ⊗ dP + dP ⊗ a. Its squared norm is 2‖a‖²‖dP‖² + 2⟨a,dP⟩². This depends on the other projectors in the group and on the incoming amplitude at the split. The coefficient norm alone cannot characterize it. The linearized RMS two-body perturbation for independent uniform noise at the requested scale was 309.76 mHa in the continuous fit and 309.18 mHa on the final chart. These are derivative-based estimates. Six central differences per chart agreed to relative error below 2.1 × 10⁻¹⁰.

## A stronger fixed-orbital test

Merging the nine groups into two and allowing arbitrary real coefficients gives an optimistic numerical floor of 19.911452 mHa. This larger space admits cross-group coefficients unavailable in the requested architecture.

Keeping the original nine projector spans and allowing every within-group coefficient matrix to be arbitrary gives a numerical optimum between **24.432725756 and 24.432725777 mHa**. This relaxation removes the positive-semidefinite restriction on W Wᵀ, its rank cap, and all normalization and one-body constraints. The block normal-equation residual norm was 5.98 × 10⁻⁹. The explicit residual and a conservative numerical estimate for the smallest Gram eigenvalue give the two sides of the interval. See blockfloor.py and bestedit-table-nine-block.json for the formula and iteration history. This is floating-point evidence for the current words and group assignment. Replacing only the weights, offsets or copy count cannot meet 20 mHa on that table. Other words and group assignments remain open.

## Full-XOR compiler and official results

Of 3,290 zero-parent cells, 3,231 changed to reduce adjacent word differences. No live cell changed. The largest numerical change in a decoded vector was 1.16 × 10⁻¹⁶. All 15 loaders had mixed rank 30. The live-rectangle witnesses establish that rank even with arbitrary edits to dead cells at this order and gauge, for both address splits. This is a rank statement with no universal CCX lower bound.

The 4+7 plans cost 4,075 CCX per pass. The selected 3+8 plans cost **247 each for loaders 0 through 14**, totaling 3,705. The 15 serialized KMBs passed the symbolic full-XOR checks at all 1,219 addresses for 35 independent incoming word bits. They restored selection and scratch, used at most 128 qubits, had no word controls or Z_POW, and canceled all 3,705 HMR phase coefficients. The second checker rejected 240 of 240 negative mutations.

With brot 7, J 5 and Q 405, the heuristic costs 6,422 Toffolis. Charging both passes gives 13,832 in total. The conditional cost at the measured λ_eff is 262,725,241.29. The strict 255M and 250M thresholds require at most 3,501 and 3,370 CCX per pass respectively. The conditional number is not an official score.

| Salt | CLI status | Peak RSS in KiB |
|---|---|---:|
| sw7-a-4d3b8761 | FAIL on e2 | 960,540 |
| sw7-b-f8921365 | FAIL on e2 | 960,792 |
| sw7-c-20ae9134 | FAIL on e2 | 960,700 |

The official CLI completed the circuit-recovery path on each default 78,016-shot invocation before rejecting accuracy. The three-salt schedule totals 234,048 shots. The failed JSON receipts contain no certified shot count or finite score. The verifier, data and submission hashes matched before and after the serial run. This used CPU affinity 0 and 1 and one OpenMP and BLAS thread.

## Reproduction and limitations

All 23 numerical training products, the 16 submission files and the complete loader archive matched byte for byte in the source-only rebuild. See README.md inside source.zip for the commands. The separate evidence archive contains the per-file SHA-256 manifest, raw WSL outputs, resource receipts, optimization logs, numerical comparisons and proof details.

| File | SHA-256 |
|---|---|
| submission.npz | `982f8156a3ddb2adcbd05e5a0ffed366a25a0b02cba57548ce60643caf307d4c` |
| FAILED_CHEMISTRY/best.zip | `75d949e571ebec1d7198899028c9814d15e254c575b3ba7b91744ab91b7606ed` |
| source.zip | `c24bbc62d104db14759d40721cee6675fa6690d76b69a7258cb74e0983481653` |

During the earlier 28.135037 mHa control, the launcher was edited while Bash was reading it. All three CLI results were written before a shell syntax error interrupted the post-run comparisons. The before/after checks were repeated separately and matched. The final 26.645233 mHa experiment used the corrected launcher and completed all checks in one run.

A separate extraction regenerated the reference and the expanded seed from the official files. Two Windows CUDA runs terminated with an access violation during the clean replay. The affected stages were repeated from locally regenerated inputs. The final solver synchronizes graph batches and supports a same-run recovery snapshot. The successful integer fit started from the regenerated continuous solution. No recovery array is distributed. The largest observed training allocator reservation was 1,484,783,616 bytes. The overlapping jobs for this experiment were sampled at about 2.1 GB of combined dedicated GPU memory. These measurements do not provide a continuous driver-level maximum. Other workloads shared the device.
