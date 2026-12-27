# FeMoCo76o113e results

The best local score here is **253,485,517.90**, from a reproduced control. The independent FCIDUMP build scores **1,152,610,439.26**. Both missed 243.996M and 215M. No Kaggle upload was made.

| Official measurement | Reproduced control | Independent build |
|---|---:|---:|
| R, B, C | 9, 127, 45 | 3, 381, 138 |
| brot and J | 7 and 5 | 10 and 5 |
| One-body error, mHa | 19.9999999896 | 12.4636221056 |
| Two-body error, mHa | 19.9999939241 | 16.6346931510 |
| Raw Lambda, Ha | 282.431692327 | 342.563924439 |
| SOS gap, Ha | 3.914898050 | 3.914930000 |
| Effective normalization | 46.862097009 | 51.642045782 |
| CCX per pass | 3,467 | 9,520 |
| Heuristic Toffolis | 6,422 | 9,759 |
| All Toffolis | 13,356 | 28,799 |
| Charged qubits | 405 | 775 |
| Maximum loader width | 128 | 128 |
| Independent word variables per loader | 35 | 50 |
| Symbolic Full-XOR | 15 of 15 | 15 of 15 |
| HMR outcomes checked symbolically | 3,414 | 8,209 |
| Word controls and Z_POW | 0 and 0 | 0 and 0 |
| Official passes | 3 of 3 | 3 of 3 |
| Verified shots | 234,048 | 234,048 |
| Measured verifier peak RSS, KiB | 959,340 | 968,692 |

The control uses the inherited guarded numerical input, the local C-4 plan inputs and the supplied solve143.py. Its one-body margin is only about \(1.04\times10^{-11}\) Ha, so portability to other linear algebra implementations needs testing. The independent factorization and circuits have a distinct provenance. The native optimizer used the checked integrals and mandatory fixed shift alone. It uses three groups to keep 1,219 addresses while increasing the available basis per group. This leaves the requested shape grid and increases preparation costs. The independent compiler uses the strict emitter with 50 target wires and a new two-window schedule. Its bounded fast_meet search was called 176 times and found rank reductions on 164 individual residuals. Those reductions do not correspond one-to-one to gate savings.

The official verifier SHA-256 is 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d. Three distinct salts per family produced identical score records and a single canonical digest for each family. Each call covered 1,219 addresses at 64 shots per address with a salted digest and no explicit seed. The two families were checked serially. Each run was restricted to two WSL logical CPUs and one numerical-library thread, with a 2.8 GiB virtual address limit. The wrapper verified temporary copies byte for byte. The measured RSS values apply to the verifier process and its libraries. Other jobs on the machine were outside these measurements. The two symbolic checkers agree on all loaders. The six in-memory mutations of the first loader in each family were rejected.

## What the physical optimization can save

The [equation audit](AUDIT.md) proves \(\lambda_{\rm eff}>46.78617959\) in real arithmetic using the fixed shift and strict gap floor. At most 0.1621 percent of the control's effective normalization is available. The desired range 42–45 is excluded even with new angles. The submitted symmetry terms are overwritten. The identity offsets and copy weights remain useful, particularly on a new fit whose L1 penalty is initially large. Holding the control's shape and actual normalization requires at most 3,217 loader CCX per pass for the rounded 243.996M goal, and 2,453 for 215M. At the theoretical normalization bound those ceilings only rise to 3,227 and 2,462.

With the independent shape, the heuristic alone would cost **353.85M** at the theoretical normalization bound and **390.58M** at the measured value, assuming zero loader gates in both cases. This rules out a competitive result for that shape regardless of further XOR synthesis. The ten-bit loader's workspace is already below the temporary state-preparation charge. Narrowing that loader alone cannot reduce the 775 total qubits.

## Numerical experiments

A fixed-table refit recomputed weights in copy directions orthogonal to the identity offsets, tuned offsets with repeated eigenvector assignment, rotated copies and restored the strict gap. It reached **19.801317 and 19.947000 mHa** with gap 3.914906 Ha and effective normalization **46.970861**. The wider margin costs more than the original. This was an independent numerical screen with the original words. No circuit score is attributed to it.

The screen of 98,832 requested shape and precision combinations rejects 24,708 by a positive-semidefinite rank bound alone. Of the 6,177 unresolved seven-bit J=5 combinations, even the most permissive theoretical budget allows only 3,320 CCX per pass at 215M. At eight bits the corresponding ceiling is 2,355. The six-bit ceiling is 3,542. The best budgets arise at small ranks where the symmetric-pair eigenvalue tail is already near the 20 mHa limit. These counts do not claim a realizable tensor for any untrained shape.

| Native trial | One-body error, mHa | Two-body error, mHa | Effective normalization | Interpretation |
|---|---:|---:|---:|---|
| 9 × 127 × 56, continuous | — | 23.149 | — | Missed before rounding |
| 10 × 150 × 56, continuous | — | 14.131 | — | One preliminary check only |
| 3 × 381 × 138, continuous | — | 9.709 | — | Shape retained for quantization |
| 3 × 381 × 138, direct 13-bit | 1.679 | 14.359 | 165.121 | Passed numeric screen |
| Same table, orthogonal copy rotations | 1.679 | 14.359 | 93.611 | Gram and offset contraction preserved |
| 3 × 381 × 138, L1-regularized 11-bit | 5.986 | 14.668 | 53.219 | Passed numeric screen |
| 3 × 381 × 138, discrete 10-bit | 12.464 | 16.423 | 53.089 | Before scaling and rotations |
| Same words with compensated scaling | 12.464 | 16.635 | 51.942 | Bisection restored strict feasibility |
| Same projectors with copy and sign gauges | 12.464 | 16.635 | 51.642 | Official 3/3 |
| 9 × 127 × 56, seven-bit rank 300 | 444.027 | 310.538 | — | Failed both gates |
| 10 × 150 × 56, seven-bit rank 300 | 413.129 | 252.985 | — | Failed both gates |

The continuous rows use different step budgets and seeds. They do not measure a causal effect of shape alone. The warm-start orbital chart initially mishandled a signed angle crossing the half-turn interval. The corrected encoder propagates the sign of the rounded projection to its parent, and the final exact signed chart checks all row projectors again. Only corrected diagnostics enter the table. On the ten-bit final factors, canonicalizing the internal signs lowered the sum of mixed ranks from 712 to 675, with projector discrepancy below \(8\times10^{-16}\). For each loader the rank is over GF(2) across output bits after cancelling the pure low and high address functions on the four-low-bit split. The control's mixed-rank sum is 385. Hard low-bit masks on the seven-bit straight-through experiments reached 300 at unacceptable cost in both errors. No global infeasibility for other methods follows.

The additional pivoted-Cholesky starts at (7,150,56), (8,150,56), (9,127,45) and (10,150,56) reached continuous two-body errors of 29.504, 22.863, 29.283 and 15.254 mHa. The last shape then reached 251.544, 176.638 and 91.630 mHa on fixed six-, seven- and eight-bit grids after short straight-through and weight refits. The first auxiliary job ended before completing the nine-group start. The rerun kept the completed seven- and eight-group files and finished the other two starts. The logs are separate.

The true nuclear-norm relaxation of the guarded two-body charge is within 0.00004981 Ha of its actual value. At unchanged X, offset and circuit resources, recovering the entire difference would save only about 23 score units. The independent ten-bit build has a larger gap between its two-body charge of 329.644 and its nuclear relaxation of 301.970. Neither the nuclear nor the spectral relaxation is a valid substitute for the measured charge.

## Reproducibility

The second training run started in an isolated folder containing only the required source files. It read the official FCIDUMP and fixed shift again. The regenerated clean.npz matched SHA-256 1c2f82c3a8e417617ece3b6e74a3cff919826a9bfc1bb6a6428d3bc40477fd68. The [checkpoint comparison](training-replay.json) includes the intermediate stages. A separate compilation from an extracted source archive produced the same 15 KMB files and submission.npz as the admitted run. This demonstrates same-host reproducibility. Other GPU models, library versions and floating-point implementations were not tested.

## Files and provenance

- [Independent chemistry archive](scratch.zip) and [Apache-2.0 source](source.zip) contain separate deliverables. The latter includes the complete raw-data generator, compiler, proofs, verifier runner and an optional checkpoint. Regeneration from the extracted source and archived checkpoint matched all 16 submitted member hashes.
- [Control chemistry archive](strict/rebuilt-strict.zip) and [control source](control-source.zip) preserve the inherited input attribution and separate reproduction instructions.
- [Machine-readable measurements](RESULTS.json), [proof for the independent build](scratch.proof.json), [second proof](scratch.independent.json), [control proof](strict/rebuilt-strict.proof.json), [source line index](lines.tsv), [shape grid](grid.csv.gz), [hash manifest](SHA256SUMS.txt) and [cost calculator](scores.html) support the report.

The local cost measurements do not certify prize eligibility. The [competition description](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/) treats licensing, documentation and reproducibility as separate requirements. Direct retrieval of [discussion 768065](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065) failed. No live leaderboard comparison or portfolio submission was made.
