# DQI 63 Chart · 889 qubits

**Google mean 306.695366032B, 3/3 draws passed, 0 value and 0 phase errors in 307,200 shots.** The five native draws had 1 value error and 0 phase errors in 512,000 shots. The five requested historical batches had 0 errors in 1,280 shots, including zero failures on the five named lanes. The broader replay had 0 errors in 3,328 shots.

The measured improvement over the supplied #55-Clean Google mean of 306.868280121B is **0.172914089B** or 183.662347 charged T per shot. The circuit remains 2.363366032B above the supplied 304.332B public target. At the same width and zero-error repetition factor that target needs a further 2,510.272 charged T per shot. The requested large S3 reduction was not achieved.

**The strict zero-error criterion was missed.** The official improvement qualifies by the score threshold. The one remaining native error was council5-55-D, batch 94, lane 19, weight 29. Its slot-5 extraction pivot was zero and its 12 by 11 polynomial matrix had rank 10. The five mandatory historical batches are clean. The public coordinate changes move the singular cases and cannot guarantee zero errors on new inputs.

## Artifacts and independent reproduction

Retained dqi.kmb SHA-256 a683c14406b91d9f1ffb5fd4466f98aa0d637903ed699d96dcab94da9948aac2. The isolated clean extraction verified 549 input digests. Both the digest and a direct comparison of all 580,926,991 bytes matched. Standalone Apache-2.0 source.zip SHA-256 620ccff3dcaf72b03b7bb5452e686bc35b35223b125040605698c975d350b46c. The source includes inherited notices, manifest, compiler and verification harness. It contains no circuit or prebuilt executable. See its README.md for rebuild instructions and EVIDENCE.md in the evidence archive for independent diagnostics.

Q = 889, 97,518 classical bits, highest index 97,517, 70 syndrome and 4,095 outcome registers of width 12, Z_POW = 0, 66,003,660 operations, reaction depth 23,121, 326,601 raw T and 326,283 lowered static T. Intermediate KMB files and rebuilt duplicates were removed. The root binary is the only retained circuit.

## Measurements and selection

| Build | Native value / phase | Charged T, 5 draws | Score, 5 draws (B) | Score, first 3 native (B) | Requested batch errors | All replay errors / shots |
|---|---:|---:|---:|---:|---:|---:|
| First | 1 / 0 | 325,865.446484 | 307.077001813 | 307.264895236 | 1 | 1 / 2,560 |
| Sparse | 1 / 0 | 325,841.517863 | 307.054452793 | 306.772646293 | 0 | 1 / 2,560 |
| Hoist | 1 / 0 | 325,759.366014 | 306.977037517 | 307.164855026 | 0 | 0 / 3,072 |
| Chart | 1 / 0 | 325,759.450229 | 306.977117050 | 306.695366032 | 0 | 0 / 3,328 |
| Pencil | 3 / 0 | 325,759.432143 | 307.540516872 | 307.634414365 | 0 | 0 / 3,584 |

All five candidates used the Full Chien controller and the fixed draws from #55. The choice used the first three native scores for the requested official threshold, required clean original batch replays and gave preference to zero errors over all five draws. Only the chosen build was tested with the local Google CLI. The official and native results on the same three salts agree on score, charged T, reaction depth, operation count, value and phase errors, qubit count and circuit identity. Those 307,200 shots are included in the 512,000. The separate historical tests are excluded from both means. Every binary hash changes the sampled inputs. The choice across candidates is not an independent estimate of a general failure rate.

| Salt | Native value / phase | Mean T | Native score (B) | Official score (B) | Google seconds |
|---|---:|---:|---:|---:|---:|
| default | 0 / 0 | 325,759.543496 | 306.695496203 | 306.695496203 | 394.97 |
| council5-55-A | 0 / 0 | 325,759.346729 | 306.695310951 | 306.695310951 | 307.09 |
| council5-55-B | 0 / 0 | 325,759.325479 | 306.695290944 | 306.695290944 | 298.26 |
| council5-55-C | 0 / 0 | 325,759.428623 | 306.695388052 | — | — |
| council5-55-D | 1 / 0 | 325,759.606816 | 308.104099098 | — | — |

### Every observed failing batch on the five builds

* First native default, batch 208, value lanes [135], phase lanes [].
* First historical council5-55-D, batch 101, value lanes [98], phase lanes [].
* Sparse native council5-55-C, batch 109, value lanes [103], phase lanes [].
* Sparse historical wave10-kf-B, batch 4, value lanes [255], phase lanes [].
* Hoist native default, batch 110, value lanes [163], phase lanes [].
* Chart native council5-55-D, batch 94, value lanes [19], phase lanes [].
* Pencil native council5-55-A, batch 345, value lanes [30], phase lanes [].
* Pencil native council5-55-B, batch 19, value lanes [43], phase lanes [].
* Pencil native council5-55-D, batch 332, value lanes [75], phase lanes [].

## Changes and stage costs

In the controlled replays both failure families satisfy the same condition. The current remainder vanishes modulo its active irreducible quadratic. The multiplication map then loses one rank. On three original inputs that condition makes an interior second head zero and the preceding synthesis closing reads 0/0. On two it makes converter division impossible. Changing the public extraction order alone restores three, changing converter places alone restores two, and changing both restores all five in the word model. The real full-batch replays are reported separately above. SINGULARITIES.md gives the proof, exact lines and all five witnesses. The changed order and irreducibles cost zero extra T and move the exceptional minors. They do not make all divisors nonzero.

Sparse, Hoist, Chart and Pencil use linear conjugation of the terminal padding addition, a controlled transfer on the regular even branch, a shortened padded-head return and a retained flag. The latter transfers use regular-trajectory zero identities. Hoist additionally stores the fourth interpolation value in place, retaining a lower polynomial evaluation through all 14 extraction updates. This saves 84 raw T and 82 lowered T relative to Sparse. Chart additionally uses direct basis transitions through the walk and into the interpolation pencil. It removes 2,823,184 raw converter operations (19.51%) with unchanged Toffoli count. Pencil also shares the left basis across both payloads and the product phase payments. Together these changes remove 3,670,748 raw converter operations (25.37%) at unchanged T. The source and receipts are preserved for every unselected build.

| Stage | #55-Clean Google T | Selected Google T | Saving |
|---|---:|---:|---:|
| extract | 55,496.000000 | 55,455.000000 | 41.000000 |
| terminal | 6,347.000000 | 6,323.000000 | 24.000000 |
| synthesis | 27,720.000000 | 27,720.000000 | 0.000000 |
| converter | 41,921.000000 | 41,921.000000 | 0.000000 |
| chien | 43,993.783975 | 43,969.032646 | 24.751328 |
| converter return | 47,005.716296 | 47,005.716423 | -0.000127 |
| synthesis return | 36,099.935677 | 36,099.937357 | -0.001680 |
| terminal return | 7,343.452331 | 7,290.507080 | 52.945251 |
| extract return | 60,016.179303 | 59,975.211729 | 40.967575 |
| total | 325,943.067581 | 325,759.405234 | 183.662347 |

Stage values use a replay of classical conditions with Chien calculated as the residual. Only total cost is directly reported by Google. ARCHITECTURE.md and the evidence contain the per-level walk ledger, two- and four-level block factorizations, virtual-denominator witnesses and finite product searches. No modeled savings appear in the official result.

## Run controls

CPU only. No GPU work, Kaggle upload or submission. The unmodified verify_submission_dqi.py CLI ran in WSL with --format kmb --max-workers 2 and the three fixed salts. Its SHA-256 is f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65. The unmodified kickmix.so was independently hash-checked. The baseline allocator shim uses unnamed file backing for large C++ allocations only. The Windows job cap was 1,450 MiB. Build and native WSL scopes were capped at 1,536 MiB each, at most two at once. The verifier had the WSL allowance of 3 GiB to itself. Reported maximum WSL peaks were 1,400,463,360 bytes during emission or isolated builds, 655,142,912 in the native scopes and 2,751,791,104 in the selected official scope. Both providers count phase errors on value-correct shots.
