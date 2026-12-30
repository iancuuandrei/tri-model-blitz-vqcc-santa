# V5-APEX on FeMoCo76o113e

**Six distinct angle grids passed strict chemistry, all on the cold 11/127/37 control. Two batches qualified for 4+7. Neither 250M nor 220M was reached.** The four requested lower-cost shapes yielded no strict release in this search. The best replayed 3+8 count was 4,121 CCX per pass. The lowest projection across all strict refits was **279.034M**. The supplied 277.678M circuit record stands.

The [verified table archive](verified_tables.zip) includes six named grids and 13 additional weight and offset refits, making 19 distinct passing archives. The [full variant ledger](strict_variants.csv) maps each archive to its exact angle grid and counts. All variants were checked against their grid word by word, including the tree order. Each grid has a count-only schedule and reconstruction maps.

The lowest projection comes from [this lower-normalization refit](runs/R11B/f2r7/candidates/incnull2/candidate.npz), with [its constraints](runs/R11B/f2r7/candidates/incnull2/candidate.constraints.json) and [CPU receipt](runs/R11B/f2r7/candidates/incnull2/dfthc_math.json). Its e₁ is 18.230913 mHa, e₂ is 19.948326 mHa, and λ_eff is 46.929570721. SHA-256 is `6b374ff2ff186ab3583eb5108def7db9bdd80e7c7963cd77b38392c211fa32de`. The two-body margin is only 0.001674 mHa.

For a compiler trial with more error margin use [the two 23-bit followers](submission_11_127_37_f2r7.npz) with its [constraints](submission_11_127_37_f2r7.constraints.json), [exact fan maps](submission_11_127_37_f2r7.fans.json), [CPU receipt](submission_11_127_37_f2r7.official.json) and [count-only replay](submission_11_127_37_f2r7.schedule.json). Its SHA-256 is `56e90b014c5b32b4516dee470c21331715e8c964a79caa117b21987a607e9dd0`. It has 0.006006 mHa of two-body headroom. The [24-bit alternative](submission_11_127_37_f2r6.npz) has 0.039292 mHa of two-body headroom.

## Chemistry and resources

Each of the six named grids below has A = 1,473, H₈ = 184, Xₒ = 483, 405 logical qubits and 6,439 non-loader Toffolis. Outer preparation costs 335, inner preparation 4,154 and Givens rotations 1,950. All releases have an in-domain gap of 3.914912 Ha and Λ above 49. The strict gates used both errors ≤ 19.95 mHa, λ_eff ≤ 46.935, and the task's gap and normalization tests. No provisional one-body rows are used for publication.

| Release | e₁ mHa | e₂ mHa | λ_eff | M16 batch → active bits | 3+8 CCX | 3+8 projection | If 185–205 per follower |
|---|---:|---:|---:|---|---:|---:|---:|
| [Cold control](submission_11_127_37.npz) | 17.475940 | 19.866082 | 46.934875238 | — | 4,144 | 279.940M | — |
| [One × 8 checks](submission_11_127_37_f1r8.npz) | 17.923589 | 19.882232 | 46.934176511 | 14 → 22 | 4,135 | 279.594M | 276.704–277.465M |
| [Two × 6 checks](submission_11_127_37_f2r6.npz) | 17.969744 | 19.910708 | 46.934796049 | 12, 14 → 24 | 4,126 | 279.255M | 273.134–274.655M |
| [Two × 7 checks](submission_11_127_37_f2r7.npz) | 18.230913 | 19.943994 | 46.934456183 | 12, 14 → 23 | **4,121** | **279.063M** | **273.056–274.577M** |
| [Two × 7 after GPU relock](submission_11_127_37_repairfollow2.npz) | 18.968931 | 19.936163 | 46.934980000 | 12, 14 → 23 | 4,128 | 279.332M | 273.364–274.884M |
| [Additional one-body refit](submission_11_127_37_refit.npz) | 19.316128 | 19.949370 | 46.929225320 | 12, 14 → 23 | 4,127 | 279.260M | 273.178–274.699M |

The [additional refit](submission_11_127_37_refit.npz) changes 1,119 one-body words relative to the GPU relock above while preserving the two-body grid. Its e₂ margin is 0.000630 mHa.

Every unlisted canonical batch has 30 active bits on M16. All eligible batches above keep the same dimensions after the sign rewrite. The [release ledger](releases.csv) records all 15 canonical widths for both layouts, the rewritten M16 widths, normalization, hashes and projections. Each cost JSON also includes the rewritten M8 widths. A canonical five-word load has 35 physical bits. The duplicate sign bit in each word leaves 30 payload bits. The planted initial load also carries five high functions, so its physical M16 rank can reach 35.

The score formula is λ_eff Q (T_nonloader + 2 C), where C is per-pass CCX. In the best 3+8 schedule, k = 12 and k = 14 cost 263 and 265 CCX. Replacing just those counts by 185–205 each would give 3,963–4,003 CCX and the last column above. **The last column is a sensitivity calculation using the supplied prices.** Eligibility alone does not establish those prices, fit of the alternative loader or a certified score. For the lower-normalization refit, the same replacement would project to **273.028–274.549M**. At that λ_eff a score under 250M requires C ≤ 3,357, under 240M requires ≤ 3,094, and under 220M requires ≤ 2,568. Even the optimistic two-follower calculation is 606 CCX above the 250M budget.

## Cold screens

All trajectories started at seed 42 on the official FCIDUMP and fixed shifts. The control was trained anew. V5 used independent rows even at R = 14, removing the historical R = 14 tying shortcut. Every shape satisfied A ≤ 1,473. The requested 22/63/24 screen has Xₒ = 604, above the 512 outer-preparation threshold.

| R/B/C | A | H₈ | Xₒ | Q | T_nonloader | Raw e_c | Gap-corrected e_c | Extra allowance | Worker min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14/95/31 | 1,406 | 176 | 510 | 405 | 5,744 | 16.3337 | 16.3391 | 11.4548 | 14.90 |
| 11/111/37 | 1,297 | 162 | 483 | 405 | 6,000 | 16.6708 | 16.6781 | 10.9584 | 19.33 |
| 13/95/32 | 1,311 | 164 | 492 | 405 | 5,621 | 18.3221 | 18.3268 | 7.8932 | 14.06 |
| 22/63/24 | 1,462 | 183 | 604 | 390 | 5,245 | 18.2214 | 18.2277 | 8.1230 | 15.83 |
| 11/127/37 | 1,473 | 184 | 483 | 405 | 6,439 | 13.0416 | 13.0501 | 15.0970 | 19.72 |

Errors and allowances are in mHa. The allowance is √(19.95² − e_c²) at the measured raw fit. Each screen used 55,500 signed steps after warmup and a single final 10,000-step interval at zero gamma. The [continuous audit](continuous.csv) uses the official vector evaluator. These are individual optimization trajectories. They cannot establish infeasibility for a shape.

The 22/63/24 fit exceeded the explicit 13.0 mHa cutoff by 5.2214 mHa. The 13/95/32 fit left the least room for quantization. Both stopped after screening. The other two requested shapes and the optional control received full integer solves.

## Matched tree and flatness tests

Each 64-wave test began at the same per-shape checkpoint. Both polishing branches used 2,000 continuous steps. The first used gamma 4×10⁻⁷. The second used gamma 4×10⁻⁸ and a 3×10⁻⁵ weight on the concave tree cost with refreshed tangents and carrier derivatives. The table shows CPU-decoded e₂. The last column compares the extra error √(e₂² − e_prelock²) under the first polishing branch.

| R/B/C | Balanced | Skewed | Balanced + tangent | Skewed + tangent | Extra, balanced → skewed |
|---|---:|---:|---:|---:|---:|
| 14/95/31 | 28.1832 | 27.6008 | 28.2460 | 27.5787 | 22.9419 → 22.2257 |
| 11/111/37 | 28.1724 | 26.9056 | 28.3718 | 26.7961 | 22.6871 → 21.0955 |
| 11/127/37 | 22.4546 | 22.3672 | 22.5210 | 22.2924 | 18.2432 → 18.1352 |

The skewed tree improved all three short comparisons. The tangent helped on the skewed tree and regressed on the balanced tree. Only the best short configuration went to full locking, so these results do not isolate a full-budget tree or gamma effect. See [all probes](probes.csv).

| R/B/C | SHL320 | Second pass | Focus + pairs | Final e₁ | Final e₂ | Extra from raw fit | λ_eff | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 14/95/31 | 25.1315 | — | 25.1314 | 14.0292 | 25.0797 | 19.0316 | 46.931743 | Miss |
| 11/111/37 | 24.5433 | — | 24.3387 | 15.7457 | 24.2750 | 17.6454 | 46.931470 | Miss |
| 11/127/37 | 20.2465 | 20.1682 | 19.9384 | 17.4759 | 19.8661 | 14.9859 | 46.934875 | Pass |

The two primary finalists each used a focused continuation from their first pass at wave 160. The control used the second pass at wave 160. The best complete grid was retained before one-body and fixed-gap refitting. The 14/95/31 and 11/111/37 diagnostics cost 4,016 and 3,836 CCX in the count-only replay, corresponding to 261.845M and 259.867M. Both fail the chemistry requirement. No score is claimed for either.

## Concentrated co-training

For each legal address a, the target was the adjacent transition D_k = x_k XOR x_(k−1), with a zero initial predecessor. The actual 4+7 layout uses h = a >> 4 and l = a mod 16. For each of the selected batches we imposed six to eight independent equations P_k D_k = G_k(h) XOR L_k(l). The checker computes the rank of the mixed difference after cancelling the pure row and column terms. Invalid tail cells do not supply extra constraints. Learned labels on eight-row banks alone need not survive a change to sixteen-row banks.

The optimizer ordered commuting rotations by sensitivity, used disjoint pairs, solved the 64-choice trellis, alternated label updates and within-group Hungarian assignment, then accepted grouped edits by exact residual change. The three earliest batches stayed unconstrained. In the two-follower releases, only pairs 11/12 and 13/14 carry additional checks. Their terminal rotations have disjoint endpoints. This protects their low-six-bit checks from the compiler's sign propagation. A separate two-pair attempt at seed 8102 lost one reduction under that rewrite, with k = 12 going from 24 to 28.

| Protected batches | Checks per batch | After CPU recovery | After six-wave GPU relock and CPU recovery | Outcome |
|---|---:|---:|---:|---|
| 12, 14 | 7 | 19.943994 | 19.936163 | Strict pass in both cases |
| 10, 12, 14 | 6 | 19.979009 | 19.978804 | Passes the 20 mHa chemistry limit, misses 19.95 |
| 8, 10, 12, 14 | 6 | 20.071962 | 20.069394 | Misses both limits |

The [three-follower diagnostic](runs/R11B/repairfollow3/candidates/augmented3/candidate.npz) preserved all three widths of 24 after the sign rewrite. It missed the strict gate by 0.028804 mHa. The [four-follower diagnostic](runs/R11B/repairfollow4/candidates/augmented3/candidate.npz) reached four widths of 24 in its canonical form. Only batch 14 retained that width after the sign rewrite. Its chemistry missed by 0.119394 mHa against the strict gate. A longer 162-wave continuation on the three-follower constraints retained 5,145 initial locks and ended at 34.485748 mHa with provisional one-body rows. It was rejected. No result established four qualifying followers on a passing table.

## Verification and limits

The [reproduction guide](REPRODUCE.md) describes the cold pipeline and the [pinned sources](DEPENDENCIES.json). Every published file was reread as an integer archive in a separate CPU interpreter importing the unmodified official dfthc_math.py. Each check tested the exact fixed shifts and reconstructed U. After an interrupted pass stopped at 78 archives, the [completed audit](audit_resume.log) recomputed all 129 files then on disk. A [supplemental CPU check](additional_refit.log) covered the additional named one-body refit. The consolidated ledger has 130 receipts with zero numerical discrepancy from the original measurements. Among 25 strict receipts, six are byte-identical copies of internal candidates and 19 are distinct files. Neither CPU audit imported PyTorch. The independent [row-rank and parity check](verify_tables.py) decoded 44,190 forward and reverse transitions per named grid per layout. See [candidate ledger](candidates.csv), [all receipts](readback.json), [SHA-256 manifest](SHA256SUMS.txt) and [source archive](source.zip).

The scheduler adapts the #61 high-basis and phase-witness algorithms to partial banks and smaller shapes. It performs no dead-bank packing. The ordinary beam search became unusually large on the structured transitions. I stopped only the two count workers I started, with their identities checked. Their working sets were limited to 330 MiB each. Windows reported 1.78 GB and 3.39 GB of private committed memory for the two workers, exceeding 3 GB in committed memory. This differs from resident RAM. The replacement explicitly decomposes two retained columns into seven paired planes and charges residual low directions and missing high dimensions. It replayed the full affected schedules. A separate assignment run caught a changed syndrome after a rejected proposal. The fix copies tentative labels and rechecks every update. The failed run is retained under rejected_alias_check and supplied no numerical state.

The [18 serial GPU workers](workers.csv) had a maximum observed working set of 2,410,696,704 bytes for a single GPU process. The [device samples](devices.csv) peaked at 1,171 MiB. The highest PyTorch reserved amount was 980 MiB. Per-process and periodic samples do not prove an aggregate machine-wide RAM peak. The [final device reading](gpu_final.csv) was 0 MiB. The original Stage 2 process exited normally and was never restarted. No WSL build, KMB generation, verifier salt run, submission or upload occurred. All circuit scores in this report are projections.
