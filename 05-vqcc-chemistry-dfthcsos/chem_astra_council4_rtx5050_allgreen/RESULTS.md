# FeMoCo V1-APEX results

**No seven-bit table passed the official chemistry limits.** R0 was closest. Its two-body error was 21.747617 mHa, 1.747617 mHa above the official 20 mHa limit and 2.147617 mHa above the requested calibration target. All three primary private runs met the one-body limit, the gap requirement and λ_eff ≤ 46.95. All three missed on two-body error.

## Independent cold runs

Errors are in mHa. The five columns from e₁ through λ_eff come from the unmodified official angle-word checker. Each run links to its full receipt or gate report.

| Run | R/B/C | Rows | e_c | e_out¹ | e₁ | e₂ | Gap (Ha) | Λ | λ_eff | Seconds | MiB² |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [R0](runs/R0/dfthc_math.json) | 11/127/37 | 1473 | 15.218 | 6.047 | 18.8038 | 21.7476 | 3.914912 | 283.320030 | 46.936334 | 606.12 | 854 |
| [R1](runs/R1/report.json) | 26/127/16 | 1024 | 28.991 | 14.585 | — | — | — | — | — | 346.51 | 844 |
| [R2](runs/R2/dfthc_math.json) | 9/127/45 | 1219 | 18.927 | 8.662 | 16.6889 | 27.3291 | 3.914912 | 283.177754 | 46.924465 | 652.60 | 816 |
| [R3](runs/R3/dfthc_math.json) | 10/127/41 | 1346 | 16.555 | 7.098 | 17.3716 | 22.5709 | 3.914912 | 283.173060 | 46.924074 | 727.50 | 844 |
| [R0 centered](runs/R0_centered/dfthc_math.json) | 11/127/37 | 1473 | 26.284 | 11.487 | 16.5142 | 32.5211 | 3.914912 | 287.177725 | 47.257005 | 755.12 | 854 |

¹ Unrestricted projection error for the continuous directions. The continuous error e_c uses the official shifted matrix before applying the solver tilt. Rows count distinct addresses including the one-body rows.  
² Largest device-memory sample at a stage boundary. The largest PyTorch reservation high-water mark was 912 MiB. Wall times include input loading through the recorded finish, excluding process startup and shutdown.

**R1 stopped before locking.** The shear produced 948 two-body directions, 277,718 ordered pairs, zero forced addresses and zero within-group duplicates. After 2,000 steps each, the polar seed won on joint merit (0.001260104 vs 0.001344573) and e_c (38.710 vs 41.613). The final 28.991 missed the 14.5 gate. The 14-group control was outside the requested window. R2's seven-bit miss triggered R3.

## Where the error changed

| Run | SHL 40 | SHL 160 | Soft-tail relock | Pair polish and refit | Official e₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| R0 | 25.95546 | 21.98604 | 21.66933 | 21.66800 | 21.74762 |
| R2 | 32.65359 | 27.56299 | 27.32463 | 27.32361 | 27.32915 |
| R3 | 27.48980 | 22.70154 | 22.56440 | 22.56313 | 22.57087 |
| R0 centered | 39.49272 | 32.85041 | 32.46083 | 32.46028 | 32.52110 |

Each SHL schedule began from the same in-memory continuous solution within its run. The two schedules had different budgets. The best grid was retained before pair polish. The last step adjusts the gap and can raise e₂. On R0 the relock gained 0.317 mHa and pair polish gained 0.0013 mHa.

**Copy-tax control.** The primary runs used the smooth norm with ε = 10⁻⁴ and β = 10⁻⁵. The additional centered R0 run implemented the council's centered, clipped value with zero derivative on inactive columns. It stopped continuous optimization after 14,550 accepted steps and used a larger locking budget. At 11,000 matched steps the primary and centered continuous errors were 17.630 and 26.332 mHa. The [finite-difference test](centered_derivative.json) isolates the clipping issue.

## Evidence and limits

- The [Apache-2.0 trainer](train_council4_apex.py) generated each fit from the checked official inputs. Every completed grid has its own one-body words and offsets. No historical numerical seed was loaded. The [source receipt](provenance/source_receipt.json) links the sections used for R0 to the standalone primary trainer.
- A separate CPU process reproduced all seven fields in every official receipt exactly. The [audit](audit.py) also checked dtypes, expanded rows, tree identity and source hashes.
- [Stage measurements](stages.csv), [500-step monitors](monitors.csv), [fresh archive readback](readback.json), [reproduction notes](REPRODUCE.md) and [checksums](SHA256SUMS.txt) preserve the numerical evidence. Maximum observed anchor discrepancy across runs was 0.000123014 mHa. The [post-exit sample](gpu_final.csv) recorded 0 MiB in use.
- Failed tables are retained as `candidate.npz`. No `submission.npz` qualified. Neither reserved-bit training nor compilation was triggered. There was no circuit verification, score measurement or upload. These trials do not rule out other initializations or optimization schedules.

