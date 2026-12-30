# Astra 95 · FeMoCo76o113e

**VERIFIED** a local table passed. Its **PROJECTED** score of 275,722,555.90 missed #89. No improved export was produced.

**CERTIFIED** #89 is the supplied historical comparison at 267,477,822.73 and 3,817 CCX/pass, with errors 19.8321 and 19.9274 mHa. This run made zero official shots. All gate counts below come from local symbolic replay.

**VERIFIED** the independently replayed table [runs/R3_suffix3/patchall/initial_scale/scale2.npz](runs/R3_suffix3/patchall/initial_scale/scale2.npz) measured 19.97909205 and 19.98403938 mHa, Λ 283.075512684, gap 3.9149040000 Ha and λ_eff 46.915886867. Its 4,036 CCX pass uses 14,511 walk Toffolis and 405 modeled qubits. [Raw CPU readback](independent_control.json) and [symbolic proof](proof_control.json) agree with the saved words.

Certification recommendation is **NO-GO**. Multi-seed scaling is **NO-GO**. No A100/H100 speedup was measured. [Scaling assessment](colab_ready_v8.json)

The lowest passing projection was 8,244,733.17 above the historical score, with +219 CCX/pass. The closest of the four primary layouts was the S1 joint fit. [Fresh S1 replay](independent_primary.json) measured 22.771322 and 22.984053 mHa, so it has no eligible score.

The R3 continuation passed locally with three rank-8 followers. The best copy scale had less than 0.021 mHa margin on each error. The initial R3 table provides wider margins at a slightly higher effective λ. The low score target remains unmet because the control requires twelve leaders.

## Signed β screen

**VERIFIED** all 15 endpoints used the pinned raw reference and official evaluate_dfthc_vectors on CPU, with one BLAS thread and CUDA hidden. Trainer wall time totaled 34.449 minutes. The 11-group paths start from #83. The other shapes use a direct signed seed-42 construction. The 22-group paths share 10,000 signed steps at β = 10⁻⁶ and then run 5,000 separate steps. All paths total 15,000 steps with zero GAMMA. The optimizer has no positivity cone or dual hinge.

At 11/127/37 the best error with λ_eff ≤ 49 was 11.315415 mHa, a gain of 0.636933 mHa over the matched control. At 9/127/45 the control dominated every relaxation. At 22/63/24 two penalties improved this start by more than 1.5 mHa at λ_eff ≤ 49. Both missed 20 mHa before quantization and failed the unconstrained grid. The new signed starts did not reproduce the lower errors reported for neighboring shapes. This finite screen cannot establish an intrinsic capacity limit.

The last numerical column is **PROJECTED** λ_eff × Q × (T_nl + 2 × pass). It uses the explicit scenario of 3,817 + 15 × (H16 − 93) CCX/pass. These continuous factors have no eligible competition score. [Full receipts and equal-pass projections](gate95.json)

| Shape | β | e_c mHa | Λ | Gap Ha | λ_eff | Copy tax | Min / median purity | Factor M | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [11/127/37](runs/signed11/b5/cpu.json) | 1e-05 | 11.952348 | 283.127872 | 3.9149120 | 46.920303 | 0.001652 | 1.00000 / 1.00000 | 267.4253 | yes |
| [11/127/37](runs/signed11/b6/cpu.json) | 1e-06 | 11.833465 | 283.237281 | 3.9149120 | 46.929431 | 0.144426 | 0.99233 / 1.00000 | 267.4773 | yes |
| [11/127/37](runs/signed11/b7/cpu.json) | 1e-07 | 11.566855 | 288.240890 | 3.9149120 | 47.344999 | 6.948803 | 0.91380 / 0.99997 | 269.8459 | yes |
| [11/127/37](runs/signed11/b8/cpu.json) | 1e-08 | 11.315415 | 308.169059 | 3.9149120 | 48.965120 | 35.637533 | 0.04375 / 0.99769 | 279.0799 | yes |
| [11/127/37](runs/signed11/b0/cpu.json) | 0e+00 | 11.310759 | 513.852683 | 3.9149120 | 63.309158 | 376.188374 | 0.00220 / 0.98864 | 360.8347 | yes |
| [9/127/45](runs/signed9/b5/cpu.json) | 1e-05 | 27.110593 | 283.362453 | 3.9149120 | 46.939872 | 0.340385 | 0.37630 / 1.00000 | 258.0886 | yes |
| [9/127/45](runs/signed9/b6/cpu.json) | 1e-06 | 27.157067 | 295.768957 | 3.9149120 | 47.963448 | 17.717371 | 0.00646 / 0.96862 | 263.7165 | no |
| [9/127/45](runs/signed9/b7/cpu.json) | 1e-07 | 27.751182 | 356.835842 | 3.9149120 | 52.712762 | 119.403259 | 0.00160 / 0.77310 | 289.8295 | no |
| [9/127/45](runs/signed9/b8/cpu.json) | 1e-08 | 29.479483 | 495.309326 | 3.9149120 | 62.151897 | 374.379003 | 0.00106 / 0.48828 | 341.7285 | no |
| [9/127/45](runs/signed9/b0/cpu.json) | 0e+00 | 29.949700 | 1137.560211 | 3.9149120 | 94.295120 | 1598.547883 | 0.00219 / 0.18357 | 518.4610 | no |
| [22/63/24](runs/signed22/b5/cpu.json) | 1e-05 | 34.365594 | 284.948277 | 3.9149120 | 47.071948 | 2.398589 | 0.14608 / 0.99767 | 235.8827 | yes |
| [22/63/24](runs/signed22/b6/cpu.json) | 1e-06 | 32.286563 | 295.759431 | 3.9149120 | 47.962670 | 17.908025 | 0.00610 / 0.94485 | 240.3462 | yes |
| [22/63/24](runs/signed22/b7/cpu.json) | 1e-07 | 32.067233 | 305.599368 | 3.9149120 | 48.759232 | 32.983913 | 0.00110 / 0.89750 | 244.3379 | yes |
| [22/63/24](runs/signed22/b8/cpu.json) | 1e-08 | 32.077600 | 312.101537 | 3.9149120 | 49.278531 | 43.524601 | 0.01069 / 0.88380 | 246.9401 | no |
| [22/63/24](runs/signed22/b0/cpu.json) | 0e+00 | 32.091130 | 319.454802 | 3.9149120 | 49.859285 | 56.256403 | 0.00054 / 0.87373 | 249.8504 | no |

Purity is |trace(X)| divided by the nuclear norm. Copy tax is half the sum over columns of the squared ℓ₁ norm minus the squared algebraic sum. The table uses the gap-corrected, orthogonally rotated frame. Raw frame statistics and both purity conventions are retained in each receipt. Pareto means nondominated in error and λ_eff within this finite set for one shape.

- [22/63/24 β = 1e-06](runs/free_signed22_b6/free.cpu.json) ran 320 waves and 7,180 accepted steps, giving 16.078169 / 51.503658 mHa and λ_eff 48.0366046.
- [22/63/24 β = 1e-07](runs/free_signed22_b7/free.cpu.json) ran 320 waves and 7,180 accepted steps, giving 15.806576 / 51.925022 mHa and λ_eff 48.7729562.

The unconstrained diagnostics used 18% of the inner iteration budget plus the full 650-step final solve. No lower-error shape survived for S5. Their failures do not bound longer schedules.

## Compiler fixtures

**VERIFIED** every follower below passed 2,946 directed checks with six rejected mutations, at most 128 wires, zero residual phase and zero Z_POW. The table shows CCX/pass contributions on synthetic data. [Operations and receipts](synthetic/sweep.json)

| r | m | Free | Free fb2 | Planted | Planted fb2 | B0 | B0 fb2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 24 | 253 | 269 | 247 | 267 | 287 | 309 |
| 7 | 23 | 248 | 262 | 240 | 263 | — | — |
| 8 | 22 | 238 | 255 | 230 | 255 | 266 | 290 |
| 9 | 21 | 233 | 250 | 223 | 249 | — | — |
| 10 | 20 | 230 | 248 | 219 | 248 | — | — |

Freeing two high banks permits arbitrary one-body values in the first 32 rows. For planted r = 8, the residual uses eight extra low products and eight paired writes. The eight planted high controls can also disappear. The observed total penalty was 25 CCX on that follower, versus 17 CCX on the free follower. A local write count alone understates the cost of the planted patch.

- [r6_p1_fb0](synthetic/r6_p1_fb0/proof.json) used 3,745 CCX, 128 wires, 44,190 directed checks and 90/90 rejected mutations.
- [r6_p1_fb2](synthetic/r6_p1_fb2/proof.json) used 4,053 CCX, 128 wires, 44,190 directed checks and 90/90 rejected mutations.
- [r8_p1_fb0](synthetic/r8_p1_fb0/proof.json) used 3,486 CCX, 128 wires, 44,190 directed checks and 90/90 rejected mutations.
- [r8_p1_fb2](synthetic/r8_p1_fb2/proof.json) used 3,851 CCX, 128 wires, 44,190 directed checks and 90/90 rejected mutations.

The independent synthetic 3+8 leaders used 282 and 271 CCX. The compressed B0 was measured directly on the planted chains. A low synthetic count does not establish a chemistry result.

- [Additional B0 search](runs/S2_r8_14_planted/patch0/B0_alternate/proof.json) on runs/S2_r8_14_planted/patch0/initial.npz changed B0 from 265 to 264 CCX and the pass from 3,485 to 3,484. The main tables retain the original schedule to keep bank comparisons consistent.
- [Additional B0 search](runs/S3_r6_14_planted/patch0/B0_alternate/proof.json) on runs/S3_r6_14_planted/patch0/initial.npz changed B0 from 287 to 279 CCX and the pass from 3,745 to 3,737. The main tables retain the original schedule to keep bank comparisons consistent.
- [Additional B0 search](runs/S4_graded_14_planted/patch0/B0_alternate/proof.json) on runs/S4_graded_14_planted/patch0/initial.npz changed B0 from 287 to 279 CCX and the pass from 3,531 to 3,523. The main tables retain the original schedule to keep bank comparisons consistent.
- [Additional B0 search](synthetic/r6_p1_fb0/B0_alternate/proof.json) on synthetic/r6_p1_fb0/fixture.npy changed B0 from 287 to 279 CCX and the pass from 3,745 to 3,737. The main tables retain the original schedule to keep bank comparisons consistent.
- [Additional B0 search](synthetic/r8_p1_fb0/B0_alternate/proof.json) on synthetic/r8_p1_fb0/fixture.npy changed B0 from 266 to 264 CCX and the pass from 3,486 to 3,484. The main tables retain the original schedule to keep bank comparisons consistent.

## Physical SHL320 ledger

**VERIFIED** CPU readings below are in mHa. The release count applies to the earliest constrained followers. The first 32 one-body rows are the only exempt rows on each selected follower. Individual receipts retain the full gap, Λ and input hashes. Pass costs are listed only when all 15 traces match the physical words. Failed rows have no score.

| Run | Released | Stage | e1 | e2 | λ_eff | CCX | Pass | Projected M |
|---|---:|---|---:|---:|---:|---:|---|---:|
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 0 | [initial](runs/S1_r8_12_fb2/patch0/initial.cpu.json) | 63.49470 | 23.02706 | 46.921423 | [3702](runs/S1_r8_12_fb2/patch0/proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 2 | [initial](runs/S1_r8_12_fb2/patch2/initial.cpu.json) | 58.41969 | 23.02706 | 46.921423 | [3732](runs/S1_r8_12_fb2/patch2/proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 4 | [initial](runs/S1_r8_12_fb2/patch4/initial.cpu.json) | 52.85117 | 23.02706 | 46.921423 | [3768](runs/S1_r8_12_fb2/patch4/proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [floor0](runs/S1_r8_12_fb2/patchall/floor0.cpu.json) | 29.02076 | 22.91816 | 47.139624 | [3880](runs/S1_r8_12_fb2/patchall/proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [initial](runs/S1_r8_12_fb2/patchall/initial.cpu.json) | 28.95540 | 23.02706 | 46.921423 | [3880](runs/S1_r8_12_fb2/patchall/proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [joint0](runs/S1_r8_12_fb2/patchall/joint0.cpu.json) | 24.29350 | 22.96895 | 46.995519 | [3892](runs/S1_r8_12_fb2/patchall/joint0.proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [joint1](runs/S1_r8_12_fb2/patchall/joint1.cpu.json) | 22.77132 | 22.98405 | 47.012085 | [3900](runs/S1_r8_12_fb2/patchall/joint1.proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [joint1_scale0](runs/S1_r8_12_fb2/patchall/joint1_scale/scale0.cpu.json) | 22.77132 | 22.99146 | 46.952404 | [3900](runs/S1_r8_12_fb2/patchall/joint1.proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [joint1_scale1](runs/S1_r8_12_fb2/patchall/joint1_scale/scale1.cpu.json) | 22.77132 | 22.99146 | 46.952404 | [3900](runs/S1_r8_12_fb2/patchall/joint1.proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [joint1_scale2](runs/S1_r8_12_fb2/patchall/joint1_scale/scale2.cpu.json) | 22.73004 | 22.99488 | 46.953468 | [3900](runs/S1_r8_12_fb2/patchall/joint1.proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [joint1_scale3](runs/S1_r8_12_fb2/patchall/joint1_scale/scale3.cpu.json) | 22.72946 | 22.99483 | 46.953999 | [3900](runs/S1_r8_12_fb2/patchall/joint1.proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [joint2](runs/S1_r8_12_fb2/patchall/joint2.cpu.json) | 21.86796 | 22.99926 | 47.019167 | [3896](runs/S1_r8_12_fb2/patchall/joint2.proof/proof.json) | no | — |
| [S1_r8_12_fb2](runs/S1_r8_12_fb2/report.json) | 12 | [joint3](runs/S1_r8_12_fb2/patchall/joint3.cpu.json) | 21.31071 | 23.02015 | 47.012572 | [3893](runs/S1_r8_12_fb2/patchall/joint3.proof/proof.json) | no | — |
| [S2_r8_14_planted](runs/S2_r8_14_planted/report.json) | 0 | [initial](runs/S2_r8_14_planted/patch0/initial.cpu.json) | 99.04861 | 30.25729 | 46.920647 | [3485](runs/S2_r8_14_planted/patch0/proof/proof.json) | no | — |
| [S2_r8_14_planted](runs/S2_r8_14_planted/report.json) | 2 | [initial](runs/S2_r8_14_planted/patch2/initial.cpu.json) | 76.73523 | 30.25729 | 46.920647 | [3559](runs/S2_r8_14_planted/patch2/proof/proof.json) | no | — |
| [S2_r8_14_planted](runs/S2_r8_14_planted/report.json) | 4 | [initial](runs/S2_r8_14_planted/patch4/initial.cpu.json) | 67.46472 | 30.25729 | 46.920647 | [3607](runs/S2_r8_14_planted/patch4/proof/proof.json) | no | — |
| [S2_r8_14_planted](runs/S2_r8_14_planted/report.json) | 14 | [initial](runs/S2_r8_14_planted/patchall/initial.cpu.json) | 35.17690 | 30.25729 | 46.920647 | [3851](runs/S2_r8_14_planted/patchall/proof/proof.json) | no | — |
| [S3_r6_14_planted](runs/S3_r6_14_planted/report.json) | 0 | [initial](runs/S3_r6_14_planted/patch0/initial.cpu.json) | 70.93559 | 23.48354 | 46.921160 | [3745](runs/S3_r6_14_planted/patch0/proof/proof.json) | no | — |
| [S3_r6_14_planted](runs/S3_r6_14_planted/report.json) | 2 | [initial](runs/S3_r6_14_planted/patch2/initial.cpu.json) | 57.57632 | 23.48354 | 46.921160 | [3808](runs/S3_r6_14_planted/patch2/proof/proof.json) | no | — |
| [S3_r6_14_planted](runs/S3_r6_14_planted/report.json) | 4 | [initial](runs/S3_r6_14_planted/patch4/initial.cpu.json) | 54.08406 | 23.48354 | 46.921160 | [3847](runs/S3_r6_14_planted/patch4/proof/proof.json) | no | — |
| [S3_r6_14_planted](runs/S3_r6_14_planted/report.json) | 14 | [initial](runs/S3_r6_14_planted/patchall/initial.cpu.json) | 31.40849 | 23.48354 | 46.921160 | [4058](runs/S3_r6_14_planted/patchall/proof/proof.json) | no | — |
| [S4_graded_14_planted](runs/S4_graded_14_planted/report.json) | 0 | [initial](runs/S4_graded_14_planted/patch0/initial.cpu.json) | 171.28758 | 26.75363 | 46.919652 | [3531](runs/S4_graded_14_planted/patch0/proof/proof.json) | no | — |
| [S4_graded_14_planted](runs/S4_graded_14_planted/report.json) | 0 | [nested](runs/S4_graded_14_planted/patch0/nested.cpu.json) | 83.50845 | 26.75363 | 46.919652 | [3531](runs/S4_graded_14_planted/patch0/nested.proof/proof.json) | no | — |
| [S4_graded_14_planted](runs/S4_graded_14_planted/report.json) | 2 | [initial](runs/S4_graded_14_planted/patch2/initial.cpu.json) | 162.73902 | 26.75363 | 46.919652 | [3594](runs/S4_graded_14_planted/patch2/proof/proof.json) | no | — |
| [S4_graded_14_planted](runs/S4_graded_14_planted/report.json) | 2 | [nested](runs/S4_graded_14_planted/patch2/nested.cpu.json) | 71.76281 | 26.75363 | 46.919652 | [3593](runs/S4_graded_14_planted/patch2/nested.proof/proof.json) | no | — |
| [S4_graded_14_planted](runs/S4_graded_14_planted/report.json) | 4 | [initial](runs/S4_graded_14_planted/patch4/initial.cpu.json) | 124.20405 | 26.75363 | 46.919652 | [3636](runs/S4_graded_14_planted/patch4/proof/proof.json) | no | — |
| [S4_graded_14_planted](runs/S4_graded_14_planted/report.json) | 4 | [nested](runs/S4_graded_14_planted/patch4/nested.cpu.json) | 67.88755 | 26.75363 | 46.919652 | [3637](runs/S4_graded_14_planted/patch4/nested.proof/proof.json) | no | — |
| [S4_graded_14_planted](runs/S4_graded_14_planted/report.json) | 14 | [initial](runs/S4_graded_14_planted/patchall/initial.cpu.json) | 34.29442 | 26.75363 | 46.919652 | [3893](runs/S4_graded_14_planted/patchall/proof/proof.json) | no | — |
| [S4_graded_14_planted](runs/S4_graded_14_planted/report.json) | 14 | [nested](runs/S4_graded_14_planted/patchall/nested.cpu.json) | 33.21863 | 26.75363 | 46.919652 | [3895](runs/S4_graded_14_planted/patchall/nested.proof/proof.json) | no | — |
| [R0_open](runs/R0_open/report.json) | 0 | [initial](runs/R0_open/patchall/initial.cpu.json) | 14.84808 | 19.19250 | 46.920971 | [4164](runs/R0_open/patchall/proof/proof.json) | yes | 280.617200 |
| [R3_suffix3](runs/R3_suffix3/report.json) | 0 | [fit0](runs/R3_suffix3/patch0/fit0.cpu.json) | 27.18524 | 19.86801 | 46.935121 | [4044](runs/R3_suffix3/patch0/proof/proof.json) | no | — |
| [R3_suffix3](runs/R3_suffix3/report.json) | 0 | [fit1](runs/R3_suffix3/patch0/fit1.cpu.json) | 27.18524 | 19.86801 | 46.935121 | [4044](runs/R3_suffix3/patch0/proof/proof.json) | no | — |
| [R3_suffix3](runs/R3_suffix3/report.json) | 0 | [initial](runs/R3_suffix3/patch0/initial.cpu.json) | 31.48163 | 19.87752 | 46.921682 | [4044](runs/R3_suffix3/patch0/proof/proof.json) | no | — |
| [R3_suffix3](runs/R3_suffix3/report.json) | 0 | [offsets](runs/R3_suffix3/patch0/offsets.cpu.json) | 30.05030 | 19.87752 | 46.978077 | [4044](runs/R3_suffix3/patch0/proof/proof.json) | no | — |
| [R3_suffix3](runs/R3_suffix3/report.json) | 3 | [fit0](runs/R3_suffix3/patchall/fit0.cpu.json) | 19.58219 | 19.80551 | 46.932334 | [4036](runs/R3_suffix3/patchall/retry/proof.json) | yes | 275.819217 |
| [R3_suffix3](runs/R3_suffix3/report.json) | 3 | [initial](runs/R3_suffix3/patchall/initial.cpu.json) | 19.74987 | 19.87752 | 46.921682 | [4036](runs/R3_suffix3/patchall/retry/proof.json) | yes | 275.756614 |
| [R3_suffix3](runs/R3_suffix3/report.json) | 3 | [initial_scale0](runs/R3_suffix3/patchall/initial_scale/scale0.cpu.json) | 19.74987 | 19.87752 | 46.921634 | [4036](runs/R3_suffix3/patchall/retry/proof.json) | yes | 275.756332 |
| [R3_suffix3](runs/R3_suffix3/report.json) | 3 | [initial_scale1](runs/R3_suffix3/patchall/initial_scale/scale1.cpu.json) | 20.12991 | 20.08514 | 46.915476 | [4036](runs/R3_suffix3/patchall/retry/proof.json) | no | — |
| [R3_suffix3](runs/R3_suffix3/report.json) | 3 | [initial_scale2](runs/R3_suffix3/patchall/initial_scale/scale2.cpu.json) | 19.97909 | 19.98404 | 46.915887 | [4036](runs/R3_suffix3/patchall/retry/proof.json) | yes | 275.722556 |
| [R3_suffix3](runs/R3_suffix3/report.json) | 3 | [initial_scale3](runs/R3_suffix3/patchall/initial_scale/scale3.cpu.json) | 19.96638 | 19.96729 | 46.915951 | [4036](runs/R3_suffix3/patchall/retry/proof.json) | yes | 275.722930 |
| [R8_suffix8](runs/R8_suffix8/report.json) | 0 | [fit0](runs/R8_suffix8/patch0/fit0.cpu.json) | 38.97145 | 21.76064 | 46.941026 | [3856](runs/R8_suffix8/patch0/proof/proof.json) | no | — |
| [R8_suffix8](runs/R8_suffix8/report.json) | 0 | [fit1](runs/R8_suffix8/patch0/fit1.cpu.json) | 37.40675 | 22.24442 | 46.925337 | [3856](runs/R8_suffix8/patch0/proof/proof.json) | no | — |
| [R8_suffix8](runs/R8_suffix8/report.json) | 0 | [initial](runs/R8_suffix8/patch0/initial.cpu.json) | 51.52536 | 21.47746 | 46.920907 | [3856](runs/R8_suffix8/patch0/proof/proof.json) | no | — |
| [R8_suffix8](runs/R8_suffix8/report.json) | 0 | [offsets](runs/R8_suffix8/patch0/offsets.cpu.json) | 50.23782 | 21.47746 | 46.938075 | [3856](runs/R8_suffix8/patch0/proof/proof.json) | no | — |
| [R8_suffix8](runs/R8_suffix8/report.json) | 8 | [fit0](runs/R8_suffix8/patchall/fit0.cpu.json) | 20.59019 | 21.41272 | 46.935894 | [3987](runs/R8_suffix8/patchall/proof/proof.json) | no | — |
| [R8_suffix8](runs/R8_suffix8/report.json) | 8 | [fit1](runs/R8_suffix8/patchall/fit1.cpu.json) | 20.17936 | 21.42785 | 46.925003 | [3987](runs/R8_suffix8/patchall/proof/proof.json) | no | — |
| [R8_suffix8](runs/R8_suffix8/report.json) | 8 | [initial](runs/R8_suffix8/patchall/initial.cpu.json) | 23.01083 | 21.47746 | 46.920907 | [3987](runs/R8_suffix8/patchall/proof/proof.json) | no | — |
| [R8_suffix8](runs/R8_suffix8/report.json) | 8 | [offsets](runs/R8_suffix8/patchall/offsets.cpu.json) | 21.65347 | 21.47746 | 46.955548 | [3987](runs/R8_suffix8/patchall/proof/proof.json) | no | — |

- [S1_r8_12_fb2](runs/S1_r8_12_fb2/recovery.json) used 37,816 steps in 370.6 s. The first 32 rows carried 92.97% of the squared eigenvalues. The frozen two-body grid measured 23.02706 mHa. The lock solver counted 35,743 non-nearest decisions and 1,034 clips.
- [S2_r8_14_planted](runs/S2_r8_14_planted/recovery.json) used 37,816 steps in 386.7 s. The first 32 rows carried 92.95% of the squared eigenvalues. The frozen two-body grid measured 30.25729 mHa. The lock solver counted 43,313 non-nearest decisions and 2,287 clips.
- [S3_r6_14_planted](runs/S3_r6_14_planted/recovery.json) used 37,816 steps in 377.0 s. The first 32 rows carried 92.99% of the squared eigenvalues. The frozen two-body grid measured 23.48354 mHa. The lock solver counted 31,582 non-nearest decisions and 897 clips.
- [S4_graded_14_planted](runs/S4_graded_14_planted/recovery.json) used 37,816 steps in 381.6 s. The first 32 rows carried 93.00% of the squared eigenvalues. The frozen two-body grid measured 26.75363 mHa. The lock solver counted 43,203 non-nearest decisions and 1,458 clips.
- [R0_open](runs/R0_open/recovery.json) used 37,816 steps in 75.5 s. The first 32 rows carried 92.94% of the squared eigenvalues. The frozen two-body grid measured 19.19250 mHa. The lock solver counted 0 non-nearest decisions and 82 clips.
- [R3_suffix3](runs/R3_suffix3/recovery.json) used 37,816 steps in 79.7 s. The first 32 rows carried 92.96% of the squared eigenvalues. The frozen two-body grid measured 19.87752 mHa. The lock solver counted 8,747 non-nearest decisions and 310 clips.
- [R8_suffix8](runs/R8_suffix8/recovery.json) used 37,816 steps in 86.6 s. The first 32 rows carried 92.96% of the squared eigenvalues. The frozen two-body grid measured 21.47746 mHa. The lock solver counted 23,805 non-nearest decisions and 720 clips.

The differentiable Fejér term was active before the first lock. Both analytic gradient comparisons and finite differences are logged per run. A 400-code screen used simulated rounding costs. Its chosen nested code has full two-lane projection through r = 9. The one-pass S1 rounding control without SHL measured 279.846933 mHa two-body. [Direct control](runs/direct_S1_r8_12_fb2/recovery.json)

## Matched late-wave controls

The R0, R3 and R8 continuations use exactly the same S1 locks through wave 240. Their labels count retained followers. R0 releases the entire low-bit code and keeps the sign gauge. R3 and R8 keep the final three and eight rank-8 followers. All 11,182 early locks were checked for feasibility before restarting. Each continuation reports the total accepted steps including 30,576 from S1, and wall time only for the new work.

With the same 12-link guided prefix, the frozen two-body errors were 19.192497, 19.877517, 21.477464 and 23.027063 mHa for 0, 3, 8 and 12 retained links. This comparison brackets the loss of feasibility between three and eight tested links for this ordering. It does not identify a general maximum or measure an isolated benefit from the gradient term.

All three released followers in R3 gave 19.749870 / 19.877517 mHa before any joint change to W. With no releases, one-body error was 31.481630 mHa on the same grid. The four primary layouts all missed the two-body threshold. No new certified score is claimed.

## What changed on real words

S1’s last 20 waves forced 31,232 of the 35,743 non-nearest decisions. The two-body error stayed at 23.027063 mHa across all four bank releases. The fixed-word weight fit reached 22.918161 mHa. Alternating one-body and weight updates reached 21.310711 / 23.020149 mHa. Copy scaling on the most balanced joint table still missed both thresholds. [Scaling trajectory](runs/S1_r8_12_fb2/patchall/joint1_scale/scaling.json)

S1 used three 3+8 leaders. The longer search measured 283, 271 and 271 CCX on its all-released initial words. The 282 synthetic B0 count did not transfer to that table. The other S1 releases use the same shorter search as each other. S2–S4 use a compressed B0. Releasing the first follower there can also add a bank patch to B0.

The longer #94 schedules were tested on each of R3's twelve leaders, with a second seed on B3, B7 and B9. Retaining the cheaper trace per loader lowered the count from 4,085 to 4,036. The final B0 through B14 costs were 284, 272, 272, 272, 272, 271, 271, 272, 271, 271, 273, 272, 254, 255, 254. [Leader trials](runs/R3_suffix3/patchall/retry/proof.json)

The score in each copy-scaling receipt is based on the first schedule. The projections above use the lowest verified CCX count found for the same word hash. One scaling step missed both 20 mHa limits and was excluded. All tested R3 schedules were more costly than the historical 3,817 CCX/pass.

## Verification and limits

Peak sampled device use was 938 MiB. Peak Torch reservation was 762.0 MiB. Device readings are stage samples. The initial 1,040 MiB Windows working-set setting allowed a recorded 4,096-byte excess. Subsequent processes used a 1,038 MiB cap. [Final GPU reading](gpu_final.csv) was 0 MiB. [Source provenance](inputs95.json), [reproduction](REPRODUCE.md), [complete ledger](RESULTS.json) and [checksums](SHA256SUMS.txt) accompany this report.
