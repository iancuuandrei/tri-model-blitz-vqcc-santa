<!-- SPDX-License-Identifier: Apache-2.0 -->
# Wave 3 · FeMoCo numerical handoff

**22 tables passed independent raw FCIDUMP replay. The deepest passing table had 3 transitions of rank 20 or below.**

Seven deep transitions were not achieved. No circuit was compiled, so the physical CCX count and a score below 244M are unverified. No WSL, salt verification or uploads were used.

## Candidate selection

- [Three deep edges](exports/15_95_29_F03_target_retag_three181_1.npz) has B10 and B12 at rank 20 and B14 at rank 18. The two errors are 19.203807 and 19.797839 mHa. This is the lowest sum of the three ranks among passing triples.
- [Seven reduced transitions](exports/15_95_29_F07_fit_trio7_0.npz) has B10, B12 and B14 at rank 20, plus four rank-29 reductions. No savings are assigned to those four without a loader build.
- [Seven reductions with a terminal pair](exports/15_95_29_F07_L12_dual7_close_0.npz) has B12 at rank 20 and B14 at rank 16. The other five reduced transitions have rank 29. All 281 observable terminal checks pass at B14.
- [Mixed pair without extra checks](exports/15_95_29_F02_L12_fit_one20_2_1.npz) also satisfies the raw B14 masks, with 19.549412 and 19.919088 mHa.
- [Four reduced transitions](exports/15_95_29_F04_target_retag_threeplus4_1.npz) has ranks 24, 20, 20 and 20. The closest four-rank-20 fit in the sector search missed the two-body cap by 0.162796 mHa.

The [rank map](ranks.html) shows selected examples. All 22 tables have individual proofs below. The independent audit checked 990,660 legal address, batch and split combinations and 6,139,090 parity relations.

## Seven-bit tables

Every row below meets the 19.96 mHa caps and the 46.94 normalization cap. All 75 top bits duplicate bit 5 at every legal address. F counts all noninitial transitions of M16 rank below 30. In particular, rank 26 and 28 transitions do not establish the rank-20 loader savings. L12 lists the rank-16 transitions whose raw low coefficients at masks 9, 11 and 13 vanish throughout the observed domain.

| Export | e₁ (mHa) | e₂ (mHa) | λ_eff | Reduced M16 transitions | L12 |
|---|---:|---:|---:|---|---|
| [15_95_29_F01_L12_bq1_2](exports/15_95_29_F01_L12_bq1_2.npz) | 19.885968010 | 19.670877855 | 46.937676438 | B14=16 | B14 |
| [15_95_29_F01_L12_q1_2](exports/15_95_29_F01_L12_q1_2.npz) | 19.886285457 | 19.684369888 | 46.938215776 | B14=16 | B14 |
| [15_95_29_F02_L12_fit_one20_2_1](exports/15_95_29_F02_L12_fit_one20_2_1.npz) | 19.549412382 | 19.919088079 | 46.936009491 | B12=20, B14=16 | B14 |
| [15_95_29_F02_L12_fit_one24_3_1](exports/15_95_29_F02_L12_fit_one24_3_1.npz) | 19.538188424 | 19.785350264 | 46.935605367 | B12=24, B14=16 | B14 |
| [15_95_29_F03_fit_trio20_0_1](exports/15_95_29_F03_fit_trio20_0_1.npz) | 19.530375616 | 19.819562925 | 46.935542319 | B10=20, B12=20, B14=20 | none |
| [15_95_29_F03_target_retag_three181_1](exports/15_95_29_F03_target_retag_three181_1.npz) | 19.203807062 | 19.797839185 | 46.937134810 | B10=20, B12=20, B14=18 | none |
| [15_95_29_F04_target_retag_threeplus4_1](exports/15_95_29_F04_target_retag_threeplus4_1.npz) | 19.612620244 | 19.948690273 | 46.938189835 | B8=24, B10=20, B12=20, B14=20 | none |
| [15_95_29_F06_L12_fit_hy6_1_1](exports/15_95_29_F06_L12_fit_hy6_1_1.npz) | 19.602461638 | 19.871298783 | 46.936075427 | B4=28, B6=28, B8=28, B10=28, B12=28, B14=16 | B14 |
| [15_95_29_F06_b6_3](exports/15_95_29_F06_b6_3.npz) | 19.907902844 | 19.924322609 | 46.935999705 | B4=26, B6=26, B8=26, B10=24, B12=24, B14=24 | none |
| [15_95_29_F07_L12_dual7_close_0](exports/15_95_29_F07_L12_dual7_close_0.npz) | 19.903305086 | 19.952921595 | 46.938153924 | B2=29, B4=29, B6=29, B8=29, B10=29, B12=20, B14=16 | B14 |
| [15_95_29_F07_L12_fit_hy7_1_1](exports/15_95_29_F07_L12_fit_hy7_1_1.npz) | 19.487774912 | 19.913229810 | 46.936632044 | B4=28, B5=28, B7=28, B8=28, B10=28, B12=28, B14=16 | B14 |
| [15_95_29_F07_L12_target_high_tail7_2_1](exports/15_95_29_F07_L12_target_high_tail7_2_1.npz) | 19.521578657 | 19.930226987 | 46.938632830 | B4=28, B5=28, B7=28, B8=28, B10=28, B12=26, B14=16 | B14 |
| [15_95_29_F07_L12_tightL12_2](exports/15_95_29_F07_L12_tightL12_2.npz) | 19.909595002 | 19.902456613 | 46.937924819 | B4=28, B5=28, B7=28, B8=28, B10=28, B12=26, B14=16 | B14 |
| [15_95_29_F07_b7c_3](exports/15_95_29_F07_b7c_3.npz) | 19.896526119 | 19.707723692 | 46.933320210 | B4=26, B5=26, B7=26, B8=26, B10=26, B12=26, B14=26 | none |
| [15_95_29_F07_f7b_1](exports/15_95_29_F07_f7b_1.npz) | 19.355957963 | 19.839833201 | 46.936167172 | B4=26, B5=26, B7=26, B8=26, B10=26, B12=26, B14=24 | none |
| [15_95_29_F07_fit_nested7_1_1](exports/15_95_29_F07_fit_nested7_1_1.npz) | 19.346445300 | 19.874874831 | 46.936423161 | B4=28, B5=28, B7=26, B8=26, B10=24, B12=24, B14=22 | none |
| [15_95_29_F07_fit_trio7_0](exports/15_95_29_F07_fit_trio7_0.npz) | 19.764746912 | 19.919485257 | 46.935656514 | B2=29, B4=29, B6=29, B8=29, B10=20, B12=20, B14=20 | none |
| [15_95_29_F07_tight7_0](exports/15_95_29_F07_tight7_0.npz) | 19.797296098 | 19.951142974 | 46.937450619 | B4=28, B5=28, B7=26, B8=26, B10=24, B12=24, B14=20 | none |
| [15_95_29_F08_f8_1](exports/15_95_29_F08_f8_1.npz) | 19.433951793 | 19.956312217 | 46.935623727 | B4=26, B5=26, B7=26, B8=26, B10=26, B11=26, B13=26, B14=26 | none |
| [15_95_29_F09_f9_1](exports/15_95_29_F09_f9_1.npz) | 19.318019288 | 19.831749981 | 46.935599585 | B4=28, B5=28, B6=28, B8=26, B9=26, B10=26, B12=26, B13=26, B14=26 | none |
| [15_95_29_F10_f10_1](exports/15_95_29_F10_f10_1.npz) | 19.500940090 | 19.762397847 | 46.936170688 | B3=28, B4=28, B5=28, B7=28, B8=28, B9=28, B11=26, B12=26, B13=26, B14=26 | none |
| [15_95_29_F11_b11_2](exports/15_95_29_F11_b11_2.npz) | 19.887045127 | 19.557508705 | 46.939214915 | B3=28, B4=28, B5=28, B6=28, B7=28, B8=28, B10=28, B11=28, B12=28, B13=28, B14=28 | none |

The first four one-body banks, the mixed bank and the remaining high labels were eligible for new assignments. Within each 95-row sector, matching preserves the row-to-weight association. Min-plus trellises eliminate a free common label on chains. Terminal pairs additionally solve four-row parity groups. Grouped discrete steps evaluate changes in both residuals. The signed coefficient and offset fit uses gap retraction, followed by a fresh eigenvector assignment for selection.

## Cost and verification boundary

For 1,501 addresses, 15/95/29 and a 128-wire loader, the official arithmetic gives Q = 405 and T_nl = 5,751. At p CCX per pass the cost would be λ_eff × 405 × (5,751 + 2p). The exact per-table thresholds appear in [results.json](results.json). Rank, the omitted masks and the arithmetic alone give no physical count.

For the three-rank-20 example, a hypothetical 3,450 CCX per pass gives 240,481,526.08. Strictly below 240M requires at most 3,437 CCX per pass and below 244M requires at most 3,542. Neither budget has been demonstrated.

Each [raw replay](raw_replay.json) reparsed the packaged FCIDUMP and called the unmodified evaluate_dfthc_angle_words function. The [loader handoff](loader_handoff.json) reconstructs all legal differences at M8 and M16. Mask 13 has no full observation in the 13-row tail. The raw-mask tests cover 94 banks for masks 9 and 11 and 93 for mask 13. A separate [row check](handoff_check.json) reconstructs both splits and verifies the parities and ranks.

## Search evidence

The margin input had e₂ = 19.256475664 mHa. This leaves 27.59 mHa² to the 19.96 mHa limit and 29.19 mHa² to 20 mHa. The earlier 11/127/37 grid in #98 reported 17.420036102 mHa after its joint refit. Its squared slack to 20 mHa was 96.54 mHa². The continuous errors alone did not predict these rounded margins.

Selected unsuccessful diagnostics use the packed target during training. These numbers do not have export replay status.

| Checkpoint | e₁ (mHa) | e₂ (mHa) | λ_eff |
|---|---:|---:|---:|
| n1_start | 77.760017 | 28.831878 | 47.0279274 |
| q3_projection | 72.144491 | 23.145445 | 47.0203250 |
| q7_projection | 131.885534 | 30.643300 | 47.2030166 |
| q9_projection | 192.445903 | 41.441575 | 47.3635725 |
| dN1_start | 828.456170 | 364.066589 | 47.7303300 |
| wc7_start | 202.610487 | 86.586161 | 47.2332428 |
| z7_projection | 135.757836 | 31.879167 | 47.2805447 |
| fz2_3 | 19.770807 | 20.763455 | 46.9350678 |
| bridge10_fit | 439.227948 | 117.809145 | 49.2027498 |
| bridge11_fit | 592.521811 | 160.476065 | 50.5755449 |
| target_high_q2_3 | 19.821619 | 20.495852 | 46.9370042 |
| target_high_q7_0 | 39.723462 | 27.125945 | 46.9582619 |
| fit_hy2_1_3 | 19.717711 | 20.262726 | 46.9338125 |
| q10_safe_projection | 230.450190 | 45.989234 | 47.7910871 |
| target_retag_fourdeep1_3 | 19.733040 | 20.122796 | 46.9356360 |

## Continuous work

The lowest continued 15/95/29 result was 12.397627338 mHa at λ_eff 47.142398277. It missed the normalization budget.

24/63/24 started at 13.471874613 mHa. The lowest continued error was 13.285176316 mHa at λ_eff 46.975327301.
The best checkpoint within λ_eff 46.97 gave 13.295590551 mHa at 46.951718362.
The 12.7 mHa trigger for another seven-bit lock was not reached. The two other warm starts from #109 gave 18.421386 mHa for 26/63/20 and 16.783462 mHa for 16/95/26 on the packed target. Interpolating the final two 24/63/24 checkpoints yielded no qualified improvement.

[Continuous replay](continuous_replay.json) checks the selected 24/63/24 runs against a separate FCIDUMP parse with the vector evaluator. These are continuous coefficients, with no seven-bit loader attached. The saved [normalization-qualified checkpoint](checkpoints/24_63_24.npz) is available for further work.

## Resource record

The measured process peak was 740,302,848 bytes of working set. Peak GPU allocation was 1549.0 MiB. The board read 246 MiB after the last GPU process. [Reproduction steps](REPRODUCE.md) and [input and result hashes](results.json) accompany the tables.
