# Official inverse-square-root results

Both clean builds passed three independent salts at n_p = 10. Neither met the 62,994 or 58,597.44 score target. These targets are the numbers from the task brief. No leaderboard submission was made.

| Build | Mean official score | Mean Toffolis | Arbitrary rotations | T | Worst error / tolerance | Worst x |
|---|---:|---:|---:|---:|---:|---:|
| Q35, m6 | 418491.6879812766 | 11727.500072061766 | 33 | 1 | 0.9978224529007617 | 223 |
| Q34, m5 | 688379.5104868241 | 20009.50003893968 | 33 | 1 | 0.9993242255452977 | 207 |

| Independent salt | Score Q35 | Score Q34 | Shots per build |
|---|---:|---:|---:|
| astra-delta-one | 418491.6815160045 | 688379.507472038 | 200540928 |
| astra-delta-two | 418491.68099276966 | 688379.5052990253 | 200540928 |
| astra-delta-three | 418491.70143505564 | 688379.518689409 | 200540928 |

Every completed run covered all 3,133,452 legal inputs with 64 shots per input. The six runs total 1,203,245,568 shots. WSL restarted during the Q34 second salt. That attempt contributed zero shots to the reported totals. The entire salt was rerun on the same bytes and passed. Official settings used the CLI batch size of 5,376, two or three worker processes and no seed override. Output SHA-256, verifier and runtime digests were checked before and after the runs. All files are relative to this results directory.

| Item | SHA-256 |
|---|---|
| output/m6/invsqrt.kmb | 066c5777563fe910c9a033b63a906881723ac670f76b46ecd84c225021356830 |
| output/m5/invsqrt.kmb | 9ea7a6819a9b027b30dfa116710d7a974573d6dafeb731bf41ed7624d9eeee85 |
| delta-source.zip | 0a5086492a98f36bc7a44da3f55bdacbcd1db6b7cf718d6921b33a100d52e2a7 |
| Official Python verifier | ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a |
| Official Kickmix runtime | c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e |

## Why the targets were missed

| Stage, both directions, expected Toffolis | Q35 | Q34 |
|---|---:|---:|
| Normalization, root, centering | 248 | 238 |
| DIV1 including low remainder cleanup | 314.5 | 305 |
| DIV2 including low remainder cleanup | 278 | 274.5 |
| Higher-order correction | 7517 | 16648 |
| Folded leading decisions | 1542 | 840 |
| MAIN after folding | 490 | 428 |
| Endpoint | 1338 | 1276 |
| Total | 11727.5 | 20009.5 |

The measured correction dominates both circuits. The initial arithmetic projection assigned only 267 and 403 Toffolis to that stage. Even removing the whole correction from this compiler's ledger would leave 4,210.5 and 3,361.5 Toffolis respectively, before charging any rotations. This comparison diagnoses the implementation. It does not show that the target is impossible in another design.

The full-domain checks and exact integer margins are in REPORT.json. All six raw receipts and commands are in the official subfolders. The qhdl comparisons passed with no skipped or uncovered activation targets. The separate branch check evaluated 48 and 42 conditional intervals and accounted for 687 and 549 HMR bits. A fresh extraction of delta-source.zip contains no KMB or KMX files and rebuilt byte-identical KMB and KMX with a different Python hash seed.

## Experimental reductions

The separate qhdl measure-out results saved 319 and 40 gates. Their all-input checks and measurement identities passed. They were rebuilt from text and have different hashes. No official three-salt score is claimed for them. Recolouring the primary builds left Q at 35 and 34. The qhdl window scans examined 22,836 and 38,791 windows, with 92 and 154 skipped for exceeding the eight-input scan limit. The 564 and 745 local suggestions have no global placement or phase guarantee.

The arithmetic and projection counterexamples are documented in METHOD.md and analysis/projection.json. The floating-point LP optimizer used HiGHS with integer validation on every input. Only the tested deletion order was screened at 32 and 31 rotations.
