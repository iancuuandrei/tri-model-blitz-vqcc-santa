# FeMoCo76o113e · CPU experiment 141

**Windows official PASS at 259,116,710.84827653**, 3,109.24759763 points below the #134 reference of 259,119,820.09587416. The 250M and 244M targets remain unmet. No WSL certification or upload was performed.

Selected [tight134_2](tables/tight134_2.npz) · [best.zip](best.zip) · [official replay](official.json) · [full results](results.json) · [SHA-256](SHA256SUMS.txt)

The improvement comes from refitting W and H2_I on the unchanged #134 tree and words. A gap-constrained optimization alternated with copy rotations and a line search. The winning step kept 55.8105% of the proposed update to stay within the chemistry limits. Both fresh ladders passed one B14 lock. No second follower passed. None of the direct #134 upgrades passed. The 15 loaders cost **3,597 CCX per pass**. The official walk uses 13,633 Toffolis, 405 total qubits and effective λ 46.929828194346. The best score still exceeds 250M by 9,116,710.85.

Raw e₁ = 19.9997942003 mHa, e₂ = 19.9996489242 mHa, gap = 3.914900500000 Ha, Λ = 283.242858953349. The gap clears the strict floor by 0.0000025000 Ha. Peak worker RSS was 238,010,368 bytes under the Windows working-set cap. This measures resident memory only.

## Verification

All 15 schedules were regenerated from #134 Apache-2.0 source and #98 native libraries. Every rebuilt KMB matched its pinned hash. The original schedules won all 15 races against the tested #140 settings. The #140 family costs 3,674.5 CCX in expectation. Each loader ran 64 shots per address in both directions. The rebuilt and #140 loaders rejected 165 and 166 symbolic mutations. The winning family also passed a single unmodified official 64-shot Windows run with 94,272 shots. All checks had at most 128 loader qubits, zero Z_POW and zero word, phase, scratch and selection errors.

Both full families passed separate four-salt × 16-shot recovery. Their measured mean costs were 3597.000000 and 3674.497152. Additional one-shot native negative tests rejected 30 terminal faults on the winner and 30 on the alternate. See [race](race.json), [family](family.json), [alternate](alternate.json) and [faults](faults.json).

| Batch | Rebuilt CCX | #140 expected CCX |
|---|---:|---:|
| B0 | 279 | 283.5 |
| B1 | 270 | 278.0 |
| B2 | 270 | 275.0 |
| B3 | 270 | 276.0 |
| B4 | 225 | 230.0 |
| B5 | 225 | 230.0 |
| B6 | 270 | 276.0 |
| B7 | 225 | 230.0 |
| B8 | 225 | 230.0 |
| B9 | 270 | 277.0 |
| B10 | 176 | 179.0 |
| B11 | 270 | 276.0 |
| B12 | 176 | 179.0 |
| B13 | 270 | 276.0 |
| B14 | 176 | 179.0 |

## Chemistry

The #98 endgame NPZ was absent at its original path. The file from #119 matched the #98 joint0_1 receipt hash exactly. All five controls passed independent raw FCIDUMP replay. The tables below use mHa. A dash means no circuit family was measured for those words here.

Across 139 search replays, 16 passed, covering 15 distinct NPZ hashes. The last tangent step retained the selected input unchanged. Of 125 follower attempts including recovery, 2 passed. Each new lock was added only after a raw pass. Rejections left the parent unchanged. See [first wave](waves.json), [upgrades](upgrades.json), [direct control](direct.json), [ladder](ladder.json), [coefficient search](fixed.json) and [continuation](tight.json).

| Passing table | e₁ | e₂ | λ effective | CCX/pass | Projected score |
|---|---:|---:|---:|---:|---:|
| Input 98 | 15.8925387 | 17.4200361 | 46.9501407864 | — | — |
| Input 134 | 19.9465498 | 19.9997697 | 46.9303913246 | 3597 | 259,119,820.10 |
| Input 123 | 19.0794761 | 19.2709263 | 46.9417856551 | — | — |
| Input three | 19.7521728 | 19.7898754 | 46.9358938776 | — | — |
| Input pair | 19.6815032 | 19.9052614 | 46.9387107968 | — | — |
| [rot134](tables/rot134.npz) | 19.9465498 | 19.9997697 | 46.9303913246 | 3597 | 259,119,820.10 |
| [tan134](tables/tan134.npz) | 19.9820514 | 19.9997697 | 46.9301841638 | 3597 | 259,118,676.29 |
| [fit134_0](tables/fit134_0.npz) | 19.9531848 | 19.9948921 | 46.9302691665 | 3597 | 259,119,145.62 |
| [fit134_1](tables/fit134_1.npz) | 19.9582830 | 19.9954409 | 46.9302269344 | 3597 | 259,118,912.44 |
| [fit134_2](tables/fit134_2.npz) | 19.9713076 | 19.9962009 | 46.9301630273 | 3597 | 259,118,559.58 |
| [fit134_3](tables/fit134_3.npz) | 19.9710842 | 19.9940640 | 46.9301775743 | 3597 | 259,118,639.90 |
| [fit134_4](tables/fit134_4.npz) | 19.9922265 | 19.9946795 | 46.9300859355 | 3597 | 259,118,133.93 |
| [tight134_0](tables/tight134_0.npz) | 19.9997965 | 19.9968467 | 46.9299652313 | 3597 | 259,117,467.48 |
| [tight134_1](tables/tight134_1.npz) | 19.9893156 | 19.9997982 | 46.9298986183 | 3597 | 259,117,099.68 |
| [tight134_2](tables/tight134_2.npz) | 19.9997942 | 19.9996489 | 46.9298281943 | 3597 | 259,116,710.85 |
| [tight134_tan](tables/tight134_tan.npz) | 19.9997942 | 19.9996489 | 46.9298281943 | 3597 | 259,116,710.85 |
| [98_start](tables/98_start.npz) | 15.8925387 | 17.4200361 | 46.9501407864 | — | — |
| [sparse98](tables/sparse98.npz) | 15.8925387 | 17.4200361 | 46.9501407864 | — | — |
| [s98_B14_m16_L14_restore](tables/s98_B14_m16_L14_restore.npz) | 19.9233085 | 18.0688036 | 47.0221999032 | 4,294.0 | 286,174,052.17 |
| [sparse123](tables/sparse123.npz) | 19.0794761 | 19.2709263 | 46.9417856551 | — | — |
| [s123_B14_m20_L14_restore](tables/s123_B14_m20_L14_restore.npz) | 19.9033657 | 19.5748415 | 47.0102197173 | 4,617.0 | 285,301,497.70 |

## Search scope

The two new B14 ladders were priced with #140’s 3|8 engine on dense loaders at steering speed 3 with three plane seeds and no dt18 beam. B14 used the unified compiler. These are feasible circuit prices with a limited search. They do not measure an isolated carrier benefit against a matched zero-carrier family. The 11/127/37 B14 costs 194 CCX and the 15/95/29 B14 costs 228 CCX. Fourteen dense loaders on each table account for the remainder.

- [s123_B14_m20_L14_restore](price_s123_B14_m20_L14_restore/result.json) passed full bidirectional recovery with 64 shots per address, 128 loader qubits, zero errors and 120 symbolic rejections. Its measured mean was 4617.007125 CCX. The table uses the expected circuit cost for projections.
- [s98_B14_m16_L14_restore](price_s98_B14_m16_L14_restore/result.json) passed full bidirectional recovery with 64 shots per address, 128 loader qubits, zero errors and 120 symbolic rejections. Its measured mean was 4293.998727 CCX. The table uses the expected circuit cost for projections.
- #98 passed 1 of 64 evaluations on batches 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14.
  The closest rejection by maximum error was s98_B14_m16_L13_restore at 20.074931 / 18.282341 mHa.
- #134 passed 0 of 32 evaluations on batches 4, 5, 6, 7, 8, 9, 11, 13.
  The closest rejection by maximum error was 134_B8_m20_L14 at 47.352766 / 21.679614 mHa.
- #123 passed 1 of 29 evaluations on batches 4, 5, 7, 8, 9, 10, 11, 12, 13, 14.
  The closest rejection by maximum error was s123_B14_m20_L14 at 20.042746 / 19.766784 mHa.

Refits used #140’s balanced lane DP, CPU covariance and one-body refit, #132 offset snap and the unmodified raw evaluator as the promotion gate. The packed M.npy check used chunked read-only mapping. For 20 clear misses the component of M V outside the projected row span already exceeded 20.01 mHa for a normalized probe V. Those rows received direct raw replay without a redundant weight refit. This numerical lower bound applies to the fixed two-body words only.

The original #134 m20 transitions have joint lane constraints. The mixed rank is 20 after subtracting both bank and shared low-address terms. The direct #140 control froze the endpoint shared with the adjacent lock. A separate set of upgrades retained each trained code and used a beam over sparse corrections with an exact final bank parity correction. Adjacent locked XOR transitions stayed identical. New m22 trials used one parity bit on the two strongest lanes. The carrier change propagated signs through the tree, including exact quarter turns. Merely toggling the high bit can change the chemistry. Commuting reorders and same-carrier row permutations preserved the initial physical solution. The experiment is a finite search and does not establish a global bound.

## Reproduction

Run from this directory in Windows Python 3.13 with the referenced read-only sibling workspaces in place. The scripts use the local copy of guard140.py and serial CPU workers. Start with core141.py, wave141.py and fixed141.py. Run rebuild141.py, compile141.py, tight141.py, then compile141.py with argument finalize. Run release141.py, upgrade141.py, direct141.py, ladder141.py, cost141.py and report141.py. The #140 race used the staged 3|8 engine and the 4|7 engine without extra zero-stall prefix depths. It used four plane seeds, six subspaces and no extra shears. The original deeper B0 attempt was stopped before emission. After an interrupted timing diagnostic the run continued at B3 with reduced steering speed. All winning schedules were independently regenerated.

ZIP SHA-256 `f7189c0b5e9250f1dbcd62f9851dd61e4e6a2546bb003f0c15b278cc41b07225`  
NPZ SHA-256 `4121fae94eca73d5dfef332d014320167e258e8fde3961226f3befad11acf3c8`  
Official submission SHA-256 `251594ce57b20328683407b1cd94dade31fb75a0fbb291916fbc644598e8672a`

The raw comparisons use strict E_gap > 3.914898 Ha, Λ > 49 and gap_in_domain, with e₁ and e₂ at most 20 mHa. The selected gap is 3.9149005 Ha. The #134 control measured 3.91491205 Ha. The final margins are small. Keep the serialized coefficients at full precision. The ZIP was checked for 19 unique members, valid CRCs and byte equality against the verified release.
