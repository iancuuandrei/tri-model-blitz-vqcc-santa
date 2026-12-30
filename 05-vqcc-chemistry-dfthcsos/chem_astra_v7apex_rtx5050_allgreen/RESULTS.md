# FeMoCo V7-APEX • cold FCIDUMP experiments

**Best verified model score is 269,466,489.60 at 3,870 CCX per pass.** The 15 emitted loaders passed symbolic replay in both directions. The figure is 7,441,468.99 below the supplied #77 record and 25,736,489.60 above the supplied 243.73M comparator. The 260M, 243.73M and 220M targets remain unmet. There is no official salt certification for this run.

The [physical table](submission_best_v7.npz) contains the rewritten words and consistent orbitals. Use [the canonical copy](submission_best_v7.pre.npz) to repeat the rewrite. The [chemistry receipt](submission_best_v7.official.json), [ranks](submission_best_v7.widths.json), [exact parity maps and row order](submission_best_v7.constraints.json), [circuit receipts](submission_best_v7.emitted_ccx.json), [trace bundle](proof_best.zip), [independent recheck](independent_recheck.json) and [source](source.zip) refer to those same words.

The selected trial is `runs/D/fitA/candidates/opt0x1/candidate.npz`. The physical archive SHA-256 is `cda47332e2645fd52aa3535556e71c6dc4cf5860c6a12d0f02ff1014d31e51d2`.

| Frame | e₁ mHa | e₂ mHa | Λ | E_gap Ha | Domain | λ_eff |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 19.574553 | 19.755478 | 283.1839793977 | 3.914912000000 | True | 46.924984627981 |
| After | 19.574553 | 19.755478 | 283.1839793977 | 3.914912000000 | True | 46.924984627981 |

The unmodified evaluator read both archives in fresh CPU-only interpreters. Both errors must be at most 20 mHa, Λ above 49, the gap in domain and above 3.914898 Ha, and λ_eff at most 46.935. The winner has 0.425447 mHa of one-body margin and 0.244522 mHa of two-body margin.

The official SpinFreeData_V1 model gives 405 total logical qubits and 6,439 non-loader Toffolis. The walk uses 14,179 Toffolis. The score is λ_eff × Q × (T_nl + 2 × CCX per pass). At this exact normalization and shape the strict cutoffs require at most 3,620, 3,192 and 2,568 CCX per pass respectively. The comparisons use the numbers in the brief, without loading any competing table.

## What the emitted circuits cost

| Batch | m | L | Method | Low | High | Writes | CCX | HMR | Width |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 30 | 15 | 3+8_wide | 4 | 184 | 96 | 284 | 188 | 128 |
| 1 | 30 | 15 | 3+8_wide | 4 | 173 | 96 | 273 | 177 | 128 |
| 2 | 30 | 15 | 3+8_wide | 4 | 175 | 97 | 276 | 179 | 128 |
| 3 | 30 | 15 | 3+8_wide | 4 | 175 | 96 | 275 | 179 | 128 |
| 4 | 20 | 15 | 4+7_asym | 11 | 84 | 137 | 232 | 95 | 128 |
| 5 | 30 | 15 | 3+8_wide | 4 | 174 | 96 | 274 | 178 | 128 |
| 6 | 20 | 15 | 4+7_asym | 11 | 84 | 137 | 232 | 95 | 128 |
| 7 | 30 | 15 | 3+8_wide | 4 | 174 | 96 | 274 | 178 | 128 |
| 8 | 20 | 15 | 4+7_asym | 11 | 84 | 137 | 232 | 95 | 128 |
| 9 | 30 | 15 | 3+8_wide | 4 | 173 | 96 | 273 | 177 | 128 |
| 10 | 20 | 15 | 4+7_asym | 11 | 84 | 137 | 232 | 95 | 128 |
| 11 | 30 | 15 | 3+8_wide | 4 | 174 | 96 | 274 | 178 | 128 |
| 12 | 20 | 15 | 4+7_asym | 11 | 84 | 137 | 232 | 95 | 128 |
| 13 | 30 | 15 | 3+8_wide | 4 | 174 | 97 | 275 | 178 | 128 |
| 14 | 20 | 15 | 4+7_asym | 11 | 84 | 137 | 232 | 95 | 128 |

All 44,190 legal address-directions were replayed with the actual preceding and succeeding words. Replay checked selection, output, clean scratch and the coefficient of every measurement outcome. The pass uses 2,182 HMR operations and at most 128 loader qubits. All 90 negative controls were rejected. The result is a constructive count for these operation streams. It does not establish optimality or file-format acceptance.

## Cold-fit and tree comparison

| Shape | Steps | Continuous | Tree | Safe pairs | 64 waves | SHL320 | Relock 2 | Focused incl. pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11/127/37 | 62000 | 12.514164 | protected | 14 | 22.672078 | 20.902054 | 20.834308 | 20.894845 |
| 11/127/37 | 62000 | 12.514164 | native | 1 | 21.110270 | — | — | — |
| 11/127/37 | 62000 | 12.514164 | refined | 1 | 20.929875 | 19.018155 | 18.930766 | 18.846323 |
| 10/127/43 | 62000 | 12.923617 | protected | 14 | 24.193966 | 22.394286 | 22.492099 | 22.590284 |
| 11/127/42 | 55500 | 11.267617 | protected | 14 | 21.935998 | 19.986051 | 19.985530 | 20.033667 |
| 11/127/42 | 55500 | 11.267617 | refined | 1 | 19.864268 | — | — | — |

Errors above are two-body mHa before final one-body and gap recovery. Every shape used seed 42, its own pivoted Cholesky initialization, 600 projection steps and 7,600 positive-cone steps. Each tree screen started from its own shape's signed fit. The protected tree preserved all 75 payloads at all 32 sign assignments on 11/127/37, with maximum vector error 6.66e-16 up to row sign. The same final cold state rounded to 253.067896 mHa on that tree and 272.687655 on the native tree. The 64-wave ranking reversed. The lower-error refined tree was therefore also locked on 11/127/37. Its checks are imposed in the actual post-sign frame.

All five masks are the exact 93-bit constants from #77's release builder. Each control depends solely on address >> 4. Every paired half-bank mismatch count is zero. This also applies to the partial final bank on 10/127/43. The 3+8 emitter receives only a duplicated representation of these same masks. The 76 one-body addresses are included throughout.

| Shape | Fit | e₁ mHa | e₂ mHa | λ_eff | Gate |
| --- | --- | --- | --- | --- | --- |
| 11/127/37 | endgame | 19.997113 | 18.773781 | 46.93485081 | pass |
| 11/127/37 | endgame_protected | 14.551834 | 20.780962 | 46.92928718 | miss |
| 11/127/37 | endgame_shl | 19.079046 | 18.967515 | 46.93474503 | pass |
| 10/127/43 | endgame | 16.858303 | 22.344418 | 46.92959094 | miss |
| 11/127/42 | endgame | 15.963313 | 19.925694 | 46.93488000 | pass |

## Depth and low modes

The 11/127/37 focused base missed the 18.5 mHa goal by 0.273781 mHa. On 11/127/42 the protected tree left only 0.074306 mHa of two-body margin. The focused continuation finished above 20 mHa, so the deep runs used the better two-pass grid. All intended mixed ranks were recovered in those runs. None passed chemistry. The final two-body readbacks were 313.430854 mHa for 12 followers at m = 18, L = 12, 459.245138 for 13 at m = 16, L = 12, 475.988163 for 12 at m = 14, L = 12 and 121.804306 for 12 at m = 18, L = 15. The extra 42-copy refined-tree control was screened at 64 waves only.

The best [11/127/37 archive](submission_11_127_37_best_v7.npz) is also the global winner. The best [11/127/42 archive](submission_11_127_42_best_v7.npz) costs 4,182 CCX per pass and 292,169,787.60 on the same model. No passing 10/127/43 archive was available.

The strongest valid tables use L = 15. The lowest score came from six disjoint m = 20 followers. Each pair used an exact ten-word trellis and destination-specific sign prices. The m = 19 follow-up reached 19.814489 and 20.076410 mHa after two further cycles. It missed the two-body gate by 0.076410 mHa. The m = 22 run with eight followers passed after surface updates, whereas the nine-follower attempt missed. Eleven m = 24 followers passed on the focused 11/127/37 base. The smaller 10/127/43 shape did not meet the 19.5 mHa continuation gate.

For L = 6, the pilot fixed the first 20 physical words, chose complementary terminal rotations, learned a lane-wise full-rank binary fan and searched all 128 constant-plus-feature functions per active coordinate. It alternated whole-word changes, exact conditional weight sweeps, GPU relaxation of the remaining angles and a separate gap and offset fit. Neither single-transition pilot survived. No further L = 6 batches were added. The m = 22 last loader used 149 CCX with the five pure-high controls and 154 with them excluded. The whole-table costs in the diagnostic file carry no valid chemistry score.

For L = 12, the three quad sets were (0,1,8,9), (2,3,10,11) and (4,5,12,13). The tested systematic code shares low syndromes across nodes and solves for the remaining bits with a four-row XOR minimization. A within-group permutation carried the weight rows with it. These restrictions are stronger than the two rank bounds alone. The misses apply to this construction. The initial merge of the one-body rows broke the third check in the mixed bank at rows 68, 69, 76 and 77 for three runs. Repair changed only eligible one-body words and preserved the two-body objective. The corrected trials below have zero failed required quads. The original invalid proposals remain identified in the ledger.

| SHL base trial | Followers | m | L | e₁ | e₂ | λ_eff | Final loader CCX | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checkp24 | 1 | 24 | 6 | 67.659928 | 24.132300 | 47.111004 | 155 | miss |
| checkp22 | 1 | 22 | 6 | 67.402707 | 24.245220 | 47.109766 | 149 | miss |
| recheckq22 | 10 | 22 | 12 | 296.245323 | 84.638964 | 46.983336 | 232 | miss |
| outq20 | 11 | 20 | 12 | 373.305190 | 101.952853 | 47.162874 | 220 | miss |
| recheckq18 | 12 | 18 | 12 | 611.205325 | 150.037615 | 47.383712 | 201 | miss |
| recheckq16 | 12 | 16 | 12 | 752.059430 | 180.044551 | 47.793641 | 189 | miss |
| outt14 | 13 | 16 | 15 | 409.161507 | 88.090175 | 46.959645 | — | miss |
| outt12 | 12 | 18 | 15 | 252.865986 | 56.039375 | 46.942027 | — | miss |
| outt10 | 11 | 20 | 15 | 166.174810 | 41.189950 | 46.934879 | — | miss |
| outt8 | 10 | 22 | 15 | 47.318573 | 21.508058 | 46.931991 | — | miss |
| outt8b | 7 | 22 | 15 | 33.683997 | 20.224293 | 46.930904 | — | miss |
| outt6 | 10 | 24 | 15 | 30.169447 | 19.913988 | 46.929915 | — | miss |

The diagnostic table uses fixed-grid recovery on the GPU proposals. Independent one-body rematching and coupled recovery generated the passing alternatives in the full ledger. See [the structured circuit evidence](results/diagnostics.json) and [the projection ledger](projections.csv). A dash is unmeasured.

## Evidence and limits

The input SHA-256 values were checked against the pinned official package. Only the raw FCIDUMP and fixed shifts supplied molecular data. The fixed #79 topology, the five #77 mask constants and the local solver and compiler source were reused. No third-party weights, warm tables, guarded archive, WSP input, WSL job, release binary, salt run or upload was used.

The GPU ran one job at a time. Peak sampled NVIDIA usage was 1380 MiB. Peak reserved and allocated Torch memory were 1200.0 and 665.6 MiB. Sampling cannot rule out a shorter driver transient. The largest recorded CPU helper working set was 461,402,112 bytes. CPU verification used an empty CUDA device list and single-thread BLAS. The initial six-disjoint-pair attempt stopped on a host allocation failure. Its logged partial result was excluded and the retry used disk-backed prices. The fast traceback matched the original test costs and words after using matching compiler optimization flags.

See [the GPU samples](devices.csv), [the final GPU reading](gpu_final.csv), [reproduction instructions](REPRODUCE.md), [the full archive ledger](trials.csv) and [hash manifest](SHA256SUMS.txt).

## All 227 official-math readbacks, including 28 passes

Each row identifies a separate evaluation. Multiple weight fits can share a grid and a verified operation stream. Only rows satisfying the complete gate in both frames have a model score. The CSV includes raw Λ, gap, domain, both frames, per-loader ranks, hashes and proof paths. D and Ds denote 11/127/37, B denotes 10/127/43 and A denotes 11/127/42. The first uncorrected recoverq22, recoverq18 and recoverq16 rows failed the boundary check and were superseded.

| Trial | e₁ mHa | e₂ mHa | λ_eff | Gate | CCX/pass | Model score |
| --- | --- | --- | --- | --- | --- | --- |
| A/endgame/augmented1 | 15.963313 | 19.931175 | 46.92642808 | pass | 4182 | 292,196,461.23 |
| A/endgame/augmented2 | 15.963313 | 19.926753 | 46.93230138 | pass | 4182 | 292,233,032.46 |
| A/endgame/augmented3 | 15.963313 | 19.925694 | 46.93488000 | pass | 4182 | 292,249,088.75 |
| A/endgame/finish1 | 15.963313 | 19.992754 | 46.92214432 | pass | 4182 | 292,169,787.60 |
| A/endgame/null1 | 15.963313 | 19.944553 | 46.92325146 | pass | 4182 | 292,176,681.42 |
| A/endgame/null2 | 15.963313 | 19.937069 | 46.92997555 | pass | 4182 | 292,218,550.24 |
| A/focus/pairs | 103.266708 | 20.033667 | 46.96662854 | miss | — | — |
| A/focus/relock_focus | 103.346987 | 20.034232 | 46.95512402 | miss | — | — |
| A/lock/pairs | 100.856673 | 19.984806 | 46.97584264 | miss | — | — |
| A/lock/relock2 | 102.726799 | 19.985530 | 46.96436687 | miss | — | — |
| A/lock/SHL320 | 100.171511 | 19.986051 | 46.95117926 | miss | — | — |
| A/outq14/joint0 | 2069.972715 | 475.988163 | 51.00983226 | miss | — | — |
| A/outq14/rows | 2070.098619 | 475.996127 | 51.00960427 | miss | — | — |
| A/outq16/joint0 | 2110.818086 | 459.245138 | 49.95811576 | miss | — | — |
| A/outq16/rows | 2111.675715 | 459.306904 | 49.95945201 | miss | — | — |
| A/outq18/joint0 | 1342.353937 | 356.621079 | 51.73554789 | miss | — | — |
| A/outq18/rows | 1402.807398 | 313.430854 | 48.32163000 | miss | — | — |
| A/outt12/joint0 | 510.226169 | 130.967423 | 47.88748866 | miss | — | — |
| A/outt12/rows | 529.553172 | 121.804306 | 46.95910905 | miss | — | — |
| A/probe/probe_protected | 99.181329 | 21.935998 | 46.95202065 | miss | — | — |
| A/probe/probe_refined | 106.194058 | 19.864268 | 46.96009594 | miss | — | — |
| A/recoverq14/proposal | 2331.844346 | 460.203115 | 85.10337491 | miss | — | — |
| A/recoverq16/proposal | 2304.777717 | 444.248524 | 82.36600058 | miss | — | — |
| A/recoverq18/proposal | 1617.157718 | 304.907046 | 69.14007547 | miss | — | — |
| A/recovert12/proposal | 595.287874 | 120.513387 | 52.55996522 | miss | — | — |
| B/endgame/finish1 | 16.858303 | 22.399348 | 46.92228420 | miss | — | — |
| B/endgame/null1 | 16.858303 | 22.350546 | 46.92376339 | miss | — | — |
| B/endgame/null2 | 16.858303 | 22.344418 | 46.92959094 | miss | — | — |
| B/focus/relock_focus | 101.355387 | 22.590284 | 46.96002488 | miss | — | — |
| B/lock/pairs | 100.838489 | 22.393463 | 46.96508382 | miss | — | — |
| B/lock/relock2 | 102.579260 | 22.492099 | 46.96833383 | miss | — | — |
| B/lock/SHL320 | 100.160911 | 22.394286 | 46.95780726 | miss | — | — |
| B/probe/probe_protected | 102.278500 | 24.193966 | 46.96210930 | miss | — | — |
| D/continuous/rounding_phase3/native | 121.498054 | 252.316117 | 62.20347171 | miss | — | — |
| D/continuous/rounding_phase3/protected | 125.595172 | 240.452895 | 62.06681263 | miss | — | — |
| D/continuous/rounding_phase5/native | 112.362166 | 272.687655 | 62.51027086 | miss | — | — |
| D/continuous/rounding_phase5/protected | 112.213420 | 253.067896 | 62.20284744 | miss | — | — |
| D/endgame/augmented1 | 19.997113 | 18.778231 | 46.92981592 | pass | 4179 | 281,240,296.87 |
| D/endgame/augmented2 | 19.997113 | 18.774037 | 46.93459243 | pass | 4179 | 281,268,921.48 |
| D/endgame/augmented3 | 19.997113 | 18.773855 | 46.93475787 | pass | 4179 | 281,269,912.94 |
| D/endgame/augmented4 | 19.997113 | 18.773781 | 46.93485081 | pass | 4179 | 281,270,469.91 |
| D/endgame/finish1 | 19.997113 | 18.859571 | 46.92398620 | pass | 4179 | 281,205,360.64 |
| D/endgame/finish2 | 21.825714 | 18.867765 | 46.92711178 | miss | — | — |
| D/endgame/finish3 | 20.489715 | 18.880078 | 46.93162920 | miss | — | — |
| D/endgame/finish4 | 12.724595 | 18.915171 | 46.93747751 | miss | — | — |
| D/endgame/finish5 | 13.561573 | 18.969428 | 46.94214060 | miss | — | — |
| D/endgame/finish6 | 12.121472 | 19.027020 | 46.94734304 | miss | — | — |
| D/endgame/null1 | 19.997113 | 18.796223 | 46.92445057 | pass | 4179 | 281,208,143.54 |
| D/endgame/null2 | 19.997113 | 18.789036 | 46.92850683 | pass | 4179 | 281,232,451.81 |
| D/endgame_protected/finish1 | 14.551834 | 20.841936 | 46.92201483 | miss | — | — |
| D/endgame_protected/null1 | 14.551834 | 20.788154 | 46.92430638 | miss | — | — |
| D/endgame_protected/null2 | 14.551834 | 20.780962 | 46.92928718 | miss | — | — |
| D/endgame_shl/augmented1 | 19.079046 | 18.969019 | 46.93427564 | pass | 4180 | 281,305,039.81 |
| D/endgame_shl/augmented2 | 19.079046 | 18.968187 | 46.93461166 | pass | 4180 | 281,307,053.80 |
| D/endgame_shl/augmented3 | 19.079046 | 18.967826 | 46.93465348 | pass | 4180 | 281,307,304.42 |
| D/endgame_shl/augmented4 | 19.079046 | 18.967515 | 46.93474503 | pass | 4180 | 281,307,853.16 |
| D/endgame_shl/finish1 | 20.235282 | 19.034369 | 46.92406368 | miss | — | — |
| D/endgame_shl/finish2 | 22.667216 | 19.043537 | 46.92594877 | miss | — | — |
| D/endgame_shl/finish3 | 19.079046 | 19.045181 | 46.93085215 | pass | 4180 | 281,284,520.80 |
| D/endgame_shl/null1 | 19.079046 | 18.979968 | 46.93171347 | pass | 4180 | 281,289,683.19 |
| D/endgame_shl/null2 | 19.079046 | 18.979201 | 46.93185417 | pass | 4180 | 281,290,526.48 |
| D/fit11/a0 | 21.699458 | 24.815870 | 46.93935667 | miss | — | — |
| D/fit11/a1 | 23.703732 | 21.451497 | 46.93756288 | miss | — | — |
| D/fit11/a2 | 21.878685 | 25.239071 | 46.93985340 | miss | — | — |
| D/fit11/fresh0 | 25.277899 | 20.033184 | 46.94697677 | miss | — | — |
| D/fit11/fresh1 | 27.673648 | 20.011710 | 46.94271790 | miss | — | — |
| D/fit11/fresh2 | 26.234128 | 20.023142 | 46.94525459 | miss | — | — |
| D/fit11/opt0x0 | 20.309353 | 20.195796 | 46.92665559 | miss | — | — |
| D/fit11/opt0x1 | 20.033196 | 20.242825 | 46.92588429 | miss | — | — |
| D/fit11/opt0x2 | 19.987935 | 20.239181 | 46.92718456 | miss | — | — |
| D/fit11/opt1x0 | 20.537166 | 20.266766 | 46.92595140 | miss | — | — |
| D/fit11/opt1x1 | 20.216558 | 20.352097 | 46.92495050 | miss | — | — |
| D/fit11/opt1x2 | 20.161413 | 20.350124 | 46.92635417 | miss | — | — |
| D/fit11/s0 | 24.998936 | 20.160703 | 46.94587718 | miss | — | — |
| D/fit11/s1 | 26.877181 | 20.095617 | 46.94308803 | miss | — | — |
| D/fit11/s2 | 25.908004 | 20.156342 | 46.94521472 | miss | — | — |
| D/fit8/a0 | 21.696197 | 25.944214 | 46.94076979 | miss | — | — |
| D/fit8/a1 | 23.582367 | 25.015905 | 46.94000767 | miss | — | — |
| D/fit8/a2 | 22.364501 | 24.889595 | 46.93976523 | miss | — | — |
| D/fit8/a3 | 23.659018 | 29.186158 | 46.94202202 | miss | — | — |
| D/fit8/fresh0 | 25.447639 | 19.884685 | 46.94749406 | miss | — | — |
| D/fit8/fresh1 | 28.726848 | 19.860741 | 46.94313818 | miss | — | — |
| D/fit8/fresh2 | 26.073572 | 19.872115 | 46.94538721 | miss | — | — |
| D/fit8/fresh3 | 25.654849 | 19.901197 | 46.95019811 | miss | — | — |
| D/fit8/opt0x0 | 20.303445 | 20.120279 | 46.92670907 | miss | — | — |
| D/fit8/opt0x1 | 19.955632 | 20.174970 | 46.92583290 | miss | — | — |
| D/fit8/opt0x2 | 19.919124 | 20.168181 | 46.92709202 | miss | — | — |
| D/fit8/s0 | 25.219636 | 20.047076 | 46.94730806 | miss | — | — |
| D/fit8/s1 | 27.905377 | 19.982664 | 46.94368188 | miss | — | — |
| D/fit8/s2 | 25.616958 | 20.018646 | 46.94545989 | miss | — | — |
| D/fit8/s3 | 26.042027 | 20.132695 | 46.95139614 | miss | — | — |
| D/fit9/a0 | 23.957548 | 27.900390 | 46.94033864 | miss | — | — |
| D/fit9/fresh0 | 28.609353 | 20.309049 | 46.94743678 | miss | — | — |
| D/fit9/fresh1 | 33.212192 | 20.289634 | 46.94201993 | miss | — | — |
| D/fit9/fresh2 | 30.856905 | 20.301524 | 46.94492361 | miss | — | — |
| D/fit9/opt0x0 | 22.333276 | 20.746057 | 46.92621524 | miss | — | — |
| D/fit9/opt0x1 | 22.333276 | 20.746057 | 46.92621524 | miss | — | — |
| D/fit9/opt0x2 | 22.333276 | 20.746057 | 46.92621524 | miss | — | — |
| D/fit9/s0 | 27.809930 | 20.485764 | 46.94807949 | miss | — | — |
| D/fit9/s1 | 33.051787 | 20.290051 | 46.94197463 | miss | — | — |
| D/fit9/s2 | 29.964084 | 20.472695 | 46.94641158 | miss | — | — |
| D/fitA/a0 | 22.107228 | 26.057769 | 46.94016298 | miss | — | — |
| D/fitA/a1 | 19.463564 | 20.771241 | 46.93645626 | miss | — | — |
| D/fitA/fresh0 | 25.349734 | 19.814014 | 46.94699840 | miss | — | — |
| D/fitA/fresh1 | 22.219601 | 19.785044 | 46.94259884 | miss | — | — |
| D/fitA/opt0x0 | 19.608847 | 19.770786 | 46.92505588 | pass | 3870 | 269,466,898.76 |
| D/fitA/opt0x1 | 19.574553 | 19.755478 | 46.92498463 | pass | 3870 | 269,466,489.60 |
| D/fitA/s0 | 24.761780 | 19.988051 | 46.94816305 | miss | — | — |
| D/fitA/s1 | 21.667365 | 19.849892 | 46.94155545 | miss | — | — |
| D/fitB/a0 | 22.878111 | 27.338436 | 46.94008917 | miss | — | — |
| D/fitB/a2 | 22.250643 | 24.074375 | 46.93951339 | miss | — | — |
| D/fitB/fresh0 | 26.878791 | 20.132058 | 46.94800657 | miss | — | — |
| D/fitB/fresh1 | 30.003199 | 20.105475 | 46.94322440 | miss | — | — |
| D/fitB/fresh2 | 26.707539 | 20.117570 | 46.94601869 | miss | — | — |
| D/fitB/opt0x0 | 20.732550 | 20.324863 | 46.92671538 | miss | — | — |
| D/fitB/opt0x1 | 20.392524 | 20.423074 | 46.92609583 | miss | — | — |
| D/fitB/opt0x2 | 20.318559 | 20.415156 | 46.92783243 | miss | — | — |
| D/fitB/opt1x0 | 21.017046 | 20.468843 | 46.92631663 | miss | — | — |
| D/fitB/opt1x1 | 20.693776 | 20.586162 | 46.92519075 | miss | — | — |
| D/fitB/opt1x2 | 20.624758 | 20.585733 | 46.92696489 | miss | — | — |
| D/fitB/s0 | 26.393654 | 20.362763 | 46.94850437 | miss | — | — |
| D/fitB/s1 | 28.482315 | 20.265950 | 46.94345293 | miss | — | — |
| D/fitB/s2 | 26.151602 | 20.185737 | 46.94347679 | miss | — | — |
| D/focus/relock_focus | 102.497376 | 20.894845 | 46.97947566 | miss | — | — |
| D/focusR/pairs | 97.347808 | 18.846323 | 47.00281216 | miss | — | — |
| D/focusR/relock_focus | 96.021095 | 18.847178 | 46.98322650 | miss | — | — |
| D/lock/pairs | 97.789845 | 20.833464 | 46.99049461 | miss | — | — |
| D/lock/relock2 | 97.359541 | 20.834308 | 46.97373193 | miss | — | — |
| D/lock/SHL320 | 98.902921 | 20.902054 | 46.97077665 | miss | — | — |
| D/lockR/pairs | 97.715775 | 18.929652 | 46.99827056 | miss | — | — |
| D/lockR/relock2 | 97.175387 | 18.930766 | 46.97812893 | miss | — | — |
| D/lockR/SHL320 | 96.063921 | 19.018155 | 46.98034915 | miss | — | — |
| D/probe/probe_native | 107.416048 | 21.110270 | 46.96918782 | miss | — | — |
| D/probe/probe_protected | 98.872986 | 22.672078 | 46.98352426 | miss | — | — |
| D/probe/probe_refined | 95.520921 | 20.929875 | 46.97454365 | miss | — | — |
| D/sweep11/c0x0 | 20.583383 | 19.998359 | 46.93015941 | miss | — | — |
| D/sweep11/c0x1 | 19.825227 | 20.027369 | 46.92924257 | miss | — | — |
| D/sweep11/c1x0 | 20.430066 | 19.963005 | 46.93062213 | miss | — | — |
| D/sweep11/c1x1 | 19.788681 | 19.984366 | 46.92997367 | pass | 3972 | 273,372,493.55 |
| D/sweep11/pre0 | 19.271793 | 20.190762 | 46.92768844 | miss | — | — |
| D/sweep11/pre1 | 19.486035 | 20.019530 | 46.92926030 | miss | — | — |
| D/sweep8/c0x0 | 20.634779 | 19.887679 | 46.93035960 | miss | — | — |
| D/sweep8/c0x1 | 19.832052 | 19.927365 | 46.92951528 | pass | 3892 | 270,328,790.79 |
| D/sweep8/pre0 | 19.307304 | 20.114829 | 46.92767299 | miss | — | — |
| D/sweep9/c0x0 | 20.970238 | 20.334722 | 46.93057242 | miss | — | — |
| D/sweep9/c0x1 | 19.898096 | 20.397253 | 46.92857564 | miss | — | — |
| D/sweep9/c1x0 | 20.680861 | 20.281087 | 46.93097558 | miss | — | — |
| D/sweep9/c1x1 | 19.845986 | 20.320324 | 46.92985008 | miss | — | — |
| D/sweep9/c2x0 | 20.565887 | 20.260042 | 46.93118863 | miss | — | — |
| D/sweep9/c2x1 | 19.816318 | 20.290298 | 46.93032300 | miss | — | — |
| D/sweep9/c3x0 | 20.461078 | 20.250629 | 46.93131366 | miss | — | — |
| D/sweep9/c3x1 | 19.794319 | 20.274558 | 46.93056567 | miss | — | — |
| D/sweep9/c4x0 | 20.400802 | 20.241622 | 46.93137145 | miss | — | — |
| D/sweep9/c4x1 | 19.781482 | 20.261926 | 46.93069772 | miss | — | — |
| D/sweep9/pre0 | 19.308120 | 20.726122 | 46.92670253 | miss | — | — |
| D/sweep9/pre1 | 19.500808 | 20.380592 | 46.92866467 | miss | — | — |
| D/sweep9/pre2 | 19.529003 | 20.320366 | 46.92984244 | miss | — | — |
| D/sweep9/pre3 | 19.529941 | 20.295067 | 46.93033051 | miss | — | — |
| D/sweep9/pre4 | 19.534592 | 20.278799 | 46.93056709 | miss | — | — |
| D/sweepB/c0x0 | 20.835012 | 20.104904 | 46.93046551 | miss | — | — |
| D/sweepB/c0x1 | 19.847803 | 20.152624 | 46.92964027 | miss | — | — |
| D/sweepB/c1x0 | 20.518899 | 20.050496 | 46.93081476 | miss | — | — |
| D/sweepB/c1x1 | 19.814489 | 20.076410 | 46.93014163 | miss | — | — |
| D/sweepB/pre0 | 19.244799 | 20.347051 | 46.92812442 | miss | — | — |
| D/sweepB/pre1 | 19.437490 | 20.130467 | 46.92970682 | miss | — | — |
| Ds/checkp22/joint0 | 54.783146 | 27.260476 | 47.02055475 | miss | — | — |
| Ds/checkp22/joint1 | 53.947860 | 29.086754 | 47.12938237 | miss | — | — |
| Ds/checkp22/rows | 67.402707 | 24.245220 | 47.10976565 | miss | — | — |
| Ds/checkp24/joint0 | 55.107246 | 26.851415 | 47.01115496 | miss | — | — |
| Ds/checkp24/joint1 | 54.473449 | 28.151713 | 47.06054018 | miss | — | — |
| Ds/checkp24/rows | 67.659928 | 24.132300 | 47.11100384 | miss | — | — |
| Ds/fit6/a0 | 20.661434 | 20.067541 | 46.93553524 | miss | — | — |
| Ds/fit6/a1 | 21.581114 | 21.278954 | 46.93526188 | miss | — | — |
| Ds/fit6/a2 | 19.501713 | 20.310830 | 46.93563150 | miss | — | — |
| Ds/fit6/fresh0 | 22.840890 | 19.937200 | 46.93884410 | miss | — | — |
| Ds/fit6/fresh1 | 26.470164 | 19.917575 | 46.93442009 | miss | — | — |
| Ds/fit6/fresh2 | 22.675290 | 19.929370 | 46.93624388 | miss | — | — |
| Ds/fit6/opt0x0 | 19.666745 | 19.883767 | 46.93077084 | pass | 4002 | 274,517,554.93 |
| Ds/fit6/opt0x1 | 19.604332 | 19.881325 | 46.93109774 | pass | 4002 | 274,519,467.07 |
| Ds/fit6/s0 | 22.030043 | 19.981834 | 46.93838186 | miss | — | — |
| Ds/fit6/s1 | 25.278104 | 19.959626 | 46.93502840 | miss | — | — |
| Ds/fit6/s2 | 22.027165 | 19.951632 | 46.93638720 | miss | — | — |
| Ds/fit8b/a0 | 19.025443 | 19.974655 | 46.93547411 | miss | — | — |
| Ds/fit8b/a1 | 19.206277 | 19.861849 | 46.93513873 | miss | — | — |
| Ds/fit8b/fresh0 | 20.961245 | 19.860318 | 46.93925254 | miss | — | — |
| Ds/fit8b/fresh1 | 20.831193 | 19.835522 | 46.93467326 | miss | — | — |
| Ds/fit8b/opt0x0 | 19.548707 | 19.795344 | 46.93004710 | pass | 3940 | 272,156,494.51 |
| Ds/fit8b/opt0x1 | 19.563966 | 19.786844 | 46.93062964 | pass | 3940 | 272,159,872.77 |
| Ds/fit8b/s0 | 20.480206 | 19.901761 | 46.93804826 | miss | — | — |
| Ds/fit8b/s1 | 20.044391 | 19.853637 | 46.93523018 | miss | — | — |
| Ds/outq20/joint0 | 334.707401 | 112.888934 | 48.94979341 | miss | — | — |
| Ds/outq20/rows | 373.305190 | 101.952853 | 47.16287387 | miss | — | — |
| Ds/outt10/joint0 | 142.954352 | 47.079231 | 47.41276190 | miss | — | — |
| Ds/outt10/rows | 166.174810 | 41.189950 | 46.93487858 | miss | — | — |
| Ds/outt12/joint0 | 232.026205 | 61.846640 | 47.58856389 | miss | — | — |
| Ds/outt12/rows | 252.865986 | 56.039375 | 46.94202709 | miss | — | — |
| Ds/outt14/joint0 | 376.579274 | 102.454038 | 48.92854175 | miss | — | — |
| Ds/outt14/rows | 409.161507 | 88.090175 | 46.95964457 | miss | — | — |
| Ds/outt6/joint0 | 27.578808 | 19.969418 | 46.93037427 | miss | — | — |
| Ds/outt6/joint1 | 27.578808 | 19.969418 | 46.93037427 | miss | — | — |
| Ds/outt6/joint2 | 27.578808 | 19.969418 | 46.93037427 | miss | — | — |
| Ds/outt6/rows | 30.169447 | 19.913988 | 46.92991517 | miss | — | — |
| Ds/outt8/joint0 | 38.882750 | 22.833230 | 46.93469344 | miss | — | — |
| Ds/outt8/joint1 | 38.882750 | 22.833230 | 46.93469343 | miss | — | — |
| Ds/outt8/rows | 47.318573 | 21.508058 | 46.93199085 | miss | — | — |
| Ds/outt8b/joint0 | 31.098961 | 20.338474 | 46.93126851 | miss | — | — |
| Ds/outt8b/joint1 | 31.098961 | 20.338474 | 46.93126850 | miss | — | — |
| Ds/outt8b/joint2 | 31.098961 | 20.338474 | 46.93126850 | miss | — | — |
| Ds/outt8b/rows | 33.683997 | 20.224293 | 46.93090412 | miss | — | — |
| Ds/recheckq16/joint0 | 685.428637 | 200.450119 | 50.52141849 | miss | — | — |
| Ds/recheckq16/rows | 752.059430 | 180.044551 | 47.79364138 | miss | — | — |
| Ds/recheckq18/joint0 | 556.179296 | 180.021228 | 50.74149908 | miss | — | — |
| Ds/recheckq18/rows | 611.205325 | 150.037615 | 47.38371246 | miss | — | — |
| Ds/recheckq22/joint0 | 272.078229 | 88.908754 | 47.84220103 | miss | — | — |
| Ds/recheckq22/rows | 296.245323 | 84.638964 | 46.98333635 | miss | — | — |
| Ds/recoverp22/proposal | 110.081290 | 24.017633 | 48.25646828 | miss | — | — |
| Ds/recoverp24/proposal | 111.472605 | 23.889562 | 48.26667875 | miss | — | — |
| Ds/recoverq16/proposal | 891.625053 | 177.892042 | 56.33006836 | miss | — | — |
| Ds/recoverq18/proposal | 722.039179 | 148.481752 | 53.25129692 | miss | — | — |
| Ds/recoverq20/proposal | 452.527060 | 101.441980 | 50.08188927 | miss | — | — |
| Ds/recoverq22/proposal | 364.194381 | 84.363226 | 48.89161229 | miss | — | — |
| Ds/recovert10/proposal | 199.230578 | 41.098931 | 47.47799266 | miss | — | — |
| Ds/recovert12/proposal | 283.527812 | 55.842706 | 48.04614151 | miss | — | — |
| Ds/recovert14/proposal | 512.535067 | 87.435301 | 50.02342068 | miss | — | — |
| Ds/recovert6/proposal | 73.794362 | 19.874384 | 46.97570642 | miss | — | — |
| Ds/recovert8/proposal | 84.391931 | 21.470064 | 47.00946390 | miss | — | — |
| Ds/recovert8b/proposal | 75.267286 | 20.180237 | 46.99953134 | miss | — | — |

## All discrete projections

Two-body errors here are provisional. These states were never ranked using estimated loader costs.

| Stage | Followers | m | L | Initial mHa | Retained mHa |
| --- | --- | --- | --- | --- | --- |
| A/q14 | 12 | 14 | 12 | 1244.99597 | 1244.99597 |
| A/q16 | 13 | 16 | 12 | 1101.68059 | 1101.68059 |
| A/q18 | 12 | 18 | 12 | 735.63655 | 735.63655 |
| A/recoverq14 | 12 | 14 | 12 | — | 460.20311 |
| A/recoverq16 | 13 | 16 | 12 | — | 444.24852 |
| A/recoverq18 | 12 | 18 | 12 | — | 304.90705 |
| A/recovert12 | 12 | 18 | 15 | — | 120.51339 |
| A/t12 | 12 | 18 | 15 | 171.37467 | 171.37467 |
| D/f11 | 11 | 24 | 15 | 23.13218 | 19.99534 |
| D/f8 | 8 | 22 | 15 | 22.71858 | 19.85948 |
| D/f9 | 9 | 22 | 15 | 24.16811 | 20.34393 |
| D/pairA | 6 | 20 | 15 | 22.46455 | 19.79616 |
| D/pairB | 6 | 19 | 15 | 23.45687 | 20.09361 |
| Ds/border16 | 12 | 16 | 12 | — | 177.89204 |
| Ds/border18 | 12 | 18 | 12 | — | 148.48175 |
| Ds/border22 | 10 | 22 | 12 | — | 84.36323 |
| Ds/p22 | 1 | 22 | 6 | 28.16063 | 28.16063 |
| Ds/p24 | 1 | 24 | 6 | 27.93866 | 27.93866 |
| Ds/q16 | 12 | 16 | 12 | 634.33692 | 634.33692 |
| Ds/q18 | 12 | 18 | 12 | 486.35710 | 486.35710 |
| Ds/q20 | 11 | 20 | 12 | 384.45324 | 384.45324 |
| Ds/q22 | 10 | 22 | 12 | 238.00415 | 238.00415 |
| Ds/recoverp22 | 1 | 22 | 6 | — | 24.01763 |
| Ds/recoverp24 | 1 | 24 | 6 | — | 23.88956 |
| Ds/recoverq16 | 12 | 16 | 12 | — | 177.89204 |
| Ds/recoverq18 | 12 | 18 | 12 | — | 148.48175 |
| Ds/recoverq20 | 11 | 20 | 12 | — | 101.44198 |
| Ds/recoverq22 | 10 | 22 | 12 | — | 84.36323 |
| Ds/recovert10 | 11 | 20 | 15 | — | 41.09893 |
| Ds/recovert12 | 12 | 18 | 15 | — | 55.84271 |
| Ds/recovert14 | 13 | 16 | 15 | — | 87.43530 |
| Ds/recovert6 | 10 | 24 | 15 | — | 19.87438 |
| Ds/recovert8 | 10 | 22 | 15 | — | 21.47006 |
| Ds/recovert8b | 7 | 22 | 15 | — | 20.18024 |
| Ds/s22 | 1 | 22 | 6 | 32.83913 | 32.83913 |
| Ds/s24 | 1 | 24 | 6 | 32.34550 | 32.34550 |
| Ds/t10 | 11 | 20 | 15 | 51.48212 | 51.48212 |
| Ds/t12 | 12 | 18 | 15 | 72.71141 | 72.71141 |
| Ds/t14 | 13 | 16 | 15 | 120.99812 | 120.99812 |
| Ds/t6 | 10 | 24 | 15 | 22.27120 | 19.93163 |
| Ds/t8 | 10 | 22 | 15 | 26.39696 | 21.57972 |
| Ds/t8b | 7 | 22 | 15 | 22.08043 | 20.24438 |
