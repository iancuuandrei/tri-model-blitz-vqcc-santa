# V10-TITAN 164 | FeMoCo76o113e

4/4 screens and 9/9 standard lock endpoints have official raw receipts. New passing trials include budget_9_127_48_p1_before, budget_9_127_48_p2_before, budget_9_127_48_p3_before.

The longer 9/127/48 run passed all three raw checks. Pass 1 improved e₂ by 0.260929527 mHa versus #146. The 9/127/45 improvement was 0.166076581 mHa and missed the gate. Neither second nor third passes improved the matched-budget endpoints. This experiment does not support a 2.2 mHa recovery.

All four continuous screens missed 14.5 mHa. The 17/79/24 run was closest, at 23.196820207 mHa. The two ten-follower designs achieved the requested ranks but failed both chemistry tolerances on 9/127/48.


The lowest passing e₂ was 19.990275249406 mHa, 0.009724750594 mHa below the limit, on [budget_9_127_48_p1_before](exports/budget_9_127_48_p1_before.npz). SHA-256 90a6d063702908bad94c245157b049f8e32abed9aa4b674596c50dfa82f48125.

PROJECTED at the table's measured λ_eff, Q=405 and T_nl=6658, beating #148 requires fewer than 3190.678771 CCX/pass. Beating the supplied public target requires fewer than 2891.562627.

**VERIFIED Windows PASS** for [budget_9_127_48_p1_before](compiled/budget_9_127_48_p1_before/compile_manifest.json). Score 276,110,926.46, Q = 405, T = 14,094.00, 3,718.00 expected CCX/pass. [Verified candidate](compiled/budget_9_127_48_p1_before/candidate.zip).

The score is 20,661,154.11 above #148 and 32,380,926.46 above the supplied public target. Lower scores win. No best.zip promotion.

[Verified archive identity](receipts/audit.json) covers all 17 entries and the canonical official submission digest. ZIP SHA-256 d27a74f917960da43da054c915472aad06a8c120756ec7c8f503295c72234361.

## VERIFIED raw FCIDUMP chemistry

Continuous rows use the exact one-body eigenbasis and the official vector evaluator. Seven-bit rows use the official angle-word evaluator. All receipts pin the FCIDUMP, shifts, parser, evaluator and cost module. Errors are in mHa and the gap in Ha.

| Checkpoint | e₁ | e₂ | λ_eff | E_gap | Gate |
|---|---:|---:|---:|---:|---|
| [16_79_25](receipts/16_79_25.raw.json) | 4.52545970035e-12 | 24.523491660964 | 47.503018164815 | 3.914904000001 | >14.5 |
| [15_79_27](receipts/15_79_27.raw.json) | 6.38140962543e-12 | 27.634228403237 | 47.908712024821 | 3.914904000001 | >14.5 |
| [17_79_24](receipts/17_79_24.raw.json) | 6.6460738191e-12 | 23.196820206992 | 47.580124026898 | 3.914903999997 | >14.5 |
| [20_63_22](receipts/20_63_22.raw.json) | 5.27541143545e-12 | 28.574362856219 | 47.611513413544 | 3.914903999997 | >14.5 |

Cold runs have a 210-second optimization budget, seed 401, positive cone warm-up, signed overcomplete L-BFGS, rank trimming, signed L-BFGS and LM. Signed phases use β = 3e−7. The measurements do not establish an asymptotic limit.

### Inputs and controls

| Checkpoint | e₁ | e₂ | λ_eff | E_gap | Gate |
|---|---:|---:|---:|---:|---|
| [9_127_45](receipts/9_127_45.raw.json) | 6.23807445561e-12 | 13.772212011127 | 47.009930592981 | 3.914911999997 | Continuous |
| [old45](receipts/old45.raw.json) | 19.5206178808 | 20.894077060776 | 47.088806864629 | 3.915043360877 | FAIL |
| [9_127_48](receipts/9_127_48.raw.json) | 7.53146613592e-12 | 12.588239741239 | 46.946395601066 | 3.914912000000 | Continuous |
| [old48](receipts/old48.raw.json) | 19.7481452216 | 20.251204776595 | 47.052431578901 | 3.914912000000 | FAIL |
| [12_111_33](receipts/12_111_33.raw.json) | 7.58349641843e-12 | 13.711184599113 | 46.968322400053 | 3.914911999997 | Continuous |
| [12_111_33_high](receipts/12_111_33_high.raw.json) | 9.1875605786e-12 | 13.542035355172 | 47.089016090621 | 3.914911999997 | Continuous |
| [old12_111_33](receipts/old12_111_33.raw.json) | 19.2310346401 | 19.662400674388 | 48.108801379446 | 4.058534442258 | PASS |
| [15_95_27](receipts/15_95_27.raw.json) | 8.90781372189e-12 | 13.404851442541 | 46.968912604053 | 3.914911999997 | Continuous |
| [15_95_27_high](receipts/15_95_27_high.raw.json) | 4.96623930167e-12 | 13.311980056869 | 47.044802410283 | 3.914912000000 | Continuous |
| [old15_95_27](receipts/old15_95_27.raw.json) | 19.3853693403 | 19.993577377930 | 48.045005436143 | 4.059779136147 | PASS |

The old45 and old48 controls are the selected #146 tables. The 12/111/33 and 15/95/27 checkpoints are local job_04db inputs. The lower-error high variant is used for each. The job_04db controls are historical.

### Three-pass results

The standard RTX schedule used 220 initial stages and 112 L-BFGS steps in early stages. Both relocks used 38 stages with up to 56 steps before the final weight solve.

| Checkpoint | e₁ | e₂ | λ_eff | E_gap | Gate |
|---|---:|---:|---:|---:|---|
| [9_127_45_p1_before](receipts/9_127_45_p1_before.raw.json) | 18.0890611578 | 21.570127455214 | 48.360125706902 | 4.059411992759 | FAIL |
| [9_127_45_p2_before](receipts/9_127_45_p2_before.raw.json) | 17.4641239827 | 21.628083409000 | 48.329140576317 | 4.055780418348 | FAIL |
| [9_127_45_p3_before](receipts/9_127_45_p3_before.raw.json) | 18.3710311542 | 21.647819742637 | 48.341288867832 | 4.058880152574 | FAIL |
| [9_127_48_p1_before](receipts/9_127_48_p1_before.raw.json) | 17.1651333973 | 20.624183670321 | 48.322750140479 | 4.058719944744 | FAIL |
| [9_127_48_p2_before](receipts/9_127_48_p2_before.raw.json) | 16.8459818888 | 20.646211612833 | 48.306821853365 | 4.057851851543 | FAIL |
| [9_127_48_p3_before](receipts/9_127_48_p3_before.raw.json) | 17.1905867527 | 20.675585927231 | 48.325237443250 | 4.061889206416 | FAIL |
| [12_111_33_p1_before](receipts/12_111_33_p1_before.raw.json) | 17.9974785557 | 20.791593709428 | 48.345578655634 | 4.057617585626 | FAIL |
| [12_111_33_p2_before](receipts/12_111_33_p2_before.raw.json) | 18.3733155246 | 20.794633060965 | 48.342100283231 | 4.058430597881 | FAIL |
| [12_111_33_p3_before](receipts/12_111_33_p3_before.raw.json) | 18.7462224106 | 20.795658356236 | 48.344415989424 | 4.059420500966 | FAIL |
| [budget_9_127_48_p1_before](receipts/budget_9_127_48_p1_before.raw.json) | 17.2878989604 | 19.990275249406 | 48.372028803985 | 4.067698398154 | PASS |
| [budget_9_127_48_p2_before](receipts/budget_9_127_48_p2_before.raw.json) | 18.426183268 | 19.993371814241 | 48.331482354773 | 4.061066799666 | PASS |
| [budget_9_127_48_p3_before](receipts/budget_9_127_48_p3_before.raw.json) | 16.9052387348 | 19.993386632677 | 48.355359831490 | 4.065142688774 | PASS |
| [budget_9_127_45_p1_before](receipts/budget_9_127_45_p1_before.raw.json) | 17.5580943148 | 20.728000479434 | 48.356585132765 | 4.056215928071 | FAIL |
| [budget_9_127_45_p2_before](receipts/budget_9_127_45_p2_before.raw.json) | 17.8127607128 | 20.730767794405 | 48.364804772133 | 4.057477680006 | FAIL |
| [budget_9_127_45_p3_before](receipts/budget_9_127_45_p3_before.raw.json) | 16.8208193897 | 20.735360943473 | 48.367789524474 | 4.058364879395 | FAIL |

| Shape and pass | e₂ − continuous | e₂² − continuous² | Δe₂ vs old | Δe₂² vs old | Δe₂ vs previous pass |
|---|---:|---:|---:|---:|---:|
| 9_127_45_p1 | +7.797915444 | +275.596574755 | +0.676050394 | +28.707942213 | — |
| 9_127_45_p2 | +7.855871398 | +278.100168267 | +0.734006348 | +31.211535725 | +0.057955954 |
| 9_127_45_p3 | +7.875607732 | +278.954275930 | +0.753742682 | +32.065643388 | +0.019736334 |
| 9_127_48_p1 | +8.035943929 | +266.893172284 | +0.372978894 | +15.245657164 | — |
| 9_127_48_p2 | +8.057971872 | +267.802274179 | +0.395006836 | +16.154759058 | +0.022027943 |
| 9_127_48_p3 | +8.087346186 | +269.016073651 | +0.424381151 | +17.368558531 | +0.029374314 |
| 12_111_33_p1 | +7.249558354 | +248.903647417 | +1.129193035 | +45.680368698 | — |
| 12_111_33_p2 | +7.252597706 | +249.030042579 | +1.132232387 | +45.806763860 | +0.003039352 |
| 12_111_33_p3 | +7.253623001 | +249.072684909 | +1.133257682 | +45.849406189 | +0.001025295 |
| budget_9_127_48_p1 | +7.402035508 | +241.147324764 | -0.260929527 | -10.500190357 | — |
| budget_9_127_48_p2 | +7.405132073 | +241.271136720 | -0.257832962 | -10.376378401 | +0.003096565 |
| budget_9_127_48_p3 | +7.405146891 | +241.271729261 | -0.257818144 | -10.375785860 | +0.000014818 |
| budget_9_127_45_p1 | +6.955788468 | +239.976180196 | -0.166076581 | -6.912452346 | — |
| budget_9_127_45_p2 | +6.958555783 | +240.090909666 | -0.163309266 | -6.797722876 | +0.002767315 |
| budget_9_127_45_p3 | +6.963148932 | +240.281369777 | -0.158716117 | -6.607262766 | +0.004593149 |

Negative deltas are improvements. Units are mHa and mHa². Comparisons are endpoint differences across complete workflows.

The budget runs restore #146’s 320 first-pass stages, 200 L-BFGS steps per early stage for 48 copies or 240 for 45, 640 final steps, eight 5×84 StageLM calls, up to 29 grid sweeps and 260 annealing rounds. The repaired solver and postprocessing remain different.

The repaired lock uses β = 2e−7 locally, AIM = 3.914904, exact floor/ceil quadratic selection, per-stage Schur updates, guide gradient and positive-semidefinite guide curvature in StageLM. Passes 2 and 3 reopen 18% and 20% by freeze cost. Each uses exact rank-constrained W block minimization, StageLM, L-BFGS and progressive refreezing. Raw endpoints are checked before gap retraction. The winning trial per pass prioritizes passing chemistry, then the smaller excess and e₂.

### Co-training trials on ten followers

The budget trials start from the best newly passing raw table at 9/127/48. Each applies the joint syndrome projection then two constrained unlock/relock passes. The before row precedes gap retraction. The joint row includes retraction and coupled refitting.

The control12 trials use the historical job_04db passing table at 12/111/33 with β = 2.5e−7.

| Checkpoint | e₁ | e₂ | λ_eff | E_gap | Gate |
|---|---:|---:|---:|---:|---|
| [budget_9_127_48_m23_before](receipts/budget_9_127_48_m23_before.raw.json) | 83.5745320737 | 29.756594026681 | 48.540905588672 | 4.066897068060 | FAIL |
| [budget_9_127_48_m23_joint](receipts/budget_9_127_48_m23_joint.raw.json) | 62.9333169581 | 57.728420102803 | 50.775902763065 | 3.914903999997 | FAIL |
| [budget_9_127_48_m24_before](receipts/budget_9_127_48_m24_before.raw.json) | 78.2321719789 | 29.879392139522 | 48.446672671787 | 4.043965101759 | FAIL |
| [budget_9_127_48_m24_joint](receipts/budget_9_127_48_m24_joint.raw.json) | 58.5418126969 | 59.297607833649 | 51.452057176904 | 3.914903999997 | FAIL |
| [control12_m23_before](receipts/control12_m23_before.raw.json) | 91.6503291633 | 34.520878303926 | 48.268992999238 | 4.048092305286 | FAIL |
| [control12_m23_joint](receipts/control12_m23_joint.raw.json) | 66.5845287023 | 92.823369980127 | 51.797770968546 | 3.914904000001 | FAIL |
| [control12_m24_before](receipts/control12_m24_before.raw.json) | 93.2154761646 | 35.553765668477 | 48.299768485820 | 4.050791485963 | FAIL |
| [control12_m24_joint](receipts/control12_m24_joint.raw.json) | 67.7614068432 | 84.611946765744 | 51.338452066373 | 3.914904000001 | FAIL |

### VERIFIED CPU diagnostic only

Reduced schedule with the #159 CPU residual, a damped angular Gauss–Newton solve and the repaired rounding and reopening rules. The 24 × 6 initial and 8 × 4 relock schedules use a pure two-body target. These endpoints are separate from the RTX results.

| Checkpoint | e₁ | e₂ | λ_eff | E_gap | Gate |
|---|---:|---:|---:|---:|---|
| [cpu_9_127_45_p1](receipts/cpu_9_127_45_p1.raw.json) | 17.7164537497 | 41.006320531794 | 48.902260406288 | 4.087358224046 | FAIL |
| [cpu_9_127_45_p2](receipts/cpu_9_127_45_p2.raw.json) | 17.284299176 | 43.468151852539 | 49.154833959942 | 4.097868508219 | FAIL |
| [cpu_9_127_45_p3](receipts/cpu_9_127_45_p3.raw.json) | 19.5030193487 | 42.885846217617 | 49.192468818910 | 4.105954490988 | FAIL |
| [cpu_9_127_48_p1](receipts/cpu_9_127_48_p1.raw.json) | 18.0949421309 | 40.592652471392 | 49.032505481378 | 4.089298388259 | FAIL |
| [cpu_9_127_48_p2](receipts/cpu_9_127_48_p2.raw.json) | 18.5509122395 | 42.308086426182 | 49.393757078416 | 4.104834304162 | FAIL |
| [cpu_9_127_48_p3](receipts/cpu_9_127_48_p3.raw.json) | 17.2605831274 | 41.866178382465 | 49.389919314394 | 4.105562339642 | FAIL |
| [cpu_12_111_33_p1](receipts/cpu_12_111_33_p1.raw.json) | 18.4075600097 | 41.141657270495 | 48.830747246100 | 4.089782847517 | FAIL |
| [cpu_12_111_33_p2](receipts/cpu_12_111_33_p2.raw.json) | 19.6151016574 | 43.445007661610 | 49.030668733402 | 4.096339980268 | FAIL |
| [cpu_12_111_33_p3](receipts/cpu_12_111_33_p3.raw.json) | 19.0191058642 | 42.499681310730 | 49.034209971004 | 4.101484711671 | FAIL |

| CPU shape and pass | Δe₂ vs old, mHa | Δe₂² vs old, mHa² | Tax, mHa | Tax, mHa² |
|---|---:|---:|---:|---:|
| cpu_9_127_45_p1 | +20.112243471 | +1244.955867335 | +27.234108521 | +1491.844499877 |
| cpu_9_127_45_p2 | +22.574074792 | +1452.917769254 | +29.695939841 | +1699.806401796 |
| cpu_9_127_45_p3 | +21.991769157 | +1402.633349579 | +29.113634206 | +1649.521982122 |
| cpu_9_127_48_p1 | +20.341447695 | +1237.652139760 | +28.004412730 | +1489.299654880 |
| cpu_9_127_48_p2 | +22.056881650 | +1379.862882142 | +29.719846685 | +1631.510397262 |
| cpu_9_127_48_p3 | +21.614973606 | +1342.665597449 | +29.277938641 | +1594.313112569 |
| cpu_12_111_33_p1 | +21.479256596 | +1306.025962683 | +27.599621915 | +1509.249241402 |
| cpu_12_111_33_p2 | +23.782606987 | +1500.858690437 | +29.902972306 | +1704.081969157 |
| cpu_12_111_33_p3 | +22.837280636 | +1419.612911233 | +28.957645956 | +1622.836189953 |

### Fixed-word gap ablation

| Checkpoint | e₁ | e₂ | λ_eff | E_gap | Gate |
|---|---:|---:|---:|---:|---|
| [bcd_old45_before](receipts/bcd_old45_before.raw.json) | 19.2667167468 | 20.846074396814 | 47.935063842156 | 4.054667372486 | FAIL |
| [bcd_old45_retract](receipts/bcd_old45_retract.raw.json) | 19.2667167468 | 20.989667677524 | 47.100919835358 | 3.914904000001 | FAIL |
| [bcd_old48_before](receipts/bcd_old48_before.raw.json) | 19.1244633505 | 20.201692625355 | 47.987505307945 | 4.053537472824 | FAIL |
| [bcd_old48_retract](receipts/bcd_old48_retract.raw.json) | 19.1244633505 | 20.347675097725 | 47.158951959448 | 3.914904000001 | FAIL |

These independent CPU controls hold the #146 directions fixed, apply 24 pure W block sweeps and one-body offset correction, then replay before and after the gap retraction. They do not measure unlocking.

### Independent CPU relocks from #146

These start from the pure W refits above. Two shorter relocks reopen 18% and 20% of directions. A higher-error proposal is recorded but not retained.

| Checkpoint | e₁ | e₂ | λ_eff | E_gap | Gate |
|---|---:|---:|---:|---:|---|
| [warm_old45_p2](receipts/warm_old45_p2.raw.json) | 18.3459850497 | 20.857809058730 | 47.996695358438 | 4.057635760873 | FAIL |
| [warm_old45_p3](receipts/warm_old45_p3.raw.json) | 19.5438240051 | 20.994211949806 | 48.067353538337 | 4.067008235968 | FAIL |
| [warm_old48_p2](receipts/warm_old48_p2.raw.json) | 19.2039392962 | 20.234391936274 | 48.200524021544 | 4.062329591739 | FAIL |
| [warm_old48_p3](receipts/warm_old48_p3.raw.json) | 20.3908059541 | 20.346474863428 | 48.085268399058 | 4.063960805470 | FAIL |

## VERIFIED circuit tests on projected words

These are structural pilots on #146 words, independent of the chemistry trials. No chemistry or score is inferred from them. Every B5–B14 transition has 15 active masks. Rank alone does not enforce L=12.

- m=23, B5 at 233.00 expected CCX, 64 shots per direction and address, 15-loader total 3569.00 expected CCX per pass.
- m=24, B5 at 235.50 expected CCX, 64 shots per direction and address, 15-loader total 3627.50 expected CCX per pass.

The same pilot words were also replayed with 24 pure W block sweeps and one-body offset adjustment. This is a fixed-word control.

| Checkpoint | e₁ | e₂ | λ_eff | E_gap | Gate |
|---|---:|---:|---:|---:|---|
| [pilot23](receipts/pilot23.raw.json) | 389.284630126 | 60.756215898849 | 52.207316394778 | 4.359562270100 | FAIL |
| [pilot24](receipts/pilot24.raw.json) | 240.098504488 | 57.050781402738 | 51.863728362565 | 4.333758282159 | FAIL |

- [m=23 manifest](family23/compile_manifest.json). PROJECTED score at hypothetical λ_eff = 46.94, 262,271,617.20. The pilot fails chemistry.
- [m=24 manifest](family24/compile_manifest.json). PROJECTED score at hypothetical λ_eff = 46.94, 264,495,869.10. The pilot fails chemistry.

## Resources and reproducibility

- Peak logged PyTorch reservation 1362.0 MiB. Per-worker allocator ceiling 1,540 MiB. TF32 disabled, FP32 products with FP64 anchors and acceptance checks.
- GPU worker peak RSS 1,022,373,888 bytes. Raw helper peak RSS 211,824,640 bytes. Compiler peak RSS 220,000,256 bytes.
- Device initially at 0 MiB. An external process interrupted the first 20/63/22 attempt. The device-wide peak in the active-worker log was 2439 MiB including external usage. The worker stopped without affecting that process. A second conflict interrupted 12/111/33. Execution resumed from its saved stage-90 checkpoint after a fresh 0 MiB check.
- Final 0 MiB confirmed in logs/final-nvidia-smi.txt.
- [Three-worker A100 queue](job_04df_v10_a100_v9lock_repaired_gentle_m24_sub235m.py) embeds sources, seeds and tree inputs, uses β = 2.5e−7 and tries both ten-follower designs. CPU smoke exercises extraction, source compilation, seed shapes and actual parity projection. No A100 execution or upload.
- Windows entry point [run164.ps1](run164.ps1) uses the RTX virtual environment, this work directory and the read-only official verifier. The #159 compiler and guard are local copies to keep writes here. See [results.json](results.json) for exact trials, input pins and resource receipts.
- [Operator checks](logs/test_lock.log) exercised both rounding modes. The finite-difference absolute errors for the guide gradient and curvature were 9.18e−10 and 8.23e−6. [Packed input check](logs/packed.log) found a maximum absolute difference of 1.39e−17 against the raw reconstruction.
- [Reproduction notes](REPRODUCE.md) cover source provenance, the queue, the longer runs and the separate CPU controls.
- Raw FCIDUMP SHA-256 e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd.
