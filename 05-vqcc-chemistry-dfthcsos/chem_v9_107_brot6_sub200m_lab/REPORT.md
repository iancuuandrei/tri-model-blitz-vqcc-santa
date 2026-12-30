<!-- SPDX-License-Identifier: Apache-2.0 -->
# Native six-bit FeMoCo search · #107

**HOLD. Neither gate fired.** At D = 1,920 a native six-bit tree achieved **19.43006879 mHa** unrestricted. That is 2.56993 mHa below the proposed KILL threshold and 5.43007 mHa above the GO threshold. No tested cost-compatible group assignment reached 25 mHa. There is no verified score.

A one-group PSD construction gives **19.43406115 mHa** against the raw packaged integrals. Its shape is 1 / 1920 / 640. At J = 5 the official T_nl is 82,594 and Q is 475. At assumed λ_eff = 47 even zero loader cost projects to 1843.911M. This is a geometric witness only. The one-body table, offsets, SOS gap, normalization, circuits and official submission were outside this witness. The previous one-body observation on a different tree cannot be combined with it without retesting.

## Integral and witness checks

- [swap_psd.npz](swap_psd.npz) contains words2 (1920 × 75, integer 0…31), tree_edges (75 × 2), bits = 6 and w_b_rho_c (1 × 1920 × 640). SHA-256 `af5a441fdce16ff31a2bab2c817a131d8e7045e5d12bee79550e8fdfb5dd6a59`.
- [swap.npz](swap.npz) is the corresponding two-body word table. SHA-256 `68167db2e9c5952f00167a7a8707d12eabc3a9dc73407cbd150a9367de6d694d`. The best table has rank 1,920. Its largest absolute orthonormality defect was 3.16e-14.
- [witness.py](witness.py) projects the leading 640 positive eigenmodes scaled by their square roots via least squares. The resulting signed real factors give PSD covariance. After the packed residual passed 22 mHa, the official decoder and fixed-shift loader were used with an independent, low-memory raw pair replay. The packaged FCIDUMP passed the official hash check. All 4,282,201 two-electron records were reduced into symmetric pairs with float32 rounding and fixed shifts. Both the largest matrix discrepancy and decoder discrepancy were zero. Full residuals are streamed in blocks. This did not invoke the full submission verifier.
- Input M SHA-256 `2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e`. Context SHA-256 `187b9b05959e58025ad0fe229fcb65898e440381f77fe4f4fa36ed9469054c30`. [Raw receipt](swap_psd_raw.json) and [input receipt](inputs.json).

## Exact resource scan and conditional projections

[atlas.csv](atlas.csv) covers all 11,397 requested integer tuples. [pareto.csv](pareto.csv) contains 474 nondominated rows when maximizing D and RC and minimizing the projected score. [atlas_brot6.py](atlas_brot6.py) calls unmodified SpinFreeData_V1 with N = 76, χ = 10, β = 6. Source SHA-256 `7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da`. A = 76 + RB. T_nl includes both prep directions plus 1,650 Givens Toffolis. For every scanned point the verifier's prep temporary allocation covers any valid loader. Hence Q is the two persistent prep counts plus 6J plus the larger prep temporary count.

The claim that k₂ is always 4 needs a qualification. For B = 15 the inner Toffoli method caps it at 3. Its qubit method retains 4. Both are tabulated. No adjustment to the supplied model was made.

For target S and λ_eff = L, the maximum integer CCX/pass is ceil((S/(LQ) − T_nl)/2) − 1. Every strict boundary was checked on both sides at L = 47 and 48. Actual scored λ_eff depends on the submitted chemistry. The tables here assume **47**, J = 5 and r = 25. For the other J values the CSV provides both the fixed r = 25 sensitivity and natural r = 5J. At J = 4 a 25-bit payload is hypothetical.

The projected CCX per loader uses a 3+8 split, ceil(A/8) − 9 high products, 4 low products, ceil(7r/2) paired writes and a 3-gate allowance. Multiply by ceil(75/J) for a pass. Padding the last batch still unloads the preceding one. The unmodified model determines resources, while this loading formula is a scenario. For a check on scale, [calibrate.py](calibrate.py) counted static CCX opcodes in four external #103 r = 30 synthetic samples. At A = 1,501 and 1,588 the model gives 291 and 302 versus observed 283/299 and 295/338 for carrier/strict. No r = 25 circuits were synthesized. Of the 3,799 J = 5 rows, 597 project below 200M and 84 below 175M. Adding 36 CCX to each loader leaves 182 and 0 respectively. Active width is an upper bound after angle canonicalization, and savings are compiler-dependent.

### Five lowest projected scores at J = 5

|R / B / C|A|T_nl|Q|Max <200M|Max <180M|Max <175M|Proxy/pass|Proxy M|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|67 / 15 / 5|1081|3023|346|4637|4022|3869|3330|157.465|
|68 / 15 / 5|1096|3035|346|4631|4016|3863|3345|158.148|
|69 / 15 / 5|1111|3050|346|4624|4009|3855|3375|159.368|
|67 / 15 / 6|1081|3195|346|4551|3936|3783|3330|160.262|
|70 / 15 / 5|1126|3062|346|4618|4003|3849|3405|160.538|

### Lowest projections for five different B values

|R / B / C|A|T_nl|Q|Max <200M|Max <180M|Max <175M|Proxy/pass|Proxy M|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|67 / 15 / 5|1081|3023|346|4637|4022|3869|3330|157.465|
|44 / 23 / 7|1088|3130|364|4280|3695|3549|3330|167.487|
|33 / 31 / 10|1099|3220|364|4235|3650|3504|3360|170.054|
|22 / 47 / 14|1110|3540|381|3814|3255|3116|3375|184.263|
|16 / 63 / 19|1084|3861|381|3653|3095|2955|3330|188.400|

### Requested chemistry examples and larger controls

|R / B / C|A|T_nl|Q|Max <200M|Max <180M|Max <175M|Proxy/pass|Proxy M|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|36 / 31 / 18|1192|4030|367|3782|3202|3057|3525|191.119|
|28 / 47 / 18|1392|4269|384|3406|2852|2713|3900|217.821|
|24 / 63 / 24|1588|5162|385|2945|2392|2254|4275|248.119|
|15 / 95 / 29|1501|5451|400|2593|2061|1928|4110|257.015|
|11 / 127 / 42|1473|6635|402|1975|1445|1313|4065|278.970|
|9 / 127 / 48|1219|6358|400|2140|1608|1475|3585|254.326|
|28 / 63 / 24|1840|5585|385|2733|2181|2043|4740|272.601|
|15 / 127 / 32|1981|6793|402|1896|1366|1234|5010|317.665|

## What the searches measured

All figures below are **full** packed Frobenius errors in mHa. The projected residual for a fixed dictionary is exact up to floating-point error. It is an upper bound on the best attainable span error across dictionaries. If F contains packed projector rows, Q = chol(FFᵀ)⁻¹ F has orthonormal rows. We compute sqrt(‖M‖² − ‖Q M Qᵀ‖²). A rank-deficient control repeated one direction across groups at 9 / 127 / 48, so two-pass orthogonalization retained its 1,142 independent directions. The truncated one-sided training loss in the logs is never substituted for this error.

|D|Single-mode OMP|Joint|850 core, 6 bit|850 core, 7 bit|Best 6 bit|Table|
|---:|---:|---:|---:|---:|---:|---|
|400|1556.4323|552.6094|881.8856|881.8856|286.3104|z400|
|800|866.8121|295.3890|446.8004|446.8004|116.9355|z800|
|1143|607.3059|206.3806|144.9501|145.1121|65.3532|z1143|
|1425|468.4650|159.2627|90.5640|89.8949|42.5088|z1425|
|1512|432.6490|147.0078|79.9111|79.2865|36.9410|z1512|
|1764|345.8815|115.5805|56.7705|56.4181|25.7791|z1764|
|1920|297.8628|98.3511|46.1303|45.7972|19.4301|swap|

The two 850-core controls share an exact axis/pair prefix. Both train their tails from scratch. Matched masked pursuit with a 1,150-row core and 16 sweeps gives **20.55135** at six bits versus **17.86029** at seven bits. The best curve uses separate optimization budgets. It need not describe a single nested dictionary.

The unweighted log-log regression for the best observed errors is 70.7984 (D/1000)^−1.67553 mHa, log R² 0.97916, largest relative discrepancy 22.1%. Restricting to D ≥ 1,143 gives 92.7138 (D/1000)^−2.30644 mHa. For single-mode OMP the corresponding estimate is 646.6153 (D/1000)^−1.03504 mHa, log R² 0.98551, largest relative discrepancy 10.5%. Restricting to D ≥ 1,143 gives 745.2597 (D/1000)^−1.36600 mHa. Local exponents on the best curve are 1.292, 1.631, 1.950, 2.369, 2.334, 3.337. There is no exact universal scaling law implied by seven measurements, and no global minimum certificate.

### Four construction families and refinements

1. **Residual OMP.** [span6_solver.py](span6_solver.py) tracks a one-sided residual on 432 eigenvalue-weighted matrix modes. It selects the largest remaining mode norm, unpacks it, starts from the largest absolute eigenvector and sweeps all 64 choices per angle to maximize the absolute quadratic form. A second run applies two power steps. The projection is updated after each atom. The search over the entire discrete manifold is heuristic.
2. **Tree and joint pursuit.** For 240 leading matrix modes weight each orbital eigenvector by the squared product of mode and orbital eigenvalues. The top 3,072 terms cover 99.871% of that weight. Quantize bottom-up, propagate signs to the parent and refine a shared tree by 240 label exchanges. [joint.py](joint.py) selects residual columns and alternates the orbital eigensolve with recombination of the 400 weighted modes. Every tree is rooted at 0. No seven-bit input dictionary is used to initialize the native searches.
3. **Exact coordinate subspace plus trainable tail.** The 76 axes and selected (eᵢ+eⱼ)/√2 give the coordinate span of the diagonals and selected pairs exactly. Start with the largest pair energies. In [pursuit.py](pursuit.py) remove that span, then fit each new projector by maximizing (uᵀHu)² / ((u²)ᵀB(u²)), where B marks pairs outside the exact span. The split probabilities change affinely in cos² and [masked.cpp](masked.cpp) evaluates all 64 options. This lets a nearly redundant projector express a useful direction after the core is removed. With 1,150 core vectors and 770 tail vectors the raw hybrid gave 41.5796, masked pursuit 31.7547, 16 refits 20.5514, another 42 refits 19.5203, and ten candidate replacement rounds 19.4301. [exchange.py](exchange.py) uses inverse-Gram leave-one-out gains followed by a joint least-squares acceptance check.
4. **Group-native controls.** [native_groups.py](native_groups.py) forms pivoted Cholesky modes of the positive spectral truncation, allocates co-localized fields and searches a separate native dictionary inside each group. Five projector refits precede the conditional PSD solves. Both this and direct grouping of the span-optimized dictionaries were tested. The latter is especially costly because the exact core and its correction vectors land in different groups.

Coordinate maximizers were checked on three ordinary and three masked objectives against all 75 × 64 single-word alternatives. Each final word fits five active bits via subtree sign propagation, which leaves the projector unchanged. Each physical register is still six bits.

### Shared trees on a matched 1,150-row core

|Tree|Weighted projector loss|Final span mHa|
|---|---:|---:|
|star|0.0195004|43.63222|
|comb|0.0195291|43.80784|
|pivoted|0.0164859|43.84522|
|exchange|0.0109972|41.93329|
|balanced|0.0098537|41.45431|
|refined|0.0072188|41.57956|

The balanced tree won the matched raw hybrid test among the listed candidates. No test establishes optimality of the shared topology.

## Why the groups fail

|D|R / B / C|Best span|Signed lower bound¹|PSD fit on same table|Best grouped fit²|
|---:|---|---:|---:|---:|---:|
|1143|9 / 127 / 48|65.3532|299.2643|1131.7644|1094.0448 (local9_127_48)|
|1425|15 / 95 / 29|42.5088|232.8466|1295.4362|1036.3440 (local15_95_29)|
|1512|24 / 63 / 24|36.9410|210.9584|1990.2124|1092.1319 (local24_63_24)|
|1764|28 / 63 / 24|25.7791|165.8246|2013.1630|1047.5981 (local28_63_24)|
|1920|15 / 128 / 32|19.4301|153.7701|1208.5341|1017.6695 (local15_128_32)|

¹ [bound.py](bound.py) merges the first floor(R/2) groups into one and the rest into another, and permits arbitrary signed symmetric weights in both. Whiten both spans and rotate into principal-vector bases. Each coefficient pair then has Gram entries 1 on the diagonal and t = σᵢσⱼ off diagonal. The closed-form projection captures ‖H₂‖² plus Σ(H₁ᵢⱼ − tH₂ᵢⱼ)²/(1−t²). This yields a numerical lower bound for each tested grouping, even with unlimited copies. It does not cover regrouping or changing the tree.

² [groups.py](groups.py) whitens each group and projects the residual with that group removed onto its span. Keeping the largest C positive eigenpairs exactly minimizes that conditional block loss. The real factors may have either sign. Sweeps do not establish the joint optimum. Every fitted e₂ was independently recomputed from the explicit factors. Additional signed unconstrained conjugate-gradient diagnostics include normal residuals in [results.json](results.json) and are approximate. At D = 1,920 the 15 / 128 / 32 control is just outside the B grid. The in-grid 128 / 15 / 6 split on the best table gives 4106.0844 mHa, with a two-supergroup signed floor of 149.235904 mHa. The two cheapest J = 5 shapes 67 / 15 / 5 and 68 / 15 / 5 gave 3290.6669 and 3275.4802 mHa with group-native training. Their signed two-block floors are 329.9160 and 329.4520 mHa.

## Wave 3 decision

Keep six bits open as a representation result. Stop weight-only tuning on the measured groupings. The next experiment should use the same masked objective **within** groups, reserving exact axes and selected pair directions locally. Optimize assignment and dictionary together with the two-supergroup bound after each assignment change. Use 36 / 31 / 18 as a cost screen at 3,782 CCX/pass maximum for 200M under λ_eff = 47. Its present small-D error gives no reason to expect an immediate pass. Test 15 / 127 / 32 as a chemistry control only. Require a ≤14 mHa full span, a ≤25 mHa grouped CPU result and a compatible one-body solution on the same tree before escalation. A real submission still needs both errors ≤20 mHa, valid shift and normalization metrics, synthesized loaders and verifier replay.

## Reproduction and limits

Run [reproduce.ps1](reproduce.ps1) in this directory on the original Windows host with Python 3.13, NumPy 2.4.4, SciPy, psutil and MinGW g++ 13.2. It uses NumPy's ILP64 OpenBLAS entry points. All training is CPU-only, single threaded. Each Python worker sets a Windows hard working-set maximum of 272 MiB. Largest measured Python peak working set **218,202,112 bytes** (218.202 decimal MB) from deep.json. Source and output files stay in the lab. Only official metric/cost code and read-only input or calibration data are used externally. No GPU, WSL operations, guarded archive, uploads or submission certification.
