<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo V9 #114 · structured loader feasibility

**KILL for these short CPU fits. No sub-200M seed.** Both error limits are 20 mHa. This is a fixed-shift chemistry screen with explicit integer words for the discrete experiments. No loader was synthesized, no grader run, no upload made. The numerical minima over a fixed projector span below are conditional. A better learned dictionary or a different binary code can change them.

With 1,184 distinct projectors, further orbital recovery gave **83.918765 mHa** at 15/95/29, **93.977731 mHa** at 24/63/24.

With all 15 L12 locks and full physical gradients, e₂ was 152.437329 mHa on 15/95/29 and 171.183871 mHa on the 24/63/24 control. The lowest e₂ across all seven-bit bank experiments was **166.650671 mHa**. The all-15 L12 trials with mixed output rank 16 reached **714.526198 mHa** at best.

## The score arithmetic

For one pass P the score is λ_eff Q (T + 2P). At 24/63/24, 15 × 183 = 2,745, five gates over the supplied budget. This price needs λ_eff < 46.824371149. At 46.86 the score would be 200.152181M. A lower bound near 46.78618 alone therefore does not rule it out.

The published #85 183 was a rank-16, L12 transition on 1,473 addresses. It was not an all-15 price on 1,588 addresses. At rank 30 the ordinary paired-write construction for 12 low functions already uses 180 writes before building low and high functions. #108’s 153 follower additionally needs low/output structure. Bank equality alone does not provide it. Cache synthesis, pure-high spill, one-body exception gates and cleanup still have to fit.

|Shape|Q|T outside loaders|P max at 46.86|P max at 46.95|Unrestricted rank-RC PSD error|
|---|---:|---:|---:|---:|---:|
|15/95/29|405|5751|2393|2383|2.730975|
|24/63/24|390|5462|2740|2730|0.640356|
|24/63/20|389|5020|2975|2965|1.629534|
|28/63/20|390|5390|2776|2766|0.727074|
|28/47/18|389|4569|3201|3190|1.244159|

## 1 and 3 · Shared projectors from the first training step

K counts full two-body donor banks in this table. Empty high addresses are free. The first 76 rows straddle h=4. Recipients include its last four slots and the ragged last bank, unless a partial donor is specified. We chose slots within each rho, moved weights with their vectors and paired whole banks at the same low index across different groups. Every donor and its copies share an orbital variable throughout training. Recipient weights start at zero and can then diverge. Exact zero without a refit is reported only when C is unchanged. For 1,105 and 1,112 vectors the two partial boundary banks together contribute 1 or 8 additional unique rows beyond K=69. These are separate slot-count tests. They do not prove an affine-inclusive dimension of 69. The full-bank cases below use the explicitly measured number of distinct rows.

|Shape|K|Distinct|All PSD in span|Rank RC in span|Initial grouped refit|After joint training|
|---|---:|---:|---:|---:|---:|---:|
|15/95/29|65|1040|69.205317|69.239778|431.849692|242.253852|
|15/95/29|69 + partial|1105|47.905465|47.958450|359.053558|178.226192|
|15/95/29|70|1120|46.010302|46.066237|342.076262|169.357367|
|15/95/29|74|1184|39.570483|39.639288|304.584290|152.776290|
|15/95/29|75|1200|37.800234|37.873178|295.324162|146.018827|
|15/95/29|78|1248|32.113646|32.202249|218.441007|121.914344|
|15/95/29|80|1280|26.670958|26.779836|176.925830|99.832529|
|24/63/20|60|960|82.763325|82.770700|571.797353|302.501706|
|24/63/20|65|1040|75.655892|75.665287|532.813099|272.541862|
|24/63/20|70|1120|64.636702|64.649204|509.494319|259.488393|
|24/63/20|72|1152|61.748248|61.761889|505.099767|253.957102|
|24/63/24|65|1040|75.860009|75.860722|530.031688|268.207995|
|24/63/24|69 + partial|1112|65.884233|65.885220|471.011677|240.830560|
|24/63/24|70|1120|64.640505|64.641538|506.871738|255.026828|
|24/63/24|74|1184|39.447927|39.449896|343.778215|169.148395|
|24/63/24|75|1200|45.633013|45.634785|308.120219|162.670879|
|24/63/24|78|1248|35.721264|35.723730|225.898497|125.217399|
|24/63/24|80|1280|34.784801|34.787446|222.741778|126.285034|
|28/47/18|60|960|108.001535|108.004059|943.425477|511.640226|
|28/47/18|65|1040|94.307981|94.311555|848.749691|446.328011|
|28/47/18|70|1120|85.512666|85.517206|856.232507|414.755210|
|28/47/18|72|1152|83.727800|83.732601|829.419819|404.280716|
|28/63/20|60|960|108.239287|108.239702|779.252893|356.695772|
|28/63/20|65|1040|79.314985|79.315779|514.658889|259.015733|
|28/63/20|70|1120|67.917036|67.918224|443.868365|233.668899|
|28/63/20|72|1152|61.554144|61.555577|409.054577|208.178002|

For a fixed dictionary form the packed rank-one projectors P and an orthonormal row basis V. The best globally mixed PSD rank-s squared error is ||M||² − Σ max(λᵢ(VMVᵀ),0)² over the top s eigenvalues. Taking the full span or s=RC gives the two exact numerical relaxations above. They are lower bounds only while those orbital directions are fixed. The unrestricted PSD column in the cost table drops even this span constraint. None of these relaxations requires a seven-bit Givens chart.

For the grouped search, whiten each Pᵣ via Cholesky, subtract all other groups, and diagonalize the projected residual. Its largest C positive eigenpairs solve that block exactly. Eight Gauss–Seidel sweeps precede and follow nine preconditioned limited-memory quasi-Newton trials on tied orbitals and independent W. Each shared orbital receives its summed gradient. Full packed FP64 residuals determine acceptance. The 15-group run starts from #106 margin vectors. The 24-group runs start from #105. C=20 truncates the local covariances. R=28 adds four random frames at B=63, or uses held-out rows from the 24 groups at B=47. These are short local fits with unequal initialization quality. There is no global optimality claim.

Extended K=74, 15/95/29. Two further cycles of 21 orbital trials plus ten conditional sweeps obtained 83.918765 grouped and 26.511600 / 26.611818 unrestricted / rank-RC in that new span.

Extended K=74, 24/63/24. Two further cycles of 21 orbital trials plus ten conditional sweeps obtained 93.977731 grouped and 24.878545 / 24.881426 unrestricted / rank-RC in that new span.

## Exact GF(2) closure on 15/95/29

For H=94 impose H−K+1 disjoint bank pairs separated by XOR 16. The additional prefix variant uses XOR 96 instead, with X[h]=X[h XOR 96] XOR X[32] XOR X[64] for every h≥K. All three of these physical banks precede K, including at K=65. The identity holds including the 76 original rows. For all pairs the pointwise XOR is the same 16×75 mask. Equal differences give H−K independent linear equations. They preserve every affine high-address function, including the constant. Thus every transition lies in a shared subspace of dimension at most K, even after including the eight affine directions. The zero-mask case is exact aliasing. The nonzero case changes the low bit of column 73 everywhere and of column 74 at odd low addresses, in zero-based indexing. The joint case also enforces the three L12 checks. Every run restores the original first 76 words as explicit exceptions. The table shows ranks before exceptions, checked on the padded truth table. These are legal linear subspaces and do not assert that #108’s particular static high-product generator realizes them for the same cost.

|Family|K|Max bank + affine rank|Max output rank|Distinct two-body words|After W refit e₂|Final e₁ / e₂|
|---|---:|---:|---:|---:|---:|---:|
|alias|65|65|30|1024|434.685806|1010.770270 / 360.250606|
|alias|70|70|30|1104|357.879414|747.899185 / 288.488182|
|alias|75|75|30|1184|312.072240|647.949810 / 258.555655|
|alias|80|80|30|1264|191.708703|339.134710 / 166.650671|
|joint|65|65|30|1425|1486.078070|2917.779715 / 962.972542|
|joint|70|70|30|1425|1410.472056|2700.241283 / 898.178401|
|joint|75|75|30|1425|1341.407680|2536.318372 / 850.382434|
|joint|80|80|30|1425|1258.049951|2466.475810 / 797.014053|
|prefix|65|65|30|1425|595.570494|1423.381582 / 482.771502|
|prefix|70|70|30|1425|421.167592|900.647299 / 364.709172|
|prefix|75|75|30|1425|356.464420|539.638405 / 300.022531|
|prefix|80|80|30|1425|302.940758|396.376939 / 254.257920|
|xor|65|65|30|1425|434.836968|902.126297 / 348.761249|
|xor|70|70|30|1425|358.133439|831.180100 / 284.513016|
|xor|74|74|30|1425|317.278302|730.472225 / 262.692466|
|xor|75|75|30|1425|312.210301|623.873850 / 259.884924|
|xor|78|78|30|1425|229.050759|436.489344 / 200.575803|
|xor|80|80|30|1425|191.714079|337.796025 / 168.186843|

All 15 batches use the same donor relation. Ten conditional PSD sweeps precede four discrete rounds, then eight more sweeps. The shifted models reopen the first 73 columns, preserving the shift. The joint case also reprojects the L12 checks. The K-only and K+L12 tables are separate from the rank-16 experiments. No untested compiler assumption can turn a failed chemical fit into a pass.

## 2 · Depth scaling for L12

Each cell is **e₁ / e₂ in mHa** measured on decoded seven-bit words. The #106 15/95/29 input reproduces 19.879315 / 19.256476. #105 24/63/24 is continuous, with e₂ 13.471875. Signed rounding on the #106 15-group tree plus two free recovery cycles yielded 298.838893 / 135.118917 before locking. Its high error confounds the direct 24-group curve. The supplemental #106 b2joint_3 control is a separate seven-bit continuation of the #105 24-group data with its own tree. It starts at 19.908398 / 22.663115. A dash denotes an unrun control.

|Locked suffix|15/95/29 margin|24/63/24 direct|24/63/24 control|
|---:|---:|---:|---:|
|2|32.002854 / 20.503048|247.666325 / 123.755927|26.874368 / 23.884211|
|3|54.383981 / 24.636580|242.304717 / 122.412364|—|
|4|57.074132 / 25.314877|237.564344 / 120.932539|44.257959 / 26.749993|
|5|70.101417 / 28.380785|239.593530 / 119.544221|—|
|6|66.596060 / 28.683605|228.870442 / 118.016762|64.852522 / 31.404552|
|7|74.972427 / 30.504272|224.790545 / 116.830308|—|
|8|84.272137 / 33.564318|231.943184 / 116.557557|83.987003 / 36.874814|
|9|93.390152 / 36.330459|266.392405 / 117.685072|—|
|10|105.855291 / 39.687949|276.207431 / 117.540094|159.676925 / 49.319175|
|11|110.341336 / 42.081675|290.721558 / 123.710748|—|
|12|152.333222 / 53.864218|338.606920 / 127.064357|241.155537 / 64.020295|
|13|178.455057 / 61.314980|398.740651 / 132.784132|—|
|14|270.807815 / 92.760716|289.999354 / 144.184047|—|
|15|465.292450 / 172.974184|742.943922 / 236.608663|303.416011 / 171.183871|

### Rank-16 product code

|Depth|15/95/29 margin|24/63/24 direct|24/63/24 control|
|---:|---:|---:|---:|
|2|84.485048 / 28.690178|271.892806 / 127.763440|—|
|8|305.189884 / 103.002298|436.584925 / 180.586401|—|
|15|2934.472093 / 714.526198|3106.432837 / 868.389845|3012.728514 / 826.149831|

At 15 locks we also recomputed the full molecular gradient on each of three fractional parity steps, before constrained integer updates. The 15-group L12-only run reached 346.393008 / 152.437329. The 24-group controls at depth 15 above include this stronger relaxation. These trials start from the supplied checkpoint family. The structured optimizer acts from its first update. They do not duplicate an entire cold-start GPU trajectory.

Each depth has one shared permutation across all its locked nodes, restricted to the one-body sector and individual rho sectors. Positions with high curvature are first offered the four unconstrained low labels. Then 17,000 sector-local swap proposals are priced jointly. Signed six-bit bins use bit 6 equal to bit 5. Smooth cubic interpolation between adjacent bit signs gives a differentiable product-parity penalty. Five bounded steps use a local curvature model in the main sweep. For each of the disjoint low-address sets {0,1,8,9}, {2,3,10,11}, {4,5,12,13}, min-plus XOR convolution finds the exact best four-word repair for every possible syndrome under the quadratic price. A suffix of k<15 locks has k+1 nodes sharing one syndrome. At k=15 the zero incoming word forces zero syndrome. That extra condition may contribute to the jump at full depth. Incomplete checks containing a free tail word can always be completed.

The unrestricted output sweep typically has mixed rank 30. The additional rank-16 subcode permits 4,3,3,3,3 independent bits in the five lanes. A binary linear hash per lane fixes a separable row and node syndrome. This differs from #85’s optimized dense output basis. Integer training alternates exact conditional W fits with projected coordinate proposals from the full residual gradient. Each proposed batch is evaluated against the molecular objective, with backoff after an increase. Initial and final PSD sweeps number eight and six in the main curve. Four integer rounds are used. The supplemental molecular relaxation uses six integer rounds. Offsets start at −Yd, followed by up to five damped least-squares updates on the one-body error with recomputed eigensystem and Hungarian assignment. The search prioritizes e₂. It does not impose a gap retraction or a copy rotation to lower λ. The large e₁, gaps and normalizations are properties of these fits. None supplies a global lower bound.

## Reproduction and limits

All 89 trained states were structurally rechecked. For 31 selected states the official vector or projector kernels and an independent Gram identity reproduced e₁ within 9.09e-13 mHa and e₂ within 4.95e-09 mHa. This checks the cached molecular calculation without reparsing the raw FCIDUMP.

A separate zero-weight control freezes every recipient weight at zero on the primary K=74 orbital dictionaries and solves ten conditional PSD sweeps on the remaining slots. It gives 280.114831 mHa at 15/95/29 and 291.991163 mHa at 24/63/24.

For the ordinary K=74 alias layouts, adjoining the free affine high-address functions to the 74 donor indicators yields dimension 81 at 15/95 and 81 at 24/63 under the tested padding. The first four one-body banks were extended with the label of h=4. This dimension counts a sufficient span, not a gate lower bound. The independent GF(2) experiments above explicitly avoid that overhead.

The FP64 array M is opened with read-only mmap and off-diagonal entries scaled by √2. Full residuals are accumulated in 192-row tiles. All stored errors use the fixed context and actual vectors or words, not the parity loss. Results include unsuccessful trials, per-iteration traces, input and artifact SHA-256 values and peak working sets. All .npz outputs here are diagnostic states, not submissions. Use a fresh copy of the scripts and C source in the same directory hierarchy if rerunning. The aliases and lock scripts skip finished cases.

Windows native CPU, one thread per BLAS/OpenMP library, CUDA device list empty. The numerical process has a hard working-set maximum of 255,000,000 bytes rounded to pages. Highest measured peak **255,000,576 bytes**. Processes ran serially. No other workload was changed.

~~~powershell
$env:TMP=$PWD.Path
$env:TEMP=$PWD.Path
$env:CUDA_VISIBLE_DEVICES=""
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
gcc -O3 -march=native -shared quad.c -o quad.dll
python -B core.py
python -B alias.py
python -B run.py
python -B banks.py
python -B control.py
python -B check.py
python -B report.py
~~~
