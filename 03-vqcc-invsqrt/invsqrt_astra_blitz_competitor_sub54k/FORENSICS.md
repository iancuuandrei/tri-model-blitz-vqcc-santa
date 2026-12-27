# What the public inverse circuit actually costs

Both circuits use 36 qubits. Costs below are expected Toffolis per shot, with separate charges for arbitrary rotations and direct T gates. I inferred the V30 stage cuts by the arithmetical changes in the gate groups. The [public structure card](analysis/v30_struct.json) explicitly leaves the stages unlabeled. Cross-cut optimizations make other attributions possible. Counts are exact for the stated zero-based half-open ranges, including the register operations in the numbering.

| Stage | V30 forward | Reverse | Expected sum | New Δ/d sum | Difference |
|---|---:|---:|---:|---:|---:|
| NORM | 46 | 37.78125 | 83.78125 | 97.5 | +13.71875 |
| ROOT | 35 | 35 | 70 | 70 | 0 |
| CENTRE | 9 | 9 | 18 | 18 | 0 |
| DIV1 | 150 | 182.5 | 332.5 | 278.5 | −54 |
| DIV2 | 121 | 120 | 241 | 261 | +20 |
| H1 | 56 | 64 | 120 | 676.5 | +556.5 |
| BM | 185 | 212.375 | 397.375 | 593 | +195.625 |
| END and scale processing | 126 | included | 126 | 350 | +224 |
| **Total** | | | **1,388.65625** | **2,344.5** | **+955.84375** |

[Stage ranges and charged counts](analysis/v30_stages.json) · [All cuts](cuts.json) · [New build ledger](output/build.json)

## Independent count

The [public V30 notebook](https://www.kaggle.com/code/lijiancheng123/33-93702-lb-1-public-notebook-33-rotations?scriptVersionId=386942720) contains an audit record and patches on a separately compiled parent. The [Friends notebook](https://www.kaggle.com/code/manwithacat/the-real-150k-was-the-friends-we-made) in the local snapshot pins exactly the same inverse digest. That pin establishes common component selection. The local snapshot alone does not establish a version number, team rank or private score. [audit_sources.py](audit_sources.py) reads those two local notebooks as data. It does not execute any notebook code.

For the forensic count only, [profile_stream.py](profile_stream.py) reads the [public catalog](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks) stream without writing a competitor binary to disk. A SHA-256 check binds it to the notebook record. The analysis is outside the build and its source package. The tool propagates classical bits as Boolean decisions. Each HMR introduces a fresh variable. Classical inversion complements a bit on the current active branch. A conditional HMR overwrites only the active rows. The probability of a decision is the average of its two branches. This handles stale or overwritten bits and stacked conditions, where charging every written conditional as an independent half would give the wrong answer.

I found 33,447 operations, 1,261 measurements and 1,543 static product gates. The computed dynamic total is exactly 44,437/32, with 33 arbitrary rotations and 11/2 direct T gates. The notebook records an integer margin of 44,650,118, giving 237.6760065 rotation equivalents and an expected cost of 58,597.461234. The catalog's separate local default-salt score is 58,597.438635. The two numbers refer to an expectation and a measured draw. I did not repeat the official V30 verification.

DIV1's growing root-dependent operand and tapered triangular tail explain why this stage costs more than DIV2. The fixed-divisor pass leads into the pairwise correction and folded leading main signs. In the main inverse, groups of eleven static products execute for 9.5 on average. The four physical arbitrary-phase wires are q0, q1, q19 and q20. V30 changes the lowest phase in a temporary basis spanning two conditional additions, with a sign change for one low scale pattern. It retains all 33 rotations. The assessment of the exact rotation basis and the arithmetic interpretation combines the observed row groupings, the notebook description and the older model below. No unsupported claim of a bit-for-bit reconstructed V30 generator is made.

## Source survey

* **shreyansh-vqcc** at b967bfa5f8424aa2f58ce7f3de0ddae498242354. The December 24 research log identifies the V30 lineage. The compact phase pass replaces a five-operation Clifford sequence by CZ through the parity identity. Its 529 matches remove 2,116 uncharged operations. The 58,597.610847 result is a one-shot-per-input check on the transformed digest, not a second independently developed inverse arithmetic chain. [Research log](/D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/shreyansh-vqcc/competition/RESEARCH_2026-12-24.md) · [Compaction](/D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/shreyansh-vqcc/competition/compact_inverse.py)
* **jakedamico-vqcc** at 3ad3bc4beeadcc612335f5411025b5f95f2e9e55. The 19ac study separates the continued square root, the odd divisor, the high correction, the 24-position main field, measured carries and the low copies in the phase word. Its 60,127-era ledger belongs to an earlier circuit. The cost of the old DIV2 region includes part of the high correction, which matters in cross-version comparisons. [Model](/D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/model.md) · [Row map](/D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/rowmap.md)
* **acceleratorer-vqcc** at 00288db76fbf4d07421158e6fe9c076d19c45fd0. The source-owned segment fitter uses single-bit normalization, an exponent parity, centered quadratic words, signed-digit rows and angle calibration. The later refresh also evaluated public compiled inverses, with separate smoke and full verification records. This was an independent arithmetic reference, with no imported segment data. [Model](/D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/acceleratorer-vqcc/src/invsqrt/model.py) · [Refresh](/D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/acceleratorer-vqcc/milestone/2026-12-22-invsqrt-source-refresh.md)
* **google-vqcc-compilers** at 7c53660d5f94435e6fa1e1f4510d1fb584cf6624. Its compiler fits per-octave bins, reads unary QROM coefficients, emits truncated products, and searches the batch and ancilla allocation. The independent integer evaluation and circuit compiler split informed the checks here. Its approximation is a different architecture. [Compiler](/D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/google-vqcc-compilers/src/invsqrt_compiler.py)
* **manwithacat-tools** at c2d4c3fa921de70157108fb6097aef6d26327ed3. QHDL's product census and equivalence testing complement the official judge. The activation checker samples classical outcomes for changed instructions. The separate sign-coefficient test checks the restricted generator grammar. The fast vqk executable used here belongs to the Jake D'Amico toolchain. [QHDL registry](/D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts/qhdl_rewrite.py) · [Activation checker](/D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts/qhdl_alloutcome.py)

## What transfers from the previous work

The 173-Toffoli front was measured for m=6, where the root keeps six variable bits. The m=7 implementation here spends 70 for ROOT and 18 for CENTRE. It uses 97.5 for normalization. Reusing the m=6 count would silently change the divisor width. The earlier Q36 work furnished the Apache gate kit, arithmetic primitives, measurement checks and the scale coding pattern. The new implementation shifts the scale encoding to the 20-bit corrected numerator. At the endpoint it recovers k exactly. The cost of the width reduction is included.

The m7_u19 proposal supplies an arithmetic idea, including a dense precision model. Its published local LP screen masks x below 16 and allows a free intercept. A larger idealized margin is useful during search, but those settings alone do not certify a circuit with exactly 32 rotations. The full phase basis, the very small x, the cost of the nonlinear transform and all measurement debts must be checked together.

[Earlier Q36 costs](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_q36_cleanroom_sub58k/METHOD.md) · [m=6 front](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_opus55_newgen_q35/README.md) · [Dense LP screen](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_m7_u19/test_deltad_3m_lp.py) · [Four-flag design](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/end_m7_q36.py)

