<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9-TITAN 120 · Modular shifts and the 11/127/37 audit

**VERIFIER_LEGAL for a non-XOR circuit that exchanges both reachable endpoints with zero phase and clean workspace. FORBIDDEN as a general compiler for the proposed unequal-shift formula.** The checker applies the same file on return. A correct adjoint in a separate file cannot repair a failed return step. The literal arbitrary-input XOR oracle is a stronger requirement than this executable test.

**Unchanged #100 words reached 3,598 CCX/pass, down five from 3,603.** The saving comes from replaying D-CHEM-0038. The projected score is 259,242,750.06. The gap to the exact sub-244M ceiling is 401 CCX/pass. Only the original #100 score has a prior chemistry certificate. No new chemistry result or leaderboard submission is claimed.

## What the official code checks

The unmodified package is in [dfthcsos](../../data/official/verifiers/dfthcsos/). Line numbers refer to the files hashed in [results.json](results.json).

| Source | Observed behavior |
|---|---|
| [verify.py](../../data/official/verifiers/dfthcsos/verify.py) 582–600, 648–660 | Load the family, derive the seed, recover once, then evaluate chemistry, resources and score. There is no second oracle-input test. |
| [circuits.py](../../data/official/verifiers/dfthcsos/scoreinfra/circuits.py) 307–361, 419–479 | Check disjoint, common public registers, forbid Z_POW, verify batch count and exact selection width. Here the registers are 11 + 5 × 7. The 128-wire cap is in verify.py 134, 539–554. |
| circuits.py 385–417, 496–520 | Basis-state trajectories. Initialize selection with all legal addresses and words at zero. Sample HMR outcomes. Check phase, selection, scratch and repeated words. No Hadamard, coherent address input or random word input is generated. |
| circuits.py 522–542 | Clear the simulator between stages and rewrite the actual preceding batch. Check final padding. All 75 positions are used here. |
| circuits.py 544–557 | Execute sim.do(circuits[k]) again in descending order. Require the exact preceding batch, then zero after B0. Charge both traversals. |
| [SCORING_README.md](../../data/official/verifiers/dfthcsos/SCORING_README.md) 238–250, 268–286 and circuits.py 10–14 | The stated oracle is XOR for arbitrary z. The scoring discussion also permits constructions that load the words and notes sampling limitations. Checker acceptance alone does not establish literal XOR or settle external eligibility. |

For one active slice let X_D denote XOR by D, T_a addition modulo 2^b, and F = T_c X_D T_−a. With B and C the two bases, D = B XOR C, the forward endpoint B+a always maps to C+c. The same file restores B+a exactly when

    ((C + d) mod 2^b) XOR D = (B − d) mod 2^b,   d = c − a.

This condition must hold on every lane of every address, including B0 where the previous word is zero. It is equivalently a condition on the carry masks. A shared shift d=0 always works. A difference of half the modulus also works because adding it toggles the MSB. For arbitrary endpoints these are the only universally safe differences, as setting B=C forces 2d=0. Other differences can work on particular data.

**Counterexample.** Fourteen identities followed by +1 on lane 0 give 0 → 1 → 2. A true inverse gives 1 → 0. Six unmodified recovery calls rejected reverse ANGLE_14. Native replay confirmed every value. Among 192 independently shifted fixture pairs the exact formula failed on 1,269–1,508 addresses per pair. All 76 one-body rows stayed intact. The failed circuits were in memory only. See [unequal.json](unequal.json) and [phase.json](phase.json).

## Full-chain receipts

Each family has 15 files. Each official invocation runs both traversals over all addresses and all 75 columns. The two directions use the same files. The runs used 12 + 12 + 12 + 12 + 12 + 4 independent repetitions per address. The cap rejected an initial single-allocation attempt at 64. No official code was edited. The extra per-file native tests use the same chunk sizes.

| Family | Shots/dir | CCX/pass | CCX both | Loader Q | Walk T | Total Q | Projected |
|---|---|---|---|---|---|---|---|
| [champion](champion/chain.json) | 94272 | 3598 | 7196 | 128 | 13635 | 405 | 259.242750M |
| [shared64](shared64/chain.json) | 96064 | 2989 | 5978 | 119 | 11729 | 405 | 223.003903M |
| [tag5](tag5/chain.json) | 101632 | 1985 | 3970 | 118 | 9432 | 390 | 172.689071M |
| [tag8](tag8/chain.json) | 101632 | 2069 | 4138 | 118 | 9600 | 390 | 175.764958M |
| [tag15](tag15/chain.json) | 101632 | 2265 | 4530 | 118 | 9992 | 390 | 182.942027M |

**All new scores are projections.** I called the original resource_costs with the physical family, the measured two-pass count and shape metadata, then score_from_metrics with #100’s archived passing metrics, λ_eff = 46.94576866177339. The FCIDUMP chemistry calculation and full verify() were not rerun under this memory cap. The synthetic rows have no accuracy, gap or normalization certificate. For the upgraded champion, the recovered uint8 words and unchanged factorization support using the old metrics. Its circuit-dependent submission digest changed.

- shared64 recovered words SHA-256 `18a518407b11f52a5d4db5b8084a6e3f36059c15e6f453b500785ee95f4f3746`
- tag5 recovered words SHA-256 `28a6b6a613a9651644e3ce8a9205f8747c8beac6b937cadb1229eb2f8b2f1abc`
- tag8 recovered words SHA-256 `91805e54023ebad15aa84b3c503d22c5c5d1295b54da1533a52c6d2a768443ed`
- tag15 recovered words SHA-256 `0f2c6881c4b2e5aaa13188e0193ff1254df1fa7b7e0269ddc30737f0273ef8b7`
- champion recovered words SHA-256 `b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd`

### Shared shift, K=64, A=1,501, r=16, b=3

Use T_a X_D T_−a. This conjugation is an involution for any D. B0 uses D = B0 XOR (−a) with the negation restricted to the active bits. This maps zero to B0+a and returns it to zero. A lone final add would in general break replay. The first file costs 203, including four extra CCX to XOR the negated shift. Fourteen subsequent files cost 199 each. Fifteen independent deltas give distinct batches. This chain misses 200M by 605 CCX/pass at the reference normalization.

### Different shifts via one protected bit

The additional [tag compiler](tag120.py) designates the low bit of word_0 as a batch marker. Each delta toggles this bit, and both shifts preserve it. For each transition define T to add the preceding or following shift according to this marker. Then T X_D T⁻¹ is self-inverse on all inputs. On the two reachable endpoints the marker chooses the correct shift in either direction. A reversible linear change of basis and an X set the toggle in a dependent coordinate. This imposes a real restriction on fitted words. It cannot be assumed on arbitrary external tables.

For A=1,588, K=32, r=16, b=3 the four active high input bits require four marker products on either side. Each shifted file costs 123 + 2 × (4 + 10) = 151. Each unshifted file costs 123. We shifted suffixes of 5, 8 and 15 batches. Suffixes test a single entry boundary and do not identify chemistry-sensitive batches. There are 15 distinct nonzero affine tables in the full run. See the [5](tag5/), [8](tag8/) and [15](tag15/) directories. The independent [variable-shift trials](variable120.py) also support general per-bank offsets. For b=7 the marker lane has even shifts, leaving six active bits on that lane.

## Arithmetic and phase proof

With c₀=0, compute pᵢ=(zᵢ XOR cᵢ) AND (aᵢ XOR cᵢ) and cᵢ₊₁=cᵢ XOR pᵢ. This is the majority carry. The highest carry-out is discarded. Write the sum from high to low. Before changing zᵢ, measure pᵢ and correct its phase using the surviving two linear forms. For subtraction use complement, addition and complement. This takes b−1 CCX per full lane on the exhaustive variable-input test. No global optimum is asserted.

A measurement outcome m on a basis component with bit p adds the sign (−1)^(mp). The conditional NEG, Z and CZ expansion of that same product contributes the identical sign, canceling it. Each outcome is uniform, and no data gate depends on an outcome. Thus a fixed branch has a common scale 2^(−#HMR/2). Each residual Boolean coefficient must vanish. This proves phase preservation on superpositions by linearity. The strict core uses formal word symbols and no nonlinear dependence on them. The adder checks cover 64, 256 and 16,384 ordered input pairs, separately for both signs. See [proof.json](proof.json).

An independent off-trajectory check used a uniform superposition over all legal addresses, with one pseudorandom 35-bit label per address, on every file of all four synthetic families. The branch-resolved bit-sliced calculation found zero residuals in 8,491,512 address/outcome coefficients. The normalized overlap was +1 for every branch. A deleted conditional CZ reduced the absolute overlap on a selected branch in each of 60 trials. This is an exact calculation of the common-branch signs, separate from native basis-state sampling. The official checker additionally rejected an uncorrected phase, dirty work, a changed address and a rotation.

## Measured shift and fallback prices

For a shared shift an affine addend costs zero nonlinear gates to form. The arbitrary high table uses #103 cuts and a monomial basis, followed by exact HMR cleanup. Each side pays the displayed table price plus the adder. The entry correction is a separate strict XOR by −a. For affine inputs its lower-bit OR recurrence is cheaper than constructing a generic high table. The arbitrary entries are measured examples, not functions of H alone.

| A | H | b | 5-lane adder | Affine table | Per-bank table | Entry affine | Entry per-bank |
|---|---|---|---|---|---|---|---|
| 1501 | 94 | 3 | 10 | 0 | 45 | 4 | 45 |
| 1501 | 94 | 4 | 15 | 0 | 47 | 10 | 47 |
| 1501 | 94 | 7 | 30 | 0 | 55 | 22 | 55 |
| 1588 | 100 | 3 | 10 | 0 | 48 | 4 | 48 |
| 1588 | 100 | 4 | 15 | 0 | 50 | 9 | 50 |
| 1588 | 100 | 7 | 30 | 0 | 58 | 22 | 58 |

For K=64, r=16 the following are true per-transition prices on unequal offsets. Each cell gives CCX / Q. The tagged and strict tests have different base constraints. The strict test needs no marker and handles all 35 starting bits independently. The [strict compiler](strict120.py) XORs the base delta, the two offsets and the two carry vectors. It computes the b−1 carry-source bits out of place for one lane at a time using a 5|6 address split. It erases each base bit by HMR with the full quadratic ANF correction. This is the measured cost of this explicit compute and uncompute design. It does not bound re-synthesis of the final delta table.

| A | b | Tagged affine | Tagged per-bank | Strict affine | Strict per-bank |
|---|---|---|---|---|---|
| 1501 | 3 | [207 / 119](variable/A1501_affine_b3.json) | [429 / 119](variable/A1501_perbank_b3.json) | [585 / 119](strict/A1501_affine_b3.json) | [635 / 119](strict/A1501_perbank_b3.json) |
| 1501 | 4 | [217 / 119](variable/A1501_affine_b4.json) | [467 / 119](variable/A1501_perbank_b4.json) | [755 / 119](strict/A1501_affine_b4.json) | [825 / 119](strict/A1501_perbank_b4.json) |
| 1501 | 7 | [245 / 119](variable/A1501_affine_b7.json) | [579 / 119](variable/A1501_perbank_b7.json) | [1265 / 124](strict/A1501_affine_b7.json) | [1395 / 125](strict/A1501_perbank_b7.json) |
| 1588 | 3 | [207 / 119](variable/A1588_affine_b3.json) | [441 / 119](variable/A1588_perbank_b3.json) | [588 / 119](strict/A1588_affine_b3.json) | [638 / 120](strict/A1588_perbank_b3.json) |
| 1588 | 4 | [217 / 119](variable/A1588_affine_b4.json) | [479 / 119](variable/A1588_perbank_b4.json) | [758 / 121](strict/A1588_affine_b4.json) | [828 / 122](strict/A1588_perbank_b4.json) |
| 1588 | 7 | [245 / 119](variable/A1588_affine_b7.json) | [591 / 119](variable/A1588_perbank_b7.json) | [1268 / 127](strict/A1588_affine_b7.json) | [1398 / 128](strict/A1588_perbank_b7.json) |

## Shared-shift matrix of 192 verified transitions

Each cell gives **verified CCX/loader · modeled CCX/pass · projected score in millions**. The first two numeric columns give core cost and maximum physical loader Q. The pass model repeats the transition price 15 times and adds the verified B0 correction once. These rows price one transition each. Only the complete families above have full-chain receipts. Bold marks conditional scores below 200M. The complete [matrix](matrix/) includes base tables and per-file test receipts. [results.json](results.json) contains unrounded values, hashes, seeds and all branch checks.

The 16-row mixed rank r is computed after removing the pure high and low terms. It is checked on the actual base delta before modular addition. #116 supplies compact 3|8 for K=32, compressed 3|8 for K=48 and the upper K=64 ranks, and compact 4|7 for K=64 at r=16,20. #115 supplies steered 4|7 for K=74, counting its first five banks within the 74 logical labels. At addresses 96–99 in bank coordinates the latter aliases 64–67. K≤64 uses separate one-body exceptions. All synthetic shifts vanish on h=0…4. The first 76 rows in the shared-shift matrix are preserved exactly as generated. They are synthetic. The tagged experiment requires a marker pattern at input, including the first 76 rows. The supplied #100 words are checked separately, including all 76 rows.

### A=1,501 · 15/95/29

Walk T = 5,751 + 2P. Total Q = 405. At the archived λ, sub-200M requires P ≤ 2,384.

| K | r | Core | Q | Affine 3 | Affine 4 | Affine 7 | Bank 3 | Bank 4 | Bank 7 |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 16 | 123 | 118 | **143 · 2149 · 191.062** | **153 · 2305 · 196.994** | 183 · 2767 · 214.562 | 233 · 3540 · 243.956 | 247 · 3752 · 252.018 | 293 · 4450 · 278.560 |
| 32 | 20 | 136 | 118 | **156 · 2344 · 198.477** | 166 · 2500 · 204.409 | 196 · 2962 · 221.977 | 246 · 3735 · 251.371 | 260 · 3947 · 259.433 | 306 · 4645 · 285.975 |
| 32 | 24 | 149 | 118 | 169 · 2539 · 205.892 | 179 · 2695 · 211.824 | 209 · 3157 · 229.392 | 259 · 3930 · 258.786 | 273 · 4142 · 266.848 | 319 · 4840 · 293.390 |
| 32 | 30 | 168 | 118 | 188 · 2824 · 216.730 | 198 · 2980 · 222.662 | 228 · 3442 · 240.230 | 278 · 4215 · 269.624 | 292 · 4427 · 277.685 | 338 · 5125 · 304.228 |
| 48 | 16 | 158 | 128 | 178 · 2674 · 211.026 | 188 · 2830 · 216.958 | 218 · 3292 · 234.526 | 268 · 4065 · 263.920 | 282 · 4277 · 271.981 | 328 · 4975 · 298.524 |
| 48 | 20 | 169 | 128 | 189 · 2839 · 217.300 | 199 · 2995 · 223.232 | 229 · 3457 · 240.800 | 279 · 4230 · 270.194 | 293 · 4442 · 278.256 | 339 · 5140 · 304.798 |
| 48 | 24 | 190 | 128 | 210 · 3154 · 229.278 | 220 · 3310 · 235.210 | 250 · 3772 · 252.778 | 300 · 4545 · 282.172 | 314 · 4757 · 290.234 | 360 · 5455 · 316.776 |
| 48 | 30 | 224 | 128 | 244 · 3664 · 248.672 | 254 · 3820 · 254.604 | 284 · 4282 · 272.172 | 334 · 5055 · 301.566 | 348 · 5267 · 309.627 | 394 · 5965 · 336.169 |
| 64 | 16 | 179 | 119 | 199 · 2989 · 223.004 | 209 · 3145 · 228.936 | 239 · 3607 · 246.504 | 289 · 4380 · 275.898 | 303 · 4592 · 283.960 | 349 · 5290 · 310.502 |
| 64 | 20 | 210 | 119 | 230 · 3454 · 240.686 | 240 · 3610 · 246.618 | 270 · 4072 · 264.186 | 320 · 4845 · 293.580 | 334 · 5057 · 301.642 | 380 · 5755 · 328.184 |
| 64 | 24 | 220 | 128 | 240 · 3604 · 246.390 | 250 · 3760 · 252.322 | 280 · 4222 · 269.890 | 330 · 4995 · 299.284 | 344 · 5207 · 307.346 | 390 · 5905 · 333.888 |
| 64 | 30 | 259 | 128 | 279 · 4189 · 268.635 | 289 · 4345 · 274.567 | 319 · 4807 · 292.135 | 369 · 5580 · 321.529 | 383 · 5792 · 329.591 | 429 · 6490 · 356.133 |
| 74 | 16 | 183 | 128 | 203 · 3049 · 225.285 | 213 · 3205 · 231.218 | 243 · 3667 · 248.786 | 293 · 4440 · 278.180 | 307 · 4652 · 286.241 | 353 · 5350 · 312.783 |
| 74 | 20 | 211 | 128 | 231 · 3469 · 241.256 | 241 · 3625 · 247.188 | 271 · 4087 · 264.757 | 321 · 4860 · 294.151 | 335 · 5072 · 302.212 | 381 · 5770 · 328.754 |
| 74 | 24 | 234 | 128 | 254 · 3814 · 254.375 | 264 · 3970 · 260.307 | 294 · 4432 · 277.876 | 344 · 5205 · 307.270 | 358 · 5417 · 315.331 | 404 · 6115 · 341.873 |
| 74 | 30 | 276 | 128 | 296 · 4444 · 278.332 | 306 · 4600 · 284.264 | 336 · 5062 · 301.832 | 386 · 5835 · 331.226 | 400 · 6047 · 339.288 | 446 · 6745 · 365.830 |

### A=1,588 · 24/63/24

Walk T = 5,462 + 2P. Total Q = 390. At the archived λ, sub-200M requires P ≤ 2,730.

| K | r | Core | Q | Affine 3 | Affine 4 | Affine 7 | Bank 3 | Bank 4 | Bank 7 |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 16 | 123 | 118 | **143 · 2149 · 178.694** | **153 · 2304 · 184.370** | 183 · 2767 · 201.324 | 239 · 3633 · 233.035 | 253 · 3845 · 240.798 | 299 · 4543 · 266.357 |
| 32 | 20 | 136 | 118 | **156 · 2344 · 185.835** | **166 · 2499 · 191.511** | 196 · 2962 · 208.465 | 252 · 3828 · 240.175 | 266 · 4040 · 247.938 | 312 · 4738 · 273.498 |
| 32 | 24 | 149 | 118 | **169 · 2539 · 192.975** | **179 · 2694 · 198.651** | 209 · 3157 · 215.605 | 265 · 4023 · 247.316 | 279 · 4235 · 255.079 | 325 · 4933 · 280.638 |
| 32 | 30 | 168 | 118 | 188 · 2824 · 203.411 | 198 · 2979 · 209.087 | 228 · 3442 · 226.041 | 284 · 4308 · 257.752 | 298 · 4520 · 265.515 | 344 · 5218 · 291.074 |
| 48 | 16 | 158 | 128 | **178 · 2674 · 197.919** | 188 · 2829 · 203.594 | 218 · 3292 · 220.548 | 274 · 4158 · 252.259 | 288 · 4370 · 260.022 | 334 · 5068 · 285.581 |
| 48 | 20 | 169 | 128 | 189 · 2839 · 203.961 | 199 · 2994 · 209.636 | 229 · 3457 · 226.590 | 285 · 4323 · 258.301 | 299 · 4535 · 266.064 | 345 · 5233 · 291.623 |
| 48 | 24 | 190 | 128 | 210 · 3154 · 215.495 | 220 · 3309 · 221.171 | 250 · 3772 · 238.125 | 306 · 4638 · 269.836 | 320 · 4850 · 277.599 | 366 · 5548 · 303.158 |
| 48 | 30 | 224 | 128 | 244 · 3664 · 234.170 | 254 · 3819 · 239.846 | 284 · 4282 · 256.800 | 340 · 5148 · 288.511 | 354 · 5360 · 296.274 | 400 · 6058 · 321.833 |
| 64 | 16 | 179 | 119 | 199 · 2989 · 209.453 | 209 · 3144 · 215.129 | 239 · 3607 · 232.083 | 295 · 4473 · 263.794 | 309 · 4685 · 271.557 | 355 · 5383 · 297.116 |
| 64 | 20 | 210 | 119 | 230 · 3454 · 226.480 | 240 · 3609 · 232.156 | 270 · 4072 · 249.110 | 326 · 4938 · 280.821 | 340 · 5150 · 288.584 | 386 · 5848 · 314.143 |
| 64 | 24 | 220 | 128 | 240 · 3604 · 231.973 | 250 · 3759 · 237.649 | 280 · 4222 · 254.603 | 336 · 5088 · 286.314 | 350 · 5300 · 294.077 | 396 · 5998 · 319.636 |
| 64 | 30 | 258 | 128 | 278 · 4174 · 252.845 | 288 · 4329 · 258.521 | 318 · 4792 · 275.475 | 374 · 5658 · 307.186 | 388 · 5870 · 314.949 | 434 · 6568 · 340.508 |
| 74 | 16 | 184 | 128 | 204 · 3064 · 212.200 | 214 · 3219 · 217.875 | 244 · 3682 · 234.829 | 300 · 4548 · 266.540 | 314 · 4760 · 274.303 | 360 · 5458 · 299.862 |
| 74 | 20 | 211 | 128 | 231 · 3469 · 227.030 | 241 · 3624 · 232.705 | 271 · 4087 · 249.659 | 327 · 4953 · 281.370 | 341 · 5165 · 289.133 | 387 · 5863 · 314.693 |
| 74 | 24 | 234 | 128 | 254 · 3814 · 239.663 | 264 · 3969 · 245.339 | 294 · 4432 · 262.293 | 350 · 5298 · 294.004 | 364 · 5510 · 301.766 | 410 · 6208 · 327.326 |
| 74 | 30 | 276 | 128 | 296 · 4444 · 262.732 | 306 · 4599 · 268.408 | 336 · 5062 · 285.362 | 392 · 5928 · 317.073 | 406 · 6140 · 324.836 | 452 · 6838 · 350.395 |

## Unchanged 11/127/37 table

The [assembled family](champion/upgrade/) contains all 15 files. I checked the SHA of each [D-CHEM-0038 logical trace](../chem_v4_council/council_04/c4_leader_breaker_astra/trace_index.json), converted it into KMB and confirmed 11 files were byte-identical to [#100](../chem_astra100_certify_gpu98_260m_allgreen/release/). Native tests used the actual adjacent words in both directions. The original canonical submission digest also matched the [archived PASS](../chem_astra100_certify_gpu98_260m_allgreen/verify_logs/salt0.json). No factorization, weights or angle words changed.

Original digest `8029b94ef987db06b70e859db7238060c680c011edcfb22962fdfb9759d804d8`

New digest `ff37dc70e6275f059ce0d2592cb427c5495de17cabaef0dc3b0c7a4bea705eee`

The dynamic test used #112 terminal scheduling with #103 cuts, one plane seed and the five invariant gauge controls on B1–B14. The #115 run used 72 resident labels and exact spill, with 32 swaps, one trial and one point search. The reduced variant also separates the mixed subspace and emits the pure residuals. Every price below has a native file receipt. This bounded comparison establishes no global minimum. B0 passed formal XOR. Each other winning #100 file had a counterexample to arbitrary-word XOR despite restoring both trajectory endpoints.

| k | m | Original | Dynamic | Steered | Steered reduced | Selected |
|---|---|---|---|---|---|---|
| 0 | 30 | 281 | 302 | 581 | – | 280 |
| 1 | 30 | 270 | 287 | 542 | – | 270 |
| 2 | 30 | 270 | 282 | 542 | – | 270 |
| 3 | 30 | 270 | 282 | 542 | – | 270 |
| 4 | 20 | 225 | 251 | 542 | 450 | 225 |
| 5 | 20 | 225 | 252 | 542 | 450 | 225 |
| 6 | 30 | 270 | 284 | 542 | – | 270 |
| 7 | 20 | 225 | 251 | 542 | 450 | 225 |
| 8 | 20 | 225 | 252 | 542 | 450 | 225 |
| 9 | 30 | 270 | 283 | 542 | – | 270 |
| 10 | 16 | 178 | 228 | 542 | 383 | 176 |
| 11 | 30 | 270 | 284 | 542 | – | 270 |
| 12 | 16 | 177 | 226 | 542 | 383 | 176 |
| 13 | 30 | 270 | 285 | 542 | – | 270 |
| 14 | 16 | 177 | 226 | 542 | 383 | 176 |

The unchanged m=20 followers use 225 CCX. The unchanged m=16 followers omit ANF masks 9, 11 and 13 and use 176 each. Only the independent [dense fixture](champion/dense16.npz) restores those coefficients with seeded combinations from the same 16-dimensional output space. Its [strict price](champion/dense16.json) is 216. A [new 7+3+5 schedule](champion/dense16_carrier.json) uses the five invariant controls and costs 205 = 79 high + 11 low + 51 + 24 + 40 writes. This modified fixture is not a saving on the original words.

### Conditional follower targets

Let L include the initial 280-cost leader. Let S, D and F count sparse rank-16, dense rank-16 and rank-20 followers. With S+D+F+L=15 and L≥1, the measured-price model gives P=10+270L+176S+205D+225F. The projected score is λ_eff × 405 × (6,439 + 2P). With the old normalization, P≤3,197 beats 244M and P≤2,960 beats 235M. The proposed 3,195 budget leaves two gates of cushion. The table gives the fewest sparse followers for each feasible L with D=0.

| Target M | F16 L12 | F20 | Leaders incl. B0 | P | Projected |
|---|---|---|---|---|---|
| 244 | 5 | 9 | 1 | 3185 | 243.537982M |
| 244 | 6 | 7 | 2 | 3181 | 243.385878M |
| 244 | 7 | 5 | 3 | 3177 | 243.233773M |
| 244 | 8 | 3 | 4 | 3173 | 243.081669M |
| 244 | 9 | 1 | 5 | 3169 | 242.929565M |
| 235 | 10 | 4 | 1 | 2940 | 234.221594M |
| 235 | 11 | 2 | 2 | 2936 | 234.069490M |
| 235 | 12 | 0 | 3 | 2932 | 233.917386M |

The current (3,4,8) mix needs at least five transition replacements for 244M and seven for 235M at these prices. Converting four later leaders and one m20 to sparse m16 gives (8,3,4) at 3,173. Converting all seven later leaders gives (10,4,1) at 2,940. Keeping five leaders and replacing three later leaders and three m20 followers with sparse m16 gives (9,1,5) and 3,169 CCX. Keeping three leaders and converting the other five later leaders and all four m20 followers gives (12,0,3) and 2,932. A dense-only m16 plan with one leader reaches 3,150 and cannot reach 235M. All 680 four-class profiles are in results.json. Fitting these profiles while preserving accuracy and normalization remains unverified.

## Reusable entry point

Use [checked_loader](modshift_compile.py) with canonical core bytes for X XOR Y, two A×5 base tables and two ceil(A/16)×5 high tables in b-bit units. The function proves the core, checks replay, performs native verification and returns bytes and a receipt. It refuses to overwrite an existing destination. At B0 use zero X and zero preceding offsets with first=True. The conjugate option constructs the missing entry correction. For a general transition it rejects a mismatched reverse endpoint before emission. Choose strict for arbitrary-input XOR. Tagged methods require an already toggling dependent coordinate. The [API tests](api_test120.py) reproduced five existing byte strings and rejected the unprotected unequal case.

~~~python
from modshift_compile import checked_loader
raw, receipt = checked_loader(core_kmb, X, Y, a_prev, a_next, 3, method="strict")
~~~

## Provenance and reproduction

Recorded peak Windows working set **154,071,040 bytes**. The Win64 guard sets a hard working-set maximum of 281,000,000 bytes, a process commit limit of 287,000,000 and a job commit limit of 290,000,000. Computation used CPU only, one thread per numerical library, no WSL and no uploads. Python 3.13.7, NumPy 2.4.4, local native Kickmix. The SHA ledger pins the original Google code, Apache compiler dependencies and native modules. No external files were written by the compiler.

All 342 local KMB paths (324 distinct byte strings) have matched receipts with 64 shots per legal address in each direction, ≥28 rejected symbolic mutations each, width ≤128, no rotations and zero selection, word, scratch or phase errors. Identical copies share the original execution evidence. Static native CCX totals for unconditional circuits were cross-checked against the decoder. Official chains used live simulator counts. The per-file mutation suite includes 20 separate output flips, four other gate or state faults, a forbidden rotation and three detected gate deletions. The independent challenge cases are in phase.json. The two early logs matrix.log and upgrade.log retain a failed bank-map assertion and an unavailable module during development. Their resumed runs and the complete receipts supersede those partial logs.

Run from this directory in Windows PowerShell with the same sibling Apache projects and CPython runtime. The full script resumes matching completed outputs. In a clean copy of this folder containing the scripts and notices only at the same project depth, it rebuilds everything. The second command rechecks the manifest, all KMB receipts and native static counts. The third repeats all five official 64-shot family checks without cached recovery results.

~~~powershell
.\reproduce.ps1
python -B check120.py
python -B check120.py --chains
~~~

The compiler and scripts are distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE), [SHA256SUMS.txt](SHA256SUMS.txt) and [results.json](results.json).
