# FeMoCo76o113e · variable-width ANGLE loaders · #145

The lowest **VERIFIED Windows score** was **272,109,658.75** on 12/111/35 at J=5, with 4,098 CCX per pass. The lowest new-width score on 12/111/35 was **284,286,888.85** at J=6. It differed from the matched J=5 control by +4.48%. Lower is better.

The best result was 12,989,838.65 above the supplied #134 threshold and 28,379,658.75 above the supplied public target. No best.zip was exported. The public target is a comparison supplied with the brief.

**CERTIFIED** is reserved for independent three-salt certification. No new certification, WSL invocation, GPU operation or upload was performed here. **VERIFIED** means 64-shot bidirectional native Kickmix checks plus a decoded two-endpoint proof and negative tests. Every reported full family also passed the unmodified Windows verifier. **PROJECTED** marks arithmetic using verified unit costs, without a passing chemistry submission for that combination.

## VERIFIED complete families

Counts are sums over one forward traversal. High includes the last products needed to clean up scratch. The loader qubit column includes selection, data and scratch. Q is the official total problem qubit count. Each family directory contains a submission archive, its tree, every KMB and the individual checks.

| Base | J | K | Q | Loader qubits | Scratch | Low | High | Writes | CCX/pass | Official score | Errors in mHa | Receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12/111/35 | 5 | 15 | 405 | 128 | 82 | 60 | 2583 | 1455 | 4098 | 272,109,658.75 | 16.695006 / 19.290220 | [PASS](12_111_35_J5_random/official.json) |
| 12/111/35 | 6 | 13 | 412 | 128 | 75 | 52 | 2731 | 1508 | 4291 | 284,286,888.85 | 16.695006 / 19.290220 | [PASS](12_111_35_J6_random/official.json) |
| 12/111/35 | 7 | 11 | 419 | 128 | 68 | 44 | 3762 | 1496 | 5302 | 328,934,100.70 | 16.695006 / 19.290220 | [PASS](12_111_35_J7_random/official.json) |
| 12/111/35 | 8 | 10 | 426 | 128 | 61 | 40 | 4343 | 1551 | 5934 | 359,735,860.57 | 16.695006 / 19.290220 | [PASS](12_111_35_J8_random/official.json) |
| 12/111/35 | 9 | 9 | 433 | 128 | 54 | 36 | 5110 | 1575 | 6721 | 397,677,756.69 | 16.695006 / 19.290220 | [PASS](12_111_35_J9_random/official.json) |
| 12/111/35 | 10 | 8 | 440 | 128 | 47 | 32 | 5686 | 1560 | 7278 | 427,143,002.77 | 16.695006 / 19.290220 | [PASS](12_111_35_J10_random/official.json) |
| 11/127/35 | 6 | 13 | 412 | 128 | 75 | 52 | 3763 | 1508 | 5323 | 326,961,104.31 | 17.828345 / 17.201343 | [PASS](11_127_35_J6_random/official.json) |
| 11/127/37 | 6 | 13 | 412 | 128 | 75 | 52 | 3759 | 1508 | 5319 | 330,342,649.02 | 16.914995 / 15.961994 | [PASS](11_127_37_J6_random/official.json) |

The separate prefix-tree QROM smoke tests established the padding contract on real data before optimization. Both runs started from zeros, loaded all 75 words and cleared back to zeros.

| J | K | Words padded | Q | Shots/address/direction | Receipt |
| --- | --- | --- | --- | --- | --- |
| 8 | 10 | 5 | 426 | 64 | [PASS](smoke8/official.json) |
| 10 | 8 | 5 | 440 | 64 | [PASS](smoke10/official.json) |

## Gauge and provenance

For each source I used the tree embedded in its NPZ. The separate tree.npy beside the primary input differs. The loader sidecar tree_edges.npy is the embedded tree. The reconstruction test used the official Givens decoder on the input angles and every regauged table. The other archive arrays were retained unchanged. A row may flip its overall sign, which leaves its outer product unchanged.

| Source | Matches adjacent tree.npy | Largest 1 minus absolute dot, magnitude | Input SHA-256 |
| --- | --- | --- | --- |
| 12/111/35 | False | 6.66e-16 | 02ef4717dc0480dfab2183c13f75960f123d705ca1c586c1dac5d5c69aac3f37 |
| 11/127/35 | True | 6.66e-16 | 777d4f0c51be27c20f9ffe73917df7a65e29148c38554d0c7f33c5ace0b61b18 |
| 11/127/37 | True | 8.88e-16 | 22006e9c45a6f86b7f9901f7ff0927186158317c9b70c804a1c4561a27ecaeed |

The sign carrier for each lane is bit 6 XOR bit 5, constant on each group of 16 addresses. Its value is chosen independently of the seven bank address bits and the constant over GF(2). Reversing the Givens tree selects the signed chart one edge at a time. A CX bracket exposes each unchanged carrier as a high control. The opening transition has no such inputs. A lane padded with zero loses its carrier on the final transition.

The quadratic gauge uses independent products of bank bits. It passed both complete QROM smoke tests. In the matched B0 comparison at J=7 the quadratic gauge cost 542 CCX and the random gauge cost 539 CCX. The full paired-plane sweep used the same deterministic random-gauge recipe at every width.

## Paired planes and the live-control limit

The input tensor is the address table with its pure low and pure high terms removed, expressed in low algebraic normal form. The output rank is m. The solver draws a subspace of the right kernel of the flattened tensor. For two independent low directions it solves the simultaneous homogeneous constraints on the shared output mask in 64 bits. It accepts both tensor columns together only when they extend the basis by two. Low-product spill must remain in the allowed span. It then solves B G = Mᵀ over GF(2) and checks the product bit for bit. B and G digests, dimensions and seeds are in the receipts. The counting estimate from the brief is a parameter count for a generic tensor. It gives no construction or universal lower bound for an individual table.

The following measurements use the actual second transition B1. The 3/8 column uses a three-bit low address and eight-bit high address in the full family. The 4/7 column uses a separate verified probe on the same table. The solver uses masks in the seven-dimensional low function space, so their packed values range from 1 to 127. Restricting them to the integers 1 through 7 would span at most three directions.

| J | m | Kernel dim | dt | Pairs | Counting estimate | High + cleanup | 3/8 CCX | 4/7 CCX | 3/8 live capacity | Evictions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 30 | 35 | 16 | 97 | 94 | 172 | 273 | 318 | 92 | 93 |
| 6 | 36 | 77 | 20 | 116 | 111 | 195 | 315 | 405 | 86 | 123 |
| 7 | 42 | 119 | 22 | 136 | 128 | 335 | 475 | 498 | 80 | 210 |
| 8 | 48 | 161 | 26 | 155 | 144 | 423 | 582 | 691 | 74 | 232 |
| 9 | 54 | 203 | 28 | 175 | 160 | 537 | 716 | 919 | 68 | 256 |
| 10 | 60 | 245 | 30 | 195 | 175 | 628 | 827 | 1210 | 62 | 291 |

The optional J=11 B1 probe used two output blocks of ranks 32 and 34. It passed at 1235 CCX and 128 qubits. This is a unit measurement only.

The scheduler keeps the low monomials live and fills a high-control window. Each step releases a linear combination chosen to preserve the earliest remaining demands. When one product cannot economically reach a needed direction, the compiler adds two or more products into one scratch qubit. Measurement corrections are linear or quadratic on surviving controls. The original moving target list caused repeated work and hit its iteration cap on J=9 and J=10. The finished scheduler locks a group of writes that fits after an eviction and completes that group before changing it.

### Fixed-order calculation from decoded B1 circuits

At low address zero the two controls of each paired write reduce to its high functions. The analysis replays the emitted KMB on those bank addresses. Let P denote the protected span of the constant, high address bits and carriers. At a cut let U and V include P and the demanded directions in the prefix and suffix respectively. A scheduler with capacity C must have generated at least dim U − dim P directions before the cut and at least dim V − C after it. The excess over a single basis build is at least max(0, dim(U ∩ V) − C). A dynamic program also sums the rank deficits for disjoint consecutive intervals. The floor below takes the stronger result. This argument assumes this write order, these high functions and a fixed live capacity. Other factorizations and orders may behave differently.

| J | Cut after pair | Protected | Prefix rank | Suffix rank | Intersection | C | Excess | High floor | High observed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 16 | 14 | 46 | 176 | 46 | 92 | 0 | 162 | 172 |
| 6 | 38 | 15 | 91 | 171 | 86 | 86 | 0 | 161 | 195 |
| 7 | 57 | 16 | 130 | 174 | 128 | 80 | 48 | 208 | 335 |
| 8 | 76 | 17 | 169 | 175 | 168 | 74 | 94 | 253 | 423 |
| 9 | 81 | 18 | 176 | 176 | 176 | 68 | 108 | 266 | 537 |
| 10 | 80 | 19 | 176 | 176 | 176 | 62 | 114 | 304 | 628 |

### Necessary counts with these fixed write streams

Each row sums the rank certificates from all its decoded loaders. The pass floor adds the observed low and paired-write counts, which are fixed in this comparison. The target ceiling is the largest integer pass cost compatible with the supplied 243.73M target at the verified Q, λ and fixed cost. These inequalities apply to the measured circuit structure.

| J | High floor | Pass floor | Target ceiling | Floor minus ceiling |
| --- | --- | --- | --- | --- |
| 5 | 2435 | 3950 | 3352 | 598 |
| 6 | 2102 | 3662 | 3243 | 419 |
| 7 | 2288 | 3828 | 3138 | 690 |
| 8 | 2532 | 4123 | 3036 | 1087 |
| 9 | 2424 | 4035 | 2938 | 1097 |
| 10 | 2432 | 4024 | 2843 | 1181 |

All six fixed streams exceed the target even with this optimistic rank accounting. Any successful redesign must change at least one of the held assumptions, such as the paired decomposition, order, control capacity or the role of output wires.

## VERIFIED synthetic follower unit prices

Deterministic 4|7 synthetic probes have random carried data, J unchanged high controls, and a mixed delta restricted to the listed monomials. L=12 omits masks 9, 11 and 13. L=13 omits 14 and 15. L=15 uses all nonconstant masks. The ranks are round(6J × 16/30) for L=12 and 13 and round(6J × 20/30) for L=15. Every saved fixture includes both endpoints and a circuit.

| J | L | m | A=1311 | A=1406 | A=1408 | A=1473 |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 12 | 16 | [168](followers/A1311_J5_L12/angle_k_0.json) | [175](followers/A1406_J5_L12/angle_k_0.json) | [175](followers/A1408_J5_L12/angle_k_0.json) | [185](followers/A1473_J5_L12/angle_k_0.json) |
| 5 | 13 | 16 | [177](followers/A1311_J5_L13/angle_k_0.json) | [185](followers/A1406_J5_L13/angle_k_0.json) | [185](followers/A1408_J5_L13/angle_k_0.json) | [195](followers/A1473_J5_L13/angle_k_0.json) |
| 5 | 15 | 20 | [224](followers/A1311_J5_L15/angle_k_0.json) | [238](followers/A1406_J5_L15/angle_k_0.json) | [238](followers/A1408_J5_L15/angle_k_0.json) | [253](followers/A1473_J5_L15/angle_k_0.json) |
| 6 | 12 | 19 | [185](followers/A1311_J6_L12/angle_k_0.json) | [202](followers/A1406_J6_L12/angle_k_0.json) | [202](followers/A1408_J6_L12/angle_k_0.json) | [216](followers/A1473_J6_L12/angle_k_0.json) |
| 6 | 13 | 19 | [199](followers/A1311_J6_L13/angle_k_0.json) | [217](followers/A1406_J6_L13/angle_k_0.json) | [217](followers/A1408_J6_L13/angle_k_0.json) | [232](followers/A1473_J6_L13/angle_k_0.json) |
| 6 | 15 | 24 | [265](followers/A1311_J6_L15/angle_k_0.json) | [297](followers/A1406_J6_L15/angle_k_0.json) | [298](followers/A1408_J6_L15/angle_k_0.json) | [321](followers/A1473_J6_L15/angle_k_0.json) |
| 7 | 12 | 22 | [218](followers/A1311_J7_L12/angle_k_0.json) | [242](followers/A1406_J7_L12/angle_k_0.json) | [241](followers/A1408_J7_L12/angle_k_0.json) | [257](followers/A1473_J7_L12/angle_k_0.json) |
| 7 | 13 | 22 | [237](followers/A1311_J7_L13/angle_k_0.json) | [261](followers/A1406_J7_L13/angle_k_0.json) | [261](followers/A1408_J7_L13/angle_k_0.json) | [281](followers/A1473_J7_L13/angle_k_0.json) |
| 7 | 15 | 28 | [330](followers/A1311_J7_L15/angle_k_0.json) | [366](followers/A1406_J7_L15/angle_k_0.json) | [366](followers/A1408_J7_L15/angle_k_0.json) | [397](followers/A1473_J7_L15/angle_k_0.json) |
| 8 | 12 | 26 | [274](followers/A1311_J8_L12/angle_k_0.json) | [305](followers/A1406_J8_L12/angle_k_0.json) | [304](followers/A1408_J8_L12/angle_k_0.json) | [331](followers/A1473_J8_L12/angle_k_0.json) |
| 8 | 13 | 26 | [295](followers/A1311_J8_L13/angle_k_0.json) | [327](followers/A1406_J8_L13/angle_k_0.json) | [323](followers/A1408_J8_L13/angle_k_0.json) | [353](followers/A1473_J8_L13/angle_k_0.json) |
| 8 | 15 | 32 | [420](followers/A1311_J8_L15/angle_k_0.json) | [468](followers/A1406_J8_L15/angle_k_0.json) | [468](followers/A1408_J8_L15/angle_k_0.json) | [512](followers/A1473_J8_L15/angle_k_0.json) |
| 9 | 12 | 29 | [337](followers/A1311_J9_L12/angle_k_0.json) | [372](followers/A1406_J9_L12/angle_k_0.json) | [370](followers/A1408_J9_L12/angle_k_0.json) | [409](followers/A1473_J9_L12/angle_k_0.json) |
| 9 | 13 | 29 | [374](followers/A1311_J9_L13/angle_k_0.json) | [418](followers/A1406_J9_L13/angle_k_0.json) | [417](followers/A1408_J9_L13/angle_k_0.json) | [453](followers/A1473_J9_L13/angle_k_0.json) |
| 9 | 15 | 36 | [555](followers/A1311_J9_L15/angle_k_0.json) | [622](followers/A1406_J9_L15/angle_k_0.json) | [620](followers/A1408_J9_L15/angle_k_0.json) | [676](followers/A1473_J9_L15/angle_k_0.json) |
| 10 | 12 | 32 | [432](followers/A1311_J10_L12/angle_k_0.json) | [479](followers/A1406_J10_L12/angle_k_0.json) | [478](followers/A1408_J10_L12/angle_k_0.json) | [519](followers/A1473_J10_L12/angle_k_0.json) |
| 10 | 13 | 32 | [482](followers/A1311_J10_L13/angle_k_0.json) | [539](followers/A1406_J10_L13/angle_k_0.json) | [537](followers/A1408_J10_L13/angle_k_0.json) | [573](followers/A1473_J10_L13/angle_k_0.json) |
| 10 | 15 | 40 | [744](followers/A1311_J10_L15/angle_k_0.json) | [814](followers/A1406_J10_L15/angle_k_0.json) | [819](followers/A1408_J10_L15/angle_k_0.json) | [827](followers/A1473_J10_L15/angle_k_0.json) |

## PROJECTED follower score matrix in millions

For each shape, the official SpinFreeData_V1 heuristic gives the fixed cost and workspace. The projection is λ × Q × (fixed + 2 × (opening + (K − 1) × follower)). The opening price is a verified first transition at the same A and J. For A=1311 and 1406 this is a shortened prefix of the primary table, a synthetic proxy. The matched 12/111/35 calculation uses its measured λ. The other shapes use the reference assumption 46.94. No refit or accepted λ is implied for those shapes.

The unit-price scenario uses the same price for the final transition even when zero padding changes the carrier count. It does not show that the synthetic transitions can be chained or preserve chemistry. For the primary shape, results.json also gives the sensitivity to substituting its real dense final transition when there is padding.

| J | L | 12/111/35 | 12/111/33 | 13/95/33 | 14/95/29 |
| --- | --- | --- | --- | --- | --- |
| 5 | 12 | 220.261 | 216.437 | 208.376 | 209.612 |
| 5 | 13 | 225.591 | 221.760 | 213.167 | 214.935 |
| 5 | 15 | 253.837 | 249.972 | 238.185 | 243.147 |
| 6 | 12 | 228.212 | 224.316 | 208.884 | 217.374 |
| 6 | 13 | 235.182 | 231.278 | 215.382 | 224.336 |
| 6 | 15 | 272.824 | 268.874 | 246.015 | 261.467 |
| 7 | 12 | 236.264 | 232.297 | 217.232 | 225.748 |
| 7 | 13 | 244.141 | 240.164 | 224.705 | 233.221 |
| 7 | 15 | 285.494 | 281.467 | 261.288 | 274.524 |
| 8 | 12 | 257.269 | 253.215 | 236.858 | 246.236 |
| 8 | 13 | 264.116 | 260.054 | 244.416 | 254.155 |
| 8 | 15 | 316.371 | 312.244 | 289.408 | 304.906 |
| 9 | 12 | 284.166 | 280.018 | 255.303 | 273.493 |
| 9 | 13 | 299.469 | 295.302 | 267.335 | 288.453 |
| 9 | 15 | 365.566 | 361.318 | 326.196 | 354.794 |
| 10 | 12 | 313.120 | 308.875 | 289.502 | 301.749 |
| 10 | 13 | 330.200 | 325.934 | 303.959 | 319.098 |
| 10 | 15 | 411.841 | 407.475 | 379.716 | 398.614 |

### Closest projected rows per shape

| Shape | J | L | Q | Fixed | Opening | Follower | Maximum follower for 200M | Maximum λ | M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12/111/35 | 5 | 12 | 405 | 6100 | 286 | 175 | 136 | 42.674314 | 220.261 |
| 12/111/33 | 5 | 12 | 405 | 5913 | 286 | 175 | 144 | 43.375245 | 216.437 |
| 13/95/33 | 5 | 12 | 405 | 5711 | 273 | 168 | 152 | 45.053112 | 208.376 |
| 14/95/29 | 5 | 12 | 405 | 5554 | 286 | 175 | 156 | 44.787517 | 209.612 |

**0 of 72 projections reach 200M.** The lowest was 208.376M. These measurements do not establish an accepted sub-200M submission or a general impossibility result. A positive demonstration would need one consistent fitted table with verified padding, a legal trajectory and an official accuracy pass.

### J=8 through J=10 with both endpoints priced at zero

For each row, remove both the opening and final padded transitions from the bill. At the assumed λ, the remaining K − 2 identical followers must fit within floor((200,000,000 / (λ Q) − fixed) / 2) CCX. The table shows the smallest overrun at each width, selecting the most favorable result across all four shapes and three follower types.

| J | Shape | L | Interior count | Unit price | Interior cost | Pass budget | Excess |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 13/95/33 | 12 | 8 | 274 | 2192 | 2145 | 47 |
| 9 | 13/95/33 | 12 | 7 | 337 | 2359 | 2064 | 295 |
| 10 | 13/95/33 | 12 | 6 | 432 | 2592 | 1986 | 606 |

36 of 36 J=8–10 cases exceed the budget from the interior alone. With measured opening and follower prices, the lowest projection in this range is 236.858M at J=8, L=12 on 13/95/33. This conclusion applies to these prices, ranks and λ assumptions. Different fitted data could have lower ranks or better decompositions.

## Checks and reproducibility

Across 212 saved loader receipts, 2332 mutations were rejected. Each record reports zero word, phase, selection and scratch errors, no Z_POW and at most 128 qubits. The full-family simulation runs inside the official verifier with 64 shots per address, both directions. The independent proof decodes each KMB and checks both endpoints and every independent HMR phase coefficient. Negative tests are symbolic. These are trajectory checks, with no universal-XOR claim for arbitrary input words.

The peak recorded Windows working set was 238,010,368 bytes. The guard requests a hard maximum working set of 238,000,000 bytes. The limit applies to physical residency. The verifier allocates large reference tensors. CPU workers ran serially with one thread requested for BLAS and OpenMP, CUDA hidden and no torch imports.

See [REPRODUCE.md](REPRODUCE.md) for the commands, [results.json](results.json) for the full ledger including the exploratory runs, [official.json](official.json) for the verifier receipts and [SHA256SUMS.txt](SHA256SUMS.txt) for file hashes.
