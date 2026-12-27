# Cold seven-bit FeMoCo76o113e experiment

**The chemistry gate failed.** The late 45-copy chart met the one-body and normalization targets with 19.341796 mHa and λ_eff 46.938417. Its two-body error was 28.709303 mHa. The lowest two-body error among the trials at the requested normalization and one-body accuracy was 28.705408 mHa on 48 copies. No best.zip, three-salt score, prize claim or upload follows from these results.

The independent circuit diagnostics below use the earlier 45-copy table called edit45. The two compiler variants regenerated the same numerical table and all fifteen KMBs byte for byte in a second extraction. They cannot be applied to a different word table without recompilation.

## What the starting number meant

The old 21.494 mHa number came from projecting a historical, fixed table into two larger coefficient spaces. The historical table itself had measured two-body error 29.952 mHa. The independent cold seven-bit reference from that study measured 31.765 mHa. The shift from 21.494 to 20.000 is 1.494 mHa. Achieving strictly below 19.900 would require more than 1.594 mHa even starting at that optimistic relaxation.

## Verified numerical inputs

The run started with the official FCIDUMP and fixed shift archive. The reference reader checked both hashes and preserved Google's float32 rounding of the electronic integrals. The source manifest lists the numerical inputs separately from documentation and prior code. No externally trained projector, weight, spectrum, density, tree, circuit, synthesis basis or solver plan was loaded. The two official source hashes for evaluation are recorded in official-math.json. The verifier entry point has SHA-256 `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`.

All 14 direct tree variants and the trained tables in official-math.json, extra-official.json and last-official.json were evaluated with the unmodified evaluate_dfthc_angle_words function on newly parsed references. The continuous-only control used evaluate_dfthc_vectors. No salt was run and no verifier shots were claimed. No uploaded score or competition eligibility was established.

## From integrals to a grid

Each symmetric 76 by 76 matrix becomes a vector of 2,926 lower-triangular entries, multiplying each off-diagonal entry by √2 to preserve inner products. Let M denote the two-electron target after the fixed shift. For group r let Z contain the packed unit projectors and Yᵣ = Wᵣᵀ Zᵣ. Stack the Yᵣ into Y. Two-body error is ‖YᵀY − M‖F.

Pivoted Cholesky, clustering by orbital profile, PSD Procrustes projection and a 600-step Adam fit seeded 9 groups of 186 directions and 56 copies. Row and copy deletion used the marginal change in squared residual and an increasing penalty before excision. Positive weights were parametrized by squares. Subsequent sphere L-BFGS solves used a damped inverse Gram block for the copies of each projector. The training scripts use a CUDA graph with an Armijo retry, normalized tangent projection and periodic preconditioner refresh.

| Continuous stage | Error before SOS scaling in mHa |
|---|---:|
| 186 directions and 56 copies | 14.142612 |
| 155 directions and 52 copies | 17.298168 |
| 139 directions and 50 copies | 19.233245 |
| 127 directions and 48 copies after excision and relaxation | 18.180658 |
| 127 directions and 48 copies after continuation | 13.325138 |
| 127 directions and 45 copies after continuation | 14.408754 |

The 14.408754 mHa result excludes the subsequent gap constraint. With the unmodified density and a rank-one gap projection it became 14.724372 mHa at λ_eff 46.927344. The 48-copy value became 13.670412 mHa at 46.923262. The continuous errors alone do not characterize a seven-bit submission.

An additional continuation met the requested simultaneous continuous targets. A strict float32 Armijo comparison had stalled around 14.556 mHa after gap correction. Allowing an absolute objective tolerance of 2 × 10⁻¹⁰ in the line search and periodically restarting the history allowed the fit to move. The float64 measurement at 9,600 steps was **14.444303 mHa at λ_eff 46.895109 and gap 3.914901** for 45 copies. The target used a 0.00232 displacement along the unit packed density outer product. The error measurement still used the original shifted Hamiltonian. This late experiment is separate from the earlier pair of diagnostic archive replays.

The common tree search compared the original chart, balanced, star, comb, Huffman, pivoted QR on the orbital profile, agglomerative, hybrid, four greedy variants and two single-objective trees. Greedy merging charged each pair for its actual squared distance to the nearest π/64 split, weighted by incoming squared amplitude. The initial screening heuristic held H fixed. For the official direct measurements each table instead received its own offset fit, exact gap adjustment and fresh one-body eigensystem. Direct rounding on the best two-body tree still measured 325.056328 mHa in this latter test.

The differentiable chart builds all active children at each level, then pulls back the residual through the same tree. The optimizer alternated a straight-through fraction of the rounding displacement, a periodic squared grid penalty and a sensitivity-ordered freeze. The 45-copy long schedule used the relative greedy tree. The 48-copy long schedule used the two-body greedy tree. Both locked all 85,725 angles over 120 stages and refitted the weights. A separate bounded-dual consensus approach did poorly, at 132.559 and 105.569 mHa before offset adjustment.

The late 14.444303 mHa continuation generated a new greedy tree from its own contracted Gram weights. The 120-stage quantizer yielded 28.773940 mHa and four subsequent discrete sweeps brought this to 28.689228 mHa before the offset fit. On 46 and 47 copies the continuous screens were 14.257474 and 13.725877 mHa, respectively. Their two short quantization runs measured 30.768645 and 32.153912 mHa for 46 copies and 30.389067 and 32.346171 mHa for 47 copies. These are screening values before the final offset adjustment. The 46- and 47-copy screens had a smaller optimization budget than the long runs on 45 and 48 copies.

## Discrete edits and continuous refit

For a single projector change d, its copy coefficients w and a = wᵀYᵣ, the exact change to the residual is a dᵀ + d aᵀ + ‖w‖² d dᵀ. Each sweep screened ±1 and ±2 in all 75 positions. It evaluated the retained single edits and their within-row pairs in float64 using the full residual. This is a screened search. It does not enumerate every two-position combination. A triangular Gram update accounts for interactions between earlier and later row changes. Each accepted prefix had negative squared-cost increments, and the final full-matrix result was checked against their sum to 2 × 10⁻¹² in squared Hartree. The 45-copy solve accepted 1,594 moves including 792 pairs. The 48-copy solve accepted 1,949 including 1,251 pairs.

For fixed Z the continuous solver works with the blocks ZᵣZₛᵀ and the change in WᵣWᵣᵀ about a directly evaluated residual. It optimizes the exact compressed polynomial with a smooth mixed-sign price. The inner solves are iterative. Global optimality is unknown. A control dropping the price reached 28.857097 mHa on 45 copies, at λ_eff 47.901480.

The offset solver alternated assigned-eigenvalue word sweeps with a Gauss-Newton step on the offsets. The Jacobian of the reconstructed error includes the first-order response of the exact eigenvalues. The final candidate is remeasured after a fresh assignment. Exact gap adjustment uses pᵣ = oᵣ / ‖oᵣ‖, W′ᵣ = Wᵣ + (s−1)(Wᵣpᵣ)pᵣᵀ and o′ᵣ = oᵣ/s. Thus W′ᵣo′ᵣ = Wᵣoᵣ. The absorbed one-body matrix stays fixed and the quadratic offset term sets the gap analytically. Independent column scales were compared with the rank-one result, selecting the lower exact two-body residual. The chosen gap was 3.914901 Ha.

| Measured table | e1 in mHa | e2 in mHa | λ_eff | Q | Heuristic Toffolis |
|---|---:|---:|---:|---:|---:|
| 45 copies, positive-weight screening | 18.656376 | 35.155953 | 46.926058 | 405 | 6,422 |
| 45 copies, before discrete edits | 18.534468 | 29.043146 | 46.999704 | 405 | 6,422 |
| 45 copies, after discrete edits | 19.200875 | 29.008005 | 46.996938 | 405 | 6,422 |
| 45 copies, stronger positive-eigenvalue penalty | 19.247121 | 29.057326 | 46.977607 | 405 | 6,422 |
| 48 copies, before discrete edits | 19.281466 | 28.825235 | 46.962006 | 405 | 6,658 |
| 48 copies, after discrete edits | 19.155123 | 28.665883 | 46.958131 | 405 | 6,658 |
| 48 copies, stronger positive-eigenvalue penalty | 20.908360 | 28.799166 | 46.928118 | 405 | 6,658 |
| 45 copies, late fit with refitted identity offsets | 19.341796 | 28.709303 | 46.938417 | 405 | 6,422 |
| 46 copies, short screen | 19.637599 | 30.778169 | 47.028980 | 405 | 6,500 |
| 47 copies, short screen | 19.225178 | 30.394694 | 47.008764 | 405 | 6,580 |
| 45 copies, positive fixed-word weights | 18.114602 | 29.540168 | 46.918526 | 405 | 6,422 |
| 48 copies, positive fixed-word weights | 19.216432 | 28.705408 | 46.915245 | 405 | 6,658 |

## Why fixed-weight refinements stalled

For each polished table we merged groups 1 through 4 and groups 5 through 9 and allowed an arbitrary real coefficient matrix inside each merged group. This removes PSD, copy rank and the original within-group sparsity constraints. Let A and B be orthonormal bases for the two projector spans, rotated into principal coordinates with AᵀB diagonal up to rectangular padding. For L = AᵀMA, R = BᵀMB and tᵢⱼ = σᵢσⱼ, the relaxation captures

    ‖L‖²F + Σᵢⱼ (Rᵢⱼ − tᵢⱼ Lᵢⱼ)² / (1 − tᵢⱼ²).

The code also reconstructs the projected residual directly to check cancellation. Its normal-equation residuals were below 7 × 10⁻¹⁴. The initial polished numerical floors were 21.810766 mHa for 45 copies and 21.978155 mHa for 48 copies. The late chart lowered the 45-copy floor to **21.336395 mHa**. That is about 0.158 mHa below the historical 21.494 figure. Even this enlarged coefficient space still misses the gate by 1.336395 mHa. The floor is independent of the copy count once the two-body projectors and groups are fixed. It is a floating-point calculation and gives no impossibility claim for other trees or word tables.

## Loader evidence

At fixed address order, the sign convention puts all words in 0 through 63. Changing the 3,472 cells with exactly zero incoming amplitude preserves the projector table. For each adjacent five-word XOR, the live-rectangle test picks four addresses forming a complete rectangle in the low/high split with every contributing word live. Their XOR cancels every low-only and high-only contribution. Thirty independent such XORs were found per loader for both 3+8 and 4+7. Since the canonical words have six bits each, this meets the 30-dimensional ceiling on the original table. Dead-cell edits alone cannot reach the specialized rank-23/24 profile at this order and gauge. This is a rank statement, not a circuit lower bound.

The diagnostic circuits use the 45-copy post-edit table. The first 4+7 pass cost 4,077 CCX with at most 127 qubits and 3,789 measurement symbols. All 15 serialized loaders restored the selection register, returned scratch to zero and applied the required XOR to all 35 independent incoming bits. Each measurement phase coefficient vanished. The second checker rejected 16 mutations in every loader. Word controls and Z_POW counts were both zero.

The first 4+7 per-loader counts in order from 0 to 14 were 273, 272, 271, 272, 273, 270, 273, 271, 272, 271, 273, 272, 270, 272 and 272. At λ_eff 46.996938 and Q 405, even 3,400 CCX per pass would project to 251.66M. The exact integer ceilings for strict 250M and 243M are 3,356 and 3,172 respectively. These are cost projections only.

The 3+8 route exposed 30 independent bits from each batch, computed a 96-product paired cover and used a wider prefix that releases three high wires as it completes. Loader 0 solved for a missing parity at the partial bank. Loaders 1 through 14 retained the full high space. This cost 247 CCX for loader 0 and 248 each for the other fourteen, a total of 3,719 per pass. The maximum width was 128. All 3,719 independent measurement phases canceled symbolically. The 15 loaders rejected all 240 negative mutations and used zero word controls and zero Z_POW. The improvement was 358 CCX per pass. The projected cost at the measured λ_eff and Q was 263,807,913, still above both objectives. The chemistry failure prevents this estimate from being scored. The slow narrow-prefix pilot was retired after the first loader's prefix search took about 298 seconds.

## Reproduction

The clean reconstruction started in a source-only extraction and reread the official data. All generated factors through the two 120-stage integer fits and both discrete-polish runs reproduced the recorded SHA-256 values. A second 45-copy offset fit and 3+8 compiler run regenerated all 15 binary loaders and the numerical submission. All 16 files and the complete diagnostic archive were byte-identical. The archive SHA-256 was `cd9339816aa74c2e54864637d96958fd994f7eebc60825c0f15373c6986242a6`. The two replayed compiler variants used independently compiled native kernels. Hash comparisons read the expected bytes only after generation.

The clean training process reported a 2,120,503,296-byte peak working set and 2,000,683,008 bytes of peak PyTorch GPU reservations. The latter is an allocator measurement and excludes other workloads and the driver context. The machine was shared. The deterministic GPU stages used the RTX 5050 Laptop GPU and limited PyTorch to 23.5% of the physical device. No WSL verification ran because the numerical gate failed.

See TRAINING.md, inputs.json and environment.json. The archive excludes numerical checkpoints and generated circuit plans. The checked diagnostic outputs and raw logs stay in the experiment directory. The original source licenses and notices are retained.
