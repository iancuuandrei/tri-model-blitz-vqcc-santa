# FeMoCo dfthcsos · Council 4 · Round 2 · Astra

26 December 2026 · Independent CPU replay, adversarial comparison and RTX 5050 implementation decision

**Decision.** Train tied from iteration zero with a regularized block-Kronecker L-BFGS solve. Use a short pass of 40 stiff-first locks as the first hard test. Preserve stiff locks and re-open the soft tail for a second pass. Keep the 10-wave M5 and fully differentiated periodic objectives as matched controls. Fit the normalization and the actual loader constraints early enough to move W. I withdraw the recommendation to lead with periodic QAT from [my first round][r1a].

The decisive numbers on the common 24-orbital checkpoint are **36.386 mHa for 40 stiff-first rounds, 38.565 for periodic and 38.901 for M5, all with compensated pairs**, each at about 40 single-thread CPU seconds. These values measure the full hard-grid e₂ of the reduced model. At 120 CPU seconds the 160-round stiff-first schedule won with **36.030 mHa**. The same-time ranking of the schedules matters more here than a cross-report percentage.

**The compiler and λ are independent barriers.** Opus's 11/127/37 table passes the official chemistry limits. My FP64 recheck gives e₁=16.399480, e₂=19.915914 and λ_eff=49.960340. With those directions and group cores fixed, every offset choice and copy rotation has **λ_eff ≥47.584735** by a numerical dual witness. The new 19.90 buffer also fails by 0.015914 mHa. The true 1,024-row shear with 25% reserved low bits required **6,724 CCX/pass** under my fixed 5+5 dictionary plus repairs. Even changing the reserved bits cost **5,630**. Both missed 1,680. For 10/127/41 the [Opus dossier][od] says open, with a forecast. I found no corresponding passing table in its runs. No new candidate is certified here.

## 1. Continuous discrepancy resolved

I read the complete [Fable][r1f] and [Neon][r1n] manifestos and checked the executable implementations, saved arrays and raw logs. [r2_fit.py][fit] gives three controls missing from the original comparisons.

1. **The S2 geometry is identical.** All three 6/40/15 implementations use 15 unordered group pairs, eight distinct directions per pair, 120 directions total, 2,760 angles, 3,600 weights and 8,640 ordered projector pairs. The incidence arrays are elementwise equal. The largest entrywise difference of Fable's M₂₄ and the first 300 packed pairs I streamed from the hash-checked FCIDUMP is 6.94×10⁻¹⁸ Ha. I used the latter for every replay. Neon's 43.370 refers to *sparse* S2(8,30,11) with 128 rows and 88 copies. Its actual S2(6,40,15) quantization start was about 34.79. The regular S2 graph has every edge weight 8, so a group-label permutation cannot improve that graph objective.
2. **The earlier budgets differed almost elevenfold.** Astra had eight single-thread CPU seconds. Fable used a 90-second wall limit, up to two BLAS threads, and recorded 16,330 / 23,718 iterations on two random starts. My original regularized run got 879–1,020 function evaluations on three starts. Wall time, CPU time, accepted iterations and objective evaluations are different quantities.
3. **The initial inverse matters, but it does not explain the whole gap.** I put the metrics behind the same retraction, Armijo and history code from [tlab.py][tlab], using one thread and process CPU time. The 30-second snapshots below are from the same run as each eight-second snapshot. “Row” uses my coupled orbital inverse and right-hand copy inverse. “Schur” also compensates within-group projection and uses a left inverse. Both are rescaled for Fable's objective convention. There is no extraneous local fit, rank change, initialization time or sweep inside this comparison.

| Start and H₀ | 1,000 iters | 2,500 iters | 8 CPU s | 30 CPU s | 90 CPU s |
|---|---:|---:|---:|---:|---:|
| Random 17, block Kronecker | 31.53 | 26.94 | 27.91 | **22.53** | **21.91** |
| Random 17, row | 32.89 | **26.74** | **27.89** | 22.79 | — |
| Polar 42, block Kronecker | 32.49 | 28.21 | 28.28 | 25.61 | — |
| Polar 42, row | 35.01 | 30.21 | 31.12 | 27.10 | — |
| Polar 42, compensated | **30.57** | 27.35 | 29.98 | 26.34 | — |

[Trajectory and checkpoint hashes][fitjson]. On the identical random start, changing the time budget with the same H₀ bought 6.00 mHa from 8 to 90 seconds. Swapping the two inverses at eight seconds changed the result by 0.02 mHa. At 30 seconds the gain from the Kronecker metric was 0.26 on the random start and 1.49 on this polar start. My early fit was undertrained. The polar seed started at 720.55 versus 6,838.90 for random, then lost over a longer unregularized solve. A graph-aligned initializer on a nonuniform cover is still worth testing. Its initial e₂ cannot be a hard rejection test.

### Exact formula and the convention trap

Let Z contain pᵢ=pack(uᵢuᵢᵀ), Pᵣ gather distinct rows, Yᵣ=WᵣᵀPᵣ, E=YᵀY−M, aᵢ=Σ_{(r,b)→i} Wᵣ[b,:]Yᵣ. For Fable's f=‖E‖², K=PᵣPᵣᵀ and Γ=YᵣYᵣᵀ, the GN weight block applied to D is

```text
4 [ K D Γ + (K W) Dᵀ (K W) ].
```

The inverse in the code keeps the first summand. Diagonalize both Grams, floor each eigenvalue at 10⁻⁶ times its own maximum, apply ¼ K⁻¹ g_W Γ⁻¹. Use 1/(8‖aᵢ‖²) on tangent rows with a global relative floor 10⁻¹². In chart coordinates multiply the denominator by incoming amplitude squared before flooring. Refresh every 50 continuous or 40 chart iterations. Memory is 15 secants. This is the exact inverse of a **surrogate**. The neglected transposed term and inter-group blocks generally matter. The exact copy-rotation gauge makes full unregularized H_WW singular. With L=f/4 multiply the inverse by four. The legacy [Fit.pre][fit48] has both factors, whereas the later signed [Local][loc48] and [Transport][transport] use different metrics.

A conditional PSD eigensolve is exact for one block with the others held fixed. One sweep cannot provide a global profile W*(U). The early solver comparison favors joint steps. Reset history after a material change to the active set or a nonlocal weight refit, keep it across an anchor refresh that represents the same objective. Fable's compressed HVP cost need not equal a full gradient. The action Y(δYᵀY+YᵀδY)=(YδYᵀ)Y+(YYᵀ)δY uses RC-square products and a cached Gram. That makes truncated GN a plausible recovery step after a difficult lock.

### The correct starting point for the showdown

The [noise-aware cache][cp] at κ=0.01 has SHA-256 `20a1fbadedc64bbd9edc171de2d1d5e01f8dff2cc81d53f59bb10705b7c21f95`. Its continuous e₂=24.41860683, Σ‖a‖²=10.6380 and entrywise ‖W‖₁=152.6023. The saved κ=0 unregularized fit has 21.82446, **52,779.0** and **6,980.26**. The latter is a poor quantization start. The κ=.003 fit has 22.57666, 11.8850 and 171.8705. I used it as a separate robustness test. These are reduced cold checkpoints for comparison only. Production starts from the official files.

The [training script][noise] used a **six-bit** Δ₆=π/32 for regularization, even when testing seven-bit outputs. In its f convention the objective is f+κ Δ₆² T/12, T=4Σ‖aᵢ‖² Aᵢ with Aᵢ=Σₚ depthₚ uᵢₚ². For L=f/4, the coefficient on Σ‖aᵢ‖² Aᵢ is therefore **8.0319×10⁻⁶** for κ=.01, equivalently κ₇=.04 at Δ₇=π/64. A factor of four is easy to lose here. The entrywise ℓ₁ statistic is useful for diagnosing degeneracy. It cannot determine Λ or λ_eff.

## 2. Equal-checkpoint quantizer showdown

[Driver][show], [40-second results][main], [strided results][stride]. Same U, W, 23-edge balanced chart, precision, incidence, packed target, numerical thread count and final weight objective. Input and chart construction are common setup. The timer includes stiffness evaluations, proposal construction, retries and optimizer work. The core gets 35.5 CPU seconds plus 0.5 for cyclic rank-constrained refits. From its exact saved in-memory state I branch twice for four more seconds, either continuing the block solve or mixing pair moves and exact arrowhead updates. Each branch is charged for its own full path. The unstopped main paths used **40.000–40.047 CPU seconds**. Output serialization, independent readback and e_out diagnostics are outside the timer. The machine was shared and wall times varied. The fixed starts are reproducible. Timing can change iteration counts.

* **Periodic.** My live amplitude/response gradient from [engine.py][eng], 96+3 stages, eighth-power stiffness ramp to a cap of two, then 2/12/72. I use the same Kronecker inner solver as the locking arms.
* **SHL.** Fable's [cumulative schedule][fq] locks round(2,760×.003×(1/.003)^(k/(K−1))) stiffest words, recomputed on the current solution. Skip empty increments. The rank order is ‖aᵢ‖²mᵢₑ². Free angles and W are reoptimized before the next stage. I compared K=40 and 160 at equal time.
* **M5.** I call Neon's [actual strided chemistry routines][n6] with raw coupled GN blocks, wave fractions 2.5/5.5/10/16/24/35/50/68/85/100%, 32 words in early blocks and 64 later. This run used 63 blocks, 33 with the supplied reduced-basis routine. The identical preconditioned optimizer absorbs each wave. A nearest-only control uses the same ten-wave selection and reoptimization, removing the coupled proposal. I separately called the peer's original driver with its SciPy inner solve. The latter gave 49.144 before and 49.139 after the common final fit in 17.20 CPU seconds total. That is a fidelity check outside the matched comparison.
* **Compensated pair tail.** A packet tests 20 IDs, each with two tree projections and four signed nearest candidates. Sum the exact low-rank updates over the two incident groups, include all disjoint pair cross terms, and check the full nonlinear objective. After a successful packet I compute the exact conditional top-C update in each affected group. Removing the changed projector leaves a common orthonormal basis. Its projected target is diagonalized and the updated innovation appends a different last row/column, a change of rank at most two. The actual change in W may have full column rank. Final full-grid acceptance is checked. No claim of global integer or joint-weight optimality is involved.

| Same S2 continuous e₂=24.418607 | Gradient calls | Fixed words + W | q component | With pair + border tail | Paid tail gain |
|---|---:|---:|---:|---:|---:|
| SHL 40 | 7,379 | **36.3961** | 26.99 | **36.3863** | .0097 |
| SHL 160 | 4,979 | 37.6782 | 28.69 | 37.6775 | .0006 |
| Nearest, same M5 order and 10 waves | 6,599 | 37.9744 | 29.08 | — | — |
| Periodic 96+3 | 6,265 | 38.8227 | 30.18 | 38.5652 | .2575 |
| M5 10 | 6,007 | 38.9307 | 30.32 | 38.9005 | .0302 |

Here q=√max(0,e₂²−e_c²) is a descriptive quadrature difference. At this budget SHL 40 plus the pair tail beats periodic plus the same tail by 2.179 mHa and M5 plus that tail by 2.514 mHa. The isolated **ten-wave nearest** control beat M5 by 0.956 mHa on fixed words. Neon's large gain is not a transferable discount on #48's 15.3. The two paths optimize different objectives and receive different numbers of continuous updates within the same clock. A comparison of the last two rows alone is insufficient to assign credit to the coupled proposals.

**Why fewer locks won.** The [original K=160 result][k160] of 36.0598 used 31,641 gradient calls and 206.98 elapsed seconds before GLS. My 160-round path got 4,979 calls. K=40 allowed many more updates between actual changes in the locked set. Do not select K independently of the inner solve budget. The Babai pivot argument for ordering is useful under a positive definite local quadratic model with specified random phases. Neither its sphere-average bound nor its pivot prediction is a deterministic guarantee on one nonlinear table.

**Two checks on Neon's reference.** In [02 M1][n2] the objective recomputes μ=‖a‖² and subtree masses, yet adds only the direct sine gradient. The W derivative of μ and parent-angle derivatives of the mass and carrier are absent. On the common start at τ=.048, the relative gradient discrepancy was **33.649%**. In the normalized missing-gradient direction the central difference was +0.018133987078, the full derivative +0.018133987073, and M1's −0.000461410495. [Diagnostic][num]. This invalidates an attribution to the full live-gradient #48 solver. It does not erase the six reported results for Neon's specific implementations. Also, the printed “25–36% in all six” includes a 16.8% six-bit S2 result. The projected per-group Schur scalar used to order M5 is a weighted approximation. Projecting one δp out of a group is exact as a projector-space calculation. It is not the global elimination of all unlocked variables in JᵀJ.


### Robustness and longer runs

On the second [κ=.003 checkpoint][cp2], under the [same 40-second protocol][check], the results before→after the paid pair tail were 36.922→36.902 for SHL 40, 37.735→37.662 for M5, and 39.485→39.319 for periodic. M5 and periodic exchanged places. SHL 40 won both starts. These two checkpoints use the same seed with different regularization. They are not independent statistical replicates.

At a [120-second CPU cap][long] the leading schedule changed. The 160-round route reproduced the published 36.06 to about .03 mHa on the same saved start. It needed enough inner work for hard decisions to relax.

| Method | Gradient calls | Fixed words + W | With compensated pair + border tail | CPU seconds incl. pair tail |
|---|---:|---:|---:|---:|
| SHL 160 | 18,588 | 36.0309 | **36.0301** | 119.52 |
| SHL 40 | 23,575 | 36.3478 | 36.3369 | 120.02 |
| Periodic | 25,668 | 38.5101 | 38.2449 | 120.02 |
| M5 | 29,658 | 40.9904 | 40.9492 | 120.00 |

The no-pair weight solver stopped on convergence for SHL 160 at 115.53 seconds. Its four-second tail changed less than .001 mHa. M5 got worse at the higher budget. These are fresh schedules with changed work between irreversible decisions. They do not form a monotone sequence of iterates. Retain the best hard table across schedules. [All 35 small snapshots][checked] were re-decoded independently. Maximum discrepancy from logged errors was 3.56×10⁻¹⁴ mHa or less.

The production implication is to allocate enough free-variable work per new hard decision. Use the short pass to screen the basin and the longer pass for difficult survivors. I would not use graph clustering of the coupled blocks as the default. The unclustered M5 already loses to the ten-wave nearest control on the primary start. A trial of clustered blocks should debit its construction time and compare against that control. A summed tied carrier is compulsory in the Jacobian. The finite step includes Σᵣ‖tᵣ‖²δpᵀδp with tᵣ the sum of incoming coefficient rows in group r. It belongs in the **actual trial recheck**. The GN matrix is a first-derivative Gram. Adding just one residual-curvature term and calling it the exact Hessian would omit the chart second derivatives and other parameter interactions.

### How much tying hurts

Fable's data change both multiplicity and independent row count. The reported private / two-way / three-way q/e_c ratios 1.02 / 1.10 / 1.22 compare 240 / 120 / 80 independent directions. Neon's S4(8,30,10) has just 60 directions and e_c≈206.33 mHa. Neither design isolates multiplicity.

I held **N=120, B=40, RC=96, chart, random seed, κ and budget** fixed in [a new experiment][ties]. Multiplicity four is two complete pair designs superposed with a deterministic permutation. The projector and weight dimensions are fixed, but group sizes in copy space, coverage and the optimization landscapes still change. Each fit used up to 30 CPU seconds followed by 30 seconds for SHL 40 and 100 conditional sweeps. The continuous solver stopped slightly early on some arms. [Raw results][tiesjson].

| Multiplicity | R/C | Ordered pairs | Continuous | Hard grid | q | q/e_c |
|---|---|---:|---:|---:|---:|---:|
| 1 | 3/32 | 4,800 | 26.836 | 37.588 | 26.319 | 0.981 |
| 2 | 6/16 | 8,640 | 26.993 | 39.518 | 28.863 | 1.069 |
| 4 | 12/8 | 12,124 | 26.984 | 37.766 | 26.423 | 0.979 |

This is a counterexample to a universal monotone surcharge, not a forecast of the shear's error. It changes the risk ranking of layout experiments. The 902/3452 cover has 2 / 178 / 128 / 640 IDs occurring 1 / 2 / 3 / 4 times. Keep it first. Use **1920** on 14/127/30. The 1928 collisions are 968↔1088 through 971↔1091 in group 7. Keep 1856 on 13/127/32. The 11-group private Opus run went from 13.16 continuous to 20.22 after one pass and 19.62 after a second, giving q/e_c≈1.11 before its finish. Its [code][ot] keeps the stiffest decisions and frees the soft remainder. Neon's failed “re-open the top 20%” intervention does the opposite. Tree entropy bounds on independent local noise do not bound coordinated reoptimization gains. The pooled-tree 27.774→23.413 comparison also changes the product count from 3,444 to 2,975. Measure on a common tree before attributing a gain to a solver.

## 3. Strided training and physical compiler costs

### 3.1 Reduced chemistry, fixed low bits

I replayed [the 07 protocol][n7] using its raw coupled block proposals, the shared inner solver and the κ=.01 checkpoint. A cell with k reserved bits must satisfy q≡p mod 2ᵏ, where p is drawn once with a fixed seed. The allocation sorts the marginal costs 3·4ʲhᵢ with hᵢ=4‖a‖²mᵢ². The supplied implementation permits **k through 5**, not only 3. Percentages use 6 non-gauge bits per two-body word. ε is extra **independent snapping variance** divided by the original variance. A fresh hard result is measured for each mask. The same stride/offset arrays are used for each matched M5/SHL pair. SHL ranks by h·4ᵏ and M5 by its group-adjusted estimate times 4ᵏ. All emitted numerical checkpoints were read back, with every congruence checked.

| Reserved | ε | Strided M5 | SHL 40 | SHL 160 |
|---|---:|---:|---:|---:|
| 0% | 0 | 38.931 | **36.396** | 37.678 |
| 10% | .00123 | 39.524 | — | — |
| 17% | .00647 | 40.905 | **38.387** | 38.685 |
| 25% | .02598 | 44.067 | **39.802** | 41.071 |
| 29.221% from ε=.05 | .04999 | 47.487 | — | — |
| 30% | .05615 | 47.386 | — | — |
| Structural 20.29% on this 23-word tree | separate | 86.30 | 82.71 | — |

[Strided log][stride] and [additional controls][extra]. At 30% M5 costs **+21.72%** versus the same M5 at zero and about **+30.2%** versus SHL 40. The ε=.05 result is worse than corrected periodic + pairs by 8.92 mHa. The fact that Neon's original 74.47 improves on its 77.17 periodic implementation is consistent with that baseline's weakness. It already costs +19.7% relative to its own 62.21 M5. A random fill is a sample, not the worst case. Fable's “25%” fixes three bits in the softest half with zero residues, whereas my allocation spreads the cheapest marginal drops. The results need not coincide. At 17% and 25%, here the SHL 40 costs relative to its own zero baseline are 5.47% and 9.36%.

### 3.2 Fresh full-size tables and why #6 is not a generic price

[Fresh fixture builder][fresh] starts from the independent raw-derived #37 [continuous seed][seed37] at **14.277235 mHa** and reads only the 75-edge topology from its [chart][tree37]. The older 14.941473 number is a separate gap-adjusted continuous control. The one-body words are regenerated from the eigenvectors of the raw shifted A. No historical integer payload or external trained table enters the fixture. The fresh grid has 1,219 rows, 85,725 two-body words and 5,700 one-body words. I generated all words anew on the actual 76-orbital tensor using the same ten-wave fractions and supplied strided block solver. For this **coding stress test** I freeze the response within each wave, perform one inexpensive continuous preconditioned backtrack per wave, and re-evaluate the exact physical tensor in FP64. This is intentionally a short numerical path. It does not approximate the converged chemical score. All six full-size grids miss chemistry, hence their official scores would be infinite.

The [#6 dossier][six] reports 247,260,356.9348 for **five 3+8 leaders (1,222) plus ten 4+7 followers (2,081)**, totaling 3,303 CCX/pass. The input was specially structured. The release builder requires an archived input digest, so I never ran that builder or opened its seed. A 1,024-address quotient also does not fit the hard-coded 1,216+3 slices.

I extracted [prepare_47_batch][f47] without top-level data-loading code and applied it to each new 1,219-row table. I first propagated child signs in reverse tree order, imposing b₅ XOR b₆ equal to the expected five address monomials. The gauge preserves projectors and every b₀. On the ten follower batches every b₀ transition must obey

```text
qₖ(h,l,0) XOR qₖ₋₁(h,l,0) = Hₖ(h) XOR Lₖ(l).
```

This is a bipartite parity consistency test. A nonzero XOR around any fully mandatory cycle is a proof of failure under those fixed address labels. Before assigning any holes I drop every equation touching a reserved or structurally dead endpoint and test the rest by two independent methods. For **10%, 17%, 25% and 30%**, all **50/50** lane constraints are inconsistent with the protected one-body rows. Even granting complete freedom on every one-body address, **50 / 48 / 44 / 39** of 50 are inconsistent, respectively. All ten literal follower preparations fail at every water-filled rate. Mixed column rank is 30 per follower versus the supported 23–24. The engine allows its masked witnesses on bits 2–5 only. It cannot consume arbitrary holes in b₀ and b₁. [Support audit][supportjson].

These contradictions survive even if the free bits can be redrawn without chemical cost. They concern the evaluated labeling and masks. Jointly changing the labeling, solving the parity equations before quantization or changing the compiler can alter the result.

### 3.3 Constructive costs and the fixed-point trap

I implemented a [truth-table accounting fallback][price] for independent 4+7 (77×16) and the original 5+5 budget, J=5. In 4+7 the high domain is a down-set. Its 69 nonlinear monomials plus the 11 low ones cost 80 CCX per batch. With 11 address wires, 35 payload wires and two temporary controls the width is 128. Maintain the span of all pure functions and already paid mixed functions. Project the next XOR transition onto it on mandatory rows, then pay the exact GF(2) rank decomposition of the remainder, pairing outer products by the usual mixed-product identity with pure corrections. Each paid product can feed several outputs. Reconstruct the entire actual next payload and carry it into the next difference. Check forward and reverse endpoints over all addresses.

For 5+5 use a separately labeled **1,024-row prefix** of the same freshly generated words as a coding fixture only, with the original 58-product span and 52 cache products per batch plus both shear gates. This does not claim that truncating a private fit produces a valid quotient chemistry fit. All **405 of the 405** remaining output columns after three anchors per batch fail span membership even with holes on the water-filled tables. The strict 1,680-cost projection loses data. I charge additional mixed functions until every required equation is met. These are constructive upper bounds for the stated algorithm, not lower bounds on all compilers.

| Water-filled two-body bits | Fixed 4+7 CCX | Conditional score, M | Refill 4+7 CCX | Changed bits | e₂ before→after refill | Fixed 5+5 | Refill 5+5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0% | 4,573 | 295.832 | 4,573 | 0 | 168.00→168.00 | 6,717 | 6,717 |
| 10% | 4,570 | 295.718 | 4,442 | 25,586 | 172.53→174.83 | 6,727 | 6,353 |
| 17% | 4,575 | 295.908 | 4,324 | 43,920 | 160.82→169.11 | 6,716 | 6,016 |
| 25% | 4,571 | 295.756 | 4,134 | 64,210 | 143.99→167.51 | 6,731 | 5,637 |
| 30% | 4,571 | 295.756 | 4,011 | 77,177 | 140.78→184.63 | 6,726 | 5,388 |

[Full price ledger][pricejson] and [independent FP64 readback][readback]. Conditional scores use λ=46.92 and (H,Q)=(6422,405) for the private fixture. “Fixed” reproduces each canonical word exactly. “Refill” preserves the specified upper bits after canonicalization but allows a **different** low residue, so cost savings do not belong to the original trained table. At 30%, the 4+7 saving in that optimistic case is only 12.25% and changes 44,419 words. At 25%, the changed 4+7 table would price at 279.148M if chemistry and λ passed. They do not. At 25% on the 5+5 prefix with (H,Q)=(6517,406), the corresponding fixed and optimistic prices are 380.590M and 338.910M.

### 3.4 Full 1,024-row shear regenerated from raw inputs

I also priced the **actual quotient**, removing the prefix assumption. The [seed reconstruction][qinit] streamed the checked FCIDUMP and fixed shift, retained the top 500 eigenmodes and reproduced Neon's [alignment experiment][qseed]. The 26/127/16 incidence array was independently checked against the shear. Its initial e₂ fell from **2,113.466 to 1,417.490 mHa**. The [fit][qsrc] used the 416 required copies, a response-weighted Huffman tree, γ=8.0319×10⁻⁶ and the joint Kronecker solver. In 75.83 CPU seconds, 240 accepted steps and 248 evaluations it reached 81.79359 in the direct FP32 objective. [Independent FP64 reconstruction][qcheck] gave **81.80254**. That 0.00894 mHa discrepancy already exceeds my proposed 0.001 mHa arithmetic tolerance. The short fit illustrates the need for anchored residuals. It cannot settle the converged capacity of this cover.

The [new hard grids][qtest] have 76 protected one-body rows plus exactly 948 shared two-body rows. I used the same short ten-wave approximation as in the private coding test. The [full truth-table audit][qprice] charges for every extra basis product and decodes each completed table afresh.

| Reserved | Fixed CCX | Refill CCX | Refill price, M at λ=46.92 | Changed bits | FP64 e₂ fixed → refill |
|---|---:|---:|---:|---:|---:|
| 0% | 6,724 | 6,724 | 380.324 | 0 | 203.239 → 203.239 |
| 17% | 6,730 | 6,007 | 353.007 | 36,162 | 202.846 → 206.097 |
| 25% | 6,724 | 5,630 | 338.643 | 53,400 | 203.967 → 215.152 |
| 30% | 6,720 | 5,402 | 329.957 | 64,478 | 204.710 → 227.445 |

All 405 non-anchor columns still failed the 58-product span even with allowed holes. The 25% optimistic completion changes enough physical words to add **11.19 mHa** without a W refit. All four grids fail the physical threshold, making the displayed prices strictly conditional. The computations reject the tested dictionary and fixed mask combinations. They do not prove a lower bound for arbitrary dictionaries.

### 3.5 Positive control with the actual #6 solver

I made one additional **20% structurally pinned** 1,219-row grid. All words are even, every fifth word is a multiple of four, including one-body. Reflection and whole-row sign cannot change these residues. All 50 b₀ equations are now satisfied and all ten follower ranks are 24. This is deliberately stronger than necessary, chosen to test the compiler contract. It costs **300.881 mHa** on the short full-size fit and about 82.71 on the reduced SHL 40 control, so it is scientifically useful as a compiler test, not a proposed chemistry fix.

[Dry solver][native] selects the peer's numerical functions and CPU library, replaces operation collection with a simultaneous two-direction bitset simulator, and stops short of binary encoding. It checks every input address, output payload, scratch bit and every HMR phase coefficient. It forbids even dead-cell edits for this test. No instructions were serialized. [Batch evidence][nativejson]. The default 3+8 search left batches 1, 7 and 11 unresolved. A [retry][nr] on leaders 1, 5, 7 and 11 changed only `d_target_list=(20,18,17)` to `(12,)`. It completed all four. Since every trial keeps the gauge table immutable, I could select the cheaper checked schedule independently per batch.

The [complete symbolic schedule][nselect] uses default leaders 0 and 5, the three recovered leaders and all ten default followers. The five 3+8 leaders cost **1,240**, the ten 4+7 followers **2,170** and the total is **3,410 CCX/pass** with maximum width 128 and 1,538 phase events. With H=6,422 and Q=405 this prices at **251,632,429.2** if λ=46.92 and chemistry passes. The actual grid fails chemistry. No official binary verifier was run. Even the followers alone exceed 1,680. On this machine the default leader search used 218–272 CPU seconds **per leader**. Follower searches used 26–60 seconds each. The combined default attempt took 1,660 CPU seconds before recovery.

**Adopt joint constraints on the actual transitions.** Model the actual transitions over GF(2). For each candidate future hardware-supported table first decide the orientation tags and an immutable basis for the priced upper products, then track the allowed residues in the canonical chart. Maintain a ledger for (basis, paid masks, actual words, projected chemistry). Parameterize parity-consistent b₀ transitions by high/low variables or solve their XOR equations directly. On a chain, preserve one high-stiffness anchor per connected component and propagate parity relative to that anchor, instead of setting an entire plane to zero. A b₁ constraint must account for reflection and carries. An upper-plane freeze prevents basis drift only if carry-crossing steps are rejected or the full table is recoded. Re-evaluate the completed table before accepting, never count a new fill with an old error. If the unrestricted e_out already exceeds threshold, reject that completed set of directions immediately. The verified 4+7 code remains a control for this architecture. The 1,680 limit is still open.


## 4. Normalization, complete positivity and the real chemistry check

The [independent readback][opus] rebuilt A and M from the checked packaged files. It decoded the submitted words and recomputed the Hungarian assignment, H′, e₁, tiled packed e₂, Λ and g. The [11-group submission][opustable] hash is `91aa66f515b5c1f1ef7ba275aa6e9d0b2ae4ba7cfbb5df5f0d9654d58634bff2`, matching the [Opus report][opusreport]. The largest absolute difference from that report's official metric vector was 2.17×10⁻¹². Opus used a #48 continuous start. This is a grid and chemistry result on CPU, not an independent end-to-end cold CPU fit or a certified circuit score.

### Correcting Fable's equivalence

Use s=Wᵀ1, b=o+s, ℓⱼ=‖W_:ⱼ‖₁ and H=A−unpack(Yᵀo). The [official definitions][math] imply, with c₀=559.1324731485038,

```text
g = −c₀ + 2 tr(−H)₊ + ‖o‖²/2
λ² = g(c₀ + F)
F = 2 tr H₊ + Σᵣ Fᵣ
Fᵣ = ½ Σⱼ [(ℓⱼ + |bⱼ|)² − oⱼ²].
```

For an actual nonzero column, zero copy excess requires single-signed weights **and** b of the opposite weak sign, equivalently o opposite to s with |o|≥ℓ. For example W=[1], o=+1 has a completely positive core, |o|=ℓ, but Fᵣ=4. With o=−1 it is zero. A completely positive WWᵀ of cp-rank ≤C characterizes whether a single-signed factor exists when the offsets are free of every other requirement. It says nothing about whether those offsets satisfy the spectrum, gap and e₁ budgets.

The exact statement under a **joint copy rotation with the offsets carried along** uses the augmented factor

```text
Xᵣ = [ Wᵣ ; −bᵣᵀ ],    Gᵣ = Xᵣ Xᵣᵀ.
Fᵣ = ½ 1ᵀ ( |Xᵣ| |Xᵣ|ᵀ − Gᵣ ) 1.
```

The sum is zero iff every column of Xᵣ is single-signed, by equality in the triangle inequality. If some joint rotation makes Fᵣ zero, sign-flipping columns makes Xᵣ nonnegative. Conversely any nonnegative factor of Gᵣ with ≤C columns can be zero-padded and has the form XᵣO for orthogonal O by equality of the row Grams, including deficient rank. **The correct invariant is complete positivity of the augmented Gram with cp-rank ≤ C.** This fixes the missing offset condition.

### Cheap bound, gradient and all-offset extension

For K=XXᵀ, T=|X||X|ᵀ, choose any B⪰0 with off-diagonal entries ≤1. Since T−|K| is entrywise nonnegative and zero on the diagonal,

```text
Fᵣ ≥ B₀(K) = Σᵢⱼ(−Kᵢⱼ)₊ + ½ max(0,−⟨B,|K|⟩).
```

Take the negative-eigenspace projector of |K| and scale to max positive off-diagonal 1−10⁻⁹. Hold B fixed during a short update. On the active smooth portion let S=(11ᵀ−B)⊙sign(K)−11ᵀ. The X gradient is SX. For W-only K this is the Round 1 gradient. With augmented X=[W;−bᵀ], let R=SX and r be its last row. For variables (W,o) the gradients are R_top−1r and −rᵀ. Recompute the certificate and exact F after the step. Use sign(0)=0 as a symmetric subgradient choice. A [central-difference test][augsrc] across all eleven Opus groups varied W, o and both together, shrinking h until both sides retained the Gram signs. The maximum absolute discrepancy divided by max(1, |directional derivative|) across [33 checks][aug] was **6.11×10⁻¹⁰**. This bound is a necessary test and a training signal. The actual ℓ₁ objective remains the acceptance criterion.

For arbitrary offsets use the unaugmented W core bound summed as B_W. Set m=3.914898. For 0<τ≤(c₀+B_W)/m and −2I⪯D⪯(2/τ)I, d=pack(D),

```text
λ² ≥ m [c₀+B_W+η],     η = τ [−c₀−m + ⟨D,A⟩ − ‖Yd‖²/2].
```

Indeed g≥m bounds the spectral product below by 2m tr H₊ and (g−m)(c₀+B_W)≥mτ(g−m). The spectral terms dominate τ⟨D,H⟩. Completing the square in o gives η, with Y gradient −τ(Yd)dᵀ. Project accelerated iterates onto the stated eigenvalue interval and evaluate feasible points only. The proof needs dual feasibility, not optimality. I used an inward spectral margin of 10⁻¹⁰. The numerical results are FP64, without directed-rounding interval certification.

| Table | e₁ / e₂ | Actual λ | B_W | Augmented B₀ sum | Rotation-only lower λ | All offsets + rotations lower λ |
|---|---:|---:|---:|---:|---:|---:|
| Opus 11/127/37 | 16.399 / 19.916 | 49.96034 | 16.22179 | 19.27618 | 47.72176 | **47.58474** |
| Opus 15/127/28 | 16.243 / 18.138 | 47.36175 | 1.05433 | 1.14025 | 46.96890 | **46.96418** |
| #48 release 13/127/32 | 17.995 / 19.937 | 47.51242 | .88729 | — | 46.95104¹ | **46.92610** |

¹ Earlier rotation bound using separate terms. [New Opus witnesses and measures][opusjson] and [Round 1 core tests][core]. For the 11-group case the unaugmented B_W alone is already above the **entire** F budget of 3.201374 at g=3.91491. Orthant rotation at the finish cannot fix a bad choice of core. The bound also explains why using ‖W‖₁ as a direct λ proxy is unjustified.

The [gap dual][gap] gives a useful optimization direction. With 0⪯D⪯2I minimize ⟨D,A⟩+‖Yd‖²/2, then o=−Yd at a saddle. For the unscaled objective ‖E‖²/2 the constraint g_min≤g_target gives the rank-one target shift +(ν/2)ddᵀ at a stationary point. It is not the whole coupled problem. The original constraint is g>m, equality at m fails, and e₁ and the column cost can force another o. A shifted fit's unshifted error includes the cross term with its residual. It cannot generally be obtained by adding the shift in quadrature. Monitor the raw M.

## 5. Production decision for one RTX 5050

These are explicit engineering choices for the production run. This round used zero GPU. The purpose of a kill gate is to stop an unpromising route within its allocation. Only a fixed-grid lower bound rules out that fixed grid, and only the stated core bound rules out that core.

### Stage 1 · Input, sharing and start

* Verify FCIDUMP and fixed shift hashes against [reference.py][ref]. Round two-electron values and the shift matrix as the verifier does. Contract the unshifted one-body term first. Store the isometric packed target of dimension 2,926.
* Run one candidate at a time in this order. Use the private 9/127/45 pilot for numerical calibration, then 26/127/16 with the (7,25,24) shear and masks 902/3452, 14/127/30 mask 1920, and 13/127/32 mask 1856. Keep the 11-group and 15-group Opus tables read-only for readback, not training inputs. No dependence on an external submission.
* For each tied shape compute a rank-RC spectral root, 20 polar quartimax updates, balanced clustering, and 80 two-swap restarts maximizing overlap-weighted cluster similarity. Allocate one shared direction per ID, with within-group angular diversity and a seeded isotropic tail if support candidates repeat. Ridge-fit W per group. Compete against unit-sphere random seed 17 for 2,000 evaluations **each**. Promote the lower fully recomputed joint merit after 2,000, retaining the alternate if within 5%. An initial alignment gain alone cannot win the selection.
* Assert zero forced slots and zero within-group duplicates. Scatter-add the carriers before squaring. Build the tree from aggregate response-weighted orbital mass, with a second pooled-price candidate tested on both physical grids. Recompute the exact directions after every tree change. Root and chart choice must occur before Boolean constraints.

### Stage 2 · Continuous, with normalization pressure

* Run up to 18,000 further joint evaluations on the stronger seed, 15 L-BFGS pairs, block-Kronecker refresh every 50 accepted steps. Normalize each direction after a trial, halve step size until Armijo with coefficient 10⁻⁴, reject nonfinite or uphill moves. Clear invalid secants on major penalties or a support change. Use signed W with a soft cost on negative mass and on the actual column excess. Use γ=8.0319×10⁻⁶ on Σ‖a‖²A for the main path, and 2.4096×10⁻⁶ on a restart if capacity is tight. These come from the proxy, not a full-scale optimum.
* Every 500 accepted steps refresh the gap dual, the unaugmented bound and a one-body trial. For the new bound try τ=4,8,12,32,142 subject to its admissible limit. Activate a squared hinge on excess above 3.15 with the witness frozen for at most 50 steps. Normalize the first active penalty gradient to 5% of the chemical gradient, cap its contribution at 20% during the initial fit. If the bound remains above 46.92 after a 2,000-step recovery, stop **that core trajectory**. Exact PSD conditional updates are for stationarity tests or recovery, with true joint acceptance. Do not solve W to convergence per gradient.
* Calibration target on private C45 is e₂≤15.67 before pricing becomes dominant, within 3% of #48's 15.211 screen. For the tied screen prioritize e_c≤13.5, e_out≤7.5. If e_c>15 at the cap, stop unless a measured hard pilot passes. A lower e_c alone cannot certify anything. An e_out>19.90 rules out that frozen set of projectors even with all group and copy restrictions relaxed.

### Stage 3 · Seven-bit transition

* Use stiff-first SHL 40 with a cap of 200 inner trials per round, geometric cumulative count starting at .003×71,100≈213 on the tied table. Recompute the true tied carrier, incoming amplitudes and pinned stride at every round. Lock on the nearest legal residue. Project all gradients and steps onto the remaining free coordinates. Keep the best integer table after conditional W sweeps with direct FP64 acceptance.
* On a near-pass run SHL 160 from the **same continuous checkpoint** with a cap of 200 inner trials per round. Make the second candidate a soft-tail relock from the better grid, retaining the strongest 2% of coordinates, not unlocking them. Cap that repair at 8,000 trials. At difficult transitions allow up to three damped GN corrections of 30 PCG products, debited against the inner budget. Use periodic and M5 only as equal-time pilot controls before extending to another seed. Pair/arrowhead polish is capped at four rounds, stopping after two rounds each below 0.002 mHa gain.
* For the uncompressed grid, target ≤18.5 to leave compiler and gap room. Between 18.5 and 20.5, allow the one recovery allocation if e_out<19.90 and the λ bound permits. Reject a completed fixed grid with e₂≥19.90 after the allocated joint search. Use q≤√(19.9²−e_c²) only as bookkeeping. An extrapolated q/e_c is not a gate.

### Stage 4 · Actual e₁, gap and multiplier

* Decode all words in FP64. For vᵢ the one-body rows and H=V diag(h)Vᵀ, solve π by maximum absolute overlap. The signed eigenvalues come from H, not a free least-squares fit. For F₁=Σh_{π(i)}vᵢvᵢᵀ−H, the derivative of ‖F₁‖²/2 w.r.t. H on a fixed simple branch is V diag((vᵢᵀF₁vᵢ)_{π⁻¹}) Vᵀ−F₁. Pull it through −unpack(δYᵀo+Yᵀδo). Recheck assignment and spectrum after every candidate. Treat eigenvalue zero and near-tied assignments as branch changes.
* Alternate the integer one-body solve with offsets and the actual ℓ₁ cost. Rotate (W,o) jointly on each copy space. Apply a scaled active-set normal correction and a tangent L-BFGS direction as in [joint12][joint]. Use the augmented Gram bound before long rotation searches. If it fails, release W and compensate e₂ or abandon the endpoint. Max 42 alternations, then 80 active-set trials. Aim at e₁,e₂≤19.85, g≥3.91491 and λ≤46.90. Release requires both errors **<19.90**, λ≤46.92 and every official gate, including Λ>49 and the radicand test.

### Stage 5 · Compiler feedback and release

* Run cheap compatibility checks inside stages 2–4. This stage closes the loop with an actual basis. Begin with structural zero parents and common gauge tags. Pin the basis and charge every product, including correction products for mandatory cells. If there is no compatible near-budget basis, stop the code path before a long constrained fit. Use 5–10% reserved bits first, increase only while the exact table passes. Stage 3 is repeated on the **returned legal cosets**, with the hard table and verifier quantities updated after every accepted change. Permit one 8,000-trial constrained recovery per surviving layout. No bit is “free” if the regenerated words change the physical model.
* Require c≤1,680 total CCX/pass, public width ≤128, zero scratch and phase, all endpoint transitions, exact charge and score <195M on the same table. At 26/16, H=6,517, J=7 gives Q=420 and score 194,640,112.8 at c=1,680 and λ=46.92. J=5 gives Q=406 and 188,152,109.04. A future release must build from clean source, check mutations and run the unchanged verifier under independent salts. There is no release or upload in this round.


### Numerical implementation and memory

Use β=7, χ=10, row-major packed stride 2,944, orbital stride 80, up to 1,152 unique projectors and 432 actual copies. W may be separately padded to 26×128×48, but the root arena assumes RC≤432. Gather once per group, accumulate carriers and adjoints in fixed ID order. Keep the CPU assignment solve outside CUDA graphs. Use uint8 words, int32 addresses, FP32 in the grouped GEMMs, chart, history and proposal screening. Disable TF32 for the residual and solver GEMMs. Use FP64 for reductions, QR, rank decisions, small eigensystems, the angle lookup table, dual checks, integer acceptance and official readback. An unsafe pivot, nonfinite value, branch change or ambiguous near-cutoff comparison triggers an FP64 rebuild.

Let Y₀ be the checked anchor and E₀=Y₀ᵀY₀−M. For δ=Y−Y₀ use X=δᵀ(Y₀+δ/2), E=E₀+X+Xᵀ. This costs one main residual product, saving the second product in Neon's two-term form. Form δ from ΔWᵀP+W₀ᵀΔP and Δp=pack(Δu u₀ᵀ+u₀Δuᵀ+ΔuΔuᵀ). Avoid subtracting two separately rounded FP32 roots. Refresh every 50 accepted steps, after a refit or if ‖δ‖>0.02‖Y₀‖, and verify on an actual FP64 trial if sampled discrepancy exceeds 0.001 mHa.

The [4,001× diagnostic][n1] used `dY32 = dY64.astype(np.float32)`. The proposed production subtraction `Y1_32−Y0_32` has different error. On the [same S2 state][num] and three perturbations of relative norm 10⁻³, median relative tensor discrepancy was 4.37×10⁻⁵ direct, 4.00×10⁻⁸ when casting the true increment, and 4.98×10⁻⁶ when subtracting the rounded roots. The latter is about 8.8× better than direct subtraction. A convenient precision experiment does not bound the error of a different implementation.

[Exact arena accounting][res] and [executable arithmetic][ressrc] give this allocation plan in MiB.

| Buffer family | MiB |
|---|---:|
| Target and anchor FP64, separate check matrix FP64, three FP32 pair matrices | 297.5625 |
| Unique and physical Z, dZ and adjoints | 150.9375 |
| Six FP32 and two FP64 copy roots | 48.515625 |
| FP64 QR, unique-space support and group spectral blocks | 180.125 |
| 15 curvature pairs and 16 state vectors | 44.203125 |
| Candidate tile, exact finalists, indices, chart and reductions | 101.375 |
| Library scratch, graph pools and provisional context allowance | 192 + 256 + 512 |
| **Total** | **1,782.71875** |
| **Remaining below 2 GiB** | **265.28125** |

That is 1,869,316,096 bytes. The 512 MiB context item is an assumption. Reserve the graph and library arenas before trials. Enforce a separate **1,536 MiB** cap on allocations outside the context and a measured **2,048 MiB total** on this process. If the measured context exceeds the allowance, subtract the excess from the pool and shrink tiles. Stop at preflight if the fixed arrays and context cannot fit. GPU residency remains unmeasured.

### Clock model

For p=2,926, L=416, B=127, the grouped inner work is 4Lp²+8LBp=15.483 GFLOPs including constructing δ. The main anchor work is 2Lp²+2LBp=7.432 GFLOPs. At 20 anchors/1,000, model seconds as 15.483/r₃₂ + .148646/r₆₄ + overhead, r in sustained TFLOP/s. The following are **scenarios**, not device measurements.

| FP32 / FP64, overhead per 1,000 | Seconds/1,000 | 20k continuous | 8k short grid | 32k long grid |
|---|---:|---:|---:|---:|
| 4 / .15, 1.5 s | 6.36 | 127 s | 51 s | 204 s |
| 2.5 / .10, 2.5 s | 10.18 | 204 s | 81 s | 326 s |
| 1.6 / .06, 4.0 s | 16.15 | 323 s | 129 s | 517 s |

The [historical laptop][wlog] used 37.74 s/7,600 cone evaluations and 148.7 s/(99×209) periodic evaluations, about 4.97 and 7.19 s/1,000. For a promoted candidate budget 22k continuous including the losing 2k start, 8k screening, 32k long, 8k soft relock and 8k constrained recovery. The **78k-trial** scenario is 8.3–21.0 minutes of solver time, midpoint 13.2 minutes. Add init, actual block sweeps, CPU dual and assignment checks, compiler planning and retries separately. The [historical constrained finish][blend] alone took about two minutes for 80 trials. An engineering reservation is 1 minute init and 3–6 minutes for checks and finish, giving roughly 12–28 minutes to a numerical candidate before any costly synthesis. The measurements here explicitly rule out promising a five-minute exact compiler. Time 200 warmups plus five CUDA-event windows of 1,000 trials per mode, logging accepted steps, anchors, elapsed CPU callbacks, peak allocation and free memory. No GPU was used to generate this estimate.

## 6. Reproduction, limits and round 3

All new files are [in scripts_astra][scripts] under the r2_ prefix and this report. Windows CPU, single numerical thread per diagnostic, no GPU, no WSL, no KMB serialization, no upload. No peer source was modified. Fable's and Neon's pre-existing functions are loaded read-only with bytecode disabled. Only the two-body proxy comparisons use Fable's saved continuous starts. The full-size independent smoke test uses the two official raw inputs. The separate private coding stress tests use the documented cold #37 pre-grid seed and topology. The largest recorded diagnostic working set was 236,978,176 bytes and its peak commit was 281,600,000 bytes during the fresh spectral start. Both are below 350 MB.

Use the original directory layout and run serially to replay. Timed runs can change the number of iterations. The numeric endpoints and their hashes are saved for independent re-evaluation. The native solver requires the existing CPU DLL identified by SHA in the ledger. For exact preservation of prior evidence, use a fresh copy of the script directory alongside the peer sources.

```powershell
python -B r2_fit.py
python -B r2_opus.py
python -B r2_augmented.py
python -B r2_showdown.py 40 main 0.01 shl160 m5 periodic nearest10 shl40 native
python -B r2_showdown.py 40 stride 0.01 m5_10 m5_17 m5_25 m5_30 m5_eps05 shl160_17 shl160_25
python -B r2_controls.py
python -B r2_showdown.py 120 long 0.01 shl160 shl40 periodic m5
python -B r2_ties.py
python -B r2_numeric.py
python -B r2_fresh.py 0 10 17 25 30
python -B r2_price.py 0 10 17 25 30 20
python -B r2_support.py
python -B r2_readback.py
python -B r2_ne6.py 2 0 3 4 6 8 9 10 12 13 14 1 5 7 11
python -B r2_ne6.py --relaxed 1 5 7 11
python -B r2_q10_seed.py
python -B r2_q10.py 0 17 25 30
python -B r2_q10_price.py 0 17 25 30
python -B r2_resources.py
python -B r2_summary.py
```

[Final consistency and selection checks][sum] include all original Round 1 file hashes.

**Round 3 lock.** Keep Fable's preconditioner and noise-aware objective, Neon's graph alignment as a competitive seed and the actual strided code mechanism where residues are priced, Opus's soft relock, and the normalization witness, anchored arithmetic and short compensated polish. The chemistry shortlist is testable. There is still no measured end-to-end intersection of a 948-row chemical pass, λ≤46.92 and ≤1,680 CCX/pass. Test that intersection before paying for long production runs on multiple seeds.

[r1a]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/ROUND1_ASTRA.md
[r1f]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/ROUND1_FABLE.md
[r1n]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/ROUND1_NEON.md
[scripts]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/
[fit]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_fit.py
[fitjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_fit.json
[show]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_showdown.py
[main]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_main.json
[long]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_long.json
[stride]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_stride.json
[eng]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/engine.py
[num]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_numeric.json
[check]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_check.json
[extra]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_extra.json
[ties]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_ties.py
[tiesjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_ties.json
[fresh]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_fresh.py
[supportjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_support.json
[price]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_price.py
[pricejson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_price.json
[readback]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_readback.json
[native]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_ne6.py
[nativejson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_ne6.json
[nr]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_ne6_retry.json
[nselect]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_selection.json
[opus]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_opus.py
[opusjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_opus.json
[core]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/core_bound.json
[res]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_resources.json
[ressrc]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_resources.py
[checked]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_checked.json
[qseed]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_q10seed.json
[qtest]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_q10.json
[qprice]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_q10_price.json
[qsrc]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_q10.py
[qcheck]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_q10_price.py
[sum]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_summary.py
[cp]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_fable/cache/basin_S2_k0.01.npz
[cp2]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_fable/cache/basin_S2_k0.003.npz
[tlab]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_fable/tlab.py
[noise]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_fable/t07_noiseaware.py
[fq]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_fable/t03_quant.py
[k160]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_fable/results/t03_quant_S2_k0.01_b7_K160.json
[n6]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_neon/06_strided_babai_inloop_piggyback_and_iterated_obq.py
[n7]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_neon/07_clean_strided_babai_m5_rawH_inloop_dc.py
[n2]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_neon/02_quantization_arena_m24.py
[n1]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_neon/01_forensic_autopsy_and_stiffness_geometry.py
[od]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_opus56_femoco_physics_basin/DOSSIER_FEMOCO_PHYSICS_SUB190M.md
[ot]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_opus56_femoco_physics_basin/train_femoco_sub190m.py
[opustable]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_opus56_femoco_physics_basin/runs/r11-soft/submission.npz
[opusreport]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_opus56_femoco_physics_basin/runs/r11-soft/report.json
[seed37]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_doublecliff_wf_j6/b7seed.npz
[tree37]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_doublecliff_wf_j6/q7tight-measured.npz
[six]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_xhigh_involution_sub195m/DOSSIER_INVOLUTION_SUB195M.md
[f47]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_xhigh_involution_sub195m/compiler_47.py
[fit48]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/fit.py
[loc48]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/local.py
[transport]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/whiten.py
[gap]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/dual.py
[joint]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/joint12.py
[wlog]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/baseline.log
[blend]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/blend13.log
[math]: /D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py
[ref]: /D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/reference.py
[qinit]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_q10_seed.py
[augsrc]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_augmented.py
[aug]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/r2_augmented.json
