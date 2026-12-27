# Round 2 · Astra · Can a smaller address table retain FeMoCo accuracy?

26 December 2026 · Independent review of [Fable](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/ROUND1_FABLE.md), [Neon](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/ROUND1_NEON.md) and [my first-round assumptions](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/ROUND1_ASTRA.md).

**Recommendation.** Put the first full cold search into a 26 × 127 × 16 ten-bit table with a small nonlinear address permutation. Keep 13 × 127 × 32 with mask 1856 as the paired control. The best new layout covers **277,718** ordered projector pairs with 948 distinct two-body directions, all 76 one-body addresses isolated, and no duplicate in any group. It costs **two CCX per loader** over the linear quotient and no scratch. Its capacity is still an experiment. The strongest existing raw result remains [#48, 312,402,444.66479546](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/cert-best.log).

The most consequential negative result is that 31% flexible bits did **not** translate to 31% free gates. At the proposed 10% first-order distortion allowance, a tested completion that preserved every designated bit left **40.174 mHa outside the entire projector span** on the full #48 tensor. No refit on those directions can pass, even with arbitrary coefficients across groups. At 2% that obstruction fell to 17.529 mHa. This is a measurement on two specific completions.

## 1 · Direct answers to Fable

1. **Yes, the loader can take D(L a).** Keep all nominal selection wires, conjugate by a reversible binary change of coordinates, and control on the quotient coordinates. The unused outputs of that change retain the coset index. The official heuristic still charges the nominal R, B, C, b and J. The CNOT/X wrapper costs zero Toffolis. Zero applies to the wrapper alone.
2. **The beam can be implemented on shared IDs. Its accuracy does not carry over automatically.** Mask 1856 makes 703 doubletons and 245 singletons. Gradients and angle responses must be added before squaring. A short cold fit measured a 10.84% increase in aggregate isotropic sensitivity from those cross terms. No experiment here recovered the 15.3 mHa coordinated rounding component on a tied table.
3. **Yes, nine positions can cover all 1,024 or 512 IDs.** I verified 114 and 57 banks, with two holes and one hole respectively. The old [nine-position implementation](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/compiler/nine.py) hardcodes 1,536 < A ≤ 1,728, 11 selection wires and full followers. It requires a new map and explicit padding logic. On a fully used ten-bit domain, the separated nine-position construction is a weak bet even before paying for chemistry.

I did not find an unplanted full payload loader beating the proposed generic counting scale. I accept it as a planning benchmark. It is not a universal lower bound for each structured table or for every reachable-state circuit.

## 2 · Why the quotient is allowed, and what it cannot do

The [register checks](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py:309) require identical nonoverlapping public registers, with [exact nominal selection width](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py:472). The [state check](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py:402) tests restoration, scratch and phase after each circuit. The [forward and reverse loops](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py:529) check repeated words, zero padding, previous batches and final clearance. [Topic 753092](/D:/tri-model-blitz/00-alphaevolve-arena/public_forensics/forum_rulings_CLEAN.md:23) confirms the reachable interpretation. Temporary reversible changes within selection are permitted by those checks.

Complete a rank-d binary map L to an invertible matrix A with d quotient coordinates and the remaining spectator coordinates. One loader is A⁻¹ · Dₖ · A. A rectangular L by itself would discard information. The spectator wires remain occupied. No new public bits, measurements of the address, hidden workspace or non-π phases are needed. Arbitrary invertible affine relabeling of quotient outputs changes the coding problem but leaves the equivalence classes unchanged. Row permutations within each physical group must carry w. Reordering the 76 single-particle rows is legal, independently of the two-body order.

The [cost routine](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py:488) uses the shape of the submitted weights. Neither selection compression nor empty slots reduce the state-preparation charge. At b=7, χ=10, [SpinFreeData_V1](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/costs_prepare.py) gives the following. All tested layouts hide legal temporary ANGLE scratch behind preparation.

| R / B / C | Physical A / selection | Outer + inner + rotations | H | Q for J=5 / 6 / 7 / 8 |
|---|---:|---|---:|---|
| 10 / 127 / 41 | 1,346 / 11 | 336 + 4,179 + 1,950 | 6,465 | 405 / 412 / 419 / 426 |
| 13 / 127 / 32 | 1,727 / 11 | 337 + 4,230 + 1,950 | 6,517 | 405 / 412 / 419 / 426 |
| 26 / 127 / 16 | 3,378 / 12 | 337 + 4,230 + 1,950 | 6,517 | 406 / 413 / 420 / 427 |
| 9 / 127 / 45 | 1,219 / 11 | 335 + 4,137 + 1,950 | 6,422 | 405 / 412 / 419 / 426 |

### The best affine kernel and a better two-gate alternative

Count an ordered pair once if the two distinct or equal IDs co-occur in at least one group. Exclude slots that share a one-body ID from the counts and set their weights exactly to zero in the pilot. They could instead carry the constrained one-body direction, which couples the two fits. They cannot act as independent optimizer variables.

| Nominal R, B=127 | Kernel masks | Extra map | Free IDs | Forced slots | Live duplicate slots | Ordered terms |
|---|---|---|---:|---:|---:|---:|
| 10 | 1600 | None | 948 | 0 | 0 | 143,912 |
| 13 | 1856 | None | 948 | 0 | 0 | 170,876 |
| 14 | 1920 | None | 948 | 0 | 0 | 176,746 |
| 26 | 2662,3776 | Fable sample | 948 | 152 | 0 | 239,946 |
| 26 | **1680,2112** | Best linear | 948 | 152 | 0 | **240,510** |
| 26 | 832,3466 | Best linear with 76 forced | 948 | 76 | 0 | 238,292 |
| 26 | 766,3456 | Quadratic (4,25,24) | 948 | 0 | 0 | **275,258** |
| 26 | **902,3452** | **Quadratic (7,25,24)** | **948** | **0** | **0** | **277,718** |
| 26 | 912,3452 | Quadratic (7,25,24) | 948 | 0 | 8 | 278,988 |
| 26 | 3164,2861,681 | Nine-bit quotient | 436 | 456 | 0 | 126,754 |

The [native enumerator](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/kernels2.cpp) tested all **2,539,520** two-dimensional linear kernels that keep the 76 one-body addresses distinct. Two independent high-five-bit masks span one of 155 two-planes. Each has 128² possible low-bit lifts. A nonzero kernel word below 128 is impossible because two 76-element subsets of a 128-element block intersect. In each high block q, low values below 76−q and those above it belong to at most two successive groups. For each of eight high cosets, intersect four 128-bit masks and use inclusion-exclusion on the resulting support counts. If n_S IDs occur in every group in S, the ordered union count is Σ_{S≠∅}(−1)^{|S|+1} n_S². Here |S|≤4. Independent Python set unions confirmed the winners.

**Why affine zero-waste fails at R=26.** Any two-dimensional kernel has a nonzero vector with the top physical bit zero. For every one-body address, that partner lies below 2,048 and is valid. Keeping the 76 one-body rows distinct forces at least 76 two-body slots. An affine output offset cancels in differences. A within-group permutation cannot change the number of partners. At R=13 a one-dimensional kernel avoids this problem.

**A small nonlinear change removes the obstruction.** Let q=a>>7 and use bit parity ⟨·,·⟩ over GF(2). Before the linear projection apply

```text
q ↦ q XOR v · (⟨q,f⟩ AND ⟨q,g⟩),   f=7, g=25, v=24.
```

Since ⟨v,f⟩=⟨v,g⟩=0, this shear is its own inverse. On the original 12 address bits compute a₉ ← a₉ XOR a₇ XOR a₈ and a₁₁ ← a₁₁ XOR a₇ XOR a₁₀. Apply CCX(9,11→10), then undo both XOR basis changes. The product toggles bits 10 and 11. Next use pivot 9 to XOR mask 902 XOR 512 into the other bits, and pivot 11 to XOR mask 3452 XOR 2048. Read bits 0…8 and 10. Keep bits 9 and 11 occupied. After the loader, reverse both transformations. Each way uses one CCX and 19 CNOTs, including the 11 CNOTs of the quotient. Width overhead is zero.

I enumerated **8,110,080** candidate descriptions in the specified high-five-bit shear family with no one-body conflict, including the partially occupied block 26. Its low values 0…49 avoid the shifted 0…75 only for XOR offsets 124…127. There were 589,344 descriptions with all 948 IDs and no within-group repeats. This is an optimum in that family, not a search over arbitrary nonlinear permutations. The duplicate-free winner beats Fable's sampled linear count by **15.74%** and the optimal linear count by **15.47%**. [quot2.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/quot2.py) explicitly restored all 4,096 address patterns for both shears, checked four preimages per quotient ID on the whole domain, and counted the valid slots. The 277,718 layout has 2 / 178 / 128 / 640 IDs occurring 1 / 2 / 3 / 4 times. The 275,258 layout has 52 / 128 / 78 / 690. The extra charged cost is 30 / 26 / 22 / 20 CCX per pass at J=5 / 6 / 7 / 8. Do not silently store a different physical-address flag in the Givens sign labels of tied rows. The resulting internal-angle changes could break equality of the payload table.

## 3 · Fable's law, checked on raw data

I streamed the two verified Google files into a 2,926-dimensional symmetric-pair matrix using [raw.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/raw.py). Its Frobenius norm is 12.184184978001294 Ha. [ties2.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/ties2.py) recomputed all 12 included measurements, the low-rank exclusion and an additional held-out checkpoint. The maximum difference from the saved continuous errors was below 1.7×10⁻¹³ mHa.

* The free-exponent fit is log e₂=13.91111954−0.94121018 log(RB²), with **2.206%** log RMS. The quoted fixed inverse law uses κ=2,170,461.08 and has **3.543%** log RMS. Combining the coefficient of one model with the residual of the other is misleading.
* Holding out each B in turn gives **4.145%** log RMS and 8.91% largest relative error for the refitted exponent. At 15/127/28, omitted from Fable's fit, the inverse model predicts 8.971, the free exponent 9.426, and the actual residual is 9.898 mHa. These are all from related training code, with RC clustered near 400–450. A new initializer can move the curve.
* At 36/31/12 the two extrapolations give **62.74 and 58.80 mHa**. B=31 is far outside the fitted 63–127 range. That is ample reason to demote my six-bit proposal to a five-minute falsifier. It is insufficient for an impossibility theorem. The rank-only 6.68 mHa lower bound at RC=360 likewise gives no evidence that Neon's small groups can attain 11.5.
* At 7/111 and 9/95, the inverse predictions are 25.17 and 26.72 mHa before any penalty for low RC. At 8/127 it is 16.82. The observed 9/105/45 result is 22.2541 continuously. Neither the 10-bit boundary nor a better 60-step loss establishes the capacity claimed for BP-A/B/B2/C/D.

Fable's [24-orbital data](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_fable52_chem_math/results/12_reduced_n24_s0.json) give recovery fractions approximately 30% and 39% by linear interpolation of norms. In the three-way comparison RC differs (90 versus 80), but both models have only 80 directions, so both share the 9.559 mHa spectral floor. The six-group unshared reference in the denominator has a 4.303 mHa floor. The actual sharing pattern also changes. Even the unshared 24-orbital values of e₂RB² vary from 234k to 379k. They do not support transferring a universal percentage to all 76 orbitals.

A stress calculation at B=127 puts 948 private rows near 18.03 mHa. Taking 30.3% of the improvement toward the unrestricted 10- and 13-group estimates gives 16.64 and 15.70. Taking 38.8% toward the 26-group estimate gives 13.04. At a 19.9 mHa goal that would leave quadrature allowances of 10.91, 12.23 and 15.03 respectively. These are **hypotheses**. The #48 33-copy beam's observed component was 15.304. Even the favorable transfer is tight. The three-mask design also has fewer degrees of freedom than the number of slots suggests. I would not start with 436 distinct vectors.

## 4 · Real FeMoCo test of tied starts, Polar-Quartimax and the beam

[polar2.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/polar2.py) and [pilot2.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/pilot2.py) generate the starts from the checked 76-orbital Hamiltonian, with no external numerical seed. I compared spectral roots, 20 polar updates on the spectral root and pivoted Cholesky. All use the same orbital-profile grouping, top-ray selection, round-robin ownership of distinct IDs, groupwise ridge fits and signed optimization. The forced slots of the linear 26-group model have w=0. The comparison isolates initialization under this shared routine. It omits #48's long positive-cone stage.

For the longer comparison, both arms take 120 Adam steps with a common rank-RC spectral training target, step sizes 0.008 and 0.004 with cosine decay. All reported errors use the **full shifted raw tensor in FP64**. There is one deterministic start per cell. These are short two-body diagnostics with no final one-body, gap or λ fit.

| Shape and layout | Cholesky initial → 120 | Polar initial → 120 | Polar e_out at 120 |
|---|---:|---:|---:|
| 13/32, 1856 | 2,625.30 → 334.452 | 2,614.48 → **317.134** | 166.539 |
| 26/16, 1680 + 2112 | 2,794.15 → **263.346** | 2,905.98 → 264.672 | — |
| 26/16, shear then 766 + 3456 | 2,131.32 → 229.382 | 2,326.95 → **220.932** | 99.447 |
| 26/16, shear then 902 + 3452 | 2,252.37 → **212.551** | 2,191.67 → 217.481 | 97.084 |
| 9/45, unshared | 2,787.69 → 356.980 | 2,720.21 → **330.899** | 158.922 |

Polar wins by 5.18% on the 13-group target and 7.31% on the nine-group target. Cholesky wins on the highest-coverage layout. The 24-step 13-group polar loss was 1,117 mHa versus 1,443 for plain eigenfactors. At nine groups the corresponding numbers were 1,274 and 2,207. These differences at short horizons cannot certify convergence, especially because selecting fewer directions changes the optimization dynamics.

**What Neon's rank result means.** A right rotation in O(RC) preserves the spectral Gram and changes the individual 76×76 factors. On all 405 factors the mean rank containing 99% of squared singular values fell from **46.60 to 13.43**. Neon's [implementation](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_neon/05_veronese_10bit_and_rm_code_feasibility.py) sampled every fourth column. Different eigensolver signs and sampling affect the last digits. Pivoted Cholesky itself averaged **11.17**. Thus comparing only against the raw eigenbasis overstates the advantage. The cost of the polar updates is dominated by matrix products and an SVD in RC dimensions. O(RC) here denotes the orthogonal group. The result gives no reduction in Gram rank, number of rows or loader cost until refactorization succeeds.

### Shared gradients and integer selection

Let Z contain only distinct projectors, Aᵣ gather them into group r, Yᵣ=wᵣᵀAᵣZ, and M̂=ΣYᵣᵀYᵣ. For distinct ID d put tᵣ=Σ_{b mapped to d} wᵣ[b,:] and a_d=Σᵣ tᵣ Yᵣ. A change Δp at that ID induces exactly

```text
ΔM̂ = a_dᵀ Δp + Δpᵀ a_d + (Σᵣ ‖tᵣ‖²) Δpᵀ Δp .
```

The occurrence gradients scatter-add into one variable. For an angular tangent v the squared response is 4‖a_d‖²‖v‖²+8(vᵀunpack(a_d)u_d)². Cross terms are lost by summing independent per-group variances. On the 13-group cold pilot the ratio Σ‖Σaᵣ‖² / Σ‖aᵣ‖² was **1.1084**. On the two nonlinear layouts it was **1.1327 and 1.1499**. The second layout's per-row 10th/50th/90th percentiles were 0.899 / 1.294 / 2.092. Ties can also cancel.

Compute Π=Zᵀ(ZZᵀ)⁻¹Z on unique rows only. Duplicate physical rows make the larger Gram singular. For e_out²=‖M−ΠMΠ‖² use −4(ZZᵀ)⁻¹ZMΠM(I−Π), via triangular solves or rank-revealing QR. It is an auxiliary diagnostic. Minimizing it does not enforce the group capacity or the rank-C PSD constraint. For refitted proposals, sum each affected group's actual rank-two update before evaluating the residual. Separate acceptances miss the interference term.

I tested a bottom-up subtree overlap optimizer on the tied cold pilots with a response-weighted Huffman tree. For each binary split it keeps the best child overlaps and chooses the adjacent integer phase maximizing their dot product. The unrestricted grid allows child signs to be reversed. This solves the local vector overlap problem. It is weaker than a full tensor-aware, reweighted coordinated beam. In particular these numbers do not estimate the cost of the complete annealing path.

| Polar at step 120 | Nearest e₂ after ridge refit | Subtree beam e₂ after same refit | Nearest / beam e_out | Changed words |
|---|---:|---:|---:|---:|
| 13/32 affine | 452.807 | 453.139 | 304.652 / 305.112 | 26 |
| 26/16, 275,258 terms | 412.242 | 412.452 | 264.922 / 264.992 | 26 |
| 26/16, 277,718 terms | 422.986 | 424.016 | 269.375 / 269.600 | 32 |
| 9/45 private | 454.764 | 454.882 | 285.333 / 285.633 | 28 |

A separate post-hoc 1856 test truncated the cold #48 continuous fit to 32 copies, then matched all prescribed group intersections by cardinality-constrained assignment in decreasing overlap size. Median absolute overlap of those **specific** 703 pairs was only 0.134. e₂ moved from 12.563 to 2,003.045 mHa after fitting the original group factors, with 591.759 already outside the span. This poor greedy assignment does not exclude other matchings. It is a warning against assuming nearest twins found without the coset constraints will align. Train tied from step zero.

The split-depth/Huffman identity optimizes the isotropic **linearized** independent-rounding objective for the chosen weights. A 4.7% variance improvement means about 2.4% RMS under that model. Exact nonlinear angles, group refits and correlated locking are separate objectives. A priority ordering must retain all parent dependencies.

## 5 · Which bits can the compiler actually ignore?

### Reproducing Fable's allocation, then testing the premise

For hᵢₑ=4‖aᵢ‖²mᵢₑ², m the incoming amplitude, dropping the next low bit after k removals charges 3hᵢₑ4ᵏ relative to the common seven-bit variance factor. I sorted these costs and capped the additional sum at εΣh. This reproduces **4.816055 bits per word** on #48's cold 33-copy continuous basin at ε=10%. On the released integer 32-copy table the apparent savings are 1.52778 / 1.88619 / 2.19306 bits per word at 2% / 5% / 10%, respectively. The last is **31.33%** of raw two-body bits. One-body rows were always protected.

I independently reproduced [Fable’s allocation](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/research_fable52_chem_math/14_rate_distortion.py) in [piggy2.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/piggy2.py). Its baseline is the large variance of **independent snapping**, not the 19.937 mHa error of a jointly optimized integer table. In particular the available squared margin there is just 20²−19.937²=2.516 mHa². An angle with unspecified low bits can be forced far from the nearest coarser phase. Furthermore a Δ table inherits dependencies on previous chosen words. Top-bit sign freedom and a low-precision mask cannot be double-counted.

| Full #48, e₂ mHa with unchanged coefficients | ε=2% | ε=5% | ε=10% |
|---|---:|---:|---:|
| Clear suggested low bits, capped at six | 89.365 | 140.606 | 195.712 |
| Randomize those bits, seed 8731 | 68.629 | 104.142 | 146.379 |
| Nearest coarser phase | 58.086 | 85.157 | 115.565 |
| Clear only the indicated bottom two | 63.918 | 92.050 | 121.900 |

These are controls on the real table. Their failure does not rule out retraining around a constrained grid. Exactly zero incoming amplitude is qualitatively different. Its descendants are genuine don't-cares only while the upstream zero survives, which can be tested by integer modular sine/cosine zeros.

### The 144-function claim, tested using paid products

[Neon 06](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_neon/06_multitier_piggyback_and_blueprints.py:179) samples random mixed columns. [Neon 07](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_neon/07_exact_involution_circuit_verifier.py:132) generates a synthetic circuit, runs it twice and reports 133−5 for the hypothetical invariant version. A column can indeed fan out to any payload via CNOT or conjugation while available. **144 is a function-space dimension over time**, not 144 simultaneous scratch wires, and arbitrary independent interpolation on the first 144 rows requires row rank. The cost and feasibility of realizing the required upper words are additional constraints. The 07 test uses randomized initial payloads. Its strict XOR property also follows analytically from payload-independent controls in the sampled 133-gate construction.

I took #48's first 1,024 real rows as an unplanted coding fixture. For eight J=8 middle transitions I synthesized each of the eight bit-5 deltas using an exact row/column outer-product decomposition over GF(2). A paired product realizes two mixed rank-one terms, with pure corrections supplied by the cache. Splitting one pair gave exactly **65 paid products per transition**, all serving the actual upper plane. With constant, 15 low and 63 high functions, each measured rank was **144**. The probe grants the exact preceding words every time and honors the real significance masks. It is deliberately favorable and does not pretend the other four payload planes are already implemented.

| Lower payload bit | Required entries | Misses with 79 pure functions | Misses with all 144 |
|---|---:|---:|---:|
| 0 | 21,816 | 8,577 | 6,645 |
| 1 | 32,570 | 13,724 | 11,842 |
| 2 | 43,593 | 19,535 | 17,337 |
| 3 | 52,989 | 24,407 | 22,024 |
| 4 | 59,299 | 27,210 | 25,291 |
| **Total** | **210,267** | **93,453** | **83,139** |

The greedy importance-ordered solve reduced the miss fraction from 44.44% to 39.54%. A dependent equation inconsistent with earlier pivots proves all the cares cannot simultaneously be satisfied by that fixed span. The number of misses is algorithm-dependent. This shows genuine synergy, while rejecting the hypothesis that these particular paid functions already supply the needed low bits.

### Full-table lower bounds after filling the flexible cells

I ran two cumulative compilers, keeping every mandatory bit, the 76 one-body words and final padding. The first takes exact products for payload bits 2…5, interpolates the lower two, then emits residual rank corrections as needed. The second streams disjoint position pairs, using the most constrained columns as the shared products. The final arbitrary-core column below is the unrestricted orthogonal projection floor, which relaxes PSD, grouping, copy count, one-body and normalization simultaneously.

| #48 completion | Frozen e₂ | Ridge fit to original Y | Unrestricted e_out |
|---|---:|---:|---:|
| Original words | 19.937 | — | 10.280 |
| Streaming all payload planes, ε=2% | 27.447 | 27.300 | **17.529** |
| Streaming all payload planes, ε=10% | 59.201 | 58.476 | **40.174** |
| Paid upper products plus explicit corrections, ε=10% | 72.676 | 71.358 | **46.588** |
| Nearest coarser grid, ε=10% | 115.565 | 112.487 | **69.364** |

On this full table the paid-product plan used 7,429 CCX/pass in my simple decomposition versus 8,141 using only pure functions for the lower bits. Omitting its residual corrections left 593.176 mHa. The streaming exact-word control cost 8,270 and reproduced 19.9370000005 mHa. With ε=2% it cost 7,967 and changed 12,312 words. At ε=10% it cost 7,437 and changed 33,073. These intentionally transparent decompositions are more expensive than #48's optimized 4,859. The tests isolate a mechanism. They do not claim a compiler record.

## 6 · Circuit accounting on fully used Q10 and Q9 domains

**Evidence boundary.** There is no chemically passing tied table in these tests. For an unplanted comparison I used the first 1,024 or 512 physical rows of #48, including all 76 one-body rows. These are real words and real sensitivities, with no attempt to identify incompatible rows as identical. They test synthesis at the requested table sizes. They are not a projection of a certified full Hamiltonian into fewer rows. I measured Boolean product counts with explicit constructions, without building KMBs. Every score below is the exact official **formula evaluated conditionally** at λ=47. No official verifier score exists for a failed or hypothetical table.

### Address caches, upper bounds and measured counts

With 32 positions and 32 banks the triangular-submask basis costs D=26+26=52 nonlinear functions. With 32 positions and 16 banks D=26+11=37. This costs K·D−(75−J) across a pass after exposing one invariant sign label per active follower slot. For J=5/6/7/8 the bases are **710 / 607 / 504 / 453** on Q10 and **485 / 412 / 339 / 303** on Q9. They omit all mixed writes. The final partial batch retains only 3, 5 or 3 slots at J=6,7,8. The rest must clear. A full 4+6 cache needs 68 nonlinear terms before borrowing. At J=8 the leader has only 61 or 60 scratch wires on the real 11- or 12-bit register. Neon's three extra streaming wires also have to fit. Applying one follower's pricing to every batch misses this.

For a conservative bound on the **unchanged 32-position scheme alone**, use one GF(2) rank pair per two mixed directions per output. A 31×31 derivative matrix costs at most 16 paired writes, and a 15×31 at most 8. Charging all 6J payload coordinates in every batch, including clearing padding, gives the following worst-case budgets. λ=47 again. Tighter measured variants follow below.

| J | Q10 13/32 CCX upper → score ceiling | Q9 26/16 CCX upper → score ceiling |
|---|---:|---:|
| 5 | 7,910 → 425,184,795 | 4,085 → 280,257,334 |
| 6 | 8,095 → 439,698,348 | 4,156 → 287,845,719 |
| 7 | 7,896 → 439,331,137 | 4,035 → 287,947,380 |
| 8 | 8,133 → 456,161,226 | 4,143 → 297,081,407 |

I used two explicit ways around the width issue.

* **Rank decomposition.** Take the mixed derivative matrix of each payload delta over positions and banks. Each GF(2) rank pair h₁l₁+h₂l₂ is implemented by (h₁⊕l₂)(h₂⊕l₁), correcting h₁h₂ and l₁l₂ with the pure basis. Two independent affine controls can be exposed by CNOT elimination and undone, and a multi-target write costs one conjugated CCX. If the full 4+6 or 3+6 cache does not fit, switch that batch to 5+5 or 4+5. Real product columns feed the low-bit interpolation. Strictly enforce the adopted masks and padding.
* **Streamed selector.** Pair low positions 2j and 2j+1 with disjoint indicators p and q. A desired contribution pf(h)⊕qg(h) is (f⊕q)(g⊕p)⊕fg since pq=0. The pure high correction comes from the cache. For each pair, order payload columns by number of cares, solve the restricted GF(2) systems against already paid columns, and buy a new product only on inconsistency. Price upper and lower bits together. The prefix of two low bits takes one nonlinear term. All four of its indicators are affine variants of that term. Extend by one product per active node and generate its sibling by XOR. Thus L=16 or 8 positions cost 13 or 5 low products in 3 or 2 scratch wires. Erase children by HMR with the conditioned CZ before changing the parent. Use 57 high products minus inherited labels. The 12-bit, J=8 Q10 leader uses **12+56+57+3=128** wires. Maximum pass costs for arbitrary Q10 words are 4,580 / 4,585 / 4,398 / 4,473. On Q9 they are 2,660 / 2,609 / 2,462 / 2,473. These are explicit upper bounds, far from optimized minima.

The [streamed implementation](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/stream2.py) checks paired truth values, cumulative lower bits, exposed labels, mandatory bits and padding. I took the cheaper entire pass of the two methods for each fixture. For the nonlinear 26-group map I added two CCX per loader, with the same effective-ID fixture.

| J | K | Q10 13/32, CCX → score | Q10 26/16 linear, CCX → score | Q10 26/16 quadratic, CCX → score | Q9 26/16 linear, CCX → score |
|---:|---:|---:|---:|---:|---:|
| 5 | 15 | 4,334 → 289,046,475 | 4,334 → 289,760,170 | 4,364 → 290,905,090 | 2,619 → 224,308,910 |
| 6 | 13 | 4,297 → 292,609,404 | 4,297 → 293,319,621 | 4,323 → 294,328,993 | 2,531 → 224,759,969 |
| 7 | 11 | **4,041 → 287,498,107** | 4,047 → 288,421,140 | **4,069 → 289,289,700** | **2,341 → 221,068,260** |
| 8 | 10 | 4,031 → 291,900,738 | 4,031 → 292,585,951 | 4,051 → 293,388,711 | 2,368 → 225,836,457 |

The first two J values use rank decomposition. At J=7 the 13-group and Q9 cases also use rank decomposition. The 12-bit Q10 and all J=8 winners use streaming. These are independent upper bounds for the stated significance patterns. They neither bound the best new compiler from below nor imply that a newly trained tied table will have the same prices.

### A nine-position construction and its restricted obstruction

For a compressed d=10 or d=9 address split off three low bits p and a bank h. The threshold H is 114 or 57. Let s=d−9. The three top bank bits must all be set and the next three bits (h>>s)&7 must be nonzero to flag h≥H. Three-input AND, three-input OR and their conjunction cost five nonlinear products, retaining their witnesses until restoration. On the flag, swap the top three with the next three, complement the new top three by free CNOTs, then swap the next three with p. This uses six controlled swaps. Tail p is now 7 and the flag identifies position 8. Undo both sets of swaps and complements, then erase the predicate tree with HMR and phase repair. **17 Toffolis per invocation** for the map including restoration. [prices2.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/prices2.py) checked every input. Q10 has holes at flattened indices 1016 and 1025. Q9 has one at 512.

On the exact, zero-gauge unedited prefix fixtures the high rank from just the first eight complete positions is 113 or 56 for **every** loader and J. In the separated #48-style model with four paid low products, bank-only controls and rank-two writes, this requires at least ceil(r/2) mixed writes and r−ceil(log₂ H)−inherited additional high directions. This grants the invariant directions optimistically. The bound assumes the stated map and separate predicate, low, high and write accounting. Changing live cells, labels, allowing nonlinear reuse or jointly scheduling map products can invalidate it.

For an upper bound, tile the bank-only basis into 64+50 or 32+32+50 high rows when H=114. Compute the tile indicator times all required submasks. This costs 63+49 or 1+31+31+49 products for the three-tile option including its extra split. Each tile needs at most four paired writes per payload bit. H=57 needs only 50 high products and a single tile. With five predicate witnesses and four low products the widest listed schedules fit in 127 qubits. The lower and upper scores below use R=13 for Q10 and R=26 for Q9.

| J | Q10 CCX range | Q10 conditional score range | Q9 CCX range | Q9 conditional score range |
|---|---:|---:|---:|---:|
| 5 | 2,690–5,595 | 226,459,395–337,052,745 | 1,415–2,865 | 178,359,454–233,697,254 |
| 6 | 2,323–5,473 | 216,160,332–338,153,532 | 1,218–2,795 | 173,786,683–235,008,977 |
| 7 | 1,956–7,007 | 205,378,297–404,316,983 | 1,021–2,629 | 168,954,660–232,438,500 |
| 8 | 1,773–7,090 | 201,481,386–414,395,334 | 923–2,630 | 167,837,047–236,352,613 |

### Counting and the gates a winning run would actually need

For m payload outputs, n address bits, t ANDs and arbitrary free affine functions, an ordered straight-line description takes at most t²+(2n+1+m)t+m(n+1) bits by independently specifying affine controls and output maps. Overcounting only weakens the generic counting obstruction. A fixed specification of cared entries has to be justified separately. Previous word controls, weighted tolerances, fixed labels, genuine zeros and distribution-specific structure all change the argument. A score below an asymptotic square-root estimate on a planted or partially specified instance would not refute counting.

For example, Fable's own t²+55t=0.63·35·1024 gives **125.26** at J=5. The continuous unrounded estimate costs 195.58M with 13/32 and λ=47. Rounding each loader to 126 gives 1,890 per pass and exceeds the <195M cap of 1,863. Multiplying by 1.1 makes the mismatch larger. The 63% fraction is the optimistic public allocation, while the actual #48 integer allocation retained 68.67% even before protecting one-body rows.

Neon's [calibration](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_neon/11_optimal_J_resonance_sweep.py) extrapolates 5.47·H/75 writes per independent output from a particular follower. At H=63 this is 4.5948. For J=7 and 242 outputs, that predicts 1,112 writes plus 680 cache products after the padding adjustment, 58 empirical overhead and 22 shear gates. **1,872 CCX/pass → 202,552,140** for 26/16 at λ=47. To reach 195M or 180M in this same heuristic requires ≤200 or ≤117 full output directions, respectively. Neither bound includes the cost of making chemical words with those dependencies. A model matching its own calibration point does not validate the extrapolation.

Strict integer CCX/pass ceilings using the real cost model, λ=47, targets **195 / 180 / 175M** in that order. These include all wrappers and repairs.

| Shape | J=5 | J=6 | J=7 | J=8 |
|---|---:|---:|---:|---:|
| 10/127/41 | 1889 / 1495 / 1364 | 1802 / 1415 / 1286 | 1718 / 1337 / 1210 | 1637 / 1262 / 1137 |
| 13/127/32 | 1863 / 1469 / 1338 | 1776 / 1389 / 1260 | 1692 / 1311 / 1184 | 1611 / 1236 / 1111 |
| 26/127/16 | 1851 / 1457 / 1326 | 1764 / 1378 / 1249 | **1680 / 1300 / 1174** | 1599 / 1226 / 1101 |
| 9/127/45 | 1911 / 1517 / 1385 | 1824 / 1436 / 1307 | 1739 / 1359 / 1232 | 1658 / 1284 / 1159 |

The seven-word 26-group choice at λ=47 allows 1,658 / 1,278 / 1,152 inside the loader after the two-CCX wrappers. At λ=47.5 the total caps fall to 1,628 / 1,252 / 1,127. At λ=46.86 the total caps rise to 1,695 / 1,314 / 1,187. The public 3,210-CCX, 243.73M claim again matches **J=5** at the reported multiplier. J=6 would be 247.94M.

## 7 · Round 3 GPU plan

These are proposed decisions and stop conditions for a later authorized run. This round used no GPU. Budget one RTX 5050, one process, one candidate on-device, 4.5 GiB allocator target and measured headroom before extending history. Keep two-body data in the 2,926-coordinate pair basis. A 2,926² FP64 matrix takes 65.3 MiB and a 416×2,926 root about 9.3 MiB. Gather projectors by group and scatter-add into 948 variables, with group-local weight preconditioners and a shared angle preconditioner. Never invert an expanded Gram containing duplicate projector rows.

1. **Preflight and falsifier.** Verify FCIDUMP and fixed shift hashes. Reproduce the archived #48 metric on a separate read-only control. Start 36/31/12 cold for at most 300 seconds after initialization. Check the exact continuous residual every 500 steps. Continue beyond that allocation only if e₂≤12 mHa and e_out≤6. Require ≤10 mHa before any six-bit grid test. A timeout retires it from this run only. At b=6,J=8,H=3,480,Q=382, λ=47.5 and c=3,003, its conditional price remains 172,123,470.
2. **Tied starts.** First compare the two cold roots on 26/16 with shear (7,25,24), masks 902/3452. Next run 26/16 affine 1680/2112 with zero-weight forced slots, and 13/32 affine 1856. Keep shear (4,25,24), masks 766/3456 as a rescue if its learning curve wins. Use seed 42 and the same 7,600-step warmup budget, then 3,000 / 3,300 / 2,400 signed localized steps. Keep the 26/16 and 13/32 control budgets matched. Compare unmodified packed e₂, e_out, signed column slack and trial tree noise. Reject stalled paths above 20 mHa after the screen, retaining a 4,400 / 5,400 extension for improving candidates below 20. Replicate the best with seeds 8731 and 5507.
3. **Private baseline.** Run 9/127/45 from both Cholesky and 20-step polar starts. Compare e_out-regularized and plain solves with identical evaluations. Refresh the unique-span projection every 100 steps and normalize the auxiliary loss so its initial gradient norm is 0.1 of the base gradient norm. Monitor true e₂ on the unchanged target. Keep the arm that improves the hard grid, not just its auxiliary loss. Keep 10/127/41 mask 1600 as a short diagnostic only if the two prioritized tied models cannot converge.
4. **Quantization gate.** Prefer continuous e₂≤12.7 and e_out≤7.5 for seven-bit promotion. At 19.9 mHa this leaves room for the historical 15.3 mHa component. Allow one short exception at ≤15.0 only when a hard pilot actually demonstrates a component ≤13.08. Start with a tied-response Huffman tree and a competing data-adapted tree. Use 96×209 annealed updates for the first grid and 154×266 for the winner. Every tenth stage rank candidates by measured integer loss after group refits. Propose a common integer tuple per ID and assess the full summed response across all occurrences. Start with no compression beyond the quotient. A hard-grid fit above 20 mHa after the long path does not authorize an official score.
5. **Compiler gate.** Target J=7 first, J=8 as a measured alternative. Use true paid upper products, carried previous payloads, and exactly restored padding. Begin with provably zero-incoming cells. Then test ε=0.005, 0.01 and 0.02, recomputing stiffness and the actual e_out floor after each edit. Discard a fixed completion when e_out>20. Try a new layout or retrain directions if the mandatory residual products dominate. Require fresh exact e₁/e₂≤19.90 for the release candidate. Track <210M first, then <195M, then <180M. At λ=47 the first target allows 2,060 total gates on 26/16 J=7. Do not equate a rank target with a gate count.
6. **Normalization and release.** Fit o against the final X using the constrained spectral dual, then solve the one-body assignment and angle grid. Rotate (wᵣ,oᵣ) by the same orthogonal copy matrix inside each group. This preserves the tensor, oX, ‖o‖ and gap. Price exact L1 slack after smooth orthant optimization and re-read all constraints. At g=3.914901 reaching λ=46.86 requires excess 2Λ−g−559.1324731485 ≤1.765389. The positive-spectrum term alone is 3.059705 on #48 and 2.776879 on #37's 45-copy chart. Even ideal copy rotations therefore leave λ≥46.914035 and ≥46.902233 respectively. Aim for 47 first. Reaching 46.86 requires a different spectrum or offset fit. Enforce g>3.914898, Λ>49, positive checked radicand and e₁,e₂≤20 mHa. Use g≥3.91491 as an engineering margin. Prove valid forward/reverse endpoints, public register restoration, scratch and all measurement-phase coefficients, test mutations, then run the unchanged CLI independently on three salts. Preserve cold source, seeds, logs, licensing and replay. The local [768065 export](/D:/tri-model-blitz/00-alphaevolve-arena/public_forensics/forum_rulings_host_CLEAN.md) lacks the host post body. I cannot certify cash eligibility.

For the preferred 26-group layout at λ=47, c=1,680 / 1,300 / 1,174 would give **194,971,980 / 179,969,580 / 174,995,100**. These are tight arithmetic targets, with no assertion that the required joint fit and circuit exist. Even the cheapest measured ten-bit fixture is above 4,000. A fresh chemistry pass with a 2,000-CCX compiler would already be a material achievement.

## 8 · Reproduction and evidence limits

All new files are in [scripts_astra](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra) and this report. Native Windows CPU, single numerical thread per process, no WSL, no GPU access, no KMB build, no external upload, no process termination. The largest observed Python diagnostic peak working set was **271,380,480 bytes**. The C++ search used small static count tables and was compiled locally with g++. The temporary native executable was removed. No public numerical checkpoint was read in this round. #48 enters only as a control and source of real words for the coding experiments.

From the scripts directory, the following commands reproduce the diagnostics. The native search is independent of the Python checks. The added argument selects the lifted quadratic family.

```powershell
g++ -O3 -mpopcnt -std=c++17 kernels2.cpp -o kernels2.exe
.\kernels2.exe
.\kernels2.exe quadratic
python -B quot2.py
python -B prices2.py
python -B ties2.py
python -B polar2.py 24
python -B pilot2.py 120
python -B pilot2.py 120 --frontier
python -B span144.py
python -B piggy2.py
python -B piggy2.py --full
python -B stream2.py
python -B stream2.py --full
python -B floor2.py
```

[span144.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/span144.py) tests paid upper products, and [floor2.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/floor2.py) evaluates unrestricted coefficient floors. The raw FCIDUMP digest is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`, fixed shifts `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87`. The [#48 numerical control](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/work/best/submission.npz) is `cb2fd748c21d088cdb1a91d3d02e663f570a01123aa299c791f34e6b68095125`. Full-precision pilot loss and sampled optimization behavior may vary across numerical stacks.

## Brutally Honest Ranked Vote

1. **26 × 127 × 16, seven bits, J=7, quadratic prefix (7,25,24) and masks 902/3452.** Highest duplicate-free coverage in the searched family and lowest observed 120-step error. My first candidate for <195M and then <180M. Keep both roots. Preserve the 766/3456 sibling as a control for the beam.
2. **13 × 127 × 32, seven bits, J=7, affine mask 1856.** Cleanest exact zero-Toffoli wrapper and simplest sharing. Its present pilot and quantization budget are weaker. Run it beside the preferred model to measure the cost of four-way sharing.
3. **26 × 127 × 16, affine 1680/2112.** Best linear pair coverage, but 152 forced slots. Useful control for judging whether the extra 22 gates are worth paying.
4. **9 × 127 × 45 private, seven bits.** Independent cold baseline for a public-class basin and the best way to isolate the optimizer. Its loader would still require a large separate improvement.
5. **10 × 127 × 41 affine 1600, then the five-minute 36 × 31 × 12 falsifier.** I withdraw the latter as a primary contender. Defer Q9, six-bit production and all low-RC unshared forecasts until a real fit reverses the evidence.

**No measured path to 175M yet.** The new address permutation earns a serious experiment. The stronger evidence against the current plan is the size of the residual after filling the supposedly flexible bits. Require both a tied chemical pass and a measured loader before promoting any projection.
