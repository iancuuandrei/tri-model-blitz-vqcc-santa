<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chem Council 3 · Seat 2 · Quantization physics of (11,127,37)

Fable 5.2, CPU only, one core, official `dfthc_math.py` kernels, raw FCIDUMP tensor. No GPU, WSL, `guarded.npz`, WSP, `.kmb` build or upload. Every number below is in `receipt.json` and is reproduced by `python -I -B ..\guard.py check.py` (35.8 min, 0 failed stages, peak RSS 747.3 MB).

Tags: **CERTIFIED** = official 3/3 certificate (none of mine), **VERIFIED** = computed here with the exact evaluator, **PROJECTED** = extrapolation or model.

## Verdicts

| Question | Verdict | Basis |
| --- | --- | --- |
| Cut `extra_quant` 14.0 → ≤ 10.5 mHa with a better quantizer on the same cold state, tree and shape | **NO-GO** | Sections 2 and 3 |
| Polish the #83 table to ≤ 17.5 mHa by discrete moves and weight refits | **NO-GO**. Best verified: 18.7738 → 18.7685 (weights frozen), 18.7111 (capped weight refits, two-body part only) | Section 3.1 |
| Intra-row lattice / OBQ rounding | **NO-GO**, gain 0.001 % (row Hessian is isotropic) | Section 2.2 |
| Another tree topology worth ≥ 15 % | **NO-GO**. Uncompensated: exact optimum over all trees is 1.9 % below the refined tree. Compensated proxy: no candidate beats the refined tree | Section 3.3 |
| Signed weights / copy tax as a lever on `e_c` | **NO-GO**. The PSD cone costs 0.85–3.3 mHa² at fixed frames on six cold shapes | Section 4 |
| What does carry the 12.52 vs 3.81 gap | Block-diagonal core (+77 mHa²) and copy rank (+52 mHa²) | Section 4.3 |
| Longer continuous phase | **GO to test** (PROJECTED −13 to −26 mHa² at 2× steps) | Section 5 |
| Four times more lock waves in the first 12 % of words | **GO to test** (PROJECTED −20 to −47 mHa²) | Section 5 |
| Put compiler checks on soft words | **GO** (softest 68 % of words carry 3.1 % of the priced loss) | Section 5 |

Bottom line: the 14.0 mHa is not a rounding inefficiency that a cleverer rounding rule removes. It is what is left after 99.7 % of the naive rounding variance has already been cancelled. I found no post-hoc algorithm that moves it by more than 1.5 %.

## 1. Inputs and exactness (VERIFIED)

| Object | Value |
| --- | --- |
| Cold #83 state `runs/D/probe/refined` | `e_c` = 12.515156 mHa (156.629 mHa²), 0.004 % negative weights |
| #83 endgame table `runs/D/endgame/candidates/augmented4` | `e₁` 19.997113, `e₂` 18.773781 mHa (352.455 mHa²), `λ_eff` 46.934851 |
| `extra_quant` | 195.826 mHa² = 13.9938 mHa; headroom to 20 mHa: 47.545 mHa² |
| Certified #89 | `e₁` 19.832052, `e₂` 19.927365, `λ_eff` 46.929515 (equals the certificate) |

The evaluator is the unmodified official pipeline in isometric packed (2926 × 2926) form. Engine self-tests: the angle chart equals the official decoder to 1.7e-16; the exact row-update formula equals brute force to 9e-20 Ha²; the quadratic row model predicts exact one-tick moves to 0.02 % (median) and 0.07 % (worst).

Exact row formula used throughout. With `Y[(ρ,c)] = Σ_b w_{ρbc} P_b`, `P = pack(u uᵀ)`, `E = YᵀY − M`, carrier `a = Yᵀ w̃_j`, `s = |w_j|²`, replacing one row's projector by `P + δ` changes `f = ‖E‖²` by

`Δf = 4 (Ea)·δ + 2s δᵀEδ + 2|a|²|δ|² + 2(a·δ)² + s²|δ|⁴ + 4s (a·δ)|δ|²`.

Its Hessian on the sphere is `8|a|² (I + uuᵀ) + 2Γ + 16 (Au)(Au)ᵀ + 16 s (BᵀB − K_u)`. The first term is isotropic.

## 2. Anatomy of `extra_quant`

### 2.1 The compensation ladder (VERIFIED unless marked)

| Step | `e₂` mHa | extra mHa² |
| --- | ---: | ---: |
| Bennett expectation, independent uniform rounding | 269.52 | 72,641 |
| Exact check: three uniform dithers off the grid | — | 77,920 / 69,714 / 72,619 |
| Actual nearest rounding, weights frozen | 275.22 | 75,588 |
| + exact weight refit, `w ≥ 0` | 151.31 | 22,737 |
| + exact weight refit, signed | 147.75 | 21,675 |
| Discrete row error diffusion (±3 ticks, exact objective) + `w ≥ 0` refits | 54.32 | 2,794 |
| SHL, 64 waves (Astra's probe log) | 20.930 | 281.4 |
| SHL320 (table re-evaluated here) | 19.018 | 205.1 |
| relock 2 / focus + pairs (Astra's logs) | 18.931 / 18.846 | 201.7 / 198.5 |
| #83 endgame | 18.774 | 195.8 |
| This seat: exact polish, weights frozen | 18.7685 | 195.63 |
| This seat: polish + one-norm-capped weight refits | 18.7111 | 193.48 |

The realised loss is 0.27 % of the Bennett number. Weight refits alone remove 70 %. Correlated discrete moves without continuous re-optimisation stop at 54 mHa. The last factor of 14 in variance needs the free angles to be re-optimised continuously while the grid is imposed.

### 2.2 Bennett anatomy at the cold state (VERIFIED)

**The row Hessian is isotropic.** The term `8|a_j|² m_{jk}` (carrier stiffness × subtree mass) is 99.917 % of the diagonal (72,580 of 72,641 mHa²). In the Givens-tree chart the off-diagonal to diagonal norm ratio of a row block is 0.0018 (median). For a diagonal form coordinate-wise rounding is the exact closest lattice point, so intra-row lattice rounding cannot gain: Babai pivot sums are 72,639.9 (stiff first) and 72,640.6 (soft first) against 72,640.8.

**Edges.** Each of the tree levels 0–5 carries 16.0 % (level 5: 15.6 %, level 6: 4.3 %), because the subtree masses of one level sum to 1 for every row. Top 10 edges 54.5 %, top 25 edges 76.4 %, bottom 50 edges 23.6 %.

**Depth versus carrier.** Row loss = carrier × depth mass. The depth mass `Σ_k m_jk` lies in 5.10–7.00 (carrier-weighted mean 6.241). The carrier `|a_j|²` spans 1.4e-5 to 0.0986. The carrier explains 100.7 % of the variance of the log row loss, the depth 0.2 %. Depth is a flat multiplier of 6.24 on everything.

**Rows.** Gini 0.574. Top 1 % of rows 6.6 %, top 5 % 25.0 %, top 20 % 62.0 %, bottom 50 % 12.4 %. Not 80/20.

**Words.** Gini 0.951. 1,300 of 104,775 words carry 50 %, 4,035 carry 80 %, 8,647 carry 95 %. Those are the root-to-star path words: rows are near-atomic (median participation ratio 2.80) and sit at depth ≈ 6.2, so each row has about six words with subtree mass ≈ 1.

### 2.3 Realised loss in the #83 table (VERIFIED)

**The table is not a rounding of the cold state.** Rows moved by 8.3° (median; half a step is 1.41°), 8.6 % of rows have overlap below 0.9 with their cold counterpart, weights changed by 40 %. On the straight path between the two states `e` rises to 183 mHa. An attribution along that path is exact but meaningless, so I decompose inside the table's own basin instead.

**The loss is in-basin.** Astra's own free relaxation of the SHL320 table returns to 12.781 mHa after 30 waves, at most 6.7 mHa² above the cold state. My CPU relaxation (509 evaluations, weights kept in the table's cone) reaches 14.354 mHa and recovers 146.4 of the 195.8 mHa². The decomposition below is of those 146.4 mHa².

| Stiffness rank of the word | RMS distance table − relaxed (grid steps) |
| --- | ---: |
| top 0.1 % | 0.056 |
| 0.1–1 % | 0.081 |
| 1–3 % | 0.126 |
| 3–10 % | 0.191 |
| 10–30 % | 0.739 |
| 30–100 % | 13.6 (median 1.71) |

Uniform rounding would give 0.289 everywhere. The stiff words sit three to five times closer to the relaxed valley than that; the soft words absorbed the difference by moving many steps.

**Cancellation.** The single-row displacement energy between table and relaxed state is 29,783 mHa². The realised difference is 146.4 mHa² (0.49 %). The other 99.5 % cancels between rows and weights.

**Integrated gradients, relaxed → table** (16 nodes, closure error 2e-11 mHa², path monotone):

- rows 109.7 mHa², weights 36.7 mHa²;
- by stiffness rank of the word: top 1 % 15.2, top 3 % 40.5, top 10 % 88.6 (81 % of the row part), top 30 % 102.3;
- by tree level 0–6: 22.2 / 18.3 / 13.0 / 16.9 / 19.5 / 16.0 / 3.9 mHa². The root edge alone is 20 %. Top 10 edges 59.5 %, top 25 edges 86.0 %, bottom 50 edges 14.0 %;
- by rows: 528 rows are negative (−114.5 mHa²). The 5 % most loaded rows carry 61.7 % of the net and the top 20 % carry 140 %, offset by the rest. The correlation with carrier stiffness is 0.08: unlike the Bennett number, the realised row loss is not predicted by the carrier.

**Astra's lock ledger** (`runs/D/lockR/events.jsonl`, SHL320 on the refined tree, re-read here):

| Words locked | Fit mHa | extra mHa² | Share of final |
| ---: | ---: | ---: | ---: |
| 332 (0.3 %) | 12.614 | 2.5 | 1 % |
| 1,072 (1.0 %) | 13.504 | 25.7 | 13 % |
| 3,462 (3.3 %) | 15.479 | 83.0 | 41 % |
| 11,182 (10.7 %) | 18.220 | 175.3 | 86 % |
| 25,008 (23.9 %) | 18.673 | 192.1 | 95 % |
| 104,775 | 18.965 | 203.1 | 100 % |

86 % of the loss is paid by the time the 10.7 % stiffest words are locked, while 89 % of the words are still free. The softest 76 % of the words add 5 %.

### 2.4 The three floors asked for

1. **Independent uniform rounding:** 72,641 mHa² (269.5 mHa). VERIFIED against exact dithers and actual rounding.
2. **Optimal intra-row lattice / error diffusion, rest frozen:** 72,640 mHa². VERIFIED. The formal per-row sphere bound is 387 mHa², but it is not attainable on a rectangular lattice.
3. **Inter-row cancellation:** there is no closed-form floor above zero. What is established: discrete-only cancellation reaches 2,794 mHa² (54.3 mHa); continuous compensation reaches 195.8; the table then has 0.19 mHa² of total single-move slack and 15.0 mHa² of summed single-row release gain. The only rigorous lower bounds for this shape are the spectral ones (Section 4.1).

**Why 14 and not 250.** Two mechanisms, both already used to the limit of a local method. Weights are continuous and absorb 70 % of the variance. Then the valley of near-optimal continuous solutions is wide enough along the soft directions to be steered onto the grid at the stiff words (0.06–0.19 steps instead of 0.29), and the remainder cancels between rows to 99.5 %.

## 3. Beyond SHL320 on #83's exact cold state

### 3.1 Discrete polish of the #83 table (VERIFIED)

Method: for every row, the exact 75 × 75 angle Hessian and gradient, integer steps of up to ±2 ticks by greedy single and pair moves in the quadratic model, exact acceptance test, Gauss–Seidel over rows; alternating with exact weight refits whose per-copy one-norms are capped at the table's values.

| Variant | `e₂` mHa | headroom mHa² | `e₁` | `E_gap` | `λ_eff` |
| --- | ---: | ---: | ---: | ---: | ---: |
| #83 table | 18.77378 | 47.55 | 19.997 | 3.914912 | 46.9349 |
| angles only, 5 sweeps, 1,839 words changed | 18.76851 | 47.74 | 19.927 (after one-body repair) | 3.931095 | 47.0324 |
| + capped weight refits, 3 rounds | 18.71111 | 49.89 | 20.943 | 4.067484 | 47.8441 |
| weights refit alone, capped / free | 18.71449 / 18.69754 | — | 20.60 / 21.05 | 4.0587 / 4.0581 | 47.79 / 47.92 |
| final words + free signed weights | 18.69316 | 50.57 | 21.62 | 4.0665 | 47.99 |

The table is a tight discrete optimum: 1,300 of 209,550 single moves improve the model, worth 0.19 mHa² in total. The best two-body gain is 0.063 mHa. It also moves `E_gap` off its tuned value, so the offsets and the one-body rows would have to be refitted before the table passes the gates again. Not worth it.

### 3.2 Discrete-only quantizer from the cold state (VERIFIED)

Nearest rounding 275.2 → row sweeps 102.4 → 92.8 → `w ≥ 0` refit 61.1 → 57.4 → 55.8 → refit 54.3 mHa. A third round in an earlier run ended at 52.6. Correlated rounding in a ±3-tick neighbourhood of the cold state is 14 times worse in variance than SHL.

### 3.3 Tree topology (VERIFIED for the uncompensated part, PROJECTED for the compensated proxy)

Because the row Hessian is isotropic, the uncompensated loss of a tree is `(Δ²/3) Σ_i q_i d_i` with `q_i = Σ_j |a_j|² u_ji²` and `d_i` the depth of leaf `i`. That is a prefix-code length, so the optimum over all binary trees is the Huffman tree.

| Tree, on the refined cold state | Bennett mHa² | Price law mHa² | Carrier-weighted depth |
| --- | ---: | ---: | ---: |
| refined (used by #83) | 72,580 | 317.1 | 6.241 |
| native | 72,456 | 320.7 | 6.231 |
| balanced on the refined leaf order | 73,449 | 325.8 | 6.316 |
| balanced by index | 73,363 | 330.4 | 6.309 |
| Huffman, price-weighted | 71,554 | 352.4 | 6.153 |
| Huffman, pooled carrier (exact Bennett optimum) | 71,220 | 360.1 | 6.124 |
| protected | 74,298 | 379.0 | 6.389 |
| caterpillar | 332,733 | 1,475.5 | 28.6 |

- Exact minimum over all trees 71,220; entropy bound 70,707; so no tree gains more than 1.9 % uncompensated. The pooled leaf distribution has 6.08 bits of entropy of a possible 6.25.
- A private tree per row would need a depth of 2.12 and a Bennett sum of 21,303 mHa² (3.4 times less). The format has one `tree_edges` for all 1,473 rows, so this is not available. This shared-tree factor is the structural origin of the six stiff words per row.
- Astra's concave price law `p(h) = h / (1 + (h/2.6e-8)^0.385)` reproduces the measured 64-wave results to 6–11 % (measured / predicted 0.94, 0.90, 0.89 for protected, native, refined) and predicts protected / refined = 1.19 against a measured 1.27 (64 waves) and 1.37 (SHL320). Under this law the refined tree is the best of the eight candidates, and Huffman trees are 11–14 % worse. A rigorous bound under the law (concavity plus Huffman) is 253.7 mHa², so at most 20 % could exist and nothing found approaches it.

## 4. Anatomy of the continuous gap 12.52 vs 3.81 mHa

### 4.1 Spectrum (VERIFIED)

Rank floors of `M_shifted`: 19.86 mHa at rank 290, 4.81 at 387, 3.895 at 405, **3.806 at 407**, 2.89 at 430. One eigenvalue is negative (−3.0e-4).

`V₀` (eigenvalue 7.237) is strictly definite: all 76 eigenvalues lie in [−0.155, −0.058], participation ratio 61.4, `‖√λ₀ V₀‖_* = 22.669`. The other 406 eigen-matrices are indefinite (median purity 0.0007).

### 4.2 Can a rotation make all 407 copies PSD at zero penalty?

**Lemma (rigorous).** All exact factors of the rank-407 optimum are `Y = O B₀`, `O` orthogonal. The error does not depend on `O`. `Σ_j (tr X_j)² = (I|M₄₀₇|I)` does not depend on `O` either (¼ of it is 130.46). `Σ_j ‖X_j‖_*² ≥ Σ_j (tr X_j)²` with equality exactly when every copy is semidefinite. So PSD copies are the same thing as zero copy tax, and the question is purely whether `M₄₀₇` lies in the cone `{Σ x_j x_jᵀ : X_j ⪰ 0}`.

**Necessary condition (VERIFIED, passes).** Membership requires `(A|M|B) ≥ 0` for all PSD `A, B`. All density–density entries of `M_shifted` are positive (minimum 0.0036 Ha), and an alternating search from 88 starts found no negative value for `M` or `M₄₀₇`. No obstruction.

**Construction (VERIFIED numerics, not a proof).** Alternating projections between the rotated factors and the PSD cone:

| Rotations | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Copy tax (Λ units) | 436.0 | 19.87 | 8.67 | 5.01 | 3.34 | 2.43 | 1.87 |

Every column has `e_c` = 3.806 mHa exactly. The tax falls like `iteration^−1.4` with no plateau, which is the signature of two sets that touch. Strict positivity of all 407 copies was not reached in 300 rotations. A Burer–Monteiro fit with strictly PSD copies is optimiser-limited (14.3 mHa after 220 steps) and proves nothing.

Answer to (a): for unconstrained copies the rotation removes 99.6 % of the copy tax at exactly zero error penalty, and nothing indicates that the rest is irreducible.

### 4.3 Where the gap comes from: exact fixed-frame ladder (VERIFIED)

For fixed trained rows, each line is an exact optimum of a nested model.

| Model on the cold #83 rows | `e` mHa | `e²` | Step |
| --- | ---: | ---: | --- |
| Free PSD core on all 1,397 rows (ordinary THC) | 4.868 | 23.70 | rows |
| Block-diagonal core, 11 free 127 × 127 blocks | 10.045 | 100.90 | **+77.2 group structure** |
| Each block of rank 37, signed weights | 12.372 | 153.07 | **+52.2 copies** |
| `w ≥ 0` (PSD copies, zero tax) | 12.408 | 153.95 | +0.9 PSD cone |
| Trained weights | 12.515 | 156.63 | +2.7 weight-solver slack |

The same ladder on five other cold states:

| Shape (source) | Row floor | Block full | Rank C signed | `w ≥ 0` | Trained | PSD cone cost mHa² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10/127/43 (#83) | 5.615 | 10.898 | 12.777 | 12.824 | 12.924 | 1.20 |
| 11/127/42 (#83) | 4.809 | 9.679 | 11.127 | 11.165 | 11.268 | 0.85 |
| 9/127/48 (#90) | 7.386 | 13.003 | 14.609 | 14.660 | 14.755 | 1.48 |
| 22/63/26 (#91, 30k steps) | 7.613 | 16.936 | 17.747 | 17.784 | 17.832 | 1.32 |
| 28/47/28 (#91, 30k steps) | 9.292 | 22.204 | 22.571 | 22.644 | 22.666 | 3.33 |

Answer to (a), structured part, and to (b): the shared-projector structure pays no measurable extra for staying PSD. From R = 28 to R = 9 and from B = 47 to B = 127 the PSD cone costs 0.85–3.3 mHa² at fixed frames. A copy-tax budget of 5–30 cannot be spent: on (11,127,37) the tax-priced Pareto saturates at tax 0.71 with `e_c` 12.379 (from 12.402 at tax 0.001).

Co-trained check on (11,127,37): 151 preconditioned L-BFGS evaluations over rows and weights from the cold state give 12.4002 (`w ≥ 0`) and 12.3866 (signed, tax 0.22). The difference is 0.34 mHa².

Limit of (b): the small-R and small-B numbers are at each shape's own trained frames. Frames co-trained with signed weights from scratch were not produced here (not feasible on one CPU core). An early attempt with rows sub-selected from the (11,127,37) frames gave 249–2,923 mHa and was discarded as meaningless.

So the gap is the DFTHC structure itself: the core is block-diagonal over R groups, and each block has rank C. Small B makes the block restriction dominate (16.9 of 17.8 mHa at B = 63, 22.2 of 22.7 at B = 47).

### 4.4 Is 12.52 a converged minimum? (PROJECTED)

Astra's log still falls by 0.031 mHa per 1,000 steps at step 61,000. Three fits of the last 16,000 steps are equally good (RMS 0.017–0.019 mHa):

| Law | `e_∞` | at 2× steps | at 4× steps |
| --- | ---: | ---: | ---: |
| `e_∞ + c / step^0.5` | 8.72 | 11.41 | 10.62 |
| `e_∞ + c / step` | 10.77 | 11.65 | 11.21 |
| `e_∞ + c / step²` | 11.80 | 11.99 | 11.85 |

The exact weight solve alone gives 12.515 → 12.408 (VERIFIED), but the lock re-solves the weights anyway, so I do not count it.

## 5. Blueprint

### Irreducible at this shape, tree and bit width

- The factor 6.24 of stiff words per row (shared tree, entropy 6.08 bits). VERIFIED.
- The scalar character of the per-row problem (no lattice gain). VERIFIED.
- Any `e_c` below 3.806 (rank 407), and with these rows below 4.87. VERIFIED.
- The PSD cone: nothing to recover. VERIFIED at fixed frames.

### Removable, with size

| Lever | Size | Tag |
| --- | --- | --- |
| Exact discrete polish + capped weights on a finished table | −2.3 mHa² | VERIFIED |
| 2× continuous steps (same pipeline) | `e_c` 11.4–12.0, −13 to −26 mHa² | PROJECTED |
| 4× continuous steps | `e_c` 10.6–11.85, −16 to −44 mHa² | PROJECTED |
| 4× lock waves in the first 12 % of words (SHL1280) | extra² × 0.76–0.90, −20 to −47 mHa² | PROJECTED |

The wave lever rests on measured data, not mine: Astra's Council 4 runs lost 43–55 % of `extra²` from 40 to 160 waves on four cold states (exponent −0.41 to −0.58; `chem_astra_council4_rtx5050_allgreen/RESULTS.md`, table "Where the error changed", not re-verified here), and #83 lost 27 % from 64 to 320 waves (exponent −0.20; probe and lock reports, re-read in stage F). The exponent is decaying, hence the wide range. A second pass at the same density (relock 2) gave 1.6 %.

Combined projection for `e₂(unconstrained)` on (11,127,37): 2× steps + SHL1280 + polish gives 16.6–17.8 mHa, i.e. a headroom of 82–123 mHa² against 47.5 today. The 17.5 mHa goal is plausible through budget; the 16.34 mHa goal is at the optimistic edge. Neither comes from a new rounding rule.

### Drop-in items for the RTX 5050 / A100 trainer

1. **SHL1280 pilot.** Same cold state, same refined tree, 984 waves for the first 12 % of words. Kill criterion from the ledger: the fit at 11,182 locked words must be below 17.6 mHa (it was 18.22). One run of about four times the SHL320 time.
2. **Continuous phase 5 doubled** before the tree probe. Kill criterion: `e_c` ≤ 12.0 at 124,000 steps.
3. **Check placement.** With the price law on the refined tree the softest 50 % of words carry 1.05 % of the priced loss, the softest 68 % carry 3.1 %, the softest 90 % carry 16.5 %. A row needs a median of 14 words (8 to 24 across rows) for 90 % of its own price. Followers that constrain only words outside that set cost little; the per-edge shares are in `receipt.json` (`F/check_placement_map_refined_tree`).
4. Do not spend GPU time on: OBQ or lattice rounding, more tree search, signed-weight or copy-tax sweeps, post-hoc polish.

### 9/127/45

The cold (9,127,48) state of #90 has `e_c` 14.755 mHa with a rank-48 signed optimum of 14.609 at its frames. With `e_c²` = 218 mHa² the quantizer would have to stay below 182 mHa² on 1,143 rows; #83 needs 196 on 1,397 rows. **NO-GO (PROJECTED)** unless `e_c` at R = 9 drops by about 2 mHa first.

## 6. Limits

- No table produced here passes all gates; the polished tables in `work/` are evidence for the two-body number only.
- The relaxation in 2.3 is partial (14.35 mHa against Astra's 12.78), so the in-basin decomposition covers 75 % of the loss.
- Compensated tree comparisons use a calibrated law, not new locks.
- Wave-count and training-length gains are extrapolations of logged curves.
- The PSD rotation result is numerical evidence, not an existence proof.

## 7. Reproduction

    $env:CUDA_VISIBLE_DEVICES='-1'
    $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
    Set-Location -LiteralPath '...\council_03\c3_quant_physics_fable'; $env:TMP=$env:TEMP=$PWD.Path
    python -I -B ..\guard.py check.py          # all stages A-G
    python -I -B ..\guard.py check.py B        # one stage; "-" only re-assembles the receipt

Stages: A inputs and self-tests, B Bennett anatomy, C realised loss, D polish, E continuous gap, F trees, G discrete-only quantizer. Files: `check.py`, `receipt.json`, `discovery.json` (D-CHEM-0033), `check_stdout.log`, `work/stage_*.json`, `work/polished_*.npz`.
