# V8-OMEGA · FeMoCo76o113e · RTX 5050 pilot 92

**A 132-CCX terminal transition passed on 11/127/42.** D26 local L16=8, d=80 used 99 local qubits and no bank patch. Its [full table](runs/local_42_80_8_1_swap/reopen5_pairs_gauge/table.npz) gave e₁ **19.857861 mHa**, e₂ **19.915242 mHa** and λ_eff **46.930608828**. The second adjacent lock failed.

**Hold the 12–14 follower campaign. Keep #89.** No new two-lock fit cleared the expansion gate. The closest fresh pair was 11/127/42 #85 m16 L12 at **20.095688 / 20.338658 / 46.931079418**. The previously trained #85 control does pass the chemistry gate, with only 0.007439 mHa of two-body margin.

**CERTIFIED · inherited #89** scored 267,477,822.73494348 in three official runs (282,816 shots). Its submission-table hash and summary were checked locally. **VERIFIED · this pilot** includes CPU chemistry and gate replay. The lowest modeled cost from a new passing table uses **4,056 CCX/pass**. **PROJECTED** at its measured normalization and Q, that gives **276.519014M**. No new certification, uploads or submission packaging took place.

[All trials](trials.csv) · [Machine-readable results](RESULTS.json) · [Trajectory](trajectory.csv) · [Best raw replay](independent_best.json) · [Circuit replay](audit.json) · [Budget arithmetic](budgets.csv) · [Reproduction](REPRODUCE.md)

[Comparison chart](comparison.html) · [Raw replay of each passing archive](raw_replays.json) · [Experiment schedule](replay92.ps1)

## VERIFIED · 1A, unrestricted orbital signs

All 1,397 rows start from the #78 continuous 37-copy solution. Weighted spherical clustering acts on absolute components. Given each template, the starting signs maximize overlap. The chart shares unit magnitudes and averages signed tangent gradients. A group Gram factor W Wᵀ keeps weights PSD. Every 500 steps, the search prices all single-orbital sign flips, takes the best negative proposal per row and accepts a batch only after a full FP64 decrease. Class membership stays fixed. All 76 one-body eigenvectors are recomputed without quantization. e₁ is a reconstruction check here.

| M | GPU steps | Sign changes | End e_c | End λ_eff | After PSD e_c | After PSD λ_eff | Fixed-span floor |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 12,000 | 11,662 | [127.993319](runs/A1_256_12000/s12000/cpu.json) | 49.176187931 | [124.119902](runs/A1_256_12000/s12001/cpu.json) | 54.631472470 | 54.411344 |
| 128 | 10,000 | 15,222 | [212.314607](runs/A1_128_10000/s10000/cpu.json) | 56.146192909 | [206.515499](runs/A1_128_10000/s10001/cpu.json) | 65.006178352 | 81.397772 |

All error values are mHa after gap correction unless marked raw. The second fit solves the conditional rank-C PSD problem exactly per ρ for 12 sweeps before retraction. Its normalization worsens. The packed trajectories retain step zero and every 500 steps. The 15 mHa gate stayed shut, so no affine training or projector-rank admission test followed.

**Scope of the negative result.** Let P stack the isometrically packed projectors and Q span the columns of Pᵀ. The unrestricted nearest matrix with both sides in this span is Q(Qᵀ M Q)Qᵀ. Its residual lower-bounds the error for every W at the measured U. This is floating-point evidence for fixed directions. A local fit supplies an upper bound on the best attainable error. Other class assignments, templates and signs remain unexcluded.

**PROJECTED · A1.** Council 2’s separate synthetic J=15 circuits cost 205 × 5 and 332 × 5 CCX with 126 local qubits and Q=475. Their modeled scores are 189.23M and 217.54M at the council normalization. The unrestricted fits use neither the required address-indexed class map nor an affine sign map, so those prices cannot be attached to these checkpoints.

## VERIFIED · Seven-bit controls

The gate requires e₁ and e₂ ≤20.0 mHa, λ_eff ≤46.935, Λ >49 and a valid gap above 3.914898 Ha and at most 2Λ. Every seven-bit receipt below evaluates all addresses with the unmodified official angle-word evaluator in a separate CPU process. All links point to exact receipts. Values in the following tables are **e₁ / e₂ / λ_eff**.

| Cold source | Shape | Continuous e_c | Grid e₁ / e₂ / λ_eff | Q | T_nl |
|---|---|---:|---|---:|---:|
| #78 | 11/127/37 | 12.522059 | [19.646619 / 18.967807 / 46.934851107](baseline_37.json) | 405 | 6439 |
| #78 | 11/127/42 | 11.276427 | [16.594647 / 17.304366 / 46.934764595](baseline_42.json) | 407 | 6935 |
| #60 | 28/63/24 | 11.845399 | [12.805340 / 19.009134 / 46.929799768](baseline_24.json) | 390 | 5885 |

## VERIFIED · Best measured result per setting

Each cell links to a complete seven-bit table receipt. A ✓ requires all gates together. CCX counts apply to the actual locked transitions only. The table shows the strongest joint version at each setting, including extra work. Selection favors a pass, then the λ cap, then the smaller maximum error. Fixed-budget results follow separately.

| Code and shape | B14 | B13 + B14 | CCX one / pair | Peak local Q |
|---|---|---|---:|---:|
| 11/127/37 #85 m16 L12 | [19.658378 / 19.842312 / 46.922067006](runs/omega_37_16_12_1/deep_gauge/table.cpu.json) ✓ | [20.481823 / 21.051449 / 46.925699061](runs/omega_37_16_12_2/reopen3/table.cpu.json) | 183 / 183+183 | 128 |
| 11/127/37 P_LSB r10 m20 | [30.202792 / 28.085307 / 46.927763931](runs/plant_37_10_12_1/primary/table.cpu.json) | [35.317512 / 34.470421 / 46.944984802](runs/plant_37_10_12_2/primary/table.cpu.json) | 198 / 198+198 | 124 |
| 11/127/37 P_LSB r12 m18 | [36.328524 / 38.428361 / 47.042678163](runs/plant_37_12_12_1/primary/table.cpu.json) | [46.432567 / 45.615848 / 47.107173660](runs/plant_37_12_12_2/primary/table.cpu.json) | 184 / 184+184 | 122 |
| 11/127/37 P_LSB r8 m22 | [21.132574 / 21.264720 / 46.923311072](runs/plant_37_8_12_1/reopen2/table.cpu.json) | [26.309159 / 25.737269 / 46.920887783](runs/plant_37_8_12_2/primary/table.cpu.json) | 212 / 212+212 | 126 |
| 11/127/37 local L7 d30 | [27.006641 / 25.684720 / 46.921172715](runs/local_37_30_7_1/primary/table.cpu.json) | [61.296128 / 57.749605 / 47.054267308](runs/local_37_30_7_2/primary/table.cpu.json) | 80 / 80+80 | 97 |
| 11/127/37 local L8 d80 | [19.658505 / 20.285382 / 46.934408135](runs/local_37_80_8_1_swap/reopen7/table.cpu.json) | [44.514906 / 41.088143 / 46.963424183](runs/local_37_80_8_2_swap/primary/table.cpu.json) | 132 / 132+132 | 99 |
| 11/127/42 #85 m16 L12 | [18.765526 / 19.080433 / 46.925949528](runs/omega_42_16_12_1/primary_one/table.cpu.json) ✓ | [20.095688 / 20.338658 / 46.931079418](runs/omega_42_16_12_2/reopen8/table.cpu.json) | 183 / 183+183 | 128 |
| 11/127/42 local L7 d30 | [29.338272 / 28.278921 / 46.929990312](runs/local_42_30_7_1/primary/table.cpu.json) | [74.458267 / 66.577337 / 47.016964547](runs/local_42_30_7_2/primary/table.cpu.json) | 80 / 80+80 | 97 |
| 11/127/42 local L8 d80 | [19.857861 / 19.915242 / 46.930608828](runs/local_42_80_8_1_swap/reopen5_pairs/table.cpu.json) ✓ | [48.708868 / 45.168957 / 46.948728259](runs/local_42_80_8_2_swap/primary/table.cpu.json) | 132 / 132+132 | 99 |
| 28/63/24 local L7 d120 | [28.838968 / 33.870118 / 46.935988117](runs/local_24_120_7_1/primary/table.cpu.json) | [80.255529 / 91.298895 / 47.299290622](runs/local_24_120_7_2/primary/table.cpu.json) | 181 / 181+181 | 109 |
| 28/63/24 local L7 d186 | [20.245547 / 22.598669 / 46.931074977](runs/local_24_186_7_1_swap/reopen2/table.cpu.json) | [41.724099 / 52.661424 / 46.998009337](runs/local_24_186_7_2_swap/primary/table.cpu.json) | 247 / 247+247 | 109 |

**Imported positive control.** The archived #85 V9 42-copy table independently reproduced [19.657012 / 19.992561 / 46.934970702](control85/cpu.json) with 183+183 CCX and Q_local=128. No optimizer reads this archive. It misses the stricter scaling threshold. Fresh two-lock chemistry passes in the 11 settings above total 0. No 4–8 lock run qualified.

**Local bank result.** The strongest 132/247-class trial across the one-lock local settings was 11/127/42 local L8 d80 at [19.857861 / 19.915242 / 46.930608828](runs/local_42_80_8_1_swap/reopen5_pairs/table.cpu.json) ✓. The numerical span floors for all 12 two-lock local dictionaries, including lower budgets, swaps and frozen controls, range from [26.094075 to 41.898322 mHa](span.json). Even unrestricted cross-group weights cannot repair these fixed dictionaries. Reopen directions or change the address code. This inference is specific to the measured rows.

**What changed on the 132-CCX fit.** Repricing potential row exchanges reduced initial projection cost. Five further recovery passes reopened the legal deltas and refit the free prefix, W and offsets. Two-coordinate edits on the one-body prefix and gap-tangent offset changes gave the passing result. A sixth pass independently continued the same checkpoint to a second pass without the paired one-body edit. Both share the same starting run. [Raw replays](raw_replays.json) cover every passing table and the A1 endpoints. The 42-copy full circuit costs 3,998 CCX/pass. Only B14 costs 132. Assuming the same price on all fourteen followers with B0=286 would project to 214.006M.

**VERIFIED · mixed follow-up.** We continued the passing d80 table on CPU, held D14 fixed and added #85 m16 L12 at B13. The [independent receipt](mixed/table.cpu.json) gives 28.843432 / 29.364576 / 46.927136473 at [183+132 CCX](mixed/recovery.json), with a fixed-span floor of 19.594558 mHa. This separate diagnostic missed the gates. **PROJECTED** six isolated local locks and eight #85 locks with B0=286 would cost 2,542/pass or 229.593M at the normalization cap. The tested mixed pair gives no basis to promote that schedule.

## VERIFIED · Matched comparison

Both fits use identical continuous U, W, offsets, tree, address permutation, quantized guide, stiffness, code and training budget. The sequential arm fits B14 first and freezes that XOR while extending to B13. The joint arm can choose both together. Δ is joint minus sequential e₂ in mHa. A negative value favors joint. The comparison excludes all later recovery passes.

| Code and shape | Joint B13 + B14 | Frozen B14 | Δe₂ |
|---|---|---|---:|
| 28/63/24 local L7 d186 | [74.341163 / 84.257539 / 47.132900325](runs/local_24_186_7_2/primary/table.cpu.json) | [56.136283 / 62.879392 / 46.996783824](runs/local_24_186_7_2_seq/primary/table.cpu.json) | +21.37815 |
| 11/127/37 local L8 d80 | [54.919562 / 49.139045 / 46.978801466](runs/local_37_80_8_2/primary/table.cpu.json) | [47.848678 / 51.113541 / 47.239612627](runs/local_37_80_8_2_seq/primary/table.cpu.json) | -1.97450 |
| 11/127/42 local L8 d80 | [55.992390 / 54.328122 / 46.973901935](runs/local_42_80_8_2/primary/table.cpu.json) | [58.909349 / 53.888497 / 46.968204287](runs/local_42_80_8_2_seq/primary/table.cpu.json) | +0.43963 |
| 11/127/37 #85 m16 L12 | [23.166543 / 23.510029 / 46.922377931](runs/omega_37_16_12_2/primary/table.cpu.json) | [25.055724 / 24.649371 / 46.925660646](runs/omega_37_16_12_2_seq/primary/table.cpu.json) | -1.13934 |
| 11/127/42 #85 m16 L12 | [24.085486 / 23.973021 / 46.926090281](runs/omega_42_16_12_2/primary/table.cpu.json) | [26.811474 / 25.172846 / 46.930129973](runs/omega_42_16_12_2_seq/primary/table.cpu.json) | -1.19982 |
| 11/127/37 P_LSB r8 m22 | [26.309159 / 25.737269 / 46.920887783](runs/plant_37_8_12_2/primary/table.cpu.json) | [27.222430 / 26.615866 / 46.921845798](runs/plant_37_8_12_2_seq/primary/table.cpu.json) | -0.87860 |

Joint fitting reduced e₂ in four of six matched pairs. The largest reversal came on 28/63/24 at d=186. Holding the terminal XOR fixed reduced e₂ there by 21.378 mHa. Both methods remained well above the limit. The separately tested repriced swaps narrow this gap, and they use a different initialization budget.

### Same initial budget, all settings

| Code and shape | Terminal only | Adjacent pair |
|---|---|---|
| 11/127/37 #85 m16 L12 | [20.325309 / 20.097621 / 46.922653822](runs/omega_37_16_12_1/primary/table.cpu.json) | [23.166543 / 23.510029 / 46.922377931](runs/omega_37_16_12_2/primary/table.cpu.json) |
| 11/127/37 P_LSB r10 m20 | [30.202792 / 28.085307 / 46.927763931](runs/plant_37_10_12_1/primary/table.cpu.json) | [35.317512 / 34.470421 / 46.944984802](runs/plant_37_10_12_2/primary/table.cpu.json) |
| 11/127/37 P_LSB r12 m18 | [36.328524 / 38.428361 / 47.042678163](runs/plant_37_12_12_1/primary/table.cpu.json) | [46.432567 / 45.615848 / 47.107173660](runs/plant_37_12_12_2/primary/table.cpu.json) |
| 11/127/37 P_LSB r8 m22 | [24.193528 / 23.065982 / 46.918808838](runs/plant_37_8_12_1/primary/table.cpu.json) | [26.309159 / 25.737269 / 46.920887783](runs/plant_37_8_12_2/primary/table.cpu.json) |
| 11/127/37 local L7 d30 | [27.006641 / 25.684720 / 46.921172715](runs/local_37_30_7_1/primary/table.cpu.json) | [61.296128 / 57.749605 / 47.054267308](runs/local_37_30_7_2/primary/table.cpu.json) |
| 11/127/37 local L8 d80 | [23.480409 / 23.698633 / 46.923087462](runs/local_37_80_8_1/primary/table.cpu.json) | [54.919562 / 49.139045 / 46.978801466](runs/local_37_80_8_2/primary/table.cpu.json) |
| 11/127/42 #85 m16 L12 | [20.106243 / 19.080433 / 46.925949528](runs/omega_42_16_12_1/primary/table.cpu.json) | [24.085486 / 23.973021 / 46.926090281](runs/omega_42_16_12_2/primary/table.cpu.json) |
| 11/127/42 local L7 d30 | [29.338272 / 28.278921 / 46.929990312](runs/local_42_30_7_1/primary/table.cpu.json) | [74.458267 / 66.577337 / 47.016964547](runs/local_42_30_7_2/primary/table.cpu.json) |
| 11/127/42 local L8 d80 | [25.422313 / 24.238123 / 46.924861225](runs/local_42_80_8_1/primary/table.cpu.json) | [55.992390 / 54.328122 / 46.973901935](runs/local_42_80_8_2/primary/table.cpu.json) |
| 28/63/24 local L7 d120 | [28.838968 / 33.870118 / 46.935988117](runs/local_24_120_7_1/primary/table.cpu.json) | [80.255529 / 91.298895 / 47.299290622](runs/local_24_120_7_2/primary/table.cpu.json) |
| 28/63/24 local L7 d186 | [25.108128 / 30.041375 / 46.929067197](runs/local_24_186_7_1/primary/table.cpu.json) | [74.341163 / 84.257539 / 47.132900325](runs/local_24_186_7_2/primary/table.cpu.json) |

**Training choices.** Terminal-only measurements precede the corresponding adjacent tests. The latter are independent diagnostics even after a terminal miss. They restart from the same converged factors. The guide is the passing grid for each shape. We commute disjoint terminal leaves into five triples to reduce simultaneous stiffness. Row changes stay within a single ρ or within one-body rows. The seed includes a factor permutation and a reciprocal sign-frame check. The GPU begins at the continuous error, takes 24 unconstrained chart steps and 180 steps with the exact legal suffix. For closure it uses a strong prior from the known grid, with 91% of prefix entries pinned by stiffness. It keeps 16% of the free angular displacement and 5.5% of the weight displacement. The next 160 guide steps, two straight-through proposals and twelve re-lock waves give a budget of 746 accepted steps. The solver uses packed 2,926 × 2,926 residuals, periodic FP64 anchors and exact FP64 acceptance for straight-through changes. CPU recovery uses 94 and 104 joint weight / offset iterations around nine discrete sweeps, then copy rotations. Early line-search exits and accepted edits are in each recovery file.

**Extra recovery.** Repriced swaps revisit low-bit costs across 32-address blocks. For two transitions the improved initializer eliminates unfinished low bits and prices the two current planes together by Walsh correlations. Deep runs add two weight fits and 16 sweeps. Reopening fits can change the legal deltas themselves using both physical adjoints. Only the trials shown in the ledger received these follow-ups. The grid guide is part of the warm start, so the results measure a guided continuation from previous cold runs.

**Encoding.** All one-body addresses, including 64–75, share the same code as two-body addresses 76–79. There is no patch or free bank. D26 uses 32-address parents, two child banks and bit-specific low masks. Offsets are shared within a parent. The product (u⊕q)(v⊕p) contributes two mixed terms after pure terms are removed. A singleton tail at address 1472 cannot have d independent columns when d exceeds 30. d denotes the full-bank coefficient budget. The recovered tail uses the exact terminal path and the trace includes its cost. Pure-high P_LSB has no support on bits 3–5. It plants r independent checks on the physical words, repeated within each 16-row bank and across all locked nodes. Its L12 construction uses eight nonlinear low monomials, 80−r high products and six writes per kernel coordinate. #85 uses a dense 16-dimensional kernel with three low parity checks. All quoted prices include phase cleanup by HMR and conditional CZ.

## VERIFIED loaders and PROJECTED full scores

| Shape and version | Full pass CCX | B0 | Final CCX | Peak local Q | Projected score |
|---|---:|---:|---:|---:|---:|
| [11/127/37 #85 m16 L12](runs/omega_37_16_12_1/deep_gauge/table.npz) | [4,056](runs/omega_37_16_12_1/deep_gauge/full/proof.json) | 287 | 183 | 128 | 276.519014M |
| [11/127/42 local L8 d80](runs/local_42_80_8_1_swap/reopen5_pairs_gauge/table.npz) | [3,998](runs/local_42_80_8_1_swap/reopen5_pairs_gauge/full/proof.json) | 286 | 132 | 128 | 285.193415M |
| [11/127/42 #85 m16 L12](runs/omega_42_16_12_1/primary_one_gauge/table.npz) | [4,052](runs/omega_42_16_12_1/primary_one_gauge/full/proof.json) | 287 | 183 | 128 | 287.227777M |

The selected [table](runs/omega_37_16_12_1/deep_gauge/table.npz) has SHA-256 `823c6318b9289c5cdb7c834486396a41a012e903dd2fcb82796a6fd99b34e20c`. Its [independent replay](independent_best.json) exactly matches the original metrics. Replanting the high sign gauge repairs prefix drift without changing the locked words. The ledger also keeps the slower ungauged full-pass controls. The gate-level simulator verified both directions, every address, selection, scratch and every linear phase coefficient. It checked 328,444 directed locked steps and separately 220,950 full-pass steps. Repeated trials share data. These are replay counts, not independent samples.

The last 16-address bank contains one valid address on 11/127. Its active-mask ranks are 15 for d=30 and 25 for d=80. The full banks have the requested d. On 28/63 every child bank is complete. These counts describe the fitted code, not an optimality certificate.

### PROJECTED thresholds at λ_eff = 46.935

Score = λ_eff × Q × (T_nl + 2 × CCX/pass). The pass cap is the largest integer satisfying the strict target. B0 is an observed construction on one table. Its transfer to another table is hypothetical. The 12-lock case assumes two additional 276-CCX leaders. The entries are integer ceilings on a uniform follower price.

| Shape | Target | Pass cap | B0 | 14 followers | 12 followers |
|---|---:|---:|---:|---:|---:|
| 11/127/37 | 230M | 2830 | 287 | 181 | 165 |
| 11/127/37 | 200M | 2041 | 287 | 125 | 100 |
| 11/127/37 | 195M | 1909 | 287 | 115 | 89 |
| 11/127/42 | 230M | 2552 | 287 | 161 | 142 |
| 11/127/42 | 200M | 1767 | 287 | 105 | 77 |
| 11/127/42 | 195M | 1636 | 287 | 96 | 66 |
| 28/63/24 | 243.73M | 3715 | 562 | 225 | 216 |
| 28/63/24 | 230M | 3340 | 562 | 198 | 185 |
| 28/63/24 | 200M | 2520 | 562 | 139 | 117 |
| 28/63/24 | 195M | 2384 | 562 | 130 | 105 |

At 37 copies, 287 + 14 × 183 gives 230.708M. Even perfect chemical transfer at 132 gives 203.564M. Getting below 195M needs 115 CCX per uniform follower at that B0. On 28/63/24 the tempting 3,705/pass assumes B0 also costs 247. For 243.73M the actual budget with 14 × 247 leaves **257** for B0. An uncompressed D26 first batch on the #60 control [replayed at 562](control26.json). This is one construction, not a lower bound. Combining it with 14 × 247 would give 254.892M. No full 247-CCX-loader chemistry pass was obtained.

## PROJECTED · V8-OMEGA build specification for Colab

**Decision.** Approve only a two-lock research job. Use the 42-copy local B14 as a regression fixture. The 37-copy m16 L12 code is the starting point for the cost target. Replacing one 183-CCX follower with a 132-CCX follower on 37 copies would yield 2,798/pass and 228.769M. The measured 37-copy local fit misses e₂ and the mixed 42-copy fit misses both errors. Neither schedule is ready for deployment.

1. **Start with a two-lock recovery job.** Keep #89 as the release. Use the #78 11/127/37 continuous state, same guide tree and 16-address gauge, and m16 L12 as the chemistry control. Reproduce the imported #85 V9 on 42 copies as a separate positive control. Keep the 128/256 sign template search and the sampled D26 two-lock dictionaries out of the scaling queue.
2. **Train jointly.** Port the process cap and mutex wrappers to Linux. Rebuild the C++ libraries, replace native Windows loading with shared-object loading and retain the independent CPU reader. Cache the pinned raw reference, then train in packed coordinates with FP64 anchors and TF32 off. Alternate exact code projection, prefix hardening, W / offset fitting and legal delta re-opening. Optimize multiple seeds in serial first. Preserve the same tree, row permutation, guide and number of gradient evaluations in the frozen comparison.
3. **Price before scaling.** At 37 copies the 230M cap is 2,830/pass. With B0=287, fourteen 183-CCX followers exceed it by 19 CCX. The compiler must remove at least 19 more CCX across that pass. For 195M target ≤1,909/pass. Count the emitted B0 and every unlocked batch. Keep the shared one-body code and a zero patch budget. Require local Q ≤128, no rotations and complete bidirectional phase replay.
4. **Gate every transition.** Start at B14 and reopen B13+B14 together. Admit a 4-lock trial only if both full-grid errors are below 19.6 mHa, λ_eff ≤46.935, Λ and the gap are valid, the joint run matches or beats the frozen control and the full modeled budget works. Rerun after each gap correction. Apply the same gate at 4 and 8 before 12–14. Reparse raw FCIDUMP on every promoted table. This is a build specification. No cloud run was launched.

## Resource record

36 completed serial GPU jobs. Maximum boundary reading 1232 MiB, peak allocator reservation 1116 MiB, maximum recorded process working set 1,090,560,000 bytes. The sampling interval does not establish a continuous system-wide VRAM maximum. [Final device reading](gpu_final.csv) was 0 MiB. A tensor-shape error stopped the first #85 attempt before a table was written. It was corrected and the run restarted. Its log stays outside the trial count. [Input hashes](source_pins.json) and [checksums](SHA256SUMS.txt) accompany the stored evidence.

The council P_LSB source file changed after extraction. The only function used from it, build_cross_lsb_rref, was compared line for line after newline normalization and matched the retained implementation. The [audit](audit.json) keeps the original and updated file hashes and the exact function hash.
