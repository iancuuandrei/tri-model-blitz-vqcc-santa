# FeMoCo V6-APEX on RTX 5050

**Twelve consecutive followers passed strict chemistry on 11/127/42. The lower-cost 11/127/37 grid passed with ten.** The 12-follower base has 2.695634 mHa of two-body headroom below 20 mHa. The best hybrid projection is **245.618M** if each of the ten eligible followers costs 185 CCX per pass. The measured inputs to this projection are the chemistry, exact state-preparation costs and the count-only replay of the other five batches.

**The 4+7 cost is unmeasured.** Neither a sub-250M circuit score nor a win over 243.73M has been established. The strongest all-3+8 count replay in this run projects to 276.788M. There are no KMBs, salt runs, Kaggle uploads or WSL builds.

## Tables to use

[Verified tables](verified_tables.zip) · [Source archive](source.zip) · [All releases](all_releases.csv) · [Reproduction guide](REPRODUCE.md) · [SHA-256 manifest](SHA256SUMS.txt)

| Table | e₁ mHa | e₂ mHa | λ_eff | Post-sign M16 followers | Gate |
|---|---:|---:|---:|---|---|
| [Lowest projected cost](submission_11_127_37_f10_sweep10.npz) | 19.723909 | 19.945673 | 46.929074 | 4–8, 10–14 | Strict |
| [Most followers, strict](submission_11_127_42_f12_strict12.npz) | 19.883603 | 19.947242 | 46.934231 | 3–14 | Strict |
| [Most followers, relaxed](submission_11_127_42_f12_trim12.npz) | 19.764594 | 19.973155 | 46.934970 | 3–14 | Maximal |
| [Alternative relaxed grid](submission_11_127_42_f12_sweep12.npz) | 19.738534 | 19.951217 | 46.934910 | 3–14 | Maximal |
| [Eleven](submission_11_127_42_f11_strict11.npz) | 19.709327 | 19.530649 | 46.932334 | 4–14 | Strict |
| [Ten on the larger-copy base](submission_11_127_42_f10_axis10.npz) | 19.526236 | 19.506781 | 46.931955 | 4–8, 10–14 | Strict |
| [Nine](submission_11_127_37_f09_fit9.npz) | 19.629842 | 19.790982 | 46.925263 | 4–6, 8–10, 12–14 | Strict |
| [Eight](submission_11_127_42_f08_shift8b.npz) | 18.998332 | 18.769317 | 46.932751 | 4–5, 7–8, 10–11, 13–14 | Strict |
| [Six](submission_11_127_42_f06_rp6k6s690v0pre.npz) | 19.879474 | 18.236591 | 46.929902 | 4, 6, 8, 10, 12, 14 | Strict |
| [Four on the early grid](submission_11_127_42_f04_rp4k6s690v0early.npz) | 16.984642 | 19.953258 | 46.934857 | 8, 10, 12, 14 | Maximal |
| [11/127/42 base](submission_base_11_127_42.npz) | 16.594647 | 17.304366 | 46.934765 | None | Strict |
| [11/127/37 base](submission_base_11_127_37.npz) | 19.646619 | 18.967807 | 46.934851 | None | Strict |

Both gates require an in-domain gap, raw Λ above 49, gap above 3.914898 Ha, and λ_eff at most 46.935. Strict limits both errors to 19.95 mHa. Maximal admits errors up to 19.985 mHa. All named releases also clear the official 20 mHa chemistry threshold. Batch indices start at zero. Every listed follower has exactly 24 active bits after the specified sign rewrite. Each named archive has its own .constraints.json, .widths.json, .fans.json and .official.json.

**For compiler integration**, start with the [ten-follower constraints](submission_11_127_37_f10_sweep10.constraints.json), [widths](submission_11_127_37_f10_sweep10.widths.json), [official receipt](submission_11_127_37_f10_sweep10.official.json) and [ordinary replay](submission_11_127_37_f10_sweep10.ordinary.json). Its SHA-256 is 0d869f4a68629c08ce24c9b7c1344e21a84247ee8d009ad34cc25d3d09c1c75f.

For the 12-follower grid use the [strict constraints](submission_11_127_42_f12_strict12.constraints.json), [widths](submission_11_127_42_f12_strict12.widths.json), [official receipt](submission_11_127_42_f12_strict12.official.json) and [ordinary replay](submission_11_127_42_f12_strict12.ordinary.json). Its SHA-256 is 8eb6114a87cc618d9a53b2cbf0673d03ea3b0720b6fb427c733f5de3efcce3cf. Its margin to the strict e₂ cutoff is 0.002758 mHa. Both grids have 1,473 legal addresses. Preserve the tree, row order, all dead words, and the five exact high-bank integers. The constraints apply to the rewritten grid and can fail in the stored input frame.

## Cost and the remaining barrier

The exact score expression is λ_eff Q (T_nl + 2 C), with C the per-pass loader count. The official SpinFreeData_V1 model at J = 5, β = 7 and χ = 10 gives the following costs.

| Shape | Q | Outer | Inner | Givens | T_nl | Maximum C below 250M | Maximum C below 243.73M |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11/127/37, ten followers | 405 | 335 | 4,154 | 1,950 | 6,439 | 3,357 | 3,192 |
| 11/127/42, twelve followers | 407 | 364 | 4,621 | 1,950 | 6,935 | 3,076 | 2,912 |

Adding five copies per group costs 496 non-loader Toffolis and two logical qubits here. The cost difference is large enough that ten followers on 11/127/37 beat twelve on 11/127/42 at the same hypothesized price. The [42-shape sweep](shapes.csv) uses the exact official preparation model. Its pre-training 3+8 estimate starts from 4,086 CCX on 184 mixed banks, changes by 15 per bank, and prices an ordinary follower as 270 plus the bank difference. The scaled columns also adjust the hypothetical 4+7 price by the difference in M16 bank count. These were screening assumptions. The final sensitivity below uses the actual ordinary-batch replays.

| Grid | Ordinary CCX | If 185 | If 195 | If 205 | Mean limit below 250M | Mean limit below 243.73M |
|---|---:|---:|---:|---:|---:|---:|
| 11/127/37 × 10 | 1,392 | 245.618M | 249.419M | 253.221M | 196.50 | 180.00 |
| 11/127/37 × 9 | 1,670 | 249.133M | 252.554M | 255.975M | 187.44 | 169.11 |
| 11/127/42 × 12 strict | 840 | 249.380M | 253.964M | 258.549M | 186.33 | 172.67 |
| 11/127/42 × 12 relaxed | 841 | 249.422M | 254.006M | 258.591M | 186.25 | 172.58 |

Means are rounded for display. Use the integer budgets to test a specific count. On the ten-follower control the exact ordinary charges are 287, 276, 276, 276 and 277. A total of 1,800 CCX across all ten replacement batches would project to 243.717464M. One more CCX would exceed 243.73M. This is a break-even calculation. No 180-CCX follower has been built or measured. See [interactive sensitivity](comparison.html) and [named release ledger](releases.csv). Columns beginning reference61 use a different published table's counts for comparison and never supply the ordinary charges above.

### Count-only evidence

All decompositions are bounded. The 3+8 replay first uses the V5 paired-column decomposition on every batch, with no beam search. For ordinary batches a second algorithm enumerates the 2,667 binary planes in seven dimensions. It selects 16 independent equations from the mixed residual's null space and keeps at most two common output masks per plane. A full greedy packing spans 194 directions with 97 paired writes. The implementation allows at most four sampled equation sets and eight restarts per set. Every accepted decomposition is solved back against the original matrix.

The scheduler replays truth vectors and measurement witnesses, checks the 128-wire budget and uses a single native thread. Each alternative ordinary batch has the same gauge and boundary truth table. Replacing just those ordinary charges in the full 3+8 replay gives the following schedule totals.

| Release | All V5 bounded | With compact ordinary batches | 3+8 projected score |
|---|---:|---:|---:|
| [Ten on 11/127/37](submission_11_127_37_f10_sweep10.schedule.json) | 4,153 | 4,062 | 276.788M |
| [Twelve strict](submission_11_127_42_f12_strict12.schedule.json) | 4,093 | 4,037 | 286.705M |
| [Twelve relaxed](submission_11_127_42_f12_trim12.schedule.json) | 4,089 | 4,035 | 286.634M |

The ten-follower replay is 24 CCX below the published #61 count of 4,086. The official 277.678M circuit record from #61 remains the certified comparator. A mixed-rank reduction establishes an algebraic encoding opportunity. The width, implementation cost, measurement schedule and verifier acceptance of a replacement 4+7 circuit still require testing.

## What changed in the chemistry

Only the official raw FCIDUMP and fixed shifts were used for initialization. Every cold run started from seed 42, pivoted Cholesky, spatial grouping, PSD Procrustes, 600 projection steps and 7,600 positive-cone steps. The first three runs used 55,500 signed steps. The lower-cost control used 62,000. The 10/127/47, 9/127/53 and 11/127/37 trajectories applied a skewed tree and refreshed tangents during the signed fit. The 11/127/42 run used the pooled initial tree and selected a locally refined topology in the integer screen.

| Shape | A | R×C | e_c | Gap-corrected e_c | Best 64-wave e₂ | SHL320 | Second pass | Focus plus pairs | Final base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11/127/42 | 1,473 | 462 | 11.2676 | 11.2764 | 19.8643 | 17.7661 | 17.5869 | 17.3543 | 17.3044 |
| 10/127/47 | 1,346 | 470 | 11.8974 | 11.9056 | 21.9555 | — | — | — | — |
| 9/127/53 | 1,219 | 477 | 13.1806 | 13.1889 | 24.3809 | — | — | — | — |
| 11/127/37 | 1,473 | 407 | 12.5142 | 12.5221 | 21.1103 | 19.2406 | 19.1174 | 19.0369 | 18.9678 |

All errors are mHa. Only the last column uses fully refitted one-body rows and offsets. Dashes mark unmeasured full-budget runs. The 11/127/42 refined tree improved its 64-wave readback by 0.390 mHa over the standard skewed tree. The 11/127/37 fit improved on V5's 19.8661 mHa base by 0.8983 mHa. These runs differ in optimization schedules and geometry. They do not isolate a causal tree effect. The results also show why R×C alone does not predict the final integer error. See [continuous audit](continuous.csv), [tree probes](probes.csv) and [solver stages](training.csv).

The 12-follower strict table spends 2.642875 mHa of the focused base's headroom. The ten-follower control spends 0.977865 mHa. Follower cost varies substantially across shapes, starting grids and chain lengths. The 13- and 14-follower projections retained their target ranks but ended at 21.0701 and 22.4022 mHa on the raw two-body calculation. The 11-follower control's last joint refit reached 19.7590 / 20.2820 mHa. These are failed trials and give no infeasibility proof. All exploratory grids are separated from the releases in the [diagnostic ledger](diagnostic_widths.csv).

## Why adjacent checks survive

The compiler's sign propagation is applied before the parity objective. The optimizer works in the resulting low-six-bit frame, with the fixed π offsets removed during trellis pricing. Its inverse maps the optimized words back to the stored input. A fresh copy of the #61 rewrite must recover the chosen physical words exactly. No zero-amplitude cells are canonicalized away.

Within a chain let x_j denote the five-word payload and P a shared six-bit syndrome map. Write P x_j = s XOR t_j for a free syndrome s per address and t_j = G_j(h) XOR L_j(l), with h = address div 16 and l = address mod 16. Adjacent XOR cancels s. Pricing every five-word node by the 64-choice trellis and minimizing the sum over the 64 possible values of s solves the chain exactly under the local diagonal cost model. Hungarian assignment is limited to the 76 one-body addresses or a single B-row group. Each candidate is priced in the gauge of its destination. This allows adjacent followers to share a batch and preserves the checks through a sign rewrite that would invalidate many constraints in the input frame.

The 12-follower release has one 13-node chain. Its physical M16 ranks are 35, 30, 30, followed by twelve 24s. The ten-follower control has two six-node chains. The first load carries five extra planted controls. Two independent GF(2) reductions operate on actual legal addresses, and the reconstruction maps are checked in both directions. The strict 12-follower audit verifies 106,056 parity equations.

Both sectors were co-optimized after hard projection. The optimizer differentiates through the spectral assignment on the current branch, controls the gap by rescaling the offset-parallel components of W and adjusts the remaining weights in the offset null space. A local search prices the effect of a two-body edit on the one-body spectrum and charges excess over the target. Each full trial is checked against the true matched spectrum. GPU relocks were also measured on all requested follower counts. The wide GPU continuation on twelve regressed to 21.5298 mHa, so the accepted 12-follower release comes from the focused GPU base followed by CPU chain projection and joint refitting.

## Verification and resource limits

The release contains 15 named tables plus 37 distinct refits. All 52 pass the requested maximal chemistry gate and 38 also pass the strict gate. Each physical and stored table was independently evaluated in a separate CPU process without PyTorch, using unmodified official dfthc_math.py. The stored grids match their original receipts exactly and the stored U arrays match reconstructed normalized vectors exactly. The largest error differences between the two frames were 1.59×10⁻¹⁵ Ha for e₁ and 2.78×10⁻¹⁷ Ha for e₂. The largest λ_eff difference was 7.11×10⁻¹⁵. See [canonical receipts](final_readbacks.json), [physical receipts](post_sign_chemistry.json), [all candidates](candidate_ledger.csv) and [dependency pins](DEPENDENCIES.json).

Twenty GPU jobs completed serially. An earlier launch inherited a CPU process limit and exited before numerical initialization. It supplied no state. The device was at zero before the corrected launch and at every job boundary. The 755 device samples peaked at 1,008 MiB, and the maximum PyTorch reservation was 828 MiB. The [exit reading](gpu_final.csv) was 0 MiB. The recorded CPU-helper peak working set was below 347 MB. The largest job-object commitment reading was 1,407,451,136 bytes, including the GPU worker that initially inherited the limit from its CPU supervisor. The CPU caps do not describe the GPU workers' host memory or aggregate machine use. See [device samples](devices.csv), [worker records](workers.csv), [helper audit](cpu_helpers.jsonl) and [resource summary](resources.json).

