# Meta-evolution audit

85 candidates and 646 verified matches from the arena archive (sha256 `fd5a2a80d44dcbe0`). Charts are in [the dashboard](pareto_frontier_dashboard.html). Raw numbers are in [meta_audit.json](meta_audit.json) and [migration_plan.json](migration_plan.json).

## What crossing is worth

The crossed candidate scores **+201.5 Elo** above the average of its parents (95% interval +179.3 to +223.8), an expected score of 76%. It splits into:

- **+147.8** (+136.0 to +159.1) from keeping the better parent's answer on each instance.
- **+53.7** (+39.9 to +70.0) from answers better than both parents.

With strategy tags in the model, the hybrid coefficient alone is +184.6 (-54.0 to +428.5) and the matches cannot settle it: each tag sits on too few candidates to separate it from them. The total above does not depend on that split.

Models are measured against the mean of the individual models in the same rows. *Open* means the matches set no limit on that side.

| Scope | Model | Elo | 95% interval |
| --- | --- | ---: | ---: |
| Crossed candidate | vs GPT 6.3 Astra | +168.8 | +137.3 to +203.2 |
| Crossed candidate | vs Gemini Neon | +234.1 | +203.5 to +266.1 |
| All arenas | Claude Opus 5.6 | -109.8 | -196.3 to +45.2 |
| All arenas | GPT 6.3 Astra | +87.1 | +6.3 to +135.1 |
| All arenas | Gemini Neon | +22.6 | -61.8 to +70.4 |
| All arenas | Baseline-Ref | -486.0 | -823.5 to -386.7 |
| codec_avx512 | Claude Opus 5.6 | -37.8 | -286.8 to +149.6 |
| codec_avx512 | GPT 6.3 Astra | -10.1 | -178.8 to +148.6 |
| codec_avx512 | Gemini Neon | +47.9 | -161.7 to +320.7 |
| santa_2026 | Baseline-Ref | -628.7 | open to -457.3 |
| santa_2026 | GPT 6.3 Astra | +32.6 | +9.1 to +53.7 |
| santa_2026 | Gemini Neon | -32.6 | -53.7 to -9.1 |
| santa_2026 | Hybrid-CrossPollinated | +201.4 | +179.5 to +223.7 |
| vqcc_invsqrt | Baseline-Ref | -441.3 | -1029.7 to -322.3 |
| vqcc_invsqrt | Claude Opus 5.6 | -119.2 | -260.4 to +55.5 |
| vqcc_invsqrt | GPT 6.3 Astra | +119.2 | -55.5 to +260.4 |

## Hypervolume

Codecs: ratio above 1x times decode MB/s, against the published references that raced in the same session. Racing the others could only shrink the gain, so the last column grants them their direct-call speeds. It is unknown unless direct calls were the faster method for every reference timed both ways.

| Codec | Raced | Published | With it | Over those raced | 95% interval | Over all, at least |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AS64, silesia | 6 of 11 | 4,448 | 5,210 | +17.1% | +10% to +21% | **+12.8%** |
| AS64, holdout_sealed | 6 of 11 | 1,708 | 3,273 | +91.7% | +87% to +96% | **+27.1%** |
| AS64 and as64_turbo, silesia | 1 of 11 | 376 | 408 | +8.5% | +7% to +29% | **+0.0%** |
| AS64 and as64_turbo, holdout_sealed | 1 of 11 | 115 | 232 | +101.8% | +52% to +243% | **+0.0%** |
| zpk1_neon_turbo, silesia | 3 of 11 | 462 | 1,162 | +151.7% | +115% to +179% | **+0.0%** |
| zpk1_neon_turbo, holdout_sealed | 3 of 11 | 272 | 811 | +198.7% | +97% to +216% | **+0.0%** |

Scored against the direct-call timings the archive holds, every gain would read 0. The two timing methods do not mix.

Arenas, by latest generation:

| Sub-benchmark | Generation | Before | Now | Gain |
| --- | --- | ---: | ---: | ---: |
| vqcc_invsqrt, n_p=10 | 1 | 734,663 | 970,976 | **+32.2%** |
| vqcc_invsqrt, n_p=12 | 1 | 516,832 | 918,585 | **+77.7%** |
| vqcc_invsqrt, n_p=16 | 1 | 13,844,452 | 14,844,792 | **+7.2%** |

## What to do next

*Measured* gains already exist and only need copying. *Projected* ones carry over a ratio from another sub-benchmark. *Open* ones are room nobody has shown can be reached.

| # | Arena | Do this | Why | Gain | Basis |
| ---: | --- | --- | --- | ---: | --- |
| 1 | codec_avx512 | Record the referee timings of AS64, together with the timing protocol. | The gain is 17.1% on silesia and 91.7% on holdout_sealed over the 6 of 11 references timed in the same session, and at least 12.8% on silesia and 27.1% on holdout_sealed over all of them. The archive has no speed for AS64, and next to the direct-call timings there the gain would seem to be zero. | +12.8% hypervolume | measured |
| 2 | santa_2026 | Restart island_neon from santa_hybrid_astra_neon_lns_fused. | It beats santa_neon_beam_algebraic_dag on 127 of 200 instances and never loses: total_ops 14,872 to 13,577. | -8.7% total_ops | measured |
| 3 | santa_2026 | Restart island_astra from santa_hybrid_astra_neon_lns_fused. | It beats santa_astra_multi_target_lns on 81 of 200 instances and never loses: total_ops 13,906 to 13,577. | -2.4% total_ops | measured |
| 4 | codec_avx512 | Keep one MAP-Elites grid per sub-benchmark. | 2 of 7 Pareto-optimal candidates lost their cell to a different sub-benchmark, so they can never migrate. misa77_L13_holdout_sealed (corpus=holdout_sealed) lost to misa77_L11_silesia. |  | measured |
| 5 | vqcc_invsqrt | Keep one MAP-Elites grid per sub-benchmark. | 3 of 7 Pareto-optimal candidates lost their cell to a different sub-benchmark, so they can never migrate. invsqrt_np16 (n_p=16) lost to invsqrt_np12. |  | measured |
| 6 | santa_2026 | Spend the next search on sequence instances and skip powers. | santa_hybrid_astra_neon_lns_fused beat both parents on 19 of 34 sequence instances, worth 35 of the 78 it gained beyond copying them. On powers it never did. |  | measured |
| 7 | vqcc_invsqrt | Build invsqrt_feedback_np10's recipe for n_p=4. | On n_p=10 it improved C_fusion 3.24x over opt_piecewise_linear_clz_np10, whose recipe is the best tried on n_p=4. | +109.9% hypervolume | projected |
| 8 | vqcc_invsqrt | Build invsqrt_feedback_np10's recipe for n_p=6. | On n_p=10 it improved C_fusion 3.24x over opt_piecewise_linear_clz_np10, whose recipe is the best tried on n_p=6. | +100.7% hypervolume | projected |
| 9 | vqcc_invsqrt | Build invsqrt_feedback_np10's recipe for n_p=12. | On n_p=10 it improved C_fusion 1.07x over invsqrt_np10, whose recipe is the best tried on n_p=12. | +2.4% hypervolume | projected |
| 10 | vqcc_invsqrt | Build invsqrt_feedback_np10's recipe for n_p=16. | On n_p=10 it improved C_fusion 1.07x over invsqrt_np10, whose recipe is the best tried on n_p=16. | +0.7% hypervolume | projected |
| 11 | codec_avx512 | On corpus=holdout_sealed, aim between misa77_L3 and misa77_L6: Compression Ratio 1.97, Decode Speed (MB/s) 4,149. | This is the widest gap on the frontier. Filling all of it is worth 1,190. | +3.9% hypervolume | open |
| 12 | codec_avx512 | On corpus=silesia, aim between misa77_L3 and misa77_L6: Compression Ratio 2.72, Decode Speed (MB/s) 4,176. | This is the widest gap on the frontier. Filling all of it is worth 1,609. | +3.7% hypervolume | open |
| 13 | codec_avx512 | Race every codec in one session with all the references, at least 3 rounds. | AS64 has 1 timed run per level and never raced misa77-11, misa77-13, zstd-11, zstd-19 and zstd-3. AS64 and as64_turbo have 1 timed run per level and raced only misa77-1. zpk1_neon_turbo has 1 timed run per level and raced only misa77-11, misa77-6 and zstd-3. No reference was timed beside neonz5_neon. ZPK1_lean4_verified has no timing at all. |  | open |
| 14 | santa_2026 | Give island_opus a solver here and add it to the cross. | santa_neon_beam_algebraic_dag is 6.9% worse overall than santa_astra_multi_target_lns, yet taking the better of the two per instance still improved the total by 1.8%. |  | open |
| 15 | autocorrelation_ineq | Seed it with one verified candidate per island. | The arena is empty. Baseline autoconvolution_bound is 1.505, best known is 1.5028. |  | open |
| 16 | symplectic_integrator | Seed it with one verified candidate per island. | The arena is empty. Baseline energy_drift_per_eval is 1e-06, best known is 1e-09. |  | open |

## Stalled islands

- **island_astra** in santa_2026: nothing new since generation 0, 1.03x behind where another island leads.
- **island_neon** in santa_2026: nothing new since generation 0, 1.09x behind where another island leads.
- **island_opus** in vqcc_invsqrt: nothing new since generation 0, 2.81x behind where another island leads. It is the only island on n_p=4 and n_p=6.

## Limits

- All evidence on crossing comes from one candidate, santa_hybrid_astra_neon_lns_fused in santa_2026. It matches or beats its better parent on every instance, so some uplift was certain. Only the size is informative.
- The gain of neonz5_neon is unknown, because no reference codec was timed in the same session.
- as64_turbo raced only 1 of the 11 published references. Over all of them the gain may be zero.
- zpk1_neon_turbo raced only 3 of the 11 published references. Over all of them the gain may be zero.
- Decode intervals for AS64, as64_turbo and zpk1_neon_turbo rest on one timed run per level. They cover noise inside that run, not drift between runs.
- One binary ran up to 32.5x faster in one timing session than in another, so codec gains are only computed inside one session.
- codec_avx512 (4) and vqcc_invsqrt (4) have very few independent units, so their Elo intervals are rough.
- codec_avx512 matches compare golden_ratio, golden_vector_breadth, proven_theorem_coverage and zero_sorry_roundtrip, not measured performance. Its Elo says nothing about speed.
- santa_2026 has no Pareto frontier: 1 numeric objective, not 2.

1,000 bootstrap resamples, seed 20261225. Regenerate with `python run_meta_audit.py`.
