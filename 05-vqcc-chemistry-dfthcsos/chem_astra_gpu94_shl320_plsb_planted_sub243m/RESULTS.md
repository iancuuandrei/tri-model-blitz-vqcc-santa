# V8-APEX on FeMoCo76o113e · Astra 94

**The new LSB training did not reach the 20 mHa limits.** The lowest-scoring passing export uses Astra 89 B's unchanged physical words with new leader schedules, fixed-word copy scaling and a joint weight and offset refit. Its projected score is **267,243,118.98**. This saves **234,703.76** against the previously certified reference. The 255M, 243M and 232M targets remain unmet.

## CERTIFIED

Astra 89 B previously passed three official runs covering 282,816 shots at 267,477,822.73 and 3,817 CCX per pass. The local historical summary and all reference inputs are pinned in [inputs94.json](inputs94.json). No new official runs, salts, binary submissions, cloud jobs or uploads were performed.

## VERIFIED

### Exported table

| Gate | Independent result | Required |
|---|---:|---:|
| One-body error | 19.989665265 mHa | ≤ 20 |
| Two-body error | 19.998997599 mHa | ≤ 20 |
| Effective λ | 46.921677667154 | ≤ 46.935 |
| Λ | 283.144913442440 | > 49 |
| Gap | 3.914903999997 Ha | > 3.914898, in domain |
| Loader width | 128 | ≤ 128 |
| Z_POW and residual HMR phase | 0 and 0 | both zero |

The two-body margin is **0.001002401 mHa**. The gap clears the requested floor by 0.000006000 Ha. Small numerical changes warrant a fresh replay. [best_submission.npz](best_submission.npz) is the numerical archive. [independent_best.json](independent_best.json) reparses the original FCIDUMP and fixed shifts in a separate CPU process. Its official dictionary matches the cache-based check exactly.

Archive SHA-256 `bce8eba3cc20c1f23a40c088a4738bb31cc4fb99514671795da87413d3d78216`  
Physical words SHA-256 `e2260c4e92c1f3a6a17d0c42bedb13d9bb57d9448caa393a86aaefabdcc82f99`

### Stage 1 · Synthetic loaders

The same cross-lane parity map is used at both endpoints. In the free case the syndrome of the XOR may vary by bank. In the planted case each endpoint has the identical high-only value. These tests cover every legal address, including 76 through 79 in the mixed bank and the last address 1,472.

| m | Mode | Low groups | High | Low | Mixed writes | CCX | Width | Directed | Rejections |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | Free | 5+5+5 | 80 | 11 | 137 | 228 | 128 | 2,946 | 6/6 |
| 20 | Planted | 5+5+5 | 70 | 11 | 137 | 218 | 120 | 2,946 | 6/6 |
| 18 | Free | 5+5+5 | 80 | 11 | 135 | 226 | 128 | 2,946 | 6/6 |
| 18 | Free | 8+7 | 84 | 11 | 123 | 218 | 128 | 2,946 | 6/6 |
| 18 | Planted | 5+5+5 | 68 | 11 | 135 | 214 | 118 | 2,946 | 6/6 |
| 18 | Planted | 8+7 | 68 | 11 | 123 | 202 | 120 | 2,946 | 6/6 |
| 16 | Free | 5+5+5 | 80 | 11 | 120 | 211 | 128 | 2,946 | 6/6 |
| 16 | Free | 8+7 | 84 | 11 | 109 | 204 | 128 | 2,946 | 6/6 |
| 16 | Planted | 5+5+5 | 66 | 11 | 120 | 197 | 116 | 2,946 | 6/6 |
| 16 | Planted | 8+7 | 66 | 11 | 109 | 186 | 118 | 2,946 | 6/6 |

The m = 20 compiler joins the two single writes. At m = 18 and 16 a five-column block has 90 or 80 columns, respectively. The ordinary 5+5+5 decomposition used 135 or 120 mixed writes. The 8+7 decomposition cut this to 123 or 109, with different live-register costs. The 202 and 186 CCX results require the latter decomposition in this experiment. [stage1.json](stage1.json) records all ten trials.

### Bank labels and involution

Write the low-three-bit check as H. Its rows have no support on bits 3 through 5. Stacking a shared H with itself has rank r. At each node a fixed syndrome leaves 15 − r free low bits and 15 free higher payload bits. A planted loader exposes Hx as controls, writes only in the kernel of H, and reverses the exposing CNOTs. Both directions see the same Hx = Hy = s(h). The free-offset version cannot use those extra controls in general.

Each bank has 2^r candidate labels before rank requirements, or 1,024, 4,096 and 16,384. A full-rank 93 × r label table admits the product of (2^93 − 2^i) for i = 0 through r − 1. Requiring independence from the 13 public and sign columns on the first 92 banks gives 2^r times the product of (2^92 − 2^(13+i)). This count precedes any quadratic-span condition. Bank 92 contributes the leading 2^r factor.

For the cold continuous chart the exact separable quadratic search enumerated every low-three-bit tuple in each five-word cell, with carry-aware rerounding of its higher bits. For each bank it summed the minimum conditional cost over the participating cells. Both 12- and 14-follower objectives had a unique minimizer in every bank at all three ranks. No bank label stayed arbitrary at the minimum. The minimizing columns had ranks 10, 12 and 14, combined ranks 23, 25 and 27 on the complete banks, and quadratic rank 93 in all six cases. This establishes optimality for that fixed diagonal surrogate. The GPU optimizer independently selected feasible labels as locks accumulated. The labels were not forced to equal the surrogate optima.

[bank_optima.json](bank_optima.json) contains the actual 93-entry tables. [bank_proofs.json](bank_proofs.json) verifies the resulting controls on full synthetic transitions. Every such proof passed with six rejected mutations.

### Stage 2 · Full SHL320

The isolated CPU checks measured the cold gap-corrected state at 12.522059 mHa and the refined prelock state at 12.515156 mHa in two-body error. The numerical source is Astra 83's hash-checked D/probe/refined state, descended from its 62,000-step cold fit. No previously quantized grid initializes the new arms.

Each completed trajectory includes 320 stiffness waves, all 104,775 two-body angle locks and 37,720 accepted solver steps including any shared prefix. A shared prefix is reused only when every earlier nearest lock was unforced and the complete frozen set admits a joint solution under the new checks. Each bank maintains an affine binary system. Free offsets add one direction per syndrome component and transition in that bank. Planted runs tie the endpoint syndromes directly. Every physical table includes the 76 one-body rows. The one-body solve conditions on the four two-body rows in bank 4. No bank patch is needed.

The refined tree passes the formal sign test on only one adjacent pair before reordering. The source fitted follower constraints after its unconstrained grid. Here commuting edges were ordered by curvature, continuous angles were transformed into the physical M16 convention, and each new lock had to preserve feasibility. R denotes a run that also changes the sign representation when an entire bank can be transformed consistently and penalizes angles outside the selected interval. C denotes a local five-word lookahead. The B2_14, M1_14 and A2R_14 trajectories use a full-turn periodic distance to the allowed interval and recenter free angles at each wave. These changes preserve the definition of the checks.

All values below are from CPU-only calls to the unmodified evaluator. Initial means the first full numerical table including its one-body grid and gap correction. Final includes discrete single and paired edits and a coupled weight and offset refit. All errors are in mHa.

| Run | Checks | Followers | Shared waves | Initial e1 | Initial e2 | Final e1 | Final e2 | Final λeff | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1_12 | free r=10 | 12 | 0 | 111.9275 | 61.8684 | 46.1959 | 58.0193 | 47.070084 | no |
| A2_12 | planted r=10 | 12 | 0 | 143.2365 | 68.5345 | 51.8678 | 64.3182 | 47.155737 | no |
| A1R_12 | free r=10 | 12 | 240 | 172.9411 | 26.8104 | 40.5912 | 34.0137 | 46.993642 | no |
| B1_12 | free r=12 | 12 | 240 | 231.9385 | 31.8712 | 51.5625 | 43.0940 | 47.123558 | no |
| B1_14 | free r=12 | 14 | 160 | 388.1045 | 41.7519 | 68.5620 | 60.9309 | 47.523226 | no |
| A2R_12 | planted r=10 | 12 | 80 | 314.2021 | 30.2049 | 50.6155 | 46.9276 | 47.274940 | no |
| B2_12 | planted r=12 | 12 | 80 | 527.4822 | 41.4577 | 66.9487 | 63.7023 | 47.557471 | no |
| B2_14 | planted r=12 | 14 | 0 | 754.6947 | 87.3877 | 116.3716 | 108.2162 | 48.290195 | no |
| M1_14 | free r=10/12/14 | 14 | 80 | 372.2251 | 38.8383 | 68.9045 | 58.3534 | 47.482397 | no |
| A1C_10 | free r=10 | 10 | 240 | 87.6618 | 24.3774 | 32.1666 | 26.3083 | 46.933529 | no |
| A2R_14 | planted r=10 | 14 | 0 | 627.2661 | 53.8531 | 81.0230 | 78.8690 | 47.905986 | no |

The mixed free chain used 3,292 CCX versus 3,341 for uniform free m = 18. The mixed table lowered initial e2 by 2.9135 mHa and final e2 by 2.5775 mHa. Final e1 increased by 0.3425 mHa. Both tables failed. Their seed and number of waves matched. Their feasible shared prefixes differed.

An earlier B2_14 trajectory was stopped after its free-angle representation diverged. The [last CPU diagnostic](diagnostics/B2_14_unwrapped/diagnostic.json) at wave 240 measured 848.7917 mHa. One interval penalty treated equivalent full rotations differently. The replacement run began from cold and used circular distance. The partial pilot is excluded from the completed ladder and archived under diagnostics. Its sampled peak was 880 MiB.

The matched A1 replay shared 240 waves. At that checkpoint e2 was 18.7214 mHa. Reframing and the boundary penalty together changed final pre-offset e2 from 61.7859 to 26.7724 mHa. On the improved trajectory e2 rose from 19.6882 at wave 280 to 22.6926 at 300. The initial reframing was exact on all 89 banks touched by the two-body rows. The experiment does not isolate the two changes from each other.

Ranking the new tables by the larger of the two errors puts A1C_10 first, with 32.1666 and 26.3083 mHa. The best complete Arm B table had e2 of 31.8712 mHa. Arm B stayed above 20.3 mHa, so the uniform m = 16 GPU branch was skipped. The separate mixed-width test assigned m = 20 to B1–4, 18 to B5–8 and 16 to B9–14, with nested checks. Its chemistry also failed. The 12-follower free A1 run missed the 19.8 mHa escalation gate, so its 14-follower variant was skipped. The planted A2 arm was tested at both depths.

A separate diagnostic kept the angles fixed and performed 20 rank-constrained weight sweeps without the normalization penalty. The best two-body error across eight grids was 24.18256 mHa, on the initial ten-follower words. That table failed the other gates as well. These finite searches do not establish infeasibility. One-body recovery often increased e2 and normalization while reducing e1. [RESULTS.json](RESULTS.json) records optimizer stop reasons, including line-search failures and iteration limits. [trials.csv](trials.csv) preserves both table stages and all fixed-word trials. [waves.csv](waves.csv) records the CPU vector diagnostics before offset correction. Each native run contains a controls file checking every locked transition at both stages, and at least one actual gate trace per width.

### Complete chain replays

| Table | CCX/pass | Maximum width | Directed checks | Rejections | Chemistry |
|---|---:|---:|---:|---:|---|
| [A1R_12](runs/A1R_12/proof/proof.json) | 3,565 | 128 | 44,190 | 90/90 | failed |
| [B1_14](runs/B1_14/proof/proof.json) | 3,341 | 128 | 44,190 | 90/90 | failed |
| [B2_12](runs/B2_12/proof/proof.json) | 3,252 | 128 | 44,190 | 90/90 | failed |
| [B2_14](runs/B2_14/proof/proof.json) | 3,061 | 128 | 44,190 | 90/90 | failed |
| [M1_14](runs/M1_14/proof/proof.json) | 3,292 | 128 | 44,190 | 90/90 | failed |
| [A1C_10](runs/A1C_10/proof/proof.json) | 3,653 | 128 | 44,190 | 90/90 | failed |
| [A2R_14](runs/A2R_14/proof/proof.json) | 3,299 | 128 | 44,190 | 90/90 | failed |
| [Export](proof_best.json) | 3,812 | 128 | 44,190 | 90/90 | passed |

### A smaller first loader on fully planted chains

When all fourteen transitions share the invariant, B0 itself satisfies H B0 = s(h). Subtracting the pure-high and pure-low axes annihilates this syndrome. The remaining mixed output rank is at most 30 − r. B0 starts with zero words, so it cannot use the five gauges or r syndrome columns as invariant inputs. The dedicated emitter starts with only the constant and seven high-address bits, then supplies the five post-conjugation sign bits as additional high-only outputs. No payload bit is assumed to be a clean ancilla. The generic B0 search on the low-rank table was stopped and replaced with this construction.

On the measured 14-follower planted m = 18 words the first loader cost 233 CCX. Its whole pass cost 3,061. The m = 20 planted pass cost 3,299, including 247 for B0. Both physical tables failed chemistry.

The [synthetic B0 tests](zero_synthetic.json) measured 247, 233 and 219 CCX for m = 20, 18 and 16. The [complete synthetic m = 16 chain](synthetic/complete16/proof.json) uses the curvature-optimal rank-14 labels, one 219-CCX B0 and fourteen 186-CCX followers. It passed 44,190 directed checks and rejected 90 mutations at 2,823 CCX. There are no molecular weights or chemistry results for this synthetic fixture.

### Stage 3 · Passing export

The export retains Astra 89 B's eight m = 22 followers. In the new 3+8 schedules B3, B6 and B9 each use 271 CCX, down from 272. The delayed quadratic anchor search reduced B0 from 284 to 282 CCX. The remaining zero-loader trials and selected options are in the control directory. The selected costs from B0 through B14 are 282, 271, 271, 271, 238, 238, 271, 238, 238, 271, 238, 238, 271, 238, 238.

The proof reopens compressed JSON operations, reconstructs the physical endpoints from the final archive, and runs two packed simulators. Both directions are checked on all 1,473 reachable addresses. A separate coefficient is tracked for every HMR outcome. The export has 1,964 HMR events, zero residual phase, clean scratch, unchanged selection and no rotations. Each loader rejected output, address, workspace and phase faults, a removed CCX and a removed CZ. The proof covers the specified reachable boundaries. It does not assert arbitrary dirty inputs.

B14 has mixed output rank 22 and low-address rank 15. The fixed words cannot use the tested m = 16, L = 12 or L16 ≤ 8 replacements. No speculative B14 discount was taken.

Pure copy scaling takes each amplitude to its positive square-root scale and compensates its offset. The fixed-word continuation then optimizes the weights and offsets jointly. It leaves all angle bits unchanged and enforces the target gap by an analytic rescaling. Effective λ fell from 46.9295152762 to 46.9216776672, a drop of 0.0078376090. This is smaller than the proposed 0.01 to 0.07 range. The selected candidate is control/extended/t1.npz. Its full loader proof is independent of the weight optimization.

### Resource evidence

The 11 completed native GPU jobs ran serially. Sampled device peak was 880 MiB. Peak Torch reservation was 764 MiB. The highest recorded host working sets were 1040.0 MiB for training and 1018.4 MiB for CPU readback. Device usage returned to 0 MiB. See [gpu_jobs.csv](gpu_jobs.csv) and [gpu_final.csv](gpu_final.csv).

## PROJECTED

The official preparation model returns 405 qubits and 6,439 non-loader Toffolis. The projected walk uses 6,439 + 2 × 3,812 = 14,063 Toffolis. Multiplying by the verified effective λ and 405 gives **267,243,118.98**. This is a local model result with no new official shots. Failed chemistry tables have no eligible score.

For the synthetic 2,823-CCX chain, inserting a hypothetical effective λ of 46.935 gives 229,719,837.38. This is arithmetic only. Reaching it requires a molecular fit that passes every chemistry gate.

### Colab A100/H100 recipe

1. Start with one assigned GPU and the hash-checked reference data and refined checkpoint. Keep the CPU verifier in a separate process. Port the Windows working-set limiter and mutex to Linux and replace DLL loading with locally built shared libraries. Use the GPU's native NVRTC architecture.
2. First reproduce the A1 control using one CUDA stream, the FP64 anchors, TF32 disabled and the full 320-wave schedule. Compare all 80-wave checkpoints and the CPU receipts. Keep one CPU thread per math library.
3. Reuse an unforced prefix only after prefix94.py accepts every lock. Vary the cross-lane information set and lane ordering with the same step budget. Target the wave 280–320 interval and compare one-body offset recovery separately. Measure a single arm before raising any batch size.
4. Save the frozen mask, physical chart, tree and weights at each checkpoint. Recompute the gap, verify both sectors and repeat the raw-FCIDUMP and 15-loader checks on each promoted result. No cloud speedup or quality gain has been measured.

[Reproduction](REPRODUCE.md) · [Checksums](SHA256SUMS.txt) · [Discovery record](discovery.json)
