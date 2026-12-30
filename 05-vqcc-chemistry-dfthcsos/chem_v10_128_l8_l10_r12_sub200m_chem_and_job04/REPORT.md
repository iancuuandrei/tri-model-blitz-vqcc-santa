<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo Seat 128 · job_04 decision

**REVISE. No chemistry-qualified upgrade and no sub-200M recipe.** The closest discrete upgrade had e₁ = 73.804 and e₂ = 23.742 mHa. Its λ_eff was 48.08088. It missed both 20 mHa limits. Keep the existing #100 result. No new score was established.

**CERTIFIED** — None here. **VERIFIED** — CPU computations, raw-input equivalence and word constraints below. **PROJECTED** — Every cost transferred from #124 or #127. No GPU execution, WSL, remote storage or uploads.

## VERIFIED · 87 discrete attempts

| Input | Offset-only e₁ (mHa) | Unchanged e₂ | Best rebuilt e₂ | Preserved r16 L10 e₁ / e₂ |
|---|---:|---:|---:|---:|
| #100 | 19.961 → 19.715 | 19.997 | 76.148 | 97.790 / 26.175 |
| #106 | 19.879 → 19.397 | 19.256 | 93.777 | — |
| #111 | 19.903 → 19.360 | 19.953 | 84.777 | 91.219 / 25.720 |
| #111b | 19.886 → 19.053 | 19.671 | 72.748 | 73.804 / 23.742 |

#111 denotes F07_L12_dual7_close_0. #111b denotes F01_L12_bq1_2, the L12 row with greatest e₂ margin. The four offset controls retained the original angle words. 84 independent rebuilds used all seven profiles on B14, B12+B14 and B10+B12+B14. Low XOR bits are constant per bank, with minimum-cost bitplane parity by syndrome trellis and discrete nullspace coordinate polish. Four conditional Cholesky-whitened PSD sweeps followed. This sufficient rank constraint is restrictive. Replacing a learned subspace costs far more than retaining it.

Three extra L10 trials preserved the B14 mixed basis. Jointly priced B13/B14 words were polished along ANF nullspace generators over all 65,536 codewords per coordinate with seven PSD sweeps. Earlier ranks can change. In particular a B13 edit affects the preceding transition. The final snap uses the copied-offset Jacobian, matched eigenvectors and a Newton gap retraction. The main sweep rejected steps that could not reach 3.914912 Ha. The extra #111 runs and smooth curves allowed feasible off-target gaps. None of these edits to o can change e₂.

## VERIFIED · simultaneous compression

Each number is e₂ in mHa. Columns 1–14 use the indicated number of transitions. Each transition and its predecessor are on-grid. Other angles remain continuous until the companion seven-bit check. At 14 all columns are discrete. The last column shows full rounding at one transition.

| Shape and profile | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | Grid at 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15/95/29 r12 L12 | 119.1 | 145.4 | 218.3 | 283.9 | 315.0 | 393.7 | 478.7 | 1183.8 | 258.3 |
| 15/95/29 r16 L10 | 64.3 | 113.3 | 169.0 | 201.8 | 246.1 | 346.5 | 376.6 | 779.0 | 253.4 |
| 15/95/29 r20 L8 | 77.5 | 94.4 | 184.5 | 209.3 | 290.2 | 326.2 | 385.7 | 756.4 | 256.0 |
| 15/95/29 r16 L8 | 78.8 | 122.9 | 222.9 | 264.4 | 335.5 | 346.5 | 449.6 | 918.5 | 257.3 |
| 15/95/29 r14 L8 | 89.7 | 133.9 | 252.9 | 290.3 | 307.2 | 450.6 | 465.2 | 1114.9 | 260.5 |
| 15/95/29 r12 L8 | 130.8 | 182.2 | 260.2 | 312.4 | 354.4 | 499.2 | 538.1 | 1298.0 | 276.9 |
| 24/63/24 r12 L12 | 127.7 | 196.4 | 255.6 | 328.8 | 377.0 | 470.1 | 614.2 | 1506.3 | 309.0 |
| 24/63/24 r16 L10 | 104.9 | 150.6 | 216.6 | 311.0 | 334.1 | 362.1 | 431.7 | 1036.1 | 300.3 |
| 24/63/24 r20 L8 | 82.5 | 143.7 | 215.1 | 254.4 | 314.6 | 454.0 | 637.3 | 977.9 | 295.9 |
| 24/63/24 r16 L8 | 131.9 | 190.9 | 252.4 | 309.4 | 376.4 | 512.7 | 560.6 | 1230.6 | 312.2 |
| 24/63/24 r14 L8 | 157.2 | 209.7 | 293.5 | 361.1 | 425.0 | 543.9 | 618.0 | 1396.9 | 321.3 |
| 24/63/24 r12 L8 | 158.1 | 233.9 | 303.1 | 415.0 | 468.2 | 564.8 | 714.5 | 1638.2 | 324.1 |

Initial e₂ was 12.475785 for #105 and 13.285176 for #111 push24_4. Both used the #106 margin tree, signed zero-carrier chart and fixed shifts. Each profile orders all 14 transitions by exact single-transition e₂ at fixed W, including its rounded predecessor. Each k starts afresh. The smooth fit uses digit interpolation with cubic smoothstep and multilinear XOR parity. Two penalty levels with three L-BFGS iterations each precede exact GF(2) locking. Two PSD sweeps, up to three Schur-scaled L-BFGS steps on free angles and three further PSD sweeps precede offset fitting. Costs are local measurements. They do not bound retraining or other charts. Full rounding is a short cold-start test with no long progressive lock.

[results.json](results.json) contains e₁, e₂, λ_eff, gap, all rankings, each discrete companion and 112 hard-projection controls including r12 L10. [curves.html](curves.html) shows the comparison.

## PROJECTED · strict J=5 price screen

One leader and 14 followers, using the indicated control λ_eff. The CCX limit is the largest integer per pass strictly below 200M. The measured e₂ belongs to the compressed fit. No projected score uses failed chemistry as a valid submission.

| Shape | Control λ_eff | Limit | Profile | Assumed CCX | Projection | Actual e₂ (mHa) |
|---|---:|---:|---|---:|---:|---:|
| 15/95/29 | 46.9698 | 2381 | r14 L8 | 2330 | 198.046M | 1114.92 |
| 24/63/24 | 46.9753 | 2727 | r12 L12 | 2683 | 198.373M | 1506.29 |
| 24/63/22 | 46.9551 | 2838 | r16 L10 | 2809 | 198.928M | 1121.45 |
| 26/63/20 | 47.2700 | 2819 | r16 L8 | 2709 | 195.912M | 1297.14 |

The #124 examples price strict dense leaders at 328, 359 and 399 for A = 1501, 1588 and 1714. A particular delta can cost more or less. The 24/63/24 row here uses 359 + 14 × 166 = 2683. The actual #124 synthetic family used 2684. Three 320 leaders have no demonstrated transfer to these tables. At 359 per leader, three leaders plus twelve r16 L8 cost 2949, exceeding the 24/63/22 ceiling of 2838. The 26/63/20 result uses #113's local 18.421 mHa start. No live Colab result was available.

## VERIFIED · nested support

| Peripheral orbitals | Best rectangular tails at 120 / 144 / 168 | Symmetry + core bound at 120 / 144 | Fitted e₂ at 5 / 6 groups |
|---:|---:|---:|---:|
| 15 | 14.067 / 10.029 / 7.216 | 18.553 / 13.138 | 1191.057 / 329.192 |
| 20 | 21.440 / 15.271 / 10.892 | 27.577 / 19.826 | 1203.576 / 385.011 |
| 25 | 31.171 / 20.720 / 14.820 | 38.249 / 26.287 | — |

The three greedy chains start at the least off-diagonal mass, orbital 0. Every addition scores every remaining orbital by eigendecomposition of the row Gram matrix. All subsets attaining the column minima came from the rank-120 chain. These are greedy minima across the three chains, without a global optimality claim. The 15-orbital set is 0–9, 16–19 and 74. The 20-orbital set adds 10, 11, 13, 15 and 20. The 25-orbital set adds 21, 22, 24, 31 and 32. The original sorting reproduced 19.731 / 13.530 at 15 orbitals.

Write A for the non-core principal block, B for the cross block and C for core pairs. Only g full groups contribute to the non-core rows, giving rank ≤ 24g. The cross-block error appears twice, so use the squared singular tail of [A, √2 B] plus the disjoint squared PSD rank-576 tail of C. For skew Z, replacing A by A+Z and subtracting ‖Z‖² before taking the square root gives another valid bound because the fitted principal block is symmetric. A 22-step dual search raises the best 15-orbital six-group floor to **13.657 mHa**. A sub-14 solution there remains open. The other three tested cases already exceed 14 by the simpler bound.

The support fits ranked full groups by non-core contribution, zeroed and normalized the other groups, then ran three rounds of six PSD sweeps and up to six continuous L-BFGS updates, with ten final PSD sweeps. The maximal forbidden amplitude was below 1e-14. This is a relaxation of the sparse circuit. Orbital 0 lies in the periphery, requiring a fixed initial rotation in this chart. The 76 one-body addresses also matter. With those active, 315 becomes 391 and 378 becomes 454. Only 391 fits the cited 397-row tier. The preceding XOR batch must also have compatible support.

## job_04

- **KILL L8** for direct conversion. **REVISE L10** around the existing mixed basis. **KILL r12** for this bank-constant construction. **REVISE nested periphery** only for the 15/6 case, with explicit one-body and predecessor support.
- **GO only for a one-transition diagnostic** after an independently passing 24/63/22 lock. Avoid displacing current Colab locking. Target B11 r16 L10 first using the 24/63/24 sensitivity order as a proxy. Stop above 20 mHa e₂, and require e₁ ≤ 20, a valid gap and λ_eff < 47 before expanding. There is no evidence for a full cascade today.

Inside the #113 kit, after copying [follow_sub200m_gpu.py](follow_sub200m_gpu.py), the bounded diagnostic is

```sh
python follow_sub200m_gpu.py RUN_FOLDER --out job_04_probe --order 11 --rank 16 --level 10 --cascade 1 --stop-e2 20
```

The runner accepts candidate.npz or fine4 state.npz with optional tree.npy validation. A partial state supplies a warm start and its old freeze mask is released. Use --profile with an ordered JSON mapping of batch to [rank,level] or [rank,[masks]], --cascade 4,6,8,10,12,14 for staged outputs, and optional --mirror for an already mounted destination. The runner checkpoints locally every 20 optimizer iterations, resumes at the last window, and uses the original evaluator after each stage. The mirror is disabled by default.

## Evidence boundary

The independent float32-rounded parse of 4,282,201 raw two-electron entries matched the packed target within 1.39e-17 Ha and the one-body base within 2.78e-17 Ha. The input gap constant matched exactly. Blockwise FP64 residuals avoid the 266,897,408-byte dense 76⁴ tensor. No upgraded table passed the preliminary gates, so there were zero new official dense replays, KMB builds or Kickmix runs. The script's CUDA path and Colab replay remain untested. Word mutations tested here are algebraic checks only.

[test_follow_sub200m_cpu.py](test_follow_sub200m_cpu.py) passed independent GF(2) elimination, direct Möbius checks, short banks, heterogeneous ranks, checkpoint handling, local mirror and offset gradients. Maximum e₁ gradient difference was 5.76e-8. Real inputs also matched Google's vector decoder and rejected a deliberate word mutation. Highest measured worker peak was 195,940,352 bytes. CPU thread limits were one per library, CUDA visibility empty and M read-only memory-mapped. See [NOTICE](NOTICE) and [results.json](results.json) for provenance and SHA-256 digests.
