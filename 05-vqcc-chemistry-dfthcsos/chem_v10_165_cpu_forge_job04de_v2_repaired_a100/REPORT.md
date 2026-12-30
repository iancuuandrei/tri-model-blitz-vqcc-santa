<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN 165 · job 04de v2

The one-file Colab queue artifact is `job_04de_v10_a100_gl13_k1024_k512_sub190m.py`. Its SHA-256 is `655406764fad5377313c7becbadea4146b522419278fde2829ad58e333f10d03`.

Only local CPU tests ran. No GPU execution, Drive connection, upload, trained A100 score or submission is claimed. Circuit results refer to synthetic car5 fixtures. The 190M target remains open.

## Deployment

The queue can invoke the script with its usual `--backup` argument. It defaults to three worker processes in a single wave and uses a separate output directory named `V10_job04de_v2_gl13_k1024_k512_sub190m` under the v9 runs and backup roots. The original queue script and earlier runs are intact. The standard Colab v9 environment must provide NumPy, SciPy, PyTorch on A100, the official dfthcsos package with its packaged FeMoCo data, M.npy and context.npz. No private Python or native helper needs to accompany the job. The production path accepts optional prior checkpoints and trees and has a spectral cold start. Windows smoke additionally reads the local #146 data and #160 fixtures.

| Task | A | Mask | CNOTs per side | H1 slots also used in H2 | H2 occurrences on H1 | Ordered pairs | Warm / pinned seconds | Stage 310 / 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K1024_13_127_32 | 1,727 | 1,856 | 3 | 0 | 0 | 170,876 | 2,400 / 300 | 12,798 / 71,100 |
| K1024_14_95_29 | 1,406 | 1,464 | 5 | 0 | 0 | 110,120 | 2,400 / 300 | 12,798 / 71,100 |
| K512_60_127_7 | 7,696 | GL13 | 27 | 76 | 1,064 | 224,910 | 300 / 2,100 | 5,886 / 32,700 |

All permutations were enumerated on all 2,048 or 8,192 addresses. Each H2 group has distinct slots. Among 1,024 possible high-bit masks per K1024 layout, 132 and 546 respectively passed the constraints. The search maximized the number of ordered pairs including diagonal entries, then minimized CNOT count and mask value. The measured coverage ratio is 1.552×. Counting unordered pairs including the diagonal gives 85,912 and 55,534. The 3.2× estimate does not hold under a shared counting convention.

For K512 each projection fiber has 16 addresses. Every pure H1 slot would require 15 unused addresses since H1 is injective. There are only 8,192 − 7,696 = 496 unused addresses, enough for at most 33 pure slots. This rules out the fully reserved GL13 quotient. Pinning takes place early on K512. K1024 retains the original longer warm-up so the one-body calculation sees the mature H2 approximation. Both K1024 layouts skip empty buckets during checkpoint merging, keep the strongest spectral frame in H2 during cold starts, and assert exact H2 row preservation during H1 replacement.

## Numerics and gate

- All three workers use beta 3e-7 during both continuous phases and lock. The 21.0 mHa gate uses only the post-pin FP64 audit and logs `e_c_pinned_mHa`. This is a scheduling threshold. The chemistry limit is still 20 mHa. A lambda near 47 is a goal and remains unmeasured on the new designs.
- Optimizer states, gradients and preconditioning stay FP32 with TF32 and autocast disabled. The line search forms the Gram residual from FP64-converted factors and the original FP64 target. Chemistry initialization, fixed-grid fitting and raw replay use double precision.
- W uses two damped block Cholesky inverses with ridges 0.002 on K and 0.00065 on G. The beta Hessian includes both signed rank-one terms and the smoothed diagonal. LM adds beta times B as a separate positive shift to bound the negative term, plus the usual strictly positive damping. Guide curvature is clipped at zero.
- Each freeze recomputes a local Schur diagonal by projecting every projector tangent off its group span with ridge 1e-5. Shared occurrences are summed. Cross-group normal couplings are omitted in this stiffness estimate. A direct projected-Jacobian check gave relative error 5.46e-6. The grid choice minimizes the physical gradient and quadratic change over floor and ceiling. The continuation guide is excluded from that choice.
- After 500 stages, a second pass ranks predicted local improvement and releases 15% of the originally free angles, keeping H1 pinned. It runs L-BFGS and LM and relocks in 32 batches in production, three in smoke. It retains the lower penalized endpoint. The 1,000-second lock allocation is a pacing target. Final polish, second pass and chemistry checks can overrun.
- The script inlines the portable chemistry and replay kernels. The additional decoupled-H1 diagnostic is excluded from the tied result.

## Official verification

Each new wrapper was emitted around the Apache #160 k10 inner loaders after stripping the old shear. The unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` replayed all 15 loaders and 75 words in both directions for eight seeds with eight shots per address each. All four runs had exact gathers, 128 ANGLES qubits, zero selection, word, phase and scratch errors, zero Z_POW and zero conditional CCZ. Both wrappers cost zero CCX. The job and verifier gathers also matched independently by SHA-256.

| Layout | Fixture | CCX/pass | SpinFreeData_V1 T_nl | Total Toffoli | Total Q | Projected score at 46.94 |
|---|---|---:|---:|---:|---:|---:|
| 13/127/32 | Dense | 3,486 | 6,517 | 13,489 | 405 | 256,435,332.3 |
| 13/127/32 | Followers | 2,806 | 6,517 | 12,129 | 405 | 230,580,780.3 |
| 14/95/29 | Dense | 3,486 | 5,554 | 12,526 | 405 | 238,128,028.2 |
| 14/95/29 | Followers | 2,806 | 5,554 | 11,166 | 405 | 212,273,476.2 |

The synthetic dense trajectory uses B0 plus 14 reversible B1 transitions. The follower fixture uses B0, four dense transitions and ten L12 m16 transitions. The repeated transitions intentionally test the full traversal and exact cost. A trained table may have different costs and may lack the follower structure. The job does not enforce follower structure. The assumed lambda follows #160 pricing. The official resource calculation shares scratch space across components. The 128 limit applies to ANGLES.

## Reproduction

Run in this directory under Windows Python 3.13 with the supplied local data.

```powershell
python -B -u search_masks.py
python -B -u verify_wrappers.py
python -B -u job_04de_v10_a100_gl13_k1024_k512_sub190m.py --smoke --cpu --backup "$PWD\tmp"
python -B -u integration_cpu.py
```

The integration test substitutes a local stub for subprocess launch. All three commands reached the same barrier with the supplied backup. An extra queue argument was accepted. Both K1024 projector merges and H1 replacements passed. The local mirror uses a temporary sibling and replace, publishes the summary last and ignores incomplete JSONL tails. Actual Drive filesystem behavior was not tested.

The clean-room sources are the original 04de script (SHA-256 `ec6ed7db2841fd4b2d17ae680d732bb89f3a1ac9964d2575fab5f1c9e2e11503`), Apache #146 chemistry, #160 inner loader fixtures and local Schur derivation, and #136 serializer and symbolic checks. See LICENSE and NOTICE. Only FeMoCo76o113e was used. FCIDUMP SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. The script checks the hashes of the packed matrix, context, shifts, parser, numerical checker and cost model.

## CPU results

The final smoke exited successfully and recorded the artifact digest. Earlier development runs caught an unrepresentative H1 sample and a replay variable name, both corrected before this rerun.

| CPU check | Result |
|---|---|
| PCG on the same reduced LM system | Diagonal 25 iterations, Kronecker 10. Relative residuals 8.68e-5 and 6.23e-5 at tolerance 1e-4 |
| L-BFGS first accepted iteration below 0.001 of starting gradient norm | Diagonal 14, Kronecker 1 |
| Minimum eigenvalues on active fixture | Preconditioner 1.43176, damped LM normal 1.23657e-8 |
| Relative finite-difference errors | Beta 5.28e-8, unclipped guide 3.44e-8 |
| Relative symmetry errors | Preconditioner 3.45e-8, regularizer 3.96e-8, LM 8.04e-7 |
| Relative free / pinned adjoint errors | 6.05e-8 / 9.84e-7 |
| K512 sampled lock | All 500 stages, 76 pinned rows bitwise preserved, 4,905 angles unlocked and relocked. Second pass accepted, objective 1.041e-9 to 1.096e-11 |
| Raw passing 11/127/37 control | H1 16.914995 mHa, H2 15.961994 mHa. Separate pin solver trial 11.153219 mHa |
| K1024 14/95/29 serialization probe | Raw H1 9,414.092390 mHa, H2 1,570.304139 mHa. Failed chemistry. Both reconstructed files and raw metrics identical, drift **0.0 mHa** |
| Local backup | All digests matched, summary matched and no syncing files remained |
| Windows limits | Hard working-set setting 185,000,000 bytes, readback 184,999,936. Maximum OS peak RSS 185,008,128 bytes, below 220,000,000. Kickmix peak 148,774,912 bytes |

The iteration comparison is a small correlated W-only test with identical starts and no angle updates. It measures iterations, not elapsed time. The lock probe uses a full 512-row angle dictionary and four sampled 12-row groups with two columns, on a zero target. The separate K1024 serialization probe reuses coefficients with a different address map and no training. The smoke and queue tests establish implementation behavior only. Neither implies convergence, a passing compressed table or an A100 throughput estimate.

All runs hid CUDA, blocked torch, cuda and cupy imports, and set OpenBLAS, MKL, OMP, NUMEXPR and BLIS thread counts to one. The OS reported a transient peak 8,192 bytes above the effective hard working-set setting. See `logs/peak.jsonl` for all process readings. Files in `tmp` and `queue_test` are local mirror fixtures only.

