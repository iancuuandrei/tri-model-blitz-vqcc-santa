<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo #130 · Followers first, leaders last

**No qualifying table.** The reverse pair schedule retained four followers below 21 mHa on 15/95/29 and three on 24/63/24. Every forward chain crossed 21 mHa at B1. None reached seven followers at 17.5 mHa. Both additional complete controls failed raw chemistry. The supplied #129 benchmark of 259,195,847.33 remains unbeaten. No best.zip was created.

**CERTIFIED** · None in this run. **VERIFIED** · Raw vector and angle evaluations, frozen constraints and native loader recovery. **PROJECTED** · Arithmetic on chemistry-rejected tables only.

## VERIFIED · e₂ by follower count, mHa

| Run | R/B/C | Order | Rank / ANF | k0 | k1 | k2 | k3 | k4 | k5 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| C1 | 24/63/24 | low first | r16 L12 | 18.2407 | 36.1307 | — | — | — | — |
| C2 | 24/63/24 | low first | r16 L10 | 18.2407 | 38.4208 | — | — | — | — |
| C3 | 24/63/24 | low first | r12 L12 | 18.2407 | 41.8986 | — | — | — | — |
| C4 | 15/95/29 | low first | r16 L12 | 17.3569 | 27.2225 | — | — | — | — |
| C5a | 15/95/29 | pairs | r16 L12 | 12.4758 | 13.0968 | 14.0625 | 16.3049 | 17.6036 | 26.0520 |
| C5b | 15/95/29 | pairs | r12 L12 | 12.4758 | 13.2042 | 14.2420 | 17.0919 | 18.7933 | 28.1701 |
| C6a | 24/63/24 | pairs | r16 L12 | 13.2852 | 14.5032 | 15.5738 | 19.0050 | 22.9346 | — |
| C6b | 24/63/24 | pairs | r16 L10 | 13.2852 | 14.6668 | 16.2564 | 19.9734 | 24.5617 | — |
| N1 | 24/63/24 | natural | r16 L12 | 19.9603 | 35.0315 | — | — | — | — |
| N4 | 15/95/29 | natural | r16 L12 | 18.4361 | 31.2169 | — | — | — | — |

Forward k0 fixes B0. Pair k0 is fully continuous. Each subsequent pair fixes (13,14), (11,12), (9,10), (7,8), then (5,6). Each row ends at its first e₂ > 21. [Interactive pair curves](curves.html). Dashes and all later k through 13 are unmeasured. Partial e₁ is reported independently in [raw receipts](receipts/raw_waves.json). It already exceeds 20 at C5a and C5b k3.

The tree decoder requires parent-before-child order. Among legal splits we minimized the sum of square roots of the Schur stiffness. Against the same-budget natural-order controls N1/N4, this lowered the B0 error by 1.720 and 1.079 mHa respectively. At B1 the changes were +1.099 and −3.994 mHa. This deterministic comparison does not establish a general ordering advantage.

Each main follower used 32 full-table StageLM steps with 128 PCG iterations, 228 signed L-BFGS iterations and six conditional Cholesky-whitened PSD sweeps. The 7-bit prefix or suffix was immutable across waves, including the 76 one-body addresses. The GPU trellis optimized bank syndromes for three sampled bases at r16 and two at r12. It selected the lowest feasible price after top-48 quartet completion and, for L10, even-parity repair. The basis search is heuristic. Pair projection prices both words jointly. Endgame controls use the original angles, including representatives outside the canonical interval, and clip to the grid when locking. Their errors depend on that choice.

The largest numerical replay discrepancy over the 42 main and control checkpoints was 1.6e-13 mHa. The [data](results.json) include pre-relaxation errors, λ, free-angle counts, exact mixed ranks, mask checks and stage digests. The pre-relaxation residual uses the tilted target. The table uses the physical residual after the gap correction.

### VERIFIED · Changing the angle representation

Some continuous angles moved outside the signed six-bit interval used by the seven-bit loader. R5a and R5b start at the identical first pair and re-express the remaining prefix in that interval before subsequent projections. The change preserves the current row projectors up to floating-point precision. [Separate raw receipts](receipts/raw_rephase.json) cover these trials.

- R5a · k0–5 · 12.4758, 13.0968, 13.9958, 16.0725, 17.3303, 25.2025 mHa
- R5b · k0–5 · 12.4758, 13.2042, 14.2793, 16.9388, 18.3796, 27.2775 mHa

R5a k4 gave e₂ = 17.330 mHa with e₁ = 32.915 mHa. At k5 both changes of representation still exceeded the stopping limit. The largest observed sign-aligned coordinate change before projection was below 6 × 10⁻¹⁶.

## VERIFIED · Additional seven-bit controls

The deepest checkpoint under 17.5 mHa in each original 15/95/29 pair run had three followers. The later R5a representation check reached four but still missed the seven-follower trigger. We completed both as diagnostics, freezing B9–B14 throughout 92 scheduled progressive SHL stages, masked LM, W refitting and #126 H₂_I manifold snapping. The remaining nine batches were progressively locked over a single shared schedule.

| Control | e₁ before → after, mHa | e₂, mHa | Gap, Ha | λ_eff | CCX/pass | PROJECTED score |
|---|---:|---:|---:|---:|---:|---:|
| [C5a_k3](exports/C5a_k3.npz) | 141.152807 → 140.825926 | 80.878714 | 3.9149120524 | 48.25888562 | 4,104 | 272,826,542.64 |
| [C5b_k3](exports/C5b_k3.npz) | 157.015126 → 156.969666 | 86.041965 | 3.9149120583 | 48.31017464 | 4,010 | 269,438,163.09 |

[Fresh FCIDUMP replay](receipts/raw_final.json) used unmodified dfthcsos math and verify.passes_accuracy. The two errors must each be ≤20 mHa and the gap ≥3.914912 Ha. The projected expression is λ_eff × 405 × (5751 + 2 × CCX). Neither row has a valid competition score. At the cheaper control’s λ, beating #129 requires ≤3,748 CCX/pass, a shortfall of 262. The strict limits for 244M, 230M, 215M and 200M are 3,359, 3,002, 2,618 and 2,235 CCX respectively.

### VERIFIED · Strict XOR loader costs in batch order

| Control | B0 | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 | B9 | B10 | B11 | B12 | B13 | B14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [C5a_k3](compiled/C5a_k3/audit.json) | 294 | 293 | 291 | 293 | 294 | 293 | 294 | 292 | 293 | 297 | 195 | 292 | 195 | 293 | 195 |
| [C5b_k3](compiled/C5b_k3/audit.json) | 292 | 294 | 292 | 293 | 295 | 297 | 295 | 293 | 295 | 294 | 160 | 294 | 160 | 296 | 160 |

For each loader we selected the cheapest verified candidate. The search compared #124 and #125 block-triangular shears on all transitions, adding #112, its sheared version and #121 on dense transitions. No claim of global optimality. Independent symbolic checks and unmodified Windows recovery covered 1,501 addresses × 64 shots in each direction per loader (four seeds × 16). Q ≤128. Zero word, phase, selection, scratch and Z_POW errors. Per family, 135 symbolic rejections and 15 additional simulator mutation rejections. [C5a faults](receipts/mutations_C5a_k3.json) · [C5b faults](receipts/mutations_C5b_k3.json). [compiled_best](compiled_best/README.md) contains the lower projected diagnostic.

## Provenance and limits

RTX 5050 Laptop · peak allocated 811.67 MiB · peak reserved 1170.00 MiB · maximum recorded working set 256,917,504 bytes. Allocator cap 2,200 MiB. Native Windows only. No uploads. [Commands and input paths](REPRODUCE.md) · [all SHA-256 digests](SHA256SUMS.txt).

[A100 driver](job_04_followers_first_a100.py) was smoke-tested on the RTX 5050, including both pair ranks and forward L10. No hosted A100 run. The local 24/63/22 smoke input is a truncation of #111 and the 26/63/20 input is from the #113 kit. Production runs should use the job_02 checkpoints.

| Input | SHA-256 |
|---|---|
| FCIDUMP | `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` |
| inputs\15_95_29.npz | `3601901cfad57e48bffe3df5a102eae04f234277ade972a4ff45d6883040b8d4` |
| inputs\push24_4.npz | `4eeafc998a5a856955a445736a7f0fbba8b9343f921ddce0e632636ee839343c` |
| inputs\tree15_0.tree.json | `3fe7dc9189dad45c134283f8694148ae61c2eabef0525fab96a0f6dfa07466b8` |
| inputs\tree24_0.tree.json | `0ea4a77db5a316da104754a8c639ace8cafc566e9ddf8c7b761dff6229993e81` |
| #106/M.npy | `2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e` |
| context.npz | `187b9b05959e58025ad0fe229fcb65898e440381f77fe4f4fa36ed9469054c30` |
| A100 | `3e1f5724efa9ff25708b0c145b6270a491571842c3383b85b909e71d99b53077` |
