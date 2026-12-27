# V5-APEX | compilation-aware transition projection

## Recommendation

Start the next experiment with the 29-check dual-layout table and its constraint file. Keep the 28-check table as the chemistry-margin control. On the measured B=63 shape even a perfect implementation of the tested M=8 paired-write strategy cannot reach 220M on either table. The next GPU experiment should be a bounded feasibility test. No evidence here supports launching a long run on the assumption that 220M will follow.

This is a fixed seven-bit chart. The target is the angle-word data along the forward and reverse walk. Each loader maps the previous word batch to the next and back on the same address. No reliance on a forward-only predictor is needed. The first predecessor is zero. Embed any trailing short batch in five zero-padded words.

## Which quantity to regularize

Write x_k(a) for the 30 active bits of five consecutive words. Use the signed representative q∈[−32,31], serialized as q mod 128. Bit 6 equals bit 5. Each angle is πq/64. A sign change on an internal tree edge must also propagate to its ancestors. The CPU implementation uses a reverse sign pass and checks projector equivalence. After the chart is fixed, preserve words on dead branches because they may carry a parity.

The transition is D_k=x_k ⊕ x_{k−1}. For the legal grid a=8h+l, define

    ΔD(h,l) = D(h,l) ⊕ D(h,0) ⊕ D(0,l) ⊕ D(0,0).

Here h ranges over 230 banks. Dropping h=0 and l=0 gives a 229×7×30 tensor. The high-mode rank is at most 210. Its output-mode rank is at most 30. A condition P_k D_k(a)=G_k(h)⊕L_k(l), with r independent rows in P_k, implies rank_out≤30−r and rank_high≤7(30−r). A trainable invariant can be any linear combination of output bits. Constraining individual LSBs is unnecessary. The parity condition does not make the rest of the table separable.

The affine variant fixes G⊕L to parities of address bits. Independent affine conditions reduce the global rank modulo affine functions as well. In the 29-check release, k=4,6,8,10,12,14 have 2,6,4,4,6,7 checks respectively. These pairs do not overlap. For each such k, matrix P_k acts on the current and previous five words with the same five-lane bit masks. The two ten-word supports in the reduced S2 experiment instead start at angles 5 and 15 and the latter has eight valid words.

Astra 71's M=10 address transformation is nonlinear on the tail. Of all eleven input bits, the space of linear combinations that are additive in both geometries has dimension five. Our basis has integer masks 1, 2, 4, 8 and 1360. To check the dimension, take the eleven truth columns, rearrange by the M=10 selector, mixed-difference each one and compute the rank of the resulting flattened functions. It is six. Each proposed basis vector maps to zero and the five columns are independent. See joint_geometry.py. An ordinary affine mask can lose its saving on M=10. All 29 chosen checks survive both layouts.

## Loss and derivatives

Use the host's isometric symmetric packing p_i=vech(u_i u_iᵀ), with sqrt(2) on off-diagonals. Stack Y_r=W_rᵀ P_r. Let R=YᵀY−M, F=||R||²_F/4. Keep V4's original target shift, weight penalty and final exact checks. M24 uses its own reduced physical M. With a_i=Σ_{(r,b)→i} W_{rb:}Y_r accumulated over all tied incidences,

    ∂F/∂p_i = a_i R
    ∂F/∂u_i = 2 unpack(a_i R) u_i
    h_ij = ||a_i||² × amplitude_ij².

Amplitude is the input parent amplitude before split j. The diagonal price h is a local approximation, including for correlated or nearly dead cells. It does not certify the physical loss.

For fixed book C, step s=π/64, and frozen diagonal h, use the squared-distance envelope

    Φ(θ,W) = F(θ,W) + V4 weight terms + ρ min_{z∈C} Σ h_ij (θ_ij−s z_ij)².

At a refresh, project z and then freeze it and h throughout the line search. The added loss is ρ Σ h (θ−s z)² and the angle gradient is 2ρ h (θ−s z) times the free-coordinate mask. The added weight gradient is zero during that solve. Recompute the price before the next projection. There is no straight-through gradient at a tie. Reset the host optimizer between refreshed targets. Do not combine this term with the previous periodic guide unless measuring a separate ablation.

For one protected block in one row, let r_j be the nearest signed integer to θ_j/s, and b_j(v) be the XOR syndrome of the low six bits of word v. Initialize dp[0]=0, all other states infinite. The exact conditional update for each lane is

    dp_next[t] = min_{v in allowed_j} dp[t XOR b_j(v)] + h_j (v−θ_j/s)².

Backtrack at the target syndrome. The CPU trellis uses the equivalent incremental price h(v−r)² + 2h(r−θ/s)(v−r). A physical gradient g/s can replace the linear term for a local OBQ proposal. The full projection enumerates all 64 signed words, coalescing labels. Complexity is O(rows × lanes × 64 × 2^r). The projection is exact for fixed labels and diagonal prices, not jointly optimal over row permutations, labels or chemistry. The large-grid screening step restricts jumps and applies a positive cost floor. The final gate always decodes the chosen words.

For learned separable labels, fix L and choose each G_h by summing the eight row price vectors indexed by t XOR L_l, then taking the minimum over t. Exchange G and L to update L. Fix L_0=0 by absorbing its common offset into G. With labels fixed, minimize the current price over a bijection of physical positions within each 63-row group, and independently within the 76 one-body positions. Permute W with the two-body rows. Never cross a group boundary. In the 24-orbital lab the tied block indices preserve the same residue mod 8, so a learned high label remains well-defined at all expanded occurrences. For the real grid the bank h=9 straddles the one-body boundary. Use all 1,840 labels together, then slice at 76.

## Focused continuation and host hook

The self-contained host extension in v5_guided.py imports NumPy and the local trellis library. It does not import the Windows CPU bootstrap or touch device settings. Build the library for the host OS using the provided C++17 source. Code below is for a future, authorized V4 training process. No GPU execution was performed here.

~~~python
from v5_guided import FixedBook, guided_class, relock
from quantize import Guided
from apex import gpu, splitmass
from relock import angular_costs

book = FixedBook(release_path)
Engine5 = guided_class(Guided, gpu)
eng = Engine5(raw, tie, book.tree, 24, native, log)
q2, W = relock(eng, book, angular_costs, splitmass, steps=80, probe=on_hard_probe)
~~~

The calling V4 environment must already have B=63, R=28, C=24, the private identity row layout, the usual raw dual and kernel setup, and the release in its original physical order. Keep the NPZ and its sibling .constraints.json together. The callback receives (wave, q2, W). Pass None to omit it. v5_guided.py uses stable tensor storage for graph replay and adds the penalty in both full() and fg(). The original periodic guide stays zero. The first solve requests the host gradient check. The CPU mock verifies the algebra, masks, support, and callback contract. Actual accelerator graph capture, runtime and convergence remain untested.

For a new chart, start from the canonical release. Never apply a legacy unconstrained lock mask to a frozen book without checking feasibility. In each wave obtain a feasible joint projection before committing any entries. Lock a subset from that single projection. Retaining those values guarantees at least one feasible completion. The adapter checks this on every call. It uses ρ=.18,.32,.6,1.05,1.8,3.2 and a sixfold proximal weight on the stiffest 28% at entry. The first two waves leave the chart free, followed by three 32% partial locks and a complete lock. Finish with a weights-only solve. These hardware scheduling choices are proposals. The CPU S2 trial uses the same ρ sequence with a bounded 2.5-step trust region, an exact hard incumbent, refreshed labels in the first three steps, cyclic PSD refits and 28 L-BFGS iterations per step. See focus24.py for the precise distinction.

The return value is two-body only. After relocking, recover offsets and one-body eigenvectors on the new Hamiltonian. For real CPU replay use refine.recover with the complete plans, then materialize with real.materialize and verify with lab.evaluate. For a fixed release use its original one-body rows and weights as the incumbent. On a new chart project all one-body words using the identical labels at addresses 0..75 and retain the gauge after that step. A generic bit-clearing or pair-polishing pass can destroy these equations. Reject any proposal failing the syndrome replay, the fixed shifts, decoded U agreement, the exact eigenvector assignment, either strict error bound, the gap or normalization cap. Preserve a passing incumbent separately from the training state.

## Reduced evidence and decision

The input SHA-256 values, raw traces, every numerical table and the matched ablations are recorded in m24/summary.json and m24/curve.csv. The S2 checkpoint is the Council SHL40 post-pair state with 120 unique rows, 240 expanded two-body addresses, 23 angles, 6 groups, 40 rays per group, and 15 copies. No fictitious one-body rows are appended. Recompute e₂ in two ways, directly from packed projectors and via the official reconstruct_x kernel. The baseline is 36.386337 mHa. This reduced tensor is not a physically passing submission. A B63-equivalent delta in millions is ΔCCX × 2 × 390 × 46.92998997874666 / 10⁶, only a unit conversion. No estimated M24 λ or extrapolation to 75 words enters it.

| Method at 16 checks | e₂ mHa | M8 ANF CCX | Δe₂ versus its own zero |
|---|---:|---:|---:|
| Separable post-projection | 37.759453 | 676 | +1.373116 |
| Separable and weights refit | 37.625038 | 676 | +1.238718 |
| Separable unrestricted continuation | 42.273346 | 675 | +0.795617 |
| Separable discrete relock | 36.868970 | 676 | +0.482653 |
| Separable focused continuation | 36.866269 | 676 | +0.479955 |
| Affine focused continuation | 37.481703 | 676 | +1.095390 |

At 16 checks the focused result differs from the discrete control by just 0.002701 mHa. At several lower levels the discrete control wins. This single fixture does not establish an advantage for gradient continuation. The clear measured gain comes from enforcing transition labels with a learned separable right side and reoptimizing the hard words. The unrestricted zero-check control itself regressed to 41.477729 mHa. The flat high-mode rank on the reduced fixture is expected because the 120 unique rows occupy just 15 distinct banks. Do not infer a 76-orbital high-rank reduction from those curves.

The next decision should use a matched hard incumbent and full-size compilation on the actual chosen selector. Increasing r only in global checks or reusing arbitrary masks can lower the rank headline while leaving the compiler costs nearly unchanged. The ceiling remains far above the requested budget on all release tables.