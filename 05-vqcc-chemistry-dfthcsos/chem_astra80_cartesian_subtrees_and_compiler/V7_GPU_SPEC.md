# V7-APEX experiment for #81

**Run one matched pilot at 11/127/42, J=5, before a long lock.** The existing strict11 control passes chemistry at 19.7093 / 19.5306 mHa and λ_eff 46.932334. Its four leaders cost 1,112 CCX. The measured total is 4,039. The cap for <243M is 2,892 at λ_eff 46.94. That leaves **1,780 CCX across 11 followers**, or 161.82 each. No passing candidate meets this cap.

| Priority | Candidate | Measured circuit | Conditional at 46.94 | Evidence and decision |
|---|---|---:|---:|---|
| 1 | 11/127/42, same first 4, m=22 L=6 on k=4..14 | 2,806 | 239.705M | 154 per follower. Test a learned lock. Hard projection fails at e₂=5,787.35 mHa |
| 2 | 11/127/37, J=5, m=16 L=12 | 183 per follower | 241.227M if four leaders total 1,112 | Start from #78 D at e_c=12.5221. Four-leader budget 1,158 at 11 × 183. New gauge required |
| 3 | 10/127/43, J=5, m=16 L=12 | 173 per follower | 240.885M at the same leader allowance | C=43 chemistry unmeasured. #78 B uses C=47 and e_c=11.9056 |
| 4 | 28/63/24, J=6, m=14 L=6 everywhere | 1,987 | 183.724M | Cheapest complete synthetic path. No fitted table. Requires a six-lane sign strategy |
| 5 | 11/127/37, J=6, m=18 L=6 everywhere | 1,782 | 193.451M | Synthetic. J=5, m=14 L=6 costs 1,880 and 193.890M with the existing sign-safe design |

## Pilot contract

1. Preserve the #78 A continuous checkpoint and strict11. Load independent copies. Re-score both with the fixed shifts. The A continuous control here is 11.27643 mHa. Use the exact five gauge masks from `inputs/strict.widths.json` on banks of eight for the first pilot. Train on **post-sign deltas**. Keep the 76 one-body rows in every check that the compiler prices. There is no free one-body exemption in the low-rank circuit.
2. Keep the first 20 physical words fixed for the initial experiment. Compare the original 11-follower lock against one constrained lock at k=14. Follow with k=13..14, k=9..14, then k=4..14 only while chemistry survives. Use identical row order, seed, tree, continuous state, optimizer steps and offset budget for each matched control. Changing a word also changes the following delta.
3. For each transition set h=a>>4 and l=a&15. Use `v7_tools80.low_features()` to obtain F(l)=(l₀,l₁,l₂,l₃,l₀l₁,l₂l₃). Fit a full-rank binary fan P of shape 22×30 and bank parameters V of shape H×6×22. Require D(h,l)=c(h) XOR F(l)V(h)P, over GF(2). Allow a pure low offset only on the four address bits and the three monomials l₀l₁, l₂l₃, l₁l₃. All 16 low labels are distinct. Reserve true zeros for invalid padding in any J=6 experiment.
4. Initialize each bank by minimizing current curvature-weighted bit costs over the 128 possible constant-plus-six-feature functions per active coordinate. Refit dependent columns and bank intercepts against the **whole word** objective. Alternate legal codeword moves with exact W block refits and L-BFGS on remaining angles. Never apply binary projection as the last step. Re-optimize copy rotations and offsets to recover λ_eff and E_gap. The CPU pilot optimized e₂ and did not impose the full λ objective.
5. Check every saved discrete state using `evaluate_dfthc_angle_words`, both errors ≤20 mHa, λ_eff ≤46.94, Λ>49 and 3.914898<E_gap≤2Λ. At each stage record total violations, post-sign m and L, actual cumulative emitted CCX, both errors and λ_eff. Reject a long run if the first constrained lock cannot restore the gate at matched compute. Use 13.5 mHa as a continuous screening threshold only.
6. For the six-feature compiler use `chains80.narrow(prev, post, g16, seed, use_gauge=False)` in a CPU child for the exact M8 gauge. Pass an H×5 zero placeholder for g16 only when the gauge is unchanged and excluded. Validate the returned operations with `trace80.verify_trace`. For the L=12 fallback plant a genuine M16 gauge before training. Use `quad_indices` and `check_syndromes` on D for the three four-row checks. Preserve P through adjacent transitions and retrain the leaders. The old M8 gauge cannot supply five free M16 controls.
7. For <195M stop using four high-cost leaders. The current 11/127/42 shape leaves only 523 CCX for eleven followers at λ_eff 46.94. Test the 28/63/24 all-batch code only after a short lock survives. A J=6 table must clear the three unused final words. The #79 five-lane proof gives no J=6 guarantee.

## Do not allocate a long run

- T1, T2, T3, all six partial-MSB settings, and each correlation-reordered counterpart failed real chemistry. The best 160-iteration continuous result was 79.180 mHa. The best progressive lock gave 93.893 mHa.
- The frozen strict11 C=37 ablation gave 24.648 mHa after 25 W sweeps. Use the independently fitted C=37 checkpoint.
- At 28/64/24 the J=5 budget for 195M falls to 2,014 from 2,383 at B=63. Adding a zero-weight row preserves chemistry and loses 369 CCX of budget.
- At 22/64/24 and 14/96/31 the padded warm starts measured 18.228 and 16.339 mHa continuous. They miss the 13.5 mHa screen.
- The output widths m=22 or 24 alone do not establish loader costs. The strict11 L=15 followers cost 265–267 CCX. Even m=24 with the anchored six-feature code costs 2,931 per pass, above the 2,892 cap.

## Integration

Import only `v7_tools80` in the trainer. It has no environment, device, working-directory or memory-limit side effects. It supplies the masks, sign-safe trees, signed-bin bounds, low features and mixed ranks. Its compile_transition function launches an isolated CPU child. For the anchor pilot pass narrow=True and use_gauge=False. This route reproduced 154 CCX in the bridge test. Use the CPU scripts in a separate process. They disable GPU visibility, enter this directory and enforce a Windows working-set cap. The tested DLLs target the current CPU. Rebuild them with `python -B build.py` on another Windows CPU. See the [experiment report](V7_CARTESIAN_BLUEPRINT.md) for proof scope and commands.

