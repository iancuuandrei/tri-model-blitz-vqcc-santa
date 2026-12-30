# FeMoCo V7 CPU feasibility

**Six adjacent followers pass chemistry. Neither score target fell.** The lowest projected score among the passing tables came from (24,15) on k=9…14. The 15 emitted loaders total **4,106 CCX**, at most 128 wires each, with 90/90 corruption tests rejected. The unmodified angle-word evaluator returned **16.150150 / 19.830292 mHa**, Λ 283.2567057631, gap 3.914912 Ha and λ_eff 46.9310517353. At Q=407 the resource product is **289.321909M**. No official salts were run. This is a symbolic circuit result and a score projection. No candidate qualified for the conditional best_cpu_v7_table.npz release.

The passing six-lock archive is [extra06.npz](tables/extra06.npz), SHA-256 `67bb9a413f1972067ded375515b79d0d8c1a629cdb36677660c21d5ae6bc3237`. See its [official receipt](receipts/extra06.json) and [trace index](results/extra06_pass.json). Its counts in application order are **287 274 275 275 275 275 275 276 274 270 269 271 270 270 270**. All tables include one-body addresses. The original source table, strict11 and each derived archive remain separate.

**Best return per mHa.** The paired (24,12) single lock saved 40 CCX for 0.8580 mHa, or 46.62 CCX/mHa. The most compressed passing (16,12) trial saved 93 for 2.1173 mHa, or 43.92 CCX/mHa. Extra recovery budgets differed.

## GPU recommendation

**Run one short paired (16,12) pilot on the independently fitted 11/127/37 state.** Plant a pure M16 gauge first. Start on D14, optimize both endpoints, and preserve the winning delta while updating the row-common XOR. Alternate W, copy and offset recovery with continuous optimization on the other angles. If the single-lock chemistry gates survive, jointly optimize D13 and D14 before expanding the suffix. Keep a (24,12) two-lock control. Stop the long run if the two-lock test fails at matched compute.

This is a screening choice. The measured 183-CCX circuit is in the right budget class on a 1,473-address table. At 46.94 the C=37 shape allows 3,171 CCX for a score below 243M. Whether the C=37 model absorbs these constraints is unknown. The final C=42 (16,12) trial reached **17.251575 / 19.421698 mHa**, λ_eff 46.930169, a **pass**. Its [receipt](receipts/limit16.json) is a single-follower result only. At C=42, even the less constrained (24,12) chemistry fit moved from 18.162360 to 25.242632 mHa on adding a second lock. Changing the tree, C or training trajectory invalidates extrapolation of these slopes.

**Defer the 195M run.** With the actual first four loaders of the best pass costing 1,111, C=42 leaves only 524 of its 1,635 budget for the remaining eleven. A different shape and cheaper leaders or an all-batch code are necessary for the tested designs. 28/63/24 has a larger budget, but has no chemistry or six-lane sign proof in this study. No alternate shape is asserted to pass.

## Matched k=14 ladder

All errors and differences are mHa. Reference e₂ is 17.304366404456. The original unconstrained ANGLE_14 was emitted and verified at 276 CCX with the 3+8 leader engine. “Saved / mHa” is (276 − CCX) / Δe₂, even on failures. H reduction compares the initial and permuted local objectives. A passing row must simultaneously meet both 20 mHa limits, Λ > 49, 3.914898 < E_gap ≤ 2Λ and λ_eff ≤ 46.94. Full precision and trace hashes are in [single_follower_pareto.csv](single_follower_pareto.csv).

| m | L | CCX | e₁ | e₂ | Δe₂ | λ_eff | saved / mHa | H reduction | Gates |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 24 | 15 | 270 | 23.0386 | 17.8938 | +0.5894 | 46.929238 | 10.18 | 67.9% | miss |
| 22 | 15 | 251 | 26.1266 | 18.6766 | +1.3722 | 46.929471 | 18.22 | 61.2% | miss |
| 18 | 15 | 221 | 44.3528 | 23.0719 | +5.7675 | 46.936838 | 9.54 | 53.9% | miss |
| 16 | 15 | 207 | 55.0971 | 29.1000 | +11.7956 | 46.992696 | 5.85 | 55.0% | miss |
| 24 | 12 | 236 | 54.4657 | 25.3506 | +8.0462 | 46.944124 | 4.97 | 90.6% | miss |
| 22 | 12 | 225 | 60.7100 | 27.9877 | +10.6834 | 46.954527 | 4.77 | 85.0% | miss |
| 18 | 12 | 195 | 93.0793 | 40.1498 | +22.8455 | 47.098320 | 3.55 | 79.4% | miss |
| 16 | 12 | 183 | 107.9964 | 46.9653 | +29.6609 | 47.183037 | 3.14 | 74.4% | miss |
| 24 | 10 | 207 | 96.8647 | 42.0703 | +24.7659 | 47.178352 | 2.79 | 81.3% | miss |
| 22 | 10 | 198 | 95.0175 | 43.0066 | +25.7023 | 47.149162 | 3.03 | 72.3% | miss |
| 24 | 8 | 180 | 149.8801 | 62.2908 | +44.9864 | 47.738960 | 2.13 | 64.3% | miss |
| 22 | 8 | 172 | 164.2934 | 59.1143 | +41.8099 | 47.261776 | 2.49 | 75.1% | miss |
| 30 | 6 | 173 | 275.4208 | 93.4259 | +76.1216 | 48.674437 | 1.35 | 67.7% | miss |
| 24 | 6 | 155 | 410.3336 | 99.9454 | +82.6411 | 47.783024 | 1.46 | 65.8% | miss |
| 22 | 6 | 149 | 403.1627 | 96.8541 | +79.5497 | 48.188297 | 1.60 | 68.3% | miss |

This first ladder fixes B13, with every two-body word outside B14 unchanged except for reordering and gauge placement. It uses seed 82, the original tree, the same base weights and fixed shifts. The structured search tries 512 within-bank order proposals. L15 instead uses full-syndrome pricing and up to eight Hungarian rounds within each rho and the one-body block. Both terminal batches have invariant payloads under replanting on this tree. The one-body prefix may move during recovery. All 15 points used five conditional PSD sweeps, a 1.5% damped update towards those optima, at most 90 joint L-BFGS iterations, a gap retraction, up to 100 copy-rotation steps and 15 free-prefix rounds. The conditional PSD solve is exact on the retained numerical span for each isolated block. The joint fit is local. Some line searches stopped early, including both L6 endpoints. Every saved state is scored independently. None of these 15 fixed-budget rows passed all gates.

The CSV keeps the primary measurements intact and links separately budgeted attempts in the recovery columns. Blank cells mean the extra search was not run.

## What stronger recovery changes

| m | L | CCX | e₁ | e₂ | Δe₂ | λ_eff | saved / mHa | H reduction | Gates |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 24 | 15 | 270 | 12.9362 | 17.7565 | +0.4521 | 46.928900 | 13.27 | 67.9% | pass |
| 22 | 15 | 251 | 14.3613 | 18.4527 | +1.1484 | 46.937340 | 21.77 | 61.2% | pass |
| 24 | 12 | 236 | 13.6658 | 18.1624 | +0.8580 | 46.929060 | 46.62 | 82.9% | pass |
| 22 | 12 | 225 | 14.5063 | 18.4884 | +1.1840 | 46.931442 | 43.07 | 74.7% | pass |
| 18 | 12 | 195 | 16.8954 | 19.4959 | +2.1915 | 46.929160 | 36.96 | 60.6% | pass |
| 16 | 12 | 183 | 17.2516 | 19.4217 | +2.1173 | 46.930169 | 43.92 | 47.0% | pass |
| 30 | 6 | 173 | 22.0740 | 26.5777 | +9.2733 | 46.940755 | 11.11 | 70.1% | miss |
| 22 | 6 | 149 | 24.6436 | 27.6553 | +10.3509 | 46.947105 | 12.27 | 65.8% | miss |

These rows use more work and different degrees of freedom. The L15 rows add one-body syndrome and full residual updates. Both terminal blocks may move. For L12 and L6, price each delta using all 64 choices of its predecessor, optimize legal bank assignments, then use nine coupled residual passes with the same per-lane XOR applied at both endpoints. These passes keep D14 exactly fixed. The 18- and 16-bit L12 rows include eighteen further residual passes. The 16-bit trial then received another W and offset fit plus 20 residual iterations. Keeping that same D14 and adding D13 gave **29.0989 / 31.6017 mHa**. The extra 16-bit W optimization stopped early at iteration 57. The [183-CCX table](tables/limit16.npz) is a feasible local result. Its [trace](results/limit16_angle.json) is bound to the exact post-sign words. The permutation column refers to the initialization, before physical residual refinement. [single_recovery.csv](single_recovery.csv) includes the intermediate rows, the final 16-bit trial, and each gate trace.

**Dropping output compression recovers little of the L6 error.** At fixed predecessor, m=30 improves e₂ by 3.428152 mHa over m=22. With paired recovery the two errors are 26.577664 and 27.655275 mHa, a difference of 1.077612 mHa. The original narrow emitter costs 174 versus 149 with the five real gauge controls and 184 versus 154 without them. The two-phase static emitter costs 173 versus 149. L6 therefore remains outside the gate even at full output rank in these experiments.

## Scaling on the original shape

Each cell gives e₁ / e₂ / CCX per pass. Check marks denote passing chemistry. This table uses the same fast, non-beam 4+7 pricing policy for reproducible full-pass comparisons. Every row has fifteen actual traces. [multi_follower_scaling.csv](multi_follower_scaling.csv) also gives the higher-effort 3+8 plus beam compilation of the six-lock table and the per-depth finite differences. A product computed from failed chemistry is ineligible.

| Locks | (24,15) | (22,15) | (24,12) |
|---:|---:|---:|---:|
| 1 | 13.732 / 17.479 / 4985 ✓ | 17.635 / 17.560 / 4963 ✓ | 13.666 / 18.162 / 4936 ✓ |
| 2 | 13.280 / 17.613 / 4935 ✓ | 20.465 / 18.285 / 4905 | 22.599 / 25.243 / 4853 |
| 4 | 14.100 / 19.006 / 4844 ✓ | 30.852 / 23.816 / 4787 | 56.461 / 60.741 / 4681 |
| 6 | 16.177 / 20.248 / 4755 | 36.234 / 28.473 / 4660 | 98.233 / 87.243 / 4508 |
| 8 | 16.591 / 21.851 / 4663 | 40.281 / 31.416 / 4541 | 134.556 / 108.982 / 4332 |
| 10 | 19.519 / 24.945 / 4569 | 51.420 / 40.205 / 4420 | 292.960 / 173.243 / 4160 |
| 11 | 20.613 / 26.940 / 4522 | 58.351 / 43.493 / 4359 | 322.272 / 181.643 / 4073 |

The (24,15) chain reprices gauge-dependent row destinations, eliminates the free syndrome exactly at fixed labels and alternates bank updates with Hungarian assignment. The initial six-lock run missed at e₂ 20.247871. Ten more residual steps recovered the passing 19.830292. The fast emitter charged 4,754 for that exact archive, and the stronger compiler reduced it to 4,106. The (22,15) sweep fixes the endpoint-derived order with two label rounds and a shorter recovery. Seven extra residual steps on its two-lock point gave 13.452910 / 18.088971 mHa. The (24,12) sweep freezes later deltas, pools whole-word costs through the tail, and refits the free endpoint. These are separate search schedules. Differences between columns do not isolate rank alone.

### Measured slopes under a frozen D14

A separate matched stress adds D13 by changing B12 at the same row order. The first delta remains bit-exact. The final column is (e₂ at two locks − base e₂) / 2. These are local finite differences under a specified procedure. They do not predict a constant cost per follower. See [stress_slopes.csv](stress_slopes.csv).

| m | L | e₂ at 1 | e₂ at 2 | second increment | mean increment |
|---:|---:|---:|---:|---:|---:|
| 24 | 15 | 17.8938 | 18.9778 | +1.0840 | 0.8367 |
| 24 | 12 | 25.3506 | 57.3896 | +32.0390 | 20.0426 |
| 24 | 10 | 42.0703 | 81.5453 | +39.4750 | 32.1205 |
| 24 | 8 | 62.2908 | 133.4290 | +71.1383 | 58.0623 |
| 22 | 6 | 96.8541 | 185.5270 | +88.6729 | 84.1113 |

### Resource ceilings

These are integer upper budgets from the official preparation formulas at assumed λ_eff 46.94 and J=5. Only the 11/127/42 circuits were emitted in this study. The actual score formula used above is λ_eff × Q × (T_nonloader + 2 × CCX_pass).

| R/B/C | Q | T_nonloader | <243.73M | <243M | <195M |
|---|---:|---:|---:|---:|---:|
| 11/127/42 | 407 | 6935 | 2911 | 2892 | 1635 |
| 11/127/37 | 405 | 6439 | 3190 | 3171 | 1909 |
| 10/127/43 | 405 | 6641 | 3089 | 3070 | 1808 |
| 28/63/24 | 390 | 5885 | 3714 | 3694 | 2383 |

## Calibration and proof scope

- The M16 controls come from seed 6174 with the first bank zero. The independent #77 rewrite and the compiler rewrite agreed bit for bit. Canonicalizing and replanting recovered the input words exactly. Across 794 sign changes the largest sign-adjusted orbital component discrepancy was 8.33 × 10⁻¹⁶. A separate independent shuffle of all 76 one-body rows and each set of 127 two-body rows, carrying W, preserved both errors within 10⁻⁹ mHa. The [symmetry receipt](results/symmetry.json) records the floating-point differences. The separate #79 tree differs from the base tree and was not substituted.
- Write p = uuᵀ, D = u′uᵀ + uu′ᵀ and B = Σ_c w_ic X_c. Differentiating the two-body Gram gives D⊗B + B⊗D. Its squared Frobenius norm is 4‖u′‖²‖B‖² + 8(u′ᵀBu)². One-body rows use 2λᵢ²‖u′‖² with the current Hungarian assignment held fixed. Multiply by (π/64)² for bin weights. These are exact Jacobian norms. The diagonal quadratic model excludes cross terms and higher-order residual curvature. The [tests](results/tests.json) check finite differences, every syndrome on three small problems, 85 code combinations, and the exact fixed-order L15 solution.
- L12 uses the requested disjoint four-sums. L10 adds (6,7,14,15) and (0,2,8,10). L8 needs four independent quadratics in addition to the four linear features to have seven checks. It uses monomial masks 3,12,5,10. Three quadratics would give L7. L6 uses masks 1,2,4,8,3,12. The C++ search scores full signed words and verifies an explicit c,V,P reconstruction. Its structured solutions are local. It does not prove a global minimum or physical impossibility.
- The two-phase L6/L8 emitter keeps 92 high functions live and reuses two low temporaries. Every reported implementation was replayed on all 1,473 legal addresses in both directions. Each HMR phase coefficient must cancel, scratch must return to zero, and six corruptions per loader must fail. This proves reachable-state action. Official salt certification and behavior on arbitrary input words remain outside the scope of this proof.
- All quoted chemistry uses the unmodified official angle-word evaluator on the actual emitted post-sign table, with the packaged shifts and raw checked FCIDUMP. [audit.json](audit.json) indexes hashes, memory observations and proof replay. [REPLAY.md](REPLAY.md) provides the trainer interface and run order. No GPU work, salt runs, uploads or edits to reference directories occurred.
