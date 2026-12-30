# KILL J = 6 for the next V7-APEX GPU run

Keep J = 5 for #82. **Six lanes lost all 32 equal-budget score comparisons** and all 16 comparisons at matched two-body error ceilings on the two complete checkpoints. At a shared λ_eff of 46.93 the penalty ranged from **+2.660M to +41.724M**. Every newly constrained or directly rounded table failed chemistry, so its score under the verifier's rejection rule is **∞**.

The six-lane tree itself worked. It preserved all 75 payloads for all 64 gauge assignments and lowered raw e₂ in 16 of 16 matched tests. On the released controls below, re-encoding the same chemistry for J = 6 cost more CCX and seven more qubits. These controls are the most direct comparison at equal physical accuracy.

## Same physical factors, measured λ_eff

The original evaluator and score formula use the actual words and emitted gates below. We ran a Windows symbolic backend through the original Python family checks. No official Kickmix run, salts, GPU lock or submission took place.

| Released shape | e₁ / e₂ (mHa) | λ_eff | Q₅ / Q₆ | CCX₅ / CCX₆ | Score₅ / score₆ (M) |
|---|---:|---:|---:|---:|---:|
| 11/127/37 | 17.4759 / 19.8661 | 46.934875 | 405 / 412 | 4761 / 5301 | 303.397 / 329.525 |
| 28/63/24 | 12.8053 / 19.0091 | 46.929800 | 390 / 397 | 6684 / 7636 | 352.380 / 394.179 |

The two five-lane controls use the same local compiler portfolio as J = 6. The supplied #77 record of 276.908M used different optimized gates and a different 11/127/37 table. This study did not beat it. At λ_eff = 46.93, beating it on 11/127/37 with six lanes requires at most **3,941 CCX** and a passing table.

## Equal active budgets

B counts independent mixed payload directions for actual edges. For each k we measure the rank of the adjacent XOR after removing pure high and low functions, restricted to live output lanes. We charge every gate on the whole register. Reducing the number of loaders by two did save 21–41 CCX at A = 1,219, but the qubit penalty outweighed that saving. At the other three sizes CCX also increased.

Each entry gives **J5 / J6**. CCX counts are exact for the least-cost emitted combination of three engines at each fixed table, layout and allocation. All combinations use the same words at each boundary, so choosing the cheapest engine per loader minimizes the sum. No global optimum over tables, codes, schedules or circuits is claimed. Scores below are conditional at 46.93. [The full ledger](j6_vs_j5_equal_bits.csv) includes exact integer T×Q, actual λ_eff, e₁, e₂, cumulative e₂ cost per removed bit, score_from_metrics, counts and rank by loader.

| Shape | B | CCX per pass | Model score (M) | Δ₆₋₅ (M) |
|---|---:|---:|---:|---:|
| 9/127/45 | 220 | 2646 / 2625 | 222.644 / 225.680 | +3.036 |
| 9/127/45 | 250 | 2865 / 2835 | 230.969 / 233.801 | +2.832 |
| 9/127/45 | 280 | 3074 / 3036 | 238.914 / 241.573 | +2.660 |
| 9/127/45 | 310 | 3282 / 3255 | 246.820 / 250.042 | +3.222 |
| 9/127/45 | 340 | 3495 / 3465 | 254.917 / 258.163 | +3.246 |
| 9/127/45 | 380 | 3770 / 3744 | 265.371 / 268.952 | +3.581 |
| 9/127/45 | 420 | 4046 / 4025 | 275.863 / 279.818 | +3.956 |
| 9/127/45 | 450 | 4265 / 4224 | 284.187 / 287.514 | +3.326 |
| 10/127/43 | 220 | 2808 / 2841 | 232.965 / 238.267 | +5.303 |
| 10/127/43 | 250 | 2991 / 3051 | 239.921 / 246.388 | +6.467 |
| 10/127/43 | 280 | 3200 / 3275 | 247.866 / 255.050 | +7.184 |
| 10/127/43 | 310 | 3408 / 3506 | 255.772 / 263.983 | +8.210 |
| 10/127/43 | 340 | 3621 / 3720 | 263.869 / 272.258 | +8.389 |
| 10/127/43 | 380 | 3896 / 4017 | 274.323 / 283.743 | +9.420 |
| 10/127/43 | 420 | 4172 / 4310 | 284.815 / 295.074 | +10.259 |
| 10/127/43 | 450 | 4391 / 4512 | 293.140 / 302.885 | +9.746 |
| 11/127/37 | 220 | 3111 / 3255 | 240.643 / 250.371 | +9.728 |
| 11/127/37 | 250 | 3266 / 3458 | 246.535 / 258.221 | +11.686 |
| 11/127/37 | 280 | 3468 / 3781 | 254.214 / 270.712 | +16.498 |
| 11/127/37 | 310 | 3678 / 4079 | 262.197 / 282.235 | +20.039 |
| 11/127/37 | 340 | 3928 / 4295 | 271.700 / 290.588 | +18.888 |
| 11/127/37 | 380 | 4257 / 4704 | 284.206 / 306.404 | +22.198 |
| 11/127/37 | 420 | 4532 / 5051 | 294.660 / 319.823 | +25.163 |
| 11/127/37 | 450 | 4764 / 5300 | 303.479 / 329.452 | +25.973 |
| 28/63/24 | 220 | 4254 / 4476 | 263.431 / 276.431 | +13.001 |
| 28/63/24 | 250 | 4604 / 4756 | 276.243 / 286.865 | +10.622 |
| 28/63/24 | 280 | 4755 / 5272 | 281.770 / 306.092 | +24.322 |
| 28/63/24 | 310 | 4946 / 5682 | 288.762 / 321.370 | +32.608 |
| 28/63/24 | 340 | 5373 / 6046 | 304.392 / 334.933 | +30.541 |
| 28/63/24 | 380 | 5980 / 6572 | 326.612 / 354.533 | +27.922 |
| 28/63/24 | 420 | 6361 / 7174 | 340.558 / 376.965 | +36.407 |
| 28/63/24 | 450 | 6684 / 7634 | 352.382 / 394.106 | +41.724 |

The first two shapes use the first 9 or 10 complete groups of 11/127/37, with zero columns added to W and the offsets to match C. Their errors are measured truncation controls. They do not predict trained 9/127/45 or 10/127/43 performance.

## What the tail costs

The checker starts at orbital 0 and rejects a different root. It requires exactly 13 loaders of six 7-bit registers, selection width 11 and at most 75 scratch qubits. The last three registers must become zero **after** ANGLE_12. Their incoming 21 bits still need to be cleared. The last batch carries at most 18 new payload bits. The erased payload added 18 independent XOR directions on all 32 tables. At B = 340 the last loader introduced 12 and implemented rank 30. At B = 450 the full pass introduced 450 and implemented a sum of ranks of 468.

Q = P_prep + 7J + max(Tmp_prep, Tmp_angle). This gives 405 → 412 for the 127-row shapes and **390 → 397** for 28/63/24. Total Toffolis equal twice the emitted per-pass CCX plus 6,422 / 6,641 / 6,439 / 5,885 in increasing address order. At 11/127/37 and B = 340, J = 6 needs ≤3,806 CCX to beat J = 5 at equal λ_eff. We measured 4,295.

## Matched integer chemistry

Each pair uses its own sign-safe tree on the same continuous checkpoint. Two leaders remain free. From batch 2 onward the trellis imposes the same number of deleted bits per pass, proportionally distributed over live angles. It minimizes a separable curvature penalty exactly within those check groups. We then evaluate actual errors with the original fixed shifts and full FCIDUMP. A projection can change e₁ substantially. All values in this table exceed the 20 mHa e₂ limit.

| B | e₂ on 11/127/37 (mHa) | e₂ on 28/63/24 (mHa) |
|---|---:|---:|
| 220 | 908.714 / 874.461 | 1001.660 / 868.261 |
| 250 | 661.621 / 600.093 | 721.558 / 589.395 |
| 280 | 570.460 / 482.879 | 587.350 / 477.135 |
| 310 | 409.583 / 368.316 | 412.944 / 371.920 |
| 340 | 330.507 / 305.726 | 351.278 / 300.269 |
| 380 | 260.730 / 257.061 | 272.544 / 252.513 |
| 420 | 246.529 / 241.823 | 245.383 / 230.162 |
| 450 | 237.076 / 233.808 | 231.873 / 221.976 |

At the five-lane B = 450 e₂ ceiling for 28/63/24, six lanes could drop to 420 bits. They still cost 7,174 versus 6,684 CCX and +24.583M at 46.93. [The error-ceiling sweep](results/error_caps.csv) minimizes conditional cost over the eight measured budgets at each five-lane e₂ ceiling. It also tests simultaneous e₁ and e₂ ceilings. Empty B₆ means no feasible six-lane point on that grid.

## Trees and compiler checks

The top-level trees target 11/127/37. [The other arrays](trees) include 28/63/24. The minimum-error and maximum-follower files coincide because the best observed quantizer was fully protected. With continuous error removed in quadrature, the balanced / J5 / J6 errors are 287.302 / 236.716 / 233.443 mHa and 262.181 / 231.570 / 221.659 mHa. The separate stiff-prefix trees place 61.85% and 62.44% of the weighted tangent mass in B0–B1, with mean leader-to-follower ratios 8.918 and 9.142. Their raw e₂ rises to 278.034 and 264.802 mHa.

For a signed chart q ∈ [−32,31], bits 6 and 5 agree. Traverse the edges backward with all leaf masks zero. At each edge (p,c), equal incoming masks make the sign multiplying q positive for every G. The only change is bit 6 toggled by G[k mod 6], so the merged mask is mask[p] XOR 2^(k mod 6). Our construction satisfies equality 75 times and ends at mask 3, giving a global sign (−1)^(G₀ XOR G₁). Padding creates no rotations. [The sign receipt](receipts/certificate.json) covers all 64 assignments, every signed value at every edge and extreme branches. The largest absolute component difference was 6.66 × 10⁻¹⁶, with zero bit or transition leakage.

[The 396-loader grid](j6_compiler_frontier.csv) includes actual 3+8 leaders, 4+7 asymmetric followers, 5+6 resident followers, last loaders and three-low-check projections. The latter alter rows and are excluded from the matched chemistry comparison. Across the grid and 68 full families we emitted 3,252 loader instances including repeated cases. Both directions passed 9,620,460 address tests and 39,024 of 39,024 injected faults were rejected. These are proofs on the two reachable word states per address. The use of gauge wires as controls leaves the stronger arbitrary-input XOR oracle unproved.

[Four additional within-group row permutations](results/permuted_passes.csv) achieved three low-address checks without changing the physical factors. Recompiling all 13 loaders at B = 220 saved another 18 CCX on 11/127/37 and 19 on 28/63/24. Six lanes still lost by 9.032M and 12.293M respectively. The main table keeps the shared source-order protocol. The CSV also records the best six-lane cost after these extra trials.

**Resource exception.** The production Python peak was 356,536,320 bytes. An early exploratory search reached a sampled 463,532,032 bytes (442.06 MiB), over the decimal 450 MB limit. It was stopped and its results were discarded. [Methods and reproduction](RUN.md) and [the audit](audit.json) give scope, hashes and limits.
