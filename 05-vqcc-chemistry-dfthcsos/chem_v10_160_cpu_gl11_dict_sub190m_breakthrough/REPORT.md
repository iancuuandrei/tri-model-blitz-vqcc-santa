<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN 160 · FeMoCo address compression

**VERIFIED 337,543,723.619 on the new 11/127/37 table.** The unmodified official verifier returned PASS for all 15 real circuits. The result is above the supplied #148 reference of about 255.45M. No sub-190M submission emerged.

| Route | Decision | Evidence |
|---|---|---|
| A · full dictionary | REVISE | K≤256 is mathematically excluded. The best K=512 and K=1024 fits reached 81.015 and 38.300 mHa. Neither meets the 14 mHa goal. |
| B · suffix | KILL the tested snap | All 16 raw tests failed. The best pair was 215.2513 / 54.2053 mHa. |
| C · exempt prefix | GO for chemistry, REVISE for cost | Five repaired B14 endpoints passed raw replay. The actual B13→B14 transition still has mixed rank 30. Enforcing the shared m16 contract on both endpoints lost the pass. |

## Verified result and price of an exemption

The best minimax repaired table had **e1 = 18.164293866 mHa, e2 = 19.396672631 mHa**, λ_eff = 51.5647647644, gap = 4.664010249 Ha and Λ = 287.3790808651. The #158 comparison in its saved results was 25.982641436 / 23.110628520 mHa. Different constraint schedules prevent attributing the full change to the prefix alone.

The real family used **4,862 CCX/pass**, 6,439 non-loader Toffolis, 16,163 total Toffolis, 128 ANGLES qubits and 405 whole-walk qubits. The cap applies to ANGLES. Official verify ran 94,272 address shots, each traversing both directions. The independent family check used 4 × 16 shots per address per direction and per-file fault injection. Full receipt in official_C.json. The submission digest is 8768d042cf41d029936a190767bce0b6220913abc6cf599b106657b6f140049f.

| Matched synthetic A=1473, L15 m16 | CCX | Width |
|---|---:|---:|
| Planted with 19 high controls | 185 | 118 |
| Strict XOR, same core delta | 213 | 128 |
| Four free prefix banks, arbitrary 7-bit words | 280 | 128 |

The exact marginal cost in this construction is **+95 CCX**. Making the core independent of the arbitrary incoming prefix costs 28. Four ANDs detect the five upper zero bits. Another 63 ANDs generate all nonconstant gated low monomials. CNOT fanout writes the 64-row correction. HMR and conditional phase corrections free all scratch. The correction alone costs 67. The matched proof covers h<4. Chemistry below uses h<5 or h<8. No price equivalence between those cutoffs is assumed.

## Circuit evidence

Every GL map is an invertible CNOT shear or composition of shears on the full 11-bit selection register. Apply the listed sequence, operate on the first k address qubits, then reverse the sequence. Each wrapper spends zero CCX and zero scratch. Only the projection onto the first k bits is many-to-one. The implementation checks bijectivity over 2,048 inputs, the unused selection wires in the inner circuit, and full endpoint recovery for each legal A. The inner loader can allocate up to 82 scratch qubits.

| k | B0 car5 | Dense B1 | L15 m16 | L12 m16 | Maximum ANGLES width |
|---:|---:|---:|---:|---:|---:|
| 7 | 71 | 66 | — | — | 73 |
| 8 | 97 | 98 | 82 | 82 | 104 |
| 9 | 157 | 157 | 113 | 113 | 107 |
| 10 | 238 | 232 | 196 | 164 | 128 |

Each price above was recovered on A = 1,406, 1,408, 1,473 and 1,501. For k≥8 an extra dense bridge prepares the planted endpoint. The table excludes that bridge. K=1024 uses the #153 cache with a fixed 11-bit public layout for dense loads. Smaller dictionaries use the #153 emitter, #112 paired planes and full high/low monomial bases. L12 and L15 can cost the same under a smaller low-bit split. These are achieved prices for the saved fixtures, without an optimality claim.

Across **118 loader instances in 20 family checks**, every KMB has a matching hash and symbolic proof, at least 12 rejected mutations, no Z_POW and zero word, phase, scratch or selection errors. The mutations target symbolic endpoint and measurement invariants. Official recovery checks the originals. Of the 118 instances, 103 are synthetic. Duplicate bytes across different address counts are counted once per test. Only the real 15-loader family has both an official score and matching raw chemistry.

## PROJECTED scores in millions

The complete synthetic 14/95/29 k=8 family measured 1,463 CCX/pass at width 104. The k=9 family measured 2,355 at width 107. Each traversed every address. The k=7 and k=10 values use B0 + 14 × B1. Projection uses #153's λ_eff assumption of 46.94, the measured widths, unmodified heuristic_costs and a cross-check against resource_costs. The formula is λ_eff × Q × (T_fixed + 2 × CCX/pass). None of these price rows asserts passing chemistry. Choosing a separate H1 table would require extra circuitry.

| R/B/C | A | Q | T_fixed | k7 · 995 | k8 · 1,463 | k9 · 2,355 | k10 · 3,486 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14/95/29 | 1406 | 405 | 5554 | 143.417 | 161.211 | 195.126 | 238.128 |
| 15/95/27 | 1501 | 405 | 5548 | 143.303 | 161.097 | 195.012 | 238.014 |
| 18/95/22 | 1786 | 406 | 5485 | 142.456 | 160.294 | 194.293 | 237.401 |
| 20/95/20 | 1976 | 406 | 5512 | 142.970 | 160.808 | 194.807 | 237.916 |
| 12/111/33 | 1408 | 405 | 5913 | 150.242 | 168.036 | 201.951 | 244.953 |
| 12/111/35 | 1408 | 405 | 6100 | 153.797 | 171.591 | 205.506 | 248.508 |
| 16/79/25 | 1340 | 404 | 5080 | 134.074 | 151.824 | 185.655 | 228.551 |
| 20/63/22 | 1336 | 389 | 4829 | 124.513 | 141.604 | 174.179 | 215.482 |

## A · Continuous expressivity

For a dictionary D, let Z contain the vectorized projectors dᵢdᵢᵀ with off-diagonal entries weighted by √2. Stack the weighted factors as Y and fit YᵀY to the shifted packed M. The factorization has rank at most min(K, R C) and is positive semidefinite. Orthogonal invariance of the Frobenius norm and spectral truncation imply that the best PSD rank-s approximation keeps the largest s positive eigenvalues. The discarded positive spectrum and all negative eigenvalues contribute their squared norms. The resulting lower bounds are 294.413909 mHa at K=128 and **33.768482 mHa at K=256**, before any group or quantization penalty. This rules out the 20 mHa target there. The K=512 and K=1024 rank-only bounds are 1.139588 and 0.297791 mHa. Those bounds leave room for better fits.

The FP64 target agrees with the reconstructed shifted integrals to 1.39×10⁻¹⁷ entrywise. Starting from the #156 relaxed 12/111/35 checkpoint, weighted assignment anchors the strong rows and merges competing projectors with sign alignment. Conditional PSD eigensolves alternate with preconditioned shared-direction L-BFGS. The last column counts line-search objective calls. The two 12/111/33 leaders received 450 extra iterations in three blocks. Budgets differ. The measurements are feasible upper bounds on minimum error. They do not prove a global minimum or eliminate larger K.

| K | R/B/C | e_c mHa | λ_eff | Tied e1 mHa | H2 pair coverage | Calls |
|---:|---|---:|---:|---:|---:|---:|
| 256 | 14/95/29 | 734.869547 | 100.039857 | 2841.9768 | 73.61% | 95 |
| 256 | 16/79/25 | 899.764199 | 122.668093 | 3688.5416 | 63.29% | 95 |
| 256 | 18/95/22 | 630.373829 | 90.549993 | 2452.5098 | 76.62% | 96 |
| 512 | 12/111/33 | 81.014592 | 71.169488 | 2555.0143 | 35.13% | 611 |
| 512 | 14/95/29 | 235.954122 | 74.938851 | 2783.4957 | 30.23% | 134 |
| 512 | 16/79/25 | 268.176271 | 72.809703 | 2955.6980 | 26.14% | 115 |
| 512 | 18/95/22 | 211.946355 | 72.987143 | 2619.8159 | 33.42% | 115 |
| 512 | 20/95/20 | 193.063275 | 71.462472 | 2546.1728 | 34.81% | 114 |
| 768 | 14/95/29 | 132.883897 | 64.779221 | 2678.6609 | 16.93% | 104 |
| 1024 | 12/111/33 | 38.300057 | 66.660223 | 2756.7492 | 11.78% | 662 |
| 1024 | 14/95/29 | 84.243388 | 67.024525 | 2875.7889 | 10.23% | 124 |
| 1024 | 18/95/22 | 81.120124 | 66.771227 | 2927.2699 | 11.41% | 125 |

All 12 assignments have **zero collisions in each group and 76 distinct H1 addresses**. This maximizes both cardinalities. K=768 uses a 10-bit projection with 768 occupied labels on A=1406. A full binary linear image always has power-of-two size. The JSON gives all 11 column masks, CNOTs, multiplicities and group counts. Pair coverage is the fraction of unordered distinct dictionary pairs co-occurring in at least one group. For example, 20/95/20 at K=512 reaches 34.81% with this map. Even disjoint pair sets would give at most 20 × 95 × 94 / (512 × 511) = 68.26%.

The H2-only fit uses the pinned density offset and rotates copies to reduce Λ. The first 76 shared directions were evaluated without an H1 objective. The decoupled is_H1 alternative replaces those rows with the exact continuous eigenvectors of H1 prime. The official raw vector evaluator independently reproduced e2 at 38.300056733 and 81.014591699 mHa for the longer K=1024 and K=512 fits. Decoupling brings e1 below 2×10⁻¹¹ mHa in both and leaves e2 unchanged. No 7-bit pass follows from this control.

For unrestricted symmetric THC the core is P = (ZZᵀ)⁻¹ Z M Zᵀ (ZZᵀ)⁻¹. Eliminating P at each objective call permits continuous optimization of D alone. These finite-run results are 195.713747 mHa at K=256 and 37.265169 mHa at K=512. Projecting the fitted core to PSD in an orthonormal span gives 195.713747 and 37.265220 mHa. A conventional energy benchmark cannot establish the checker’s two Frobenius thresholds.

## B · Raw FCIDUMP results after suffix tying

Each pair below is e1 / e2 in mHa. The source controls at 11/127/37 and 11/127/35 replayed at 16.9150 / 15.9620 and 17.8283 / 17.2013 mHa. The reordered charts reproduce the same factors within 4×10⁻¹⁵ in Frobenius norm. Each fit used 7-bit words in a common zero-carrier gauge. Alternating exact row assignment inside each group and weighted rounding of coset means minimizes a local Schur penalty. H1 suffix words anchor the corresponding cosets. W, H2_I and unlocked H1 coordinates were refitted using solve_one, local polishing and absorb_one. All B tests used the same injective-within-group map at each k. A different map or joint training remains untested.

| Shape | k | B14 | B12–14 | B8–14 | B5–14 |
|---|---:|---:|---:|---:|---:|
| 11/127/37 | 9 | 215.2513 / 54.2053 | 1045.5053 / 240.2563 | 2637.3646 / 581.1466 | 3099.6291 / 722.2156 |
| 11/127/37 | 8 | 305.8942 / 71.7304 | 1466.4294 / 323.9870 | 3583.6684 / 782.9250 | 4229.3084 / 1004.4922 |
| 11/127/35 | 9 | 228.8502 / 55.6340 | 855.8119 / 203.9846 | 2418.4556 / 526.5740 | 3137.0370 / 687.1157 |
| 11/127/35 | 8 | 274.3186 / 67.9500 | 1303.3294 / 273.4768 | 2905.6178 / 705.3168 | 4157.0306 / 959.1633 |

## C · Raw FCIDUMP results after prefix exemption

Every pair is e1 / e2 in mHa. Initial snaps use balanced planted widths 3,3,3,3,2 or 4,3,3,3,3. Shared lifts apply across consecutive constrained endpoints. The h<5 prefix includes 76 H1 and four H2 rows. The h<8 prefix includes 76 H1 and **52** H2 rows. Zero-cost permutations can place the 48 stiffest rows of group zero there. Within-group permutations cannot gather the 48 globally stiffest rows across group boundaries. The latter are distributed across multiple groups, with 14 and 6 in group zero on the two inputs. The tests use the strongest 52 eligible rows by weighted suffix stiffness.

| Shape | m | Exempt h | B14 | B12–14 |
|---|---:|---:|---:|---:|
| 11/127/37 | 16 | <5 | 21.4047 / 23.3870 | 22.8675 / 69.3441 |
| 11/127/37 | 16 | <8 | 21.1302 / 22.6945 | 22.1463 / 65.3428 |
| 11/127/37 | 14 | <5 | 22.2025 / 26.7273 | 24.4615 / 91.7104 |
| 11/127/37 | 14 | <8 | 20.2277 / 26.2244 | 24.3313 / 83.3118 |
| 11/127/35 | 16 | <5 | 21.4032 / 23.2595 | 21.7962 / 59.3584 |
| 11/127/35 | 16 | <8 | 19.8188 / 22.9201 | 21.7736 / 58.6376 |
| 11/127/35 | 14 | <5 | 22.0562 / 25.8461 | 22.7473 / 73.5620 |
| 11/127/35 | 14 | <8 | 20.0746 / 25.4664 | 24.1784 / 70.3637 |

Refinement preserved the entire H2 B14 tail while using exact rank-two tests for other one-tick moves, W refits and joint minimization of both residuals on the fixed grid. The five successful raw cases all derive from 11/127/37 h<8 m16. The lowest λ_eff among them was 49.924947 at 18.8995 / 19.4980 mHa. Only the lowest maximum-error case received the full circuit certificate.

**Why the passing table costs more.** Constraining B14 alone leaves B13 unconstrained. Direct rank checks found m=30 even outside the exempt banks for every passing endpoint. A second experiment planted both B13 and B14. Its core mixed rank was exactly 16 and full rank was 30, as expected from the exemptions. These raw errors were 20.6568 / 44.8056 on 11/127/37 and 20.4825 / 37.8534 on 11/127/35. Neither passed. This is the more relevant cost test for an incoming follower.

## Conditional job and execution record

The C repair cleared the ≤22 mHa development gate. The requested job_04de_v10_a100_gl11_dict_sub190m.py stays local. It implements shared dictionary gather and gradient scatter, analytic matrix-free LM, preconditioned L-BFGS and a port of the v9 priority and periodic guide in 500 lock stages at β=5×10⁻⁷. The optimizer runs FP32 with TF32 disabled on the A100 branch. Final car5 recoding and checker replay use NumPy FP64. The default table ties H1 to the dictionary, and --decouple-h1 gives an independently quantized H1 diagnostic. No GPU was used and no deployment was performed. Given the measurements above, allocating a long A100 run to this H2-only objective is premature.

The CPU smoke passed the repeated-index adjoint test, lowered a small synthetic objective by LM and L-BFGS, froze all dictionary angles over 500 stages, replayed the real baseline and serialized the gathered table twice. Unmodified raw_check reported **0.0 mHa replay drift**. The compressed smoke table itself fails chemistry, as expected for a small synthetic optimizer exercise. The smoke tests code paths and serialization. A100 performance and convergence remain unmeasured.

Run from this directory under Windows with python -B -u job_04de_v10_a100_gl11_dict_sub190m.py --smoke --cpu. For Colab supply --bundle pointing at the provisioned v9 raw_check, context and M data, --fixture pointing at a valid 7-bit tree checkpoint, and optionally --seed chem/cont_1024_12_111_33_2.npz. The script contains the solver and needs no #160 helper modules. Standard reference data and the official checker are external dependencies. Output checkpoints support --resume.

The numerical workers ran CPU-only with all requested numerical thread counts set to one. The effective Windows hard limit was 184,999,936 bytes. The highest recorded process peak was **185,016,320 bytes**. The job smoke peaked at 185,012,224 bytes. Logs include an initial failed import of an unused verifier symbol and one helper-name collision. Both were corrected and rerun. No worker imported Torch. The local copies of #158 guard and numerical utilities preserve the earlier attribution. The GL code extends the Apache #153 cache and emitter.

## Evidence map

- official_C.json and passing_C contain the real certificate, factorization, tree and 15 KMBs. certify.py calls unmodified verify with 64 shots in one invocation.
- price_table_gl11_v160.json contains the 32 projections, exact heuristic terms and proof index. proofs, fixtures and kmb retain each receipt and endpoint. loader.py, extra.py and real.py emit the circuits.
- chem_gl11_v160.json contains the 12 continuous fits, symmetric controls, raw metrics, per-group collision lists, source hashes and repair checks. chem retains the checkpoints, assignment witnesses and logs. continuous_raw.json records the independent raw vector checks.
- start.py builds the spectrum. continuous.py, refine.py and reference160.py fit A. snap.py and linked.py run the initial discrete studies. deep.py, joint.py, advance.py and squeeze.py produce the repairs. replay.py runs fresh raw replays for missing receipts. inventory.py validates the saved hashes, widths, metrics and incoming ranks.
- logs/peak.jsonl lists process arguments, effective limits and peaks. smoke/smoke.json holds the CPU receipt. SHA256SUMS.txt covers all retained files except itself.
